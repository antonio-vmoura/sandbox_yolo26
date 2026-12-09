"""R13 - POST-HOC analyses (outside the five-phase protocol) added in round 3 of the VISAPP review.

Reads only report_data/: the per-image test files (r12_test_per_image, 1,000 images, Baseline and Optimized, FP32
and FP16), the per-image cross-validation files (r12_cv_per_image, 2,694 images, Baseline recipe, each fold's
best.pt on its own held-out fold) and the r12 post-hoc tables (r12_posthoc). Writes to report_data/r13_shift/.

Size classes come from the dataset resolution of the per-image files. Phase 0 downscaled every image whose longer
side exceeded 1,024 px to exactly 1,024 px, so an image was "originally small" (longer original side <= 1,023 px) if
and only if its longer side at the dataset resolution is <= 1,023 px. Since round 4, the Phase 0 manifest is in
report_data (r12_dataset_manifest.csv), and main() asserts that this rule gives the same class as the original
resolution for all 3,694 images. On the test set the 304 originally small images are exactly the 304 images of the
640 x 480 acquisition format. The per-format CIs (3,072 x 2,304, 640 x 480, other formats) are written by r12
(r12_posthoc/format_cv_test_gap.csv and format_sam3_minus_other.csv) and are not repeated here.

Analyses
  1. Holm adjustment of the 30 quintile Wilcoxon tests of r12 (SAM 3 minus six systems x five quintiles) within each
     set (test Baseline, test Optimized, CV).
  2. SAM 3 minus each system per size class (originally small vs larger), on CV and on the test set.
  3. Test minus CV JSI per system and size class (Baseline recipe), independent bootstrap of both sets.
  4. HPO effect (Optimized minus Baseline, test) per system and size class, JSI and Boundary IoU.
  5. U-Net minus each YOLO26-seg scale on the 2,694 CV images (JSI and Boundary IoU).
  6. FP16 minus FP32 per-image agreement on the test set (all systems, both variants).
  7. Spearman trend between lesion area and the paired difference SAM 3 minus YOLO26-seg within each size class.
  8. Gate confidence under the shift: median top confidence and share of images below the CV-calibrated threshold
     (50 % budget, r12_posthoc/cascade_cv_calibrated.csv), CV against test, Baseline gates.
  9. Acquisition-format composition of the CV pool and the test set, restated from
     r12_posthoc/acquisition_format.csv as "width x height" with the share in percent.

All bootstrap CIs: 2,000 resamples of images, seed 0, percentile interval (paired where both arms score the same
images, independent for test minus CV). Wilcoxon: two-sided signed-rank on the paired per-image differences.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

RD = Path(__file__).resolve().parents[1] / "report_data"
OUT = RD / "r13_shift"
OUT.mkdir(exist_ok=True)
CVDIR, TESTDIR, R12 = RD / "r12_cv_per_image", RD / "r12_test_per_image", RD / "r12_posthoc"

SYS = {"unet": "U-Net", "sam3": "SAM 3", "nano": "YOLO26-n", "small": "YOLO26-s", "medium": "YOLO26-m",
       "large": "YOLO26-l", "xlarge": "YOLO26-x"}
YOLO = ["nano", "small", "medium", "large", "xlarge"]
N_BOOT, SEED = 2000, 0


def _index(d):
    d = d.copy()
    d["id"] = d["image"].map(lambda p: Path(str(p)).stem)
    return d.set_index("id").sort_index()


def load_test(variant, prec="fp32"):
    return {s: _index(pd.read_csv(TESTDIR / f"{variant}_{s}_{prec}.csv")) for s in SYS}


def load_cv():
    out = {}
    for s in SYS:
        stem = "unet" if s == "unet" else "sam3" if s == "sam3" else f"yolo26_{s}"
        out[s] = _index(pd.concat([pd.read_csv(CVDIR / f"{stem}_fold{k}.csv") for k in range(5)]))
    ids = out["unet"].index
    for s, d in out.items():
        assert len(d) == 2694 and (d.index == ids).all(), s
    return out


def originally_small(d):
    return d[["height", "width"]].max(axis=1) <= 1023


def boot_ci(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    m = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def boot_ci_diff(a, b):
    """CI of mean(b) - mean(a) for independent samples."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(SEED)
    ma = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1)
    mb = b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
    return np.percentile(mb - ma, [2.5, 97.5])


def wilcoxon_p(x):
    x = np.asarray(x, float)
    return 1.0 if np.allclose(x, 0) else float(stats.wilcoxon(x).pvalue)


def holm(p):
    p = np.asarray(p, float)
    order, adj, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, k in enumerate(order):
        run = max(run, (len(p) - i) * p[k])
        adj[k] = min(1.0, run)
    return adj


def paired_row(x, **keys):
    lo, hi = boot_ci(x)
    return {**keys, "n": len(x), "mean_diff": float(np.mean(x)), "ci_lo": lo, "ci_hi": hi,
            "wilcoxon_p": wilcoxon_p(x), "positive_on": int((np.asarray(x) > 0).sum())}


# 1 ---------------------------------------------------------------------------------------------------------------
def quintile_holm():
    q = pd.read_csv(R12 / "quintile_sam3_minus_other.csv")
    q = q[q.quintile > 0].copy()
    q["holm_p"] = np.nan
    for s in q.set.unique():
        m = q.set == s
        q.loc[m, "holm_p"] = holm(q.loc[m, "wilcoxon_p"].values)
    q["n_tests_in_family"] = q.groupby("set").quintile.transform("size")
    return q


# 2 ---------------------------------------------------------------------------------------------------------------
def size_class_sam3_minus_other(sets):
    rows = []
    for label, D in sets.items():
        sm = originally_small(D["unet"])
        for s in SYS:
            if s == "sam3":
                continue
            for name, mask in [("all", sm | ~sm), ("originally small", sm), ("larger", ~sm)]:
                for metric in ["jsi", "biou"]:
                    x = (D["sam3"][metric] - D[s][metric])[mask].values
                    rows.append(paired_row(x, set=label, other=SYS[s], size_class=name, metric=metric))
    return pd.DataFrame(rows)


# 3 ---------------------------------------------------------------------------------------------------------------
def size_class_gap(cv, tb):
    rows = []
    smc, smt = originally_small(cv["unet"]), originally_small(tb["unet"])
    for s in SYS:
        # the overall gap (all images) is in r12_posthoc/cv_vs_test_gap.csv and is not repeated here
        for name, mc, mt in [("originally small", smc, smt), ("larger", ~smc, ~smt)]:
            for metric in ["jsi", "biou"]:
                a, b = cv[s][metric][mc].values, tb[s][metric][mt].values
                lo, hi = boot_ci_diff(a, b)
                rows.append({"system": SYS[s], "size_class": name, "metric": metric, "n_cv": len(a), "n_test": len(b),
                             "cv_mean": a.mean(), "test_mean": b.mean(), "test_minus_cv": b.mean() - a.mean(),
                             "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


# 4 ---------------------------------------------------------------------------------------------------------------
def hpo_by_size_class(tb, to):
    rows = []
    sm = originally_small(tb["unet"])
    for s in SYS:
        for name, mask in [("all", sm | ~sm), ("originally small", sm), ("larger", ~sm)]:
            for metric in ["jsi", "biou"]:
                x = (to[s][metric] - tb[s][metric])[mask].values
                rows.append(paired_row(x, system=SYS[s], size_class=name, metric=metric))
    return pd.DataFrame(rows)


# 5 ---------------------------------------------------------------------------------------------------------------
def cv_unet_minus_yolo(cv):
    rows = []
    for s in YOLO:
        for metric in ["jsi", "biou"]:
            x = (cv["unet"][metric] - cv[s][metric]).values
            rows.append(paired_row(x, set="cv_baseline", other=SYS[s], metric=metric))
    return pd.DataFrame(rows)


# 6 ---------------------------------------------------------------------------------------------------------------
def fp16_agreement():
    rows = []
    for variant in ["baseline", "optimized"]:
        a, b = load_test(variant, "fp32"), load_test(variant, "fp16")
        for s in SYS:
            assert (a[s].index == b[s].index).all()
            for metric in ["jsi", "dsc"]:
                d = (b[s][metric] - a[s][metric]).values
                lo, hi = boot_ci(d)
                rows.append({"variant": variant, "system": SYS[s], "metric": metric, "fp16_minus_fp32": d.mean(),
                             "ci_lo": lo, "ci_hi": hi, "mean_abs_diff": np.abs(d).mean(),
                             "max_abs_diff": np.abs(d).max(), "images_abs_diff_gt_0.01": int((np.abs(d) > 0.01).sum()),
                             "images_abs_diff_gt_0.05": int((np.abs(d) > 0.05).sum())})
    return pd.DataFrame(rows)


# 7 ---------------------------------------------------------------------------------------------------------------
def area_trend_within_size_class(sets):
    rows = []
    for label, D in sets.items():
        g = D["unet"]
        frac = g.gt_px / (g.height * g.width)
        sm = originally_small(g)
        for s in YOLO:
            for name, mask in [("originally small", sm), ("larger", ~sm)]:
                x = (D["sam3"].jsi - D[s].jsi)[mask]
                rho, p = stats.spearmanr(frac[mask], x)
                rows.append({"set": label, "other": SYS[s], "size_class": name, "n": int(mask.sum()),
                             "spearman_area_vs_diff": rho, "p": p})
    return pd.DataFrame(rows)


# 8 ---------------------------------------------------------------------------------------------------------------
def gate_confidence_shift(cv, tb):
    cal = pd.read_csv(R12 / "cascade_cv_calibrated.csv")
    cal = cal[cal.budget_max_referred_cv == 0.5].drop_duplicates("gate")
    inv = {v: k for k, v in SYS.items()}
    rows = []
    for _, r in cal.iterrows():
        s = inv[r.gate]
        for label, D in [("cv_baseline", cv), ("test_baseline", tb)]:
            c, sm = D[s].max_conf, originally_small(D[s])
            rows.append({"gate": r.gate, "set": label, "threshold_from_cv": r.threshold_from_cv,
                         "median_top_confidence": c.median(), "share_below_threshold": (c < r.threshold_from_cv).mean(),
                         "share_below_threshold_originally_small": (c[sm] < r.threshold_from_cv).mean(),
                         "share_below_threshold_larger": (c[~sm] < r.threshold_from_cv).mean()})
    return pd.DataFrame(rows)


# 9 ---------------------------------------------------------------------------------------------------------------
def format_shares():
    a = pd.read_csv(R12 / "acquisition_format.csv")
    a = a[a.set.isin(["cv_baseline", "test_baseline"]) & (a.format != "other")].copy()
    wh = a.format.str.split("x", expand=True).astype(int)
    # format last, as "W x H" with spaces, so that tools reading the CSV as plain text do not merge it with the
    # neighbouring fields into one comma-grouped number
    out = pd.DataFrame({"set": a.set.str.replace("_baseline", "", regex=False), "n": a.n,
                        "share_pct": (100 * a.share).round(1),
                        "format": wh[0].astype(str) + " x " + wh[1].astype(str)})
    return out.sort_values(["set", "n"], ascending=[True, False])


def check_size_rule(cv, tb):
    """The dataset-resolution rule for originally small images agrees with the original resolution of the manifest."""
    man = pd.read_csv(RD / "r12_dataset_manifest.csv").set_index("id")
    from_manifest = man[["orig_w", "orig_h"]].max(axis=1) <= 1023
    for d in (cv["unet"], tb["unet"]):
        assert (originally_small(d) == from_manifest.loc[d.index]).all()
    test_small = man[(man.split == "test") & from_manifest]
    assert len(test_small) == 304 and ((test_small.orig_w == 640) & (test_small.orig_h == 480)).all()


def main():
    cv, tb, to = load_cv(), load_test("baseline"), load_test("optimized")
    check_size_rule(cv, tb)
    sets = {"cv_baseline": cv, "test_baseline": tb, "test_optimized": to}
    quintile_holm().to_csv(OUT / "quintile_holm.csv", index=False)
    size_class_sam3_minus_other(sets).to_csv(OUT / "size_class_sam3_minus_other.csv", index=False)
    size_class_gap(cv, tb).to_csv(OUT / "size_class_cv_test_gap.csv", index=False)
    hpo_by_size_class(tb, to).to_csv(OUT / "hpo_effect_by_size_class.csv", index=False)
    cv_unet_minus_yolo(cv).to_csv(OUT / "cv_unet_minus_yolo.csv", index=False)
    fp16_agreement().to_csv(OUT / "fp16_vs_fp32_per_image.csv", index=False)
    area_trend_within_size_class({"cv_baseline": cv, "test_baseline": tb, "test_optimized": to}).to_csv(
        OUT / "area_trend_within_size_class.csv", index=False)
    gate_confidence_shift(cv, tb).to_csv(OUT / "gate_confidence_shift.csv", index=False)
    format_shares().to_csv(OUT / "acquisition_format_shares.csv", index=False)
    print("written:", sorted(p.name for p in OUT.glob("*.csv")))


if __name__ == "__main__":
    main()
