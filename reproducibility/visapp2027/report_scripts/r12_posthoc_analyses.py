"""R12 - POST-HOC analyses (outside the 5-phase protocol) behind the audit items of the VISAPP submission.

Reads the per-image test results of the pipeline (phase5_test/per_image, copied to report_data/r12_test_per_image
because the pipeline logs are not in git) and the per-image cross-validation
results written by r12a/b/c (report_data/r12_cv_per_image, Baseline recipe, each fold's best.pt on its own
held-out fold). Writes every number the manuscript cites for these analyses to report_data/r12_posthoc/, so that
checks/run_checks.py can trace them.

Analyses
  1. Lesion-area quintiles: JSI and Boundary IoU per system, SAM 3 minus each system with a paired bootstrap CI and
     a Wilcoxon test per quintile, spread across quintiles, and the Spearman trend between lesion area and the
     paired difference. Done on the test set (Baseline and Optimized) and replicated on the 2,694 CV images.
  2. Original image size: CV and test accuracy per size class, and a CV estimate re-weighted to the test mix of
     size classes (does the size mix explain the CV-to-test gap?), plus the test-minus-CV gap of each system with a
     bootstrap CI (independent resampling of the 2,694 CV and the 1,000 test images), and accuracy per acquisition
     format (original resolution, formats with at least 20 images in one set), with bootstrap CIs per dominant test
     format (3,072 x 2,304, 640 x 480, other formats) for SAM 3 minus each system and for the test-minus-CV gap.
     The Phase 0 manifest (original and dataset resolution) is kept in report_data/r12_dataset_manifest.csv.
  3. Per-image oracle and complementarity of the seven systems (test and CV).
  4. Operating points (sensitivity, specificity, median predicted/reference area ratio).
  5. Accuracy-latency Pareto front (FP32 and FP16, dataset-scope median latency as in the paper) and its
     marginal returns.
  6. Confidence-gated cascade (lightweight gate, SAM 3 second stage). The threshold is chosen on the pooled CV
     predictions (maximum CV cascade JSI with at most half of the images referred) and applied once to the test
     set. The thresholds picked by looking at the test set are also written, flagged as optimistic.

All bootstrap CIs: 2,000 paired resamples of images, seed 0, percentile interval.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[4]  # folder holding the three repositories
RD = Path(__file__).resolve().parents[1] / "report_data"
OUT = RD / "r12_posthoc"
OUT.mkdir(exist_ok=True)
CVDIR = RD / "r12_cv_per_image"
DS = ROOT / "sandbox_yolo26/datasets/isic2018_task1_official"

SYS = {"unet": "U-Net", "sam3": "SAM 3", "nano": "YOLO26-n", "small": "YOLO26-s", "medium": "YOLO26-m",
       "large": "YOLO26-l", "xlarge": "YOLO26-x"}
LIGHT = [s for s in SYS if s != "sam3"]
GATES = ["nano", "small", "medium", "large", "xlarge"]  # U-Net max probability saturates near 1, not a usable gate
N_BOOT, SEED = 2000, 0
FAIL = 0.65  # ISIC 2018 inter-observer cut-off


TESTDIR = RD / "r12_test_per_image"  # copy of the pipeline's per-image test files, so the analyses run in this repo


def pipeline_test_path(s, variant, prec="fp32"):
    if s == "unet":
        return ROOT / f"sandbox_unet/logs/pipeline_final_v1/phase5_test/per_image/{variant}_unet_{prec}.csv"
    if s == "sam3":
        return ROOT / f"sandbox_sam3/logs/pipeline_final_v1/phase5_test/per_image/{variant}_sam3_{prec}.csv"
    return ROOT / f"sandbox_yolo26/logs/pipeline_final_v1/phase5_test/per_image/{variant}_{s}_{prec}.csv"


def test_path(s, variant, prec="fp32"):
    """Per-image test file, refreshed from the pipeline when its logs are present (they are not in git)."""
    local = TESTDIR / f"{variant}_{s}_{prec}.csv"
    src = pipeline_test_path(s, variant, prec)
    if src.exists():
        TESTDIR.mkdir(exist_ok=True)
        local.write_bytes(src.read_bytes())
    return local


def _index(d):
    d = d.copy()
    d["id"] = d["image"].map(lambda p: Path(str(p)).stem)
    return d.set_index("id").sort_index()


def load_test(variant):
    return {s: _index(pd.read_csv(test_path(s, variant))) for s in SYS}


def load_cv():
    out = {}
    for s in SYS:
        stem = "unet" if s == "unet" else "sam3" if s == "sam3" else f"yolo26_{s}"
        out[s] = _index(pd.concat([pd.read_csv(CVDIR / f"{stem}_fold{k}.csv") for k in range(5)]))
    ids = out["unet"].index
    for s, d in out.items():
        assert len(d) == 2694 and (d.index == ids).all(), s
    return out


def boot_mean_ci(x, rng_seed=SEED):
    x = np.asarray(x, float)
    rng = np.random.default_rng(rng_seed)
    m = x[rng.integers(0, len(x), (N_BOOT, len(x)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def wilcoxon_p(x):
    x = np.asarray(x, float)
    return 1.0 if np.allclose(x, 0) else float(stats.wilcoxon(x).pvalue)


MANIFEST = RD / "r12_dataset_manifest.csv"  # id, split, original and dataset resolution of every image


def manifest():
    """Phase 0 manifest (original and dataset resolution), refreshed from the YOLO26 dataset when it is present."""
    if (DS / "manifest_test.csv").exists():
        m = pd.concat([pd.read_csv(DS / f"manifest_{s}.csv").assign(split=s) for s in ["train", "val", "test"]])
        m[["id", "split", "orig_w", "orig_h", "width", "height", "scale"]].to_csv(MANIFEST, index=False)
    m = pd.read_csv(MANIFEST)
    m["originally_small"] = m[["orig_w", "orig_h"]].max(1) <= 1023
    return m.set_index("id")


# 1. Lesion-area quintiles -----------------------------------------------------------------------------------------
def quintiles(D, label, bounds_from=None):
    g = D["unet"]
    frac = g.gt_px / (g.height * g.width)
    if bounds_from is None:
        q, edges = pd.qcut(frac, 5, labels=False, retbins=True)
    else:
        edges = bounds_from
        q = pd.cut(frac, edges, labels=False, include_lowest=True)
    rows, diffs, spread, trend = [], [], [], []
    for s, d in D.items():
        jq = d.jsi.groupby(q).mean()
        rows += [{"set": label, "system": SYS[s], "quintile": int(k) + 1, "n": int((q == k).sum()),
                  "jsi": jq[k], "biou": d.biou[q == k].mean(), "n_jsi_below_0.5": int((d.jsi[q == k] < 0.5).sum())}
                 for k in jq.index]
        spread.append({"set": label, "system": SYS[s], "jsi_min": jq.min(), "jsi_max": jq.max(),
                       "range": jq.max() - jq.min(), "sd": jq.std(ddof=1)})
        if s == "sam3":
            continue
        x = D["sam3"].jsi - d.jsi
        for k in range(5):
            lo, hi = boot_mean_ci(x[q == k].values)
            diffs.append({"set": label, "other": SYS[s], "quintile": k + 1, "n": int((q == k).sum()),
                          "sam3_minus_other": x[q == k].mean(), "ci_lo": lo, "ci_hi": hi,
                          "wilcoxon_p": wilcoxon_p(x[q == k].values),
                          "sam3_better_on": int((x[q == k] > 0).sum())})
        lo, hi = boot_mean_ci(x.values)
        diffs.append({"set": label, "other": SYS[s], "quintile": 0, "n": len(x), "sam3_minus_other": x.mean(),
                      "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": wilcoxon_p(x.values),
                      "sam3_better_on": int((x > 0).sum())})
        rho, p = stats.spearmanr(frac, x)
        trend.append({"set": label, "other": SYS[s], "spearman_area_vs_diff": rho, "p": p})
    bounds = pd.DataFrame({"set": label, "edge_pct": np.asarray(edges) * 100})
    return pd.DataFrame(rows), pd.DataFrame(diffs), pd.DataFrame(spread), pd.DataFrame(trend), bounds, edges


# 2. Original image size -----------------------------------------------------------------------------------------------
def size_strata(cv, tests, man):
    rows, rew = [], []
    small_cv = man.loc[cv["unet"].index, "originally_small"]
    share_test = man.loc[man.split == "test", "originally_small"].mean()
    for s in SYS:
        d = cv[s]
        cv_small, cv_large = d.jsi[small_cv].mean(), d.jsi[~small_cv].mean()
        for name, mask in [("originally small", small_cv), ("larger", ~small_cv)]:
            rows.append({"set": "cv_baseline", "system": SYS[s], "size_class": name, "n": int(mask.sum()),
                         "jsi": d.jsi[mask].mean(), "biou": d.biou[mask].mean()})
        for variant, T in tests.items():
            t = T[s]
            st = man.loc[t.index, "originally_small"]
            for name, mask in [("originally small", st), ("larger", ~st)]:
                rows.append({"set": f"test_{variant}", "system": SYS[s], "size_class": name, "n": int(mask.sum()),
                             "jsi": t.jsi[mask].mean(), "biou": t.biou[mask].mean()})
        t = tests["baseline"][s]
        reweighted = share_test * cv_small + (1 - share_test) * cv_large
        rew.append({"system": SYS[s], "cv_share_small": small_cv.mean(), "test_share_small": share_test,
                    "cv_jsi": d.jsi.mean(), "cv_jsi_reweighted_to_test_mix": reweighted,
                    "test_jsi_baseline": t.jsi.mean(), "gap_cv_minus_test": d.jsi.mean() - t.jsi.mean(),
                    "gap_reweighted_minus_test": reweighted - t.jsi.mean(),
                    "cv_biou": d.biou.mean(), "cv_biou_reweighted": share_test * d.biou[small_cv].mean()
                    + (1 - share_test) * d.biou[~small_cv].mean(), "test_biou_baseline": t.biou.mean()})
    return pd.DataFrame(rows), pd.DataFrame(rew)


# 2c. Acquisition format (original resolution) ----------------------------------------------------------------------
def acquisition_format(cv, tests, man, min_n=20):
    fmt = man.orig_w.astype(str) + "x" + man.orig_h.astype(str)
    sets = {"cv_baseline": cv, "test_baseline": tests["baseline"], "test_optimized": tests["optimized"]}
    counts = {k: fmt.loc[D["unet"].index].value_counts() for k, D in sets.items()}
    keep = sorted({f for c in counts.values() for f, n in c.items() if n >= min_n},
                  key=lambda f: (-counts["test_baseline"].get(f, 0), -counts["cv_baseline"].get(f, 0), f))
    rows = []
    for k, D in sets.items():
        f = fmt.loc[D["unet"].index]
        for name in keep + ["other"]:
            mask = (~f.isin(keep)) if name == "other" else (f == name)
            if mask.sum() == 0:
                continue
            row = {"set": k, "format": name, "n": int(mask.sum()), "share": mask.mean()}
            for s in SYS:
                row[f"jsi:{SYS[s]}"] = D[s].jsi[mask.values].mean()
                row[f"biou:{SYS[s]}"] = D[s].biou[mask.values].mean()
            rows.append(row)
    return pd.DataFrame(rows)


# 2d. Paired comparisons and CV-to-test gaps per acquisition format ---------------------------------------------------
def format_inference(cv, tests, man, formats=("3072x2304", "640x480")):
    """Per-format bootstrap CIs: SAM 3 minus each system (paired), and test minus CV per system (independent)."""
    fmt = man.orig_w.astype(str) + "x" + man.orig_h.astype(str)
    groups = list(formats) + ["other formats"]
    diff_rows, gap_rows = [], []
    sets = {"cv_baseline": cv, "test_baseline": tests["baseline"], "test_optimized": tests["optimized"]}
    for k, D in sets.items():
        f = fmt.loc[D["unet"].index].values
        for g in groups:
            mask = ~np.isin(f, formats) if g == "other formats" else (f == g)
            for s in LIGHT:
                x = (D["sam3"].jsi.values - D[s].jsi.values)[mask]
                xb = (D["sam3"].biou.values - D[s].biou.values)[mask]
                lo, hi = boot_mean_ci(x)
                blo, bhi = boot_mean_ci(xb)
                diff_rows.append({"set": k, "format": g, "n": int(mask.sum()), "other": SYS[s],
                                  "sam3_minus_other_jsi": x.mean(), "ci_lo": lo, "ci_hi": hi,
                                  "wilcoxon_p": wilcoxon_p(x), "sam3_minus_other_biou": xb.mean(),
                                  "biou_ci_lo": blo, "biou_ci_hi": bhi})
    rng = np.random.default_rng(SEED)
    fc = fmt.loc[cv["unet"].index].values
    ft = fmt.loc[tests["baseline"]["unet"].index].values
    for g in groups:
        mc = ~np.isin(fc, formats) if g == "other formats" else (fc == g)
        mt = ~np.isin(ft, formats) if g == "other formats" else (ft == g)
        for s in SYS:
            a, b = cv[s].jsi.values[mc], tests["baseline"][s].jsi.values[mt]
            ma = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1)
            mb = b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
            lo, hi = np.percentile(mb - ma, [2.5, 97.5])
            gap_rows.append({"format": g, "system": SYS[s], "n_cv": int(mc.sum()), "n_test": int(mt.sum()),
                             "cv_jsi": a.mean(), "test_jsi_baseline": b.mean(), "test_minus_cv": b.mean() - a.mean(),
                             "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(diff_rows), pd.DataFrame(gap_rows)


# 2b. Cross-validation versus test ------------------------------------------------------------------------------------
def cv_test_gap(cv, tests):
    rows = []
    rng = np.random.default_rng(SEED)
    for s in SYS:
        a, b = cv[s].jsi.values, tests["baseline"][s].jsi.values
        ma = a[rng.integers(0, len(a), (N_BOOT, len(a)))].mean(1)
        mb = b[rng.integers(0, len(b), (N_BOOT, len(b)))].mean(1)
        lo, hi = np.percentile(mb - ma, [2.5, 97.5])
        ab, bb = cv[s].biou.values, tests["baseline"][s].biou.values
        rows.append({"system": SYS[s], "cv_jsi_per_image_mean": a.mean(), "test_jsi_baseline": b.mean(),
                     "test_minus_cv": b.mean() - a.mean(), "ci_lo": lo, "ci_hi": hi,
                     "cv_biou": ab.mean(), "test_biou_baseline": bb.mean(), "test_minus_cv_biou": bb.mean() - ab.mean()})
    return pd.DataFrame(rows)


# 3. Oracle and complementarity -------------------------------------------------------------------------------------
def oracle(D, label):
    J = pd.DataFrame({SYS[s]: d.jsi for s, d in D.items()})
    best = J.max(1)
    lo, hi = boot_mean_ci(best.values)
    fail = J < FAIL
    light = [SYS[s] for s in LIGHT]
    rows = [{"set": label, "quantity": "oracle_jsi", "value": best.mean(), "ci_lo": lo, "ci_hi": hi},
            {"set": label, "quantity": "sam3_jsi", "value": J["SAM 3"].mean()},
            {"set": label, "quantity": "images", "value": len(J)},
            {"set": label, "quantity": "all_systems_below_0.65", "value": int(fail.all(1).sum())},
            {"set": label, "quantity": "sam3_below_0.65", "value": int(fail["SAM 3"].sum())},
            {"set": label, "quantity": "sam3_below_0.65_shared_by_>=5_lightweight",
             "value": int((fail["SAM 3"] & (fail[light].sum(1) >= 5)).sum())},
            {"set": label, "quantity": "sam3_worst_system", "value": int((J.idxmin(1) == "SAM 3").sum())},
            {"set": label, "quantity": "unet_fails_yolo26l_not", "value": int((fail["U-Net"] & ~fail["YOLO26-l"]).sum())},
            {"set": label, "quantity": "yolo26l_fails_unet_not", "value": int((fail["YOLO26-l"] & ~fail["U-Net"]).sum())},
            {"set": label, "quantity": "unet_and_yolo26l_fail", "value": int((fail["U-Net"] & fail["YOLO26-l"]).sum())}]
    for name, c in J.idxmax(1).value_counts().items():
        rows.append({"set": label, "quantity": f"best_system_count:{name}", "value": int(c)})
    for pair in [("U-Net", "YOLO26-s"), ("U-Net", "YOLO26-l"), ("U-Net", "SAM 3")]:
        o = J[list(pair)].max(1)
        lo, hi = boot_mean_ci(o.values)
        rows.append({"set": label, "quantity": f"oracle_jsi:{'+'.join(pair)}", "value": o.mean(), "ci_lo": lo,
                     "ci_hi": hi})
    return rows


# 4. Operating points -------------------------------------------------------------------------------------------------
def operating_points(D, label):
    return [{"set": label, "system": SYS[s], "sensitivity": d.sensitivity.mean(), "specificity": d.specificity.mean(),
             "median_area_ratio": (d.pred_px / d.gt_px).median()} for s, d in D.items()]


# 5. Pareto front ---------------------------------------------------------------------------------------------------
def pareto(tests):
    eff = pd.read_csv(RD / "r09_efficiency_final.csv")
    rows = []
    for variant, T in tests.items():
        for prec in ["fp32", "fp16"]:
            pts = []
            for s, d in T.items():
                e = eff[(eff.variant == "optimized") & (eff.model == s) & (eff.precision == prec)].iloc[0]
                pts.append({"variant": variant, "precision": prec, "system": SYS[s], "e2e_median_ms": e.e2e_dataset_median_ms,
                            "e2e_dataset_p95_ms": e.e2e_dataset_p95_ms, "jsi": d.jsi.mean(), "biou": d.biou.mean()})
            P = pd.DataFrame(pts).sort_values("e2e_median_ms")
            P["on_front"] = [not ((P.e2e_median_ms <= r.e2e_median_ms) & (P.jsi > r.jsi)
                                  & ~((P.e2e_median_ms == r.e2e_median_ms) & (P.jsi == r.jsi))).any()
                             for r in P.itertuples()]
            F = P[P.on_front].reset_index(drop=True)
            P["d_jsi_from_prev_front"] = np.nan
            P["d_biou_from_prev_front"] = np.nan
            P["d_ms_from_prev_front"] = np.nan
            for i in range(1, len(F)):
                m = P.system == F.system[i]
                P.loc[m, "d_jsi_from_prev_front"] = F.jsi[i] - F.jsi[i - 1]
                P.loc[m, "d_biou_from_prev_front"] = F.biou[i] - F.biou[i - 1]
                P.loc[m, "d_ms_from_prev_front"] = F.e2e_median_ms[i] - F.e2e_median_ms[i - 1]
            rows.append(P)
    return pd.concat(rows)


# 6. Cascade --------------------------------------------------------------------------------------------------------
GRID = np.round(np.arange(0.0, 1.0001, 0.01), 2)


def cascade_curve(gate, second, label):
    c = gate.max_conf.fillna(0).values
    rows = []
    for t in GRID:
        low = c < t
        rows.append({"set": label, "threshold": t, "referred": low.mean(),
                     "jsi": np.where(low, second.jsi.values, gate.jsi.values).mean(),
                     "biou": np.where(low, second.biou.values, gate.biou.values).mean()})
    return pd.DataFrame(rows)


def cascade(cv, tests):
    eff = pd.read_csv(RD / "r09_efficiency_final.csv")
    lat = {(m, p): eff[(eff.variant == "optimized") & (eff.model == m) & (eff.precision == p)].e2e_dataset_median_ms.iloc[0]
           for m in SYS for p in ["fp32", "fp16"]}
    curves, cal, spear = [], [], []
    for g in GATES:
        cc = cascade_curve(cv[g], cv["sam3"], "cv_baseline").assign(gate=SYS[g])
        curves.append(cc)
        for budget in [0.5, 0.3]:
            ok = cc[cc.referred <= budget]
            best = ok.loc[ok.jsi.idxmax()]
            t = best.threshold
            low_cv = cv[g].max_conf.fillna(0).values < t
            x_cv = np.where(low_cv, cv["sam3"].jsi.values, cv[g].jsi.values) - cv["sam3"].jsi.values
            cv_lo, cv_hi = boot_mean_ci(x_cv)
            for variant, T in tests.items():
                gd, sd = T[g], T["sam3"]
                low = gd.max_conf.fillna(0).values < t
                j = np.where(low, sd.jsi.values, gd.jsi.values)
                b = np.where(low, sd.biou.values, gd.biou.values)
                lo, hi = boot_mean_ci(j)
                dlo, dhi = boot_mean_ci(j - sd.jsi.values)
                glo, ghi = boot_mean_ci(j - gd.jsi.values)
                cal.append({"gate": SYS[g], "budget_max_referred_cv": budget, "threshold_from_cv": t,
                            "cv_referred": best.referred, "cv_cascade_jsi": best.jsi,
                            "cv_sam3_jsi": cv["sam3"].jsi.mean(), "cv_gate_jsi": cv[g].jsi.mean(),
                            "cv_cascade_minus_sam3": x_cv.mean(), "cv_cascade_minus_sam3_ci_lo": cv_lo,
                            "cv_cascade_minus_sam3_ci_hi": cv_hi,
                            "cv_est_mean_latency_fp32_ms": lat[(g, "fp32")] + best.referred * lat[("sam3", "fp32")],
                            "cv_est_mean_latency_fp16_ms": lat[(g, "fp16")] + best.referred * lat[("sam3", "fp16")],
                            "test_variant": variant, "test_referred": low.mean(), "test_cascade_jsi": j.mean(),
                            "test_cascade_jsi_ci_lo": lo, "test_cascade_jsi_ci_hi": hi,
                            "test_cascade_biou": b.mean(), "test_sam3_jsi": sd.jsi.mean(),
                            "test_gate_jsi": gd.jsi.mean(),
                            "cascade_minus_sam3": (j - sd.jsi.values).mean(), "cascade_minus_sam3_ci_lo": dlo,
                            "cascade_minus_sam3_ci_hi": dhi, "cascade_minus_gate": (j - gd.jsi.values).mean(),
                            "cascade_minus_gate_ci_lo": glo, "cascade_minus_gate_ci_hi": ghi,
                            "est_mean_latency_fp32_ms": lat[(g, "fp32")] + low.mean() * lat[("sam3", "fp32")],
                            "est_mean_latency_fp16_ms": lat[(g, "fp16")] + low.mean() * lat[("sam3", "fp16")],
                            "sam3_latency_fp32_ms": lat[("sam3", "fp32")], "sam3_latency_fp16_ms": lat[("sam3", "fp16")]})
    for s in SYS:
        r_cv = stats.spearmanr(cv[s].max_conf.fillna(0), cv[s].jsi).correlation
        r_b = stats.spearmanr(tests["baseline"][s].max_conf.fillna(0), tests["baseline"][s].jsi).correlation
        r_o = stats.spearmanr(tests["optimized"][s].max_conf.fillna(0), tests["optimized"][s].jsi).correlation
        spear.append({"system": SYS[s], "spearman_conf_jsi_cv": r_cv, "spearman_conf_jsi_test_baseline": r_b,
                      "spearman_conf_jsi_test_optimized": r_o})
    # Thresholds picked on the test set in the first audit (optimistic, kept only for traceability).
    sel = []
    T = tests["optimized"]
    for g, t in [("nano", 0.7), ("nano", 0.8), ("small", 0.9)]:
        low = T[g].max_conf.fillna(0).values < t
        j = np.where(low, T["sam3"].jsi.values, T[g].jsi.values)
        sel.append({"gate": SYS[g], "threshold_chosen_on_test": t, "test_variant": "optimized",
                    "referred": low.mean(), "cascade_jsi": j.mean(),
                    "est_mean_latency_fp32_ms": lat[(g, "fp32")] + low.mean() * lat[("sam3", "fp32")]})
    return pd.concat(curves), pd.DataFrame(cal), pd.DataFrame(spear), pd.DataFrame(sel)


def main():
    for s in SYS:  # keep the FP16 files too (FP16 versus FP32 checks)
        for v in ["baseline", "optimized"]:
            test_path(s, v, "fp16")
    tests = {"baseline": load_test("baseline"), "optimized": load_test("optimized")}
    cv = load_cv()
    man = manifest()

    q_rows, q_diff, q_spread, q_trend, q_bounds = [], [], [], [], []
    edges_test = None
    for label, D in [("test_baseline", tests["baseline"]), ("test_optimized", tests["optimized"])]:
        r, d, s, t, b, edges_test = quintiles(D, label)
        q_rows.append(r), q_diff.append(d), q_spread.append(s), q_trend.append(t), q_bounds.append(b)
    for label, bf in [("cv_baseline", None), ("cv_baseline_test_bounds", edges_test)]:
        r, d, s, t, b, _ = quintiles(cv, label, bounds_from=bf)
        q_rows.append(r), q_diff.append(d), q_spread.append(s), q_trend.append(t), q_bounds.append(b)
    pd.concat(q_rows).to_csv(OUT / "quintile_jsi_biou.csv", index=False)
    pd.concat(q_diff).to_csv(OUT / "quintile_sam3_minus_other.csv", index=False)
    pd.concat(q_spread).to_csv(OUT / "quintile_spread.csv", index=False)
    pd.concat(q_trend).to_csv(OUT / "area_trend_spearman.csv", index=False)
    pd.concat(q_bounds).to_csv(OUT / "quintile_bounds.csv", index=False)

    strata, rew = size_strata(cv, tests, man)
    strata.to_csv(OUT / "size_strata.csv", index=False)
    rew.to_csv(OUT / "cv_reweighted_to_test_size_mix.csv", index=False)

    cv_test_gap(cv, tests).to_csv(OUT / "cv_vs_test_gap.csv", index=False)
    acquisition_format(cv, tests, man).to_csv(OUT / "acquisition_format.csv", index=False)
    fd, fg = format_inference(cv, tests, man)
    fd.to_csv(OUT / "format_sam3_minus_other.csv", index=False)
    fg.to_csv(OUT / "format_cv_test_gap.csv", index=False)

    orc = (oracle(tests["optimized"], "test_optimized") + oracle(tests["baseline"], "test_baseline")
           + oracle(cv, "cv_baseline"))
    pd.DataFrame(orc).to_csv(OUT / "oracle_complementarity.csv", index=False)

    op = (operating_points(tests["baseline"], "test_baseline") + operating_points(tests["optimized"], "test_optimized")
          + operating_points(cv, "cv_baseline"))
    pd.DataFrame(op).to_csv(OUT / "operating_points.csv", index=False)

    pareto(tests).to_csv(OUT / "pareto_front.csv", index=False)

    curves, cal, spear, sel = cascade(cv, tests)
    curves.to_csv(OUT / "cascade_cv_curves.csv", index=False)
    cal.to_csv(OUT / "cascade_cv_calibrated.csv", index=False)
    spear.to_csv(OUT / "confidence_jsi_spearman.csv", index=False)
    sel.to_csv(OUT / "cascade_test_selected_optimistic.csv", index=False)
    print("wrote", sorted(p.name for p in OUT.glob("*.csv")))


if __name__ == "__main__":
    main()
