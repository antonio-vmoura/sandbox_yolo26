"""R04 - figures of COMPREHENSIVE_TRAINING_REPORT_VISAPP.md (PNG 300 dpi + PDF) -> ../report_figures/.

Colour = architecture family (validated categorical slots 1-3: SAM 3 blue, U-Net orange, YOLO26 aqua);
YOLO26 sizes are direct-labelled; Baseline = hollow marker, Optimized = filled marker.
Reads only pipeline outputs and ../report_data (r01-r03, r05; r02 optional).
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]  # folder holding the three repositories
WS = Path(__file__).resolve().parents[1]
DATA, FIG = WS / "report_data", WS / "report_figures"
FIG.mkdir(exist_ok=True)
Y = ROOT / "sandbox_yolo26/logs/pipeline_final_v1"
S = ROOT / "sandbox_sam3/logs/pipeline_final_v1"
U = ROOT / "sandbox_unet/logs/pipeline_final_v1"
SIZES = ["nano", "small", "medium", "large", "xlarge"]
C = {"SAM 3": "#2a78d6", "U-Net": "#eb6834", "YOLO26": "#1baf7a"}
INK, INK2, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF, "font.size": 9,
    "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "axes.titlesize": 10, "axes.titleweight": "bold", "legend.frameon": False,
    "lines.linewidth": 2,
})


def fam(name):
    return "YOLO26" if name.startswith("YOLO26") else name


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)
    print("wrote", name)


def test_table():
    rows = []
    for v in ["baseline", "optimized"]:
        for sysname, df, model in [("U-Net", pd.read_csv(U / "summary/test_accuracy.csv"), None),
                                   ("SAM 3", pd.read_csv(S / "summary/test_accuracy.csv"), None)]:
            r = df[(df.variant == v) & (df.precision == "fp32")].iloc[0]
            rows.append({"system": sysname, "variant": v, **r.to_dict()})
        ty = pd.read_csv(Y / "summary/test_accuracy.csv")
        for s in SIZES:
            r = ty[(ty.variant == v) & (ty.model == s) & (ty.precision == "fp32")].iloc[0]
            rows.append({"system": f"YOLO26-{s[0]}", "variant": v, **r.to_dict()})
    return pd.DataFrame(rows)


def cv_table():
    out = {}
    cy = pd.read_csv(Y / "summary/phase2_cv_pixel.csv").set_index("model")
    for s in SIZES:
        out[f"YOLO26-{s[0]}"] = cy.loc[s]
    out["SAM 3"] = pd.read_csv(S / "summary/phase2_cv_pixel.csv").iloc[0]
    out["U-Net"] = pd.read_csv(U / "summary/phase2_cv_pixel.csv").iloc[0]
    return out


ORDER = ["U-Net", "SAM 3"] + [f"YOLO26-{s[0]}" for s in SIZES]


def fig_cv_vs_test(tt, cv):
    """R1: per system, CV (mean +- SD over folds) and test (mean, 95 % CI) JSI and BIoU."""
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6))
    for ax, m, lab in [(axes[0], "jsi", "JSI"), (axes[1], "biou", "Boundary IoU")]:
        for i, sysname in enumerate(ORDER):
            col = C[fam(sysname)]
            c = cv[sysname]
            ax.errorbar(i - 0.22, c[f"{m}_mean"], yerr=c[f"{m}_std"], fmt="s", ms=6, color=col, mfc=SURF,
                        mew=1.5, elinewidth=1.2, capsize=0)
            for k, (v, off) in enumerate([("baseline", 0.0), ("optimized", 0.2)]):
                r = tt[(tt.system == sysname) & (tt.variant == v)].iloc[0]
                lo, hi = r[f"{m}_ci95_low"], r[f"{m}_ci95_high"]
                ax.errorbar(i + off, r[f"{m}_mean"], yerr=[[r[f"{m}_mean"] - lo], [hi - r[f"{m}_mean"]]],
                            fmt="o", ms=6, color=col, mfc=SURF if v == "baseline" else col, mew=1.5,
                            elinewidth=1.2, capsize=0)
        ax.set_xticks(range(len(ORDER)), [o.replace("YOLO26-", "Y26-") for o in ORDER], rotation=0)
        ax.set_ylabel(lab)
        ax.grid(axis="x", visible=False)
    axes[0].set_title("JSI: 5-fold CV vs official test set")
    axes[1].set_title("Boundary IoU: 5-fold CV vs official test set")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="s", ls="", color=INK2, mfc=SURF, label="CV (mean ± SD, 5 folds)"),
         Line2D([], [], marker="o", ls="", color=INK2, mfc=SURF, label="Test, Baseline (mean, 95 % CI)"),
         Line2D([], [], marker="o", ls="", color=INK2, mfc=INK2, label="Test, Optimized (mean, 95 % CI)")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.08))
    save(fig, "R1_cv_vs_test_jsi_biou")


def fig_yolo_scaling(tt, cv, cost):
    """R2: YOLO26 scaling - accuracy vs parameters (left), training cost vs size (right)."""
    eff = pd.read_csv(Y / "summary/efficiency.csv")
    params = {s: eff[(eff.model == s)].params_fused.iloc[0] / 1e6 for s in SIZES}
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4))
    ax = axes[0]
    x = [params[s] for s in SIZES]
    cvj = [cv[f"YOLO26-{s[0]}"].jsi_mean for s in SIZES]
    cvs = [cv[f"YOLO26-{s[0]}"].jsi_std for s in SIZES]
    tb = [tt[(tt.system == f"YOLO26-{s[0]}") & (tt.variant == "baseline")].jsi_mean.iloc[0] for s in SIZES]
    to = [tt[(tt.system == f"YOLO26-{s[0]}") & (tt.variant == "optimized")].jsi_mean.iloc[0] for s in SIZES]
    col = C["YOLO26"]
    ax.errorbar(x, cvj, yerr=cvs, fmt="s-", color=col, mfc=SURF, mew=1.5, ms=6, lw=1.5, label="CV (± SD)")
    ax.plot(x, tb, "o--", color=col, mfc=SURF, mew=1.5, ms=6, lw=1.2, label="Test, Baseline")
    ax.plot(x, to, "o:", color=col, mfc=col, ms=6, lw=1.2, label="Test, Optimized")
    for xi, s, yv in zip(x, SIZES, cvj):
        ax.annotate(s[0], (xi, yv), textcoords="offset points", xytext=(0, 7), ha="center", color=INK, fontsize=8)
    ax.axhline(tt[(tt.system == "SAM 3") & (tt.variant == "baseline")].jsi_mean.iloc[0], color=C["SAM 3"], lw=1,
               ls="--")
    ax.text(x[-1], tt[(tt.system == "SAM 3") & (tt.variant == "baseline")].jsi_mean.iloc[0] + 0.003,
            "SAM 3 test (Baseline)", color=INK2, ha="right", fontsize=8)
    ax.axhline(tt[(tt.system == "U-Net") & (tt.variant == "baseline")].jsi_mean.iloc[0], color=C["U-Net"], lw=1,
               ls="--")
    ax.text(x[-1], tt[(tt.system == "U-Net") & (tt.variant == "baseline")].jsi_mean.iloc[0] - 0.009,
            "U-Net test (Baseline)", color=INK2, ha="right", fontsize=8)
    ax.set_xscale("log")
    ax.set_xlabel("parameters (M, fused, log scale)")
    ax.set_ylabel("JSI")
    ax.set_title("YOLO26 accuracy vs model size")
    ax.legend(loc="lower right", fontsize=8)
    ax = axes[1]
    piv = cost.set_index("system")
    phases = [("phase1_baseline", "Ph1"), ("phase2_cv_baseline", "Ph2 CV"), ("phase3_hpo", "Ph3 HPO"),
              ("phase4_optimized", "Ph4")]
    shades = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]  # sequential blue = ordered phases
    bottom = np.zeros(5)
    names = [f"YOLO26-{s[0]}" for s in SIZES]
    for (ph, lab), sh in zip(phases, shades):
        vals = piv.loc[names, ph].values
        ax.bar(range(5), vals, bottom=bottom, color=sh, edgecolor=SURF, linewidth=2, width=0.6, label=lab)
        bottom += vals
    for i, b in enumerate(bottom):
        ax.text(i, b + 2, f"{b:.1f} h", ha="center", color=INK, fontsize=8)
    ax.set_xticks(range(5), SIZES)
    ax.set_ylabel("GPU-hours (V100S)")
    ax.set_title("YOLO26 training cost, Phases 1-4")
    ax.legend(fontsize=8, loc="upper left")
    ax.grid(axis="x", visible=False)
    save(fig, "R2_yolo26_scaling")


def fig_pareto(tt):
    """R3: test JSI (Optimized and Baseline) vs end-to-end median latency (FP32 and FP16), log x."""
    effs = {"U-Net": pd.read_csv(U / "summary/efficiency.csv"), "SAM 3": pd.read_csv(S / "summary/efficiency.csv")}
    ey = pd.read_csv(Y / "summary/efficiency.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.6), sharey=True)
    for ax, prec in zip(axes, ["fp32", "fp16"]):
        for sysname in ORDER:
            col = C[fam(sysname)]
            for v in ["baseline", "optimized"]:
                if sysname.startswith("YOLO26"):
                    s = {x[0]: x for x in SIZES}[sysname[-1]]
                    e = ey[(ey.model == s) & (ey.variant == v) & (ey.precision == prec)].iloc[0]
                else:
                    e = effs[sysname][(effs[sysname].variant == v) & (effs[sysname].precision == prec)].iloc[0]
                j = tt[(tt.system == sysname) & (tt.variant == v)].jsi_mean.iloc[0]
                ax.plot(e.e2e_dataset_median_ms, j, "o", color=col, mfc=SURF if v == "baseline" else col,
                        mew=1.5, ms=7)
                if v == "optimized":
                    lab = sysname.replace("YOLO26-", "")
                    ax.annotate(lab, (e.e2e_dataset_median_ms, j), textcoords="offset points", xytext=(5, 3),
                                fontsize=8, color=INK)
        ax.axvline(33.3, color=INK2, lw=1, ls="--")
        ax.text(33.3, 0.733, " 30 FPS", color=INK2, fontsize=8)
        ax.set_xscale("log")
        ax.set_xlabel("end-to-end latency, median of 100 test images (ms, log)")
        ax.set_title(f"Test JSI vs measured latency - {prec.upper()}")
        ax.grid(axis="x", which="minor", visible=False)
    axes[0].set_ylabel("test JSI (n = 1,000)")
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=C[k], mfc=C[k], label=k) for k in ["SAM 3", "YOLO26", "U-Net"]]
    h += [Line2D([], [], marker="o", ls="", color=INK2, mfc=SURF, label="Baseline (hollow)"),
          Line2D([], [], marker="o", ls="", color=INK2, mfc=INK2, label="Optimized (filled)")]
    fig.legend(handles=h, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.1))
    save(fig, "R3_accuracy_vs_latency")


def fig_curves():
    """R4: Phase 1 and Phase 4 validation curves (official 100-image split) per architecture."""
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3))
    for ax, ph, title in [(axes[0], None, "")]:
        pass
    # U-Net val JSI
    for ax, sysname in zip(axes[:2], ["U-Net", "SAM 3"]):
        root = U if sysname == "U-Net" else S
        for ph, ls, lab in [("phase1_baseline", "-", "Phase 1 Baseline"), ("phase4_optimized", "--", "Phase 4 Optimized")]:
            run = {"U-Net": {"phase1_baseline": "unet_baseline", "phase4_optimized": "unet_optimized"},
                   "SAM 3": {"phase1_baseline": "sam3_baseline", "phase4_optimized": "sam3_optimized"}}[sysname][ph]
            d = pd.read_csv(root / ph / run / "results.csv")
            ax.plot(d.epoch, d.val_jsi, ls, color=C[sysname], lw=1.5 if ls == "-" else 1.2, label=lab)
            b = d.loc[d.val_jsi.idxmax()]
            ax.plot(b.epoch, b.val_jsi, "o", color=C[sysname], mfc=SURF, mew=1.5, ms=7)
            ax.annotate(f"best ep {int(b.epoch)}", (b.epoch, b.val_jsi), textcoords="offset points",
                        xytext=(4, 4), fontsize=7, color=INK2)
        ax.set_title(f"{sysname}: validation JSI per epoch")
        ax.set_xlabel("epoch")
        ax.set_ylabel("val JSI (official val, n = 100)")
        ax.legend(fontsize=7, loc="lower right")
    ax = axes[2]
    for s, ls in zip(SIZES, ["-", "-", "-", "-", "-"]):
        for ph, run, style in [("phase1_baseline", f"yolo26_{s}_baseline", "-"),
                               ("phase4_optimized", f"yolo26_{s}_optimized", "--")]:
            d = pd.read_csv(Y / ph / run / "results.csv")
            d.columns = [c.strip() for c in d.columns]
            d = d.drop_duplicates("epoch", keep="last")
            sm = d["metrics/mAP50-95(M)"].rolling(10, min_periods=1).mean()
            alpha = 0.35 + 0.13 * SIZES.index(s)
            ax.plot(d.epoch, sm, style, color=C["YOLO26"], alpha=alpha, lw=1.2)
    ax.set_title("YOLO26 n-x: val mask mAP50-95 (10-ep mean)")
    ax.set_xlabel("epoch")
    ax.set_ylabel("mask mAP50-95 (val, n = 100)")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=C["YOLO26"], ls="-", label="Phase 1"),
                       Line2D([], [], color=C["YOLO26"], ls="--", label="Phase 4")], fontsize=7, loc="lower right")
    save(fig, "R4_validation_curves")


def fig_lastpt():
    """R5: YOLO26 Phase 4 nano/xlarge fitness curves + test JSI of best.pt vs last.pt (post-hoc)."""
    p = DATA / "r02_yolo26_lastpt/summary.json"
    if not p.exists():
        print("skip R5 (r02 not run)")
        return
    import json
    last = json.loads(p.read_text())
    tt = pd.read_csv(Y / "summary/test_accuracy.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), gridspec_kw={"width_ratios": [1.1, 1]})
    ax = axes[0]
    for s, ls in [("nano", "-"), ("xlarge", "--")]:
        d = pd.read_csv(Y / f"phase4_optimized/yolo26_{s}_optimized/results.csv")
        d.columns = [c.strip() for c in d.columns]
        d = d.drop_duplicates("epoch", keep="last")
        f = d["metrics/mAP50-95(B)"] + d["metrics/mAP50-95(M)"]
        ax.plot(d.epoch, f, ls, color=C["YOLO26"], lw=1.2, label=f"{s} (Phase 4)")
        i = f.idxmax()
        ax.plot(d.epoch[i], f[i], "o", color=INK, ms=6)
        ax.annotate(f"{s} best.pt = ep {int(d.epoch[i])}", (d.epoch[i], f[i]), textcoords="offset points",
                    xytext=(6, 2), fontsize=7, color=INK)
    ax.set_xlabel("epoch")
    ax.set_ylabel("fitness = box + mask mAP50-95 (val, n = 100)")
    ax.set_title("Checkpoint selection on 100 images")
    ax.legend(fontsize=7, loc="lower right")
    ax = axes[1]
    w = 0.38
    for k, v in enumerate(["baseline", "optimized"]):
        best = [tt[(tt.model == s) & (tt.variant == v) & (tt.precision == "fp32")].jsi_mean.iloc[0] for s in SIZES]
        lst = [last.get(f"{v}_{s}", {}).get("jsi", {}).get("mean", np.nan) for s in SIZES]
        xs = np.arange(5) + (k - 0.5) * w
        ax.vlines(xs, lst, best, color=GRID, lw=2)
        ax.plot(xs, best, "o", color=C["YOLO26"], mfc=SURF if v == "baseline" else C["YOLO26"], mew=1.5, ms=6)
        ax.plot(xs, lst, "D", color=INK2, mfc=SURF if v == "baseline" else INK2, ms=5)
    ax.set_xticks(range(5), SIZES)
    ax.set_ylabel("test JSI (n = 1,000)")
    ax.set_title("Test JSI: best.pt (o) vs last.pt (◇), post-hoc")
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], marker="o", ls="", color=C["YOLO26"], mfc=SURF, label="best.pt Baseline"),
                       Line2D([], [], marker="o", ls="", color=C["YOLO26"], label="best.pt Optimized"),
                       Line2D([], [], marker="D", ls="", color=INK2, mfc=SURF, label="last.pt Baseline"),
                       Line2D([], [], marker="D", ls="", color=INK2, label="last.pt Optimized")],
              fontsize=7, loc="lower right", ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, "R5_yolo26_checkpoint_selection")


def fig_lesion_size():
    """R6: test JSI by lesion-size quintile (Optimized and Baseline), per system."""
    st = pd.read_csv(DATA / "r03_lesion_size_strata.csv")
    qs = list(dict.fromkeys(st.quintile))
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 3.4), sharey=True)
    for ax, v in zip(axes, ["baseline", "optimized"]):
        for sysname in ORDER:
            g = st[(st.system == sysname) & (st.variant == v)]
            col = C[fam(sysname)]
            yolo = sysname.startswith("YOLO26")
            ax.plot(range(5), g.jsi, "-o", color=col, lw=1.0 if yolo else 2, ms=4 if yolo else 6,
                    alpha=0.75 if yolo else 1)
            if not yolo:
                ax.annotate(sysname, (4, g.jsi.iloc[-1]), textcoords="offset points",
                            xytext=(6, 0), fontsize=8, color=INK, va="center")
            elif sysname == "YOLO26-n" and v == "optimized":
                ax.annotate("YOLO26-n (epoch-12 best.pt)", (0, g.jsi.iloc[0]), textcoords="offset points",
                            xytext=(6, -3), fontsize=7, color=INK, va="top")
        ax.set_xticks(range(5), [q.split(" ")[0] + "\n" + q.split("(")[1].rstrip(")") for q in qs], fontsize=7)
        ax.set_title(f"Test JSI by lesion-area quintile - {v.capitalize()}")
        ax.set_xlabel("lesion area as % of image (quintiles of the test set)")
        ax.set_xlim(-0.3, 4.9)
    axes[0].set_ylabel("mean JSI")
    from matplotlib.lines import Line2D
    axes[0].legend(handles=[Line2D([], [], color=C["YOLO26"], marker="o", ms=4, lw=1, label="YOLO26 n/s/m/l/x")],
                   fontsize=8, loc="lower left")
    save(fig, "R6_lesion_size")


def fig_area_ratio():
    """R7: distribution of predicted/GT area ratio on the test set (Baseline) - over/under-segmentation."""
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    data, labels, cols = [], [], []
    for sysname in ORDER:
        if sysname == "U-Net":
            p = U / "phase5_test/per_image/baseline_unet_fp32.csv"
        elif sysname == "SAM 3":
            p = S / "phase5_test/per_image/baseline_sam3_fp32.csv"
        else:
            s = {x[0]: x for x in SIZES}[sysname[-1]]
            p = Y / f"phase5_test/per_image/baseline_{s}_fp32.csv"
        d = pd.read_csv(p)
        data.append(np.log2(np.clip(d.pred_px / d.gt_px, 1 / 8, 8)))
        labels.append(sysname.replace("YOLO26-", "Y26-"))
        cols.append(C[fam(sysname)])
    bp = ax.boxplot(data, vert=True, patch_artist=True, showfliers=False, widths=0.55,
                    medianprops={"color": INK, "lw": 1.5}, whiskerprops={"color": INK2},
                    capprops={"color": INK2})
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.55)
        patch.set_edgecolor(c)
    ax.axhline(0, color=INK2, lw=1, ls="--")
    ax.set_xticks(range(1, len(labels) + 1), labels)
    ax.set_yticks(np.log2([0.5, 0.75, 1, 1.25, 1.5, 2]), ["0.5", "0.75", "1", "1.25", "1.5", "2"])
    ax.set_ylabel("predicted / GT area (log scale)")
    ax.set_title("Mask size bias on the test set (Baseline; >1 = over-segmentation)")
    ax.grid(axis="x", visible=False)
    save(fig, "R7_area_ratio")


def fig_cost_all(cost):
    """R8: training GPU-hours (Phases 1-4) vs test JSI (Optimized) - cost of accuracy."""
    tt = test_table()
    fig, ax = plt.subplots(figsize=(6.5, 3.4))
    piv = cost.set_index("system")
    for sysname in ORDER:
        h = piv.loc[sysname, "total_ph1-4"]
        for v in ["baseline", "optimized"]:
            j = tt[(tt.system == sysname) & (tt.variant == v)].jsi_mean.iloc[0]
            ax.plot(h, j, "o", color=C[fam(sysname)], mfc=SURF if v == "baseline" else C[fam(sysname)], mew=1.5,
                    ms=7)
        ax.annotate(sysname.replace("YOLO26-", "Y26-"), (h, tt[(tt.system == sysname) & (tt.variant == "baseline")]
                    .jsi_mean.iloc[0]), textcoords="offset points", xytext=(6, 2), fontsize=8, color=INK)
    ax.set_xscale("log")
    ax.set_xlabel("training GPU-hours, Phases 1-4 (V100S, log)")
    ax.set_ylabel("test JSI (hollow Baseline, filled Optimized)")
    ax.set_title("Training cost vs test accuracy")
    save(fig, "R8_training_cost_vs_accuracy")


def main():
    tt = test_table()
    cv = cv_table()
    cost = pd.read_csv(DATA / "r05_training_cost_pivot.csv")
    fig_cv_vs_test(tt, cv)
    fig_yolo_scaling(tt, cv, cost)
    fig_pareto(tt)
    fig_curves()
    fig_lastpt()
    fig_lesion_size()
    fig_area_ratio()
    fig_cost_all(cost)


if __name__ == "__main__":
    main()
