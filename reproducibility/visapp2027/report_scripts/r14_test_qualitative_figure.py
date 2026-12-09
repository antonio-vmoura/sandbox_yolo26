"""R14 - qualitative figure of the VISAPP manuscript on the official test set (replaces master_fig6, which showed the
Phase 1 predictions on the validation split).

Columns: the image and the test mask of the Optimized U-Net, YOLO26-l and SAM 3 (the a-priori comparison, FP32),
each overlaid on the GT, so no separate GT column is needed. Rows: one image drawn at random (seed 0) from each
quintile of the GT area fraction, the strata of the paper's failure analysis, so the rows show typical predictions
from the smallest to the largest lesions, and the remaining image with the largest spread of per-image JSI across
the three models.
The masks are the ones Phase 5 saved (phase5_test/masks/), and their JSI is recomputed here and checked against the
per-image results of report_data/r12_test_per_image/ before plotting.

Writes report_figures/visapp/R14_test_side_by_side.{pdf,png} and, for Table hpo, report_data/r14_revision/
hpo_per_image_wins.csv (per system, images on which the Optimized or the Baseline model has the higher test JSI).
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import r04_report_figures as r04  # noqa: E402

OUT = r04.WS / "report_figures" / "visapp"
WIDTH = 15.8 / 2.54
DATA = r04.ROOT / "sandbox_yolo26/datasets/isic2018_task1_official/test"
PER_IMAGE = r04.DATA / "r12_test_per_image"
SYSTEMS = [("U-Net", r04.U, "unet"), ("YOLO26-l", r04.Y, "large"), ("SAM 3", r04.S, "sam3")]
VARIANT = "optimized"
GT_C, PRED_C, BOTH_C, ALPHA = "#00c853", "#ff1744", "#ffd600", 0.40

plt.rcParams.update({"font.size": 8, "axes.titlesize": 7, "axes.titleweight": "normal", "legend.fontsize": 7,
                     "pdf.fonttype": 42, "figure.facecolor": "white", "savefig.facecolor": "white"})


def read_mask(path):
    a = plt.imread(str(path))
    return (a if a.ndim == 2 else a[..., :3].max(axis=2)) > 0.5


def jsi(gt, pred):
    union = (gt | pred).sum()
    return (gt & pred).sum() / union if union else 1.0


def overlay(ax, img, gt, pred):
    base = np.repeat(0.4 + 0.6 * img.mean(axis=2, keepdims=True), 3, axis=2)
    for region, c in [(gt & ~pred, GT_C), (pred & ~gt, PRED_C), (gt & pred, BOTH_C)]:
        base[region] = (1 - ALPHA) * base[region] + ALPHA * np.array(to_rgb(c))
    ax.imshow(base)
    if gt.any():
        ax.contour(gt.astype(float), levels=[0.5], colors=[GT_C], linewidths=0.8)
    if pred.any():
        ax.contour(pred.astype(float), levels=[0.5], colors=[PRED_C], linewidths=0.8, linestyles="dashed")


def hpo_wins():
    systems = [("U-Net", "unet"), ("SAM 3", "sam3")] + [(f"YOLO26-{m[0]}", m) for m in r04.SIZES]
    rows = []
    for label, model in systems:
        b = pd.read_csv(PER_IMAGE / f"baseline_{model}_fp32.csv").set_index("image").jsi
        o = pd.read_csv(PER_IMAGE / f"optimized_{model}_fp32.csv").set_index("image").jsi.loc[b.index]
        d = o - b
        rows.append(dict(system=label, baseline_jsi=round(b.mean(), 4), optimized_jsi=round(o.mean(), 4),
                         mean_diff=round(d.mean(), 4), median_diff=round(d.median(), 4),
                         optimized_better=int((d > 0).sum()), baseline_better=int((d < 0).sum()),
                         ties=int((d == 0).sum()), lost_ge_0_20=int((d <= -0.20).sum()),
                         gained_ge_0_20=int((d >= 0.20).sum())))
    out = r04.DATA / "r14_revision"
    out.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "hpo_per_image_wins.csv", index=False)
    print("wrote", out / "hpo_per_image_wins.csv")


def main():
    hpo_wins()
    scores = {}
    for label, _, model in SYSTEMS:
        df = pd.read_csv(PER_IMAGE / f"{VARIANT}_{model}_fp32.csv")
        df["id"] = df.image.map(lambda p: Path(p).stem)
        scores[label] = df.set_index("id").jsi
        if label == "SAM 3":
            area = (df.gt_px / (df.height * df.width)).set_axis(df.id)
    jsi_tab = pd.DataFrame(scores)
    ids = sorted(jsi_tab.index)
    quintile = pd.qcut(area.loc[ids], 5, labels=[f"Q{q}" for q in range(1, 6)])
    rng = np.random.default_rng(0)
    rows = [(rng.choice(sorted(quintile.index[quintile == q])), f"{q}, random") for q in quintile.cat.categories]
    spread = (jsi_tab.max(axis=1) - jsi_tab.min(axis=1)).drop(index=[i for i, _ in rows])
    rows += [(spread.idxmax(), "disagreement")]

    fig, axes = plt.subplots(len(rows), 1 + len(SYSTEMS), figsize=(WIDTH, 1.12 * len(rows) + 0.45), squeeze=False)
    for r, (ax_row, (iid, why)) in enumerate(zip(axes, rows)):
        img = plt.imread(str(DATA / "images" / f"{iid}.png"))[..., :3]
        gt = read_mask(DATA / "masks" / f"{iid}.png")
        ax_row[0].imshow(img)
        ax_row[0].set_title(f"{r + 1}: {iid.replace('ISIC_', '')} ({why})")
        for ax, (label, root, model) in zip(ax_row[1:], SYSTEMS):
            pred = read_mask(root / "phase5_test" / "masks" / f"{VARIANT}_{model}" / f"{iid}.png")
            j = jsi(gt, pred)
            assert abs(j - jsi_tab.loc[iid, label]) < 1e-6, (iid, label, j, jsi_tab.loc[iid, label])
            overlay(ax, img, gt, pred)
            ax.set_title(f"{label}: JSI {j:.3f}", color=r04.C[r04.fam(label)])
        for ax in ax_row:
            ax.axis("off")
        print(f"row {r + 1}: {iid} ({why}) " + ", ".join(f"{k} {jsi_tab.loc[iid, k]:.4f}" for k in jsi_tab))
    means = ", ".join(f"{k} {jsi_tab[k].mean():.3f}" for k in jsi_tab)
    fig.suptitle(f"Optimized models, mean JSI over the {len(ids):,} test images: {means}", fontsize=8)
    fig.tight_layout(rect=(0, 0.05, 1, 1), h_pad=0.4, w_pad=0.3)
    fig.legend(handles=[Patch(facecolor=GT_C, alpha=ALPHA, label="ground truth only (FN)"),
                        Patch(facecolor=PRED_C, alpha=ALPHA, label="prediction only (FP)"),
                        Patch(facecolor=BOTH_C, alpha=ALPHA, label="overlap (TP)")],
               loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0))
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"R14_test_side_by_side.{ext}", dpi=300)
    print("wrote", OUT / "R14_test_side_by_side")


if __name__ == "__main__":
    main()
