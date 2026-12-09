"""R18 - full-precision paired comparisons of the Optimized systems on the test set (camera-ready, 2026-12-07).

Usage: python3 report_scripts/r18_pairwise_full_precision.py

exports/tables_csv/master_tab5_pairwise_optimized.csv (notebook 04, Table M5) prints the HD95 differences and their
95 % CIs with one decimal. The camera-ready prints HD95 with two decimals everywhere (Table 1 and Table 4), so this
script recomputes the same 84 paired comparisons (7 systems, 21 pairs, metrics JSI, DSC, HD95 and BIoU) with the exact
routines of notebooks/paper_lib.py (paired_summary: mean difference A - B, seeded percentile bootstrap with 2,000
resamples and seed 0, two-sided Wilcoxon; holm: Holm adjustment within each metric) from the per-image test files of
report_data/r12_test_per_image (copies of the pipelines' phase5_test/per_image files, FP32, 1,000 images).

Before writing, every cell of the recomputed table is compared with the exported table at the precision printed
there (metric, systems, means at 4 decimals, the formatted difference and CI, the Holm p, the image counts and n);
the script stops on any mismatch, so the full-precision values below are those behind the published table.

Writes report_data/r18_camera_ready/pairwise_optimized_full_precision.csv: one row per pair and metric, in the order
of the exported table, with the full-precision difference and CI bounds (columns delta, ci_low, ci_high), the formatted
cell of the exported table (published) and the HD95 cell with two decimals (hd95_two_decimals, empty for the other
metrics).
"""
import csv
import sys
from pathlib import Path

import pandas as pd

WS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WS / "notebooks"))
import paper_lib as L  # noqa: E402

PER_IMAGE = WS / "report_data" / "r12_test_per_image"
EXPORTED = WS / "exports" / "tables_csv" / "master_tab5_pairwise_optimized.csv"
OUT = WS / "report_data" / "r18_camera_ready"
SYSTEMS = [("U-Net", "unet"), ("SAM 3", "sam3"), ("YOLO26-n", "nano"), ("YOLO26-s", "small"),
           ("YOLO26-m", "medium"), ("YOLO26-l", "large"), ("YOLO26-x", "xlarge")]
METRICS = ("jsi", "dsc", "hd95", "biou")   # order of notebook 04, cell 15


def per_image(model):
    df = pd.read_csv(PER_IMAGE / f"optimized_{model}_fp32.csv")
    df.index = [Path(str(p)).stem.split("_jpg")[0] for p in df["image"]]
    return df


def main():
    pis = {lab: per_image(m) for lab, m in SYSTEMS}
    labs = [lab for lab, _ in SYSTEMS]
    rows = []
    for k in METRICS:
        pairs = []
        for i in range(len(labs)):
            for j in range(i + 1, len(labs)):
                pairs.append((labs[i], labs[j], L.paired_summary(pis[labs[j]][k], pis[labs[i]][k])))  # labs[i] - labs[j]
        adj = L.holm([s["wilcoxon_p"] for *_, s in pairs])
        for (a, b, s), p in zip(pairs, adj):
            rows.append({"metric": L.METRIC_LABEL[k], "A": a, "B": b, "mean_A": s["mean_b"], "mean_B": s["mean_a"],
                         "delta": s["delta"], "ci_low": s["ci_low"], "ci_high": s["ci_high"],
                         "wilcoxon_p_holm": L.fmt_p(p),
                         "images_A_better": s["n_b_lower"] if k in L.LOWER_IS_BETTER else s["n_b_higher"],
                         "n": s["n"],
                         "published": L.fmt_ci(s["delta"], s["ci_low"], s["ci_high"], 1 if k == "hd95" else 4),
                         "hd95_two_decimals": L.fmt_ci(s["delta"], s["ci_low"], s["ci_high"], 2) if k == "hd95" else ""})
    with open(EXPORTED, newline="") as f:
        exported = list(csv.DictReader(f))
    if len(exported) != len(rows):
        sys.exit(f"{len(rows)} rows recomputed, {len(exported)} exported")
    bad = []
    for r, q in zip(rows, exported):
        pairs = [(r["metric"], q["metric"]), (r["A"], q["A"]), (r["B"], q["B"]),
                 (round(r["mean_A"], 4), round(float(q["mean A"]), 4)), (round(r["mean_B"], 4), round(float(q["mean B"]), 4)),
                 (r["published"], q["Δ (A − B) [95% CI]"]), (r["wilcoxon_p_holm"], q["Wilcoxon p (Holm)"]),
                 (r["images_A_better"], int(q["images where A better"])), (r["n"], int(q["n"]))]
        bad += [f"{r['metric']} {r['A']} vs {r['B']}: recomputed {x!r}, exported {y!r}" for x, y in pairs if x != y]
    if bad:
        sys.exit("mismatch with the exported table:\n  " + "\n  ".join(bad))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / "pairwise_optimized_full_precision.csv"
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (repr(v) if isinstance(v, float) else v) for k, v in r.items()})
    print(f"{len(rows)} rows recomputed; every cell equals the exported table ({EXPORTED.relative_to(WS)})")
    print(f"wrote {out.relative_to(WS)}")


if __name__ == "__main__":
    main()
