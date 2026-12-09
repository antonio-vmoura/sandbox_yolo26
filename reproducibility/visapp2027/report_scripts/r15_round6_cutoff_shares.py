"""R15 - share of the 1,000 test images that each system segments at or above the ISIC 2018 challenge cut-off
(JSI >= 0.65), for the round-6 Discussion of the VISAPP manuscript ("segmentation quality in practice").

Reads report_data/r03_failure_counts.csv (column "jsi_lt_0.65 (ISIC zeroed)", images below the cut-off) and writes
report_data/r15_round6/cutoff_shares.csv with, per system and variant, the images below and at or above the cut-off
and the share at or above it in percent (one decimal), plus the median JSI of r03 rounded to four decimals.
"""
import csv
from pathlib import Path

WS = Path(__file__).resolve().parents[1]
SRC = WS / "report_data" / "r03_failure_counts.csv"
OUT = WS / "report_data" / "r15_round6" / "cutoff_shares.csv"
N_TEST = 1000


def main():
    rows, seen = [], set()
    with SRC.open() as f:
        for r in csv.DictReader(f):
            key = (r["system"], r["variant"])
            if key in seen:  # r03 repeats the optimized U-Net row
                continue
            seen.add(key)
            below = int(r["jsi_lt_0.65 (ISIC zeroed)"])
            rows.append({
                "system": r["system"], "variant": r["variant"], "n_images": N_TEST,
                "jsi_lt_0_65": below, "jsi_ge_0_65": N_TEST - below,
                "share_ge_0_65_pct": f"{100 * (N_TEST - below) / N_TEST:.1f}",
                "jsi_median": f"{float(r['jsi_median']):.4f}",
            })
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
