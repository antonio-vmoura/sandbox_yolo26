"""R12a - POST-HOC (not part of the 5-phase protocol): per-image scores of the YOLO26-seg Phase 2 folds.

Why: Phase 2 stored only per-fold means (pixel_metrics_per_fold.csv). The post-hoc analyses of the paper (lesion-size
strata, per-image oracle, confidence-gated cascade) were computed on the test set only. Per-image scores of every
held-out fold allow (a) replicating them on the 2,694 cross-validation images and (b) calibrating the cascade
threshold without looking at the test set. This script re-runs exactly the pipeline's evaluate_cv_pixels.py path
(each fold's best.pt on its own held-out fold, segmentation_metrics.evaluate_images, top-1 instance, conf >= 0.001,
FP32, batch 1) and keeps the per-image rows. The test set is never read.

Run inside the yolo26_ft image (see r12_run.sh). Writes report_data/r12_cv_per_image/yolo26_<size>_fold<k>.csv.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace/yolo26_seg")
from segmentation_metrics import PIXEL_CONF, evaluate_images  # noqa: E402
from ultralytics import YOLO  # noqa: E402

import pandas as pd  # noqa: E402

CV = Path("/workspace/logs/pipeline_final_v1/phase2_cv_baseline")
OUT = Path("/workspace/report_data/r12_cv_per_image")
OUT.mkdir(parents=True, exist_ok=True)
SIZES = sys.argv[1:] or ["nano", "small", "medium", "large", "xlarge"]


def main():
    for s in SIZES:
        root = CV / f"yolo26_{s}"
        for k in range(5):
            csv = OUT / f"yolo26_{s}_fold{k}.csv"
            if csv.exists():
                print("skip", csv.name)
                continue
            images = [Path(p) for p in (root / "splits" / f"fold_{k}" / "val.txt").read_text().split()]
            t0 = time.time()
            rows = evaluate_images(YOLO(str(root / "runs" / f"fold_{k}" / "weights" / "best.pt")), images,
                                   conf=PIXEL_CONF, imgsz=640, half=False, device=0)
            df = pd.DataFrame(rows)
            df.insert(0, "fold", k)
            df.to_csv(csv, index=False)
            print(f"yolo26_{s} fold {k}: n={len(df)} JSI={df.jsi.mean():.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
