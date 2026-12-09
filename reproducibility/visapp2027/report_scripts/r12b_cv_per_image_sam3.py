"""R12b - POST-HOC (not part of the 5-phase protocol): per-image scores of the SAM 3 Phase 2 folds.

Same purpose as r12a (YOLO26-seg). Re-runs exactly the pipeline's evaluate_cv_pixels.py path for SAM 3 (each
fold's best.pt on its own held-out fold through inference.evaluate_annotations, top-1 instance with score >= 0.001,
FP32, batch 1) and keeps the per-image rows. The test set is never read.

Run inside the sam3_ft image (see r12_run.sh). Writes report_data/r12_cv_per_image/sam3_fold<k>.csv.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace/sam3_seg")
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from common import DEFAULT_DATA_DIR, seed_everything  # noqa: E402
from data import CocoData  # noqa: E402
from inference import Predictor, evaluate_annotations  # noqa: E402

CV = Path("/workspace/logs/pipeline_final_v1/phase2_cv_baseline/sam3")
OUT = Path("/workspace/report_data/r12_cv_per_image")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    seed_everything()
    device = torch.device("cuda:0")
    data = CocoData(DEFAULT_DATA_DIR)
    for k in [int(a) for a in sys.argv[1:]] or range(5):
        csv = OUT / f"sam3_fold{k}.csv"
        if csv.exists():
            print("skip", csv.name)
            continue
        run = CV / "runs" / f"fold_{k}"
        t0 = time.time()
        predictor = Predictor(run, run / "checkpoints" / "best.pt", device)
        rows = evaluate_annotations(predictor, data.image_dir, data.fold_json(k, "val"), precision="fp32", workers=4)
        del predictor
        torch.cuda.empty_cache()
        df = pd.DataFrame(rows)
        df.insert(0, "fold", k)
        df.to_csv(csv, index=False)
        print(f"sam3 fold {k}: n={len(df)} JSI={df.jsi.mean():.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
