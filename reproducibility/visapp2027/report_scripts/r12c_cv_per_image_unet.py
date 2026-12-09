"""R12c - POST-HOC (not part of the 5-phase protocol): per-image scores of the U-Net Phase 2 folds.

Same purpose as r12a (YOLO26-seg). Re-runs exactly the pipeline's evaluate_cv_pixels.py path for the U-Net (each
fold's best.pt on its own held-out fold through inference.evaluate_ids, bilinear upsampling and threshold 0.5,
FP32, batch 1) and keeps the per-image rows. The test set is never read.

Run inside the unet_ft image (see r12_run.sh). Writes report_data/r12_cv_per_image/unet_fold<k>.csv.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, "/workspace/unet")
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from common import DEFAULT_CACHE_DIR, read_json, seed_everything  # noqa: E402
from data import CacheData  # noqa: E402
from inference import evaluate_ids, resolve_data_root  # noqa: E402
from train_cv_unet import build_kfold_splits, build_splits_manifest  # noqa: E402
from training import load_model  # noqa: E402

CV = Path("/workspace/logs/pipeline_final_v1/phase2_cv_baseline/unet")
OUT = Path("/workspace/report_data/r12_cv_per_image")
OUT.mkdir(parents=True, exist_ok=True)


def main():
    seed_everything()
    device = torch.device("cuda:0")
    cache = CacheData(DEFAULT_CACHE_DIR)
    manifest = read_json(CV / "splits_manifest.json")
    pool = cache.ids("train") + cache.ids("val")
    splits = build_kfold_splits(pool, manifest["k"], manifest["seed"])
    assert build_splits_manifest(pool, splits, manifest["k"], manifest["seed"], len(cache.ids("test"))) == manifest
    data_root = resolve_data_root(cache, None)
    for k, (_, val_ids) in enumerate(splits):
        csv = OUT / f"unet_fold{k}.csv"
        if csv.exists():
            print("skip", csv.name)
            continue
        t0 = time.time()
        rows = evaluate_ids(load_model(CV / "runs" / f"fold_{k}" / "weights" / "best.pt", device), cache, val_ids,
                            data_root, device)
        df = pd.DataFrame(rows)
        df.insert(0, "fold", k)
        df.to_csv(csv, index=False)
        print(f"unet fold {k}: n={len(df)} JSI={df.jsi.mean():.4f} {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
