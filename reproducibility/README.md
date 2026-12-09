# Reproducibility — published results

Experimental artifacts of each publication that used this repository: training/validation curves, tuned
hyperparameters, cross-validation results, pixel-wise scores and summary tables.

| Publication | Artifacts | Code | Dataset |
|---|---|---|---|
| Rodrigues, Oliveira, Vidal. *YOLO26-seg for Skin Lesion Segmentation: Resolving the Precision-Efficiency Trade-off.* WVC 2026 | [`wvc2026/`](wvc2026/) | tag [`wvc2026`](https://github.com/antonio-vmoura/sandbox_yolo26/tree/wvc2026) | Official ISIC 2018 Task 1 benchmark |
| Rodrigues, Oliveira, Vidal. *SAM 3 vs. Lightweight Architectures in Dermoscopic Image Segmentation: A Controlled Evaluation of Segmentation Quality, Deployment Efficiency, and Cross-Validation Bias.* VISAPP 2027 — pipeline_final_v1 experiments of the YOLO26-seg arm (n, s, m, l, x; U-Net and SAM 3 in `sandbox_unet`, `sandbox_sam3`) | [`pipeline_final_v1/`](pipeline_final_v1/) | tag [`visapp2027`](https://github.com/antonio-vmoura/sandbox_yolo26/tree/visapp2027) (`yolo26_seg/`, `run_pipeline.sh`) | Official ISIC 2018 Task 1 benchmark |
| Same VISAPP 2027 paper — per-image cross-validation scores of the three arms and post-hoc analyses | [`visapp2027/`](visapp2027/) | tag [`visapp2027`](https://github.com/antonio-vmoura/sandbox_yolo26/tree/visapp2027) (`visapp2027/report_scripts/`) | Official ISIC 2018 Task 1 benchmark |
