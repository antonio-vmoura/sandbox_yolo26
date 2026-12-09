#!/usr/bin/env bash
# Launch the r12a/b/c per-image CV evaluations in each pipeline's own image on one GPU.
# Code, datasets and logs are mounted read-only; only reproducibility/visapp2027/report_data is writable.
#   GPU=0 ./r12_run.sh yolo26 [sizes...]  |  GPU=1 ./r12_run.sh sam3 [folds...]  |  GPU=0 ./r12_run.sh unet
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
P="${HERE}/../../../.."
ARM="$1"; shift
COMMON=(--rm --gpus "\"device=${GPU:-0}\"" --ipc=host --user "$(id -u):$(id -g)" -e PYTHONDONTWRITEBYTECODE=1
        -v /etc/passwd:/etc/passwd:ro -v /etc/group:/etc/group:ro
        -v "${HERE}:/workspace/report_scripts:ro" -v "${HERE}/../report_data:/workspace/report_data")
case "${ARM}" in
  yolo26)
    Y="${P}/sandbox_yolo26"
    docker run "${COMMON[@]}" -e HOME=/tmp -e YOLO_CONFIG_DIR=/tmp/ultralytics \
      -v "${Y}/datasets:/workspace/datasets:ro" -v "${Y}/logs:/workspace/logs:ro" \
      -v "${Y}/yolo26_seg:/workspace/yolo26_seg:ro" \
      --entrypoint python yolo26_ft /workspace/report_scripts/r12a_cv_per_image_yolo26.py "$@" ;;
  sam3)
    S="${P}/sandbox_sam3"
    docker run "${COMMON[@]}" -e HF_HOME=/workspace/cache/huggingface -e HF_HUB_OFFLINE=1 -e HOME=/tmp \
      -v "${S}/sam3:/workspace/sam3:ro" -v "${S}/sam3_seg:/workspace/sam3_seg:ro" \
      -v "${S}/sam3_cache:/workspace/cache:ro" -v "${S}/datasets:/workspace/datasets:ro" \
      -v "${S}/logs:/workspace/logs:ro" \
      -v "${P}/sandbox_yolo26/datasets/isic2018_task1_official:/workspace/yolo26_dataset:ro" \
      --entrypoint python sam3_ft /workspace/report_scripts/r12b_cv_per_image_sam3.py "$@" ;;
  unet)
    U="${P}/sandbox_unet"
    docker run "${COMMON[@]}" -e HOME=/tmp -e TORCH_HOME=/tmp/torch \
      -e YOLO_DATA_YAML=/workspace/yolo26_dataset/data.yaml \
      -v "${U}/datasets:/workspace/datasets:ro" -v "${U}/logs:/workspace/logs:ro" -v "${U}/unet:/workspace/unet:ro" \
      -v "${P}/sandbox_yolo26/datasets/isic2018_task1_official:/workspace/yolo26_dataset:ro" \
      --entrypoint python unet_ft /workspace/report_scripts/r12c_cv_per_image_unet.py "$@" ;;
  *) echo "unknown arm ${ARM}" >&2; exit 2 ;;
esac
