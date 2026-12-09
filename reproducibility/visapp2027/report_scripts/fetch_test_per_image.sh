#!/usr/bin/env bash
# Copy the 28 per-image test files of the three pipeline_final_v1 packages into report_data/r12_test_per_image/,
# where r12_posthoc_analyses.py, r13, r14 and r18 read them. Each file is checked against the CHECKSUMS.sha256 of its
# package first. Expects sandbox_unet and sandbox_sam3 cloned next to sandbox_yolo26 (same parent folder).
# The copies are ignored by reproducibility/visapp2027/.gitignore.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECTS="${HERE}/../../../.."
DEST="${HERE}/../report_data/r12_test_per_image"
mkdir -p "${DEST}"
n=0
for repo in sandbox_unet sandbox_yolo26 sandbox_sam3; do
  pkg="${PROJECTS}/${repo}/reproducibility/pipeline_final_v1"
  if [ ! -f "${pkg}/CHECKSUMS.sha256" ]; then
    echo "missing ${pkg}: clone ${repo} next to sandbox_yolo26" >&2
    exit 1
  fi
  (cd "${pkg}" && grep ' results/phase5_test/per_image/' CHECKSUMS.sha256 | sha256sum --check --quiet)
  for f in "${pkg}"/results/phase5_test/per_image/*.csv; do
    cp "${f}" "${DEST}/"
    n=$((n + 1))
  done
done
echo "copied ${n} files to ${DEST}"
