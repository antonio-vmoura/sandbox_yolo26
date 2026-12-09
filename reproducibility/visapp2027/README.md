# VISAPP 2027 — per-image cross-validation scores and post-hoc analyses

Post-hoc material of:

> A. V. de M. Rodrigues, R. B. Oliveira, F. de B. Vidal.
> **SAM 3 vs. Lightweight Architectures in Dermoscopic Image Segmentation: A Controlled Evaluation of Segmentation
> Quality, Deployment Efficiency, and Cross-Validation Bias.**
> VISAPP 2027, 22nd International Conference on Computer Vision Theory and Applications, SCITEPRESS.

The paper compares the U-Net ([`sandbox_unet`](https://github.com/antonio-vmoura/sandbox_unet)), the five YOLO26-seg
scales (this repository) and SAM 3 ([`sandbox_sam3`](https://github.com/antonio-vmoura/sandbox_sam3)) on the official
ISIC 2018 Task 1 partition. The results of the five phases of each arm are in the `pipeline_final_v1` package of its
repository ([`../pipeline_final_v1/`](../pipeline_final_v1/) here). This folder holds what the analyses that the
protocol did not specify in advance need and the pipeline did not write:

- the per-image cross-validation (CV) scores of the seven systems (Phase 2 fold models on their held-out folds);
- the scripts that computed them and the post-hoc analyses built on them and on the per-image test scores;
- the outputs of those analyses (CSV), and the small inputs they read.

Nothing here is a copy of a pipeline output, which is why this folder is separate from `pipeline_final_v1/`. It is the
same for all three arms: `sandbox_unet` and `sandbox_sam3` point here.

The paper sections named below are those of the published version.

## Layout

```
visapp2027/
├── README.md
├── CHECKSUMS.sha256              SHA-256 of every other file of this folder
├── .gitignore                    ignores report_data/r12_test_per_image/ (filled at run time)
├── report_scripts/               the scripts (see Scripts)
├── notebooks/paper_lib.py        statistics helpers imported by r18 (bootstrap, Wilcoxon, Holm, formatting)
├── exports/tables_csv/
│   └── master_tab5_pairwise_optimized.csv   reference table that r18 checks its result against
└── report_data/
    ├── r12_cv_per_image/         per-image CV scores, 35 files (see below)
    ├── r12_dataset_manifest.csv  input: id, split, original and dataset resolution of the 3,694 images
    ├── r03_failure_counts.csv    input of r15: failure counts and medians of the test scores per system and variant
    ├── r09_efficiency_final.csv  input of r12_posthoc: efficiency summaries of the three arms in one table
    ├── r12_posthoc/              output of r12_posthoc_analyses.py (18 files)
    ├── r13_shift/                output of r13_shift_and_robustness.py (9 files)
    ├── r14_revision/             output of r14_test_qualitative_figure.py (hpo_per_image_wins.csv)
    ├── r15_round6/               output of r15_round6_cutoff_shares.py (cutoff_shares.csv)
    └── r18_camera_ready/         output of r18_pairwise_full_precision.py (pairwise_optimized_full_precision.csv)
```

The folder names keep those of the private analysis repository in which the scripts were written, so that the scripts
run here with only the path changes listed under [Changes to the copied files](#changes-to-the-copied-files).

## Per-image CV scores (`report_data/r12_cv_per_image/`)

| Files | System | Written by |
|---|---|---|
| `unet_fold<k>.csv` | U-Net | `report_scripts/r12c_cv_per_image_unet.py` (in the `unet_ft` image of `sandbox_unet`) |
| `yolo26_<scale>_fold<k>.csv` | YOLO26-seg, `<scale>` = `nano`, `small`, `medium`, `large`, `xlarge` | `report_scripts/r12a_cv_per_image_yolo26.py` (in the `yolo26_ft` image of this repository) |
| `sam3_fold<k>.csv` | SAM 3 | `report_scripts/r12b_cv_per_image_sam3.py` (in the `sam3_ft` image of `sandbox_sam3`) |

`<k>` is the fold, 0 to 4, as in `folds/folds.csv` of the packages. Each file scores the held-out images of fold
`<k>` with the `best.pt` of that fold's Phase 2 run (Baseline recipe). The scripts call the arm's own evaluation code,
the same path as its `evaluate_cv_pixels.py` (FP32, batch 1, the Phase 5 prediction rule), and keep the per-image rows
that `evaluate_cv_pixels.py` only averages. They read no test image. `report_scripts/r12_run.sh` launches them in
the Docker image of each arm. They need the fold weights, which are not published.

Each system has 2,694 rows over its five files (538 or 539 per fold), one per image of the training + validation
pool, with no image repeated. The mean of every score over the rows of a fold equals the value of that fold in the
arm's `results/phase2_cv/<model>/pixel_metrics_per_fold.csv` to within 2.3e-07.

Columns: `fold`, then the columns of the per-image test files of the arm's package (`image`, `height`, `width`,
`n_pred`, `max_conf`, `infer_ms`, `tp`, `fp`, `fn`, `tn`, `gt_px`, `pred_px`, `dsc`, `jsi`, `jsi_thr`, `sensitivity`,
`specificity`, `accuracy`, `biou`, `nsd`, `hd95`, `empty_gt`, `empty_pred`, `both_empty`). Their definitions are in
the section "CSV columns" of each package README; `n_pred` and `max_conf` differ by arm (instances and their highest
score for YOLO26-seg and SAM 3, connected components and highest pixel probability for the U-Net).

**Path mapping.** The scripts ran in Docker, and the `image` column held container paths. In the published copies
they were replaced as in the section "Path mapping" of each package README, relative to the root of the repository
of that arm. Nothing else was changed:

| Files | Container path | Written as |
|---|---|---|
| `yolo26_*` | `/workspace/datasets/` | `datasets/` (root of `sandbox_yolo26`) |
| `sam3_*` | `/workspace/datasets/` | `datasets/` (root of `sandbox_sam3`) |
| `unet_*` | `/workspace/yolo26_dataset/` | `../sandbox_yolo26/datasets/isic2018_task1_official/` (from the root of `sandbox_unet`) |

The file stem of `image` is the ISIC id; the scripts use only the stem.

## Scripts

All scripts are run from any folder; they find their files from their own location. The post-hoc scripts need
`numpy`, `pandas`, `scipy` and `matplotlib` and run on the CPU.

| Script | Reads | Writes |
|---|---|---|
| `r12a_cv_per_image_yolo26.py`, `r12b_cv_per_image_sam3.py`, `r12c_cv_per_image_unet.py` | fold weights and fold lists under `logs/pipeline_final_v1/phase2_cv_baseline/` of each arm, prepared dataset (not published) | `report_data/r12_cv_per_image/` |
| `r12_run.sh` | — | runs r12a, r12b or r12c in the Docker image of its arm: `GPU=0 ./r12_run.sh yolo26`, `./r12_run.sh sam3`, `./r12_run.sh unet` |
| `fetch_test_per_image.sh` | the 28 per-image test files of the three packages (`results/phase5_test/per_image/`) | copies them to `report_data/r12_test_per_image/`, after checking them against each package's `CHECKSUMS.sha256` |
| `r12_posthoc_analyses.py` | `r12_cv_per_image/`, `r12_test_per_image/`, `r12_dataset_manifest.csv`, `r09_efficiency_final.csv` | `report_data/r12_posthoc/` |
| `r13_shift_and_robustness.py` | `r12_cv_per_image/`, `r12_test_per_image/`, `r12_posthoc/`, `r12_dataset_manifest.csv` | `report_data/r13_shift/` |
| `r14_test_qualitative_figure.py` | `r12_test_per_image/`; for the figure also the prepared test images and masks and the predicted masks of Phase 5 (not published) | `report_data/r14_revision/hpo_per_image_wins.csv`, then the qualitative figure |
| `r15_round6_cutoff_shares.py` | `r03_failure_counts.csv` | `report_data/r15_round6/cutoff_shares.csv` |
| `r18_pairwise_full_precision.py` | `r12_test_per_image/`, `notebooks/paper_lib.py`, `exports/tables_csv/master_tab5_pairwise_optimized.csv` | `report_data/r18_camera_ready/pairwise_optimized_full_precision.csv` |
| `r04_report_figures.py` | — | imported by r14 for shared paths and colours (its own figures need the pipeline logs) |

The docstrings of the scripts describe each analysis. Some of them name documents of the private analysis repository
(for example the training report), which are not published.

To re-run the post-hoc analyses, clone the three repositories into one folder and run, from this folder:

```bash
bash report_scripts/fetch_test_per_image.sh
python report_scripts/r12_posthoc_analyses.py
python report_scripts/r13_shift_and_robustness.py
python report_scripts/r15_round6_cutoff_shares.py
python report_scripts/r18_pairwise_full_precision.py
```

The scripts overwrite the published outputs in `report_data/`; `git diff` shows any difference. When the pipeline logs
of an arm are present (`<repo>/logs/pipeline_final_v1/`), `r12_posthoc_analyses.py` refreshes its copy of the
per-image test files from them, and when the prepared YOLO26 dataset is present it rewrites
`r12_dataset_manifest.csv` from the Phase 0 manifests.

**Reproduction check.** The commands above were run on a fresh copy of this folder and of the three packages, on the
CPU, with Python 3.11.13, NumPy 1.26.4, pandas 1.5.2 and SciPy 1.17.1. Of the 68 published outputs of r12_posthoc, r13, r15
and r18, 67 were reproduced byte for byte. The other one is `report_data/r12_posthoc/area_trend_spearman.csv`: its
Spearman coefficients are reproduced exactly, but its p-values differ in the last digits (relative difference below
1.4e-14). The unchanged original script gives the same difference with that SciPy version, so the p-values of
`scipy.stats.spearmanr` in this table can vary in their last digits with the SciPy version. The published file is the
one the analyses used.

## Inputs

| File | Content | Source |
|---|---|---|
| `report_data/r12_dataset_manifest.csv` | `id`, `split` (`train`, `val`, `test`), `orig_w`, `orig_h` (official release), `width`, `height` (dataset resolution), `scale` | columns of `dataset/manifest_<split>.csv` of [`../pipeline_final_v1/`](../pipeline_final_v1/), written by `r12_posthoc_analyses.py` |
| `report_data/r09_efficiency_final.csv` | the 28 rows of the three `results/summary/efficiency.csv` of the packages in one table, with the columns `arch`, `system` and `order` added | written by a private script that reads the three summaries with pandas and writes them again. Its values equal those of the three public files in all 1,284 shared cells up to the last floating-point digit (relative difference at most 2.3e-16, from that read and write) |
| `report_data/r03_failure_counts.csv` | per system and variant (FP32 test): images with DSC or JSI below 0.5, below the challenge cut-off of 0.65, empty predictions, medians, 5th percentiles, mean false-positive and false-negative pixels, median predicted-to-reference area ratio | written by a private script from the per-image test files of the three arms |
| `exports/tables_csv/master_tab5_pairwise_optimized.csv` | paired comparisons of the seven Optimized systems on the test set (JSI, DSC, HD95, BIoU), rounded as exported | written by the private notebook of the paper with `notebooks/paper_lib.py`. The public notebook `analysis/04_cross_architecture_results.ipynb` computes the same comparisons from the pipeline outputs (its `data/paired_tests_all_metrics.csv` agrees with the 84 rows of r18 to within 1.1e-14) |

## Outputs

| Folder | Files |
|---|---|
| `r12_posthoc/` | lesion-area quintiles (`quintile_bounds.csv`, `quintile_jsi_biou.csv`, `quintile_sam3_minus_other.csv`, `quintile_spread.csv`, `area_trend_spearman.csv`); original image size (`size_strata.csv`, `cv_reweighted_to_test_size_mix.csv`); CV against test (`cv_vs_test_gap.csv`); acquisition format (`acquisition_format.csv`, `format_sam3_minus_other.csv`, `format_cv_test_gap.csv`); per-image oracle (`oracle_complementarity.csv`); operating points (`operating_points.csv`); quality-latency front (`pareto_front.csv`); confidence-gated cascade (`cascade_cv_curves.csv`, `cascade_cv_calibrated.csv`, `confidence_jsi_spearman.csv`, and `cascade_test_selected_optimistic.csv`, thresholds chosen on the test set, written only for comparison) |
| `r13_shift/` | `quintile_holm.csv` (Holm adjustment of the 30 quintile tests of each set), `size_class_sam3_minus_other.csv`, `size_class_cv_test_gap.csv`, `hpo_effect_by_size_class.csv`, `cv_unet_minus_yolo.csv`, `fp16_vs_fp32_per_image.csv`, `area_trend_within_size_class.csv`, `gate_confidence_shift.csv`, `acquisition_format_shares.csv` |
| `r14_revision/` | `hpo_per_image_wins.csv`: per system, test images on which the Optimized or the Baseline model has the higher JSI |
| `r15_round6/` | `cutoff_shares.csv`: per system and variant, test images at or above the cut-off of 0.65 and the median JSI |
| `r18_camera_ready/` | `pairwise_optimized_full_precision.csv`: the comparisons of the reference table at full precision, with the HD95 differences at two decimals |

All CIs are percentile bootstrap intervals of 2,000 resamples of images with seed 0 (paired when both sides score the
same images, independent for test minus CV).

## Changes to the copied files

The scripts, `notebooks/paper_lib.py` and the data files are copies of the files of the private analysis repository.
The only changes:

| File | Change |
|---|---|
| `report_scripts/r12_posthoc_analyses.py`, `report_scripts/r04_report_figures.py` | `ROOT`, the folder holding the three repositories, is `parents[4]` of the script instead of `parents[3]` (one folder deeper) |
| `report_scripts/r12_run.sh` | the folder holding the repositories is `../../../..` of the script instead of `../../..`; a comment names this folder instead of the private one |
| `notebooks/paper_lib.py` | the default `PROJECTS` is `parents[2]` of this folder instead of `parents[1]`; the docstring and a comment name this folder instead of the private one |
| `report_data/r12_cv_per_image/*.csv` | the `image` paths, as in [Path mapping](#per-image-cv-scores-report_datar12_cv_per_image) |

`report_scripts/fetch_test_per_image.sh`, `.gitignore`, this README and `CHECKSUMS.sha256` were written for this
folder. The per-image test files are not copied here; `fetch_test_per_image.sh` takes them from the packages.

## Checksums

```bash
cd reproducibility/visapp2027 && sha256sum --check CHECKSUMS.sha256
```
