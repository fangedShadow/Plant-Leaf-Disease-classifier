# Experiment log

What was run, in which order, what went wrong and what was changed. Facts only; interpretation
belongs to the team. Newest cycle last.

## Local campaign, 2026-12-07 (multi-class task)

**Setup.** Laptop RTX 5060 (8 GB), PyTorch 2.11 + CUDA 12.8, Windows 11. Data under `C:/l2f/data`
(short path: PlantDoc paths exceed 260 characters inside the repo folder). Every run adds
`--set splits_dir=C:/l2f/data/splits num_workers=8 segmentation.masks_dir=… augment.heavy.random_background.backgrounds_dir=…`.
Splits are the provisional seed-42 splits from `dataset_loader.py` (not yet reviewed, ROADMAP M0).
Only the multi-class task can run locally: the binary task needs `leaves_binary` and Cassava from
Kaggle, and no Kaggle credentials are set up on this machine.

### Cycle 0: data checks before training

| Check | Result | Action |
|---|---|---|
| PlantDoc vs. figshare lab set (pHash ≤ 6) | 1 / 2,576 PlantDoc images (a *train* image) | none: cross-domain test is clean |
| PlantDoc test vs. train+val | 15 / 236 test images; 16 train/val copies, 10 with a different label | `plantdoc_exclude.csv`: skipped for training/val; test unchanged |
| figshare test vs. train+val | 101 / 2,852 (3.5%) | none: affects only the in-domain sanity check |
| Colour-threshold mask coverage (test) | lab 42% of the image, PlantDoc 62% (39% of images > 80%) | none; reported with Fix 2 |
| D8 background source | DTD, 5,640 images, all categories | provisional, Bhavpreet to confirm |

### Cycle 1: Stage 1 baselines

| Run | Epochs (best) | In-domain acc / F1 | PlantDoc acc / F1 (n = 102) |
|---|---|---|---|
| ResNet-50 | 28 (21) | 0.995 / 0.985 | 0.255 / 0.204 |
| EfficientNet-B0 | 18 (11) | 0.994 / 0.977 | 0.265 / 0.216 |

Checks: both stopped early on validation macro-F1; in-domain numbers are in the range reported for
PlantVillage [Mohanty et al.]; no errors. ~50 s per epoch for ResNet-50.

### Cycle 2: Stage 2 fixes

**Problem found in Fix 4.** At 5%, PlantDoc gives 48 mapped training images, one batch of 64, so the
configured 15 epochs were 15 optimizer steps. Training loss was still 2.1 at the end (baseline: 0.01)
and the in-domain accuracy dropped to 0.933, i.e. the model had moved but not adapted.
**Change:** `train.min_steps: 300` (new trainer option: epochs are raised until training gets at
least that many steps), `batch_size: 16`, and early stopping off (the 5% field val subset is 13 images);
the checkpoint is still chosen on field val macro-F1. Applies to both `field_finetune_*` configs. The
three Fix 4 runs are redone at the start of Cycle 3; the under-trained ones are deleted.

| Run (seed 42) | Epochs | In-domain acc / F1 | PlantDoc acc / F1 (n = 102) |
|---|---|---|---|
| + heavy augmentation (DTD backgrounds) | — | 0.997 / 0.991 | 0.353 / 0.298 |
| + leaf segmentation (colour threshold) | — | 0.992 / 0.982 | 0.382 / 0.327 |
| ViT-B/16 | — | 0.994 / 0.995 | 0.363 / 0.299 |
| DINOv2 ViT-B/14 | stopped | — | — |
| Fix 4 at 5% (15-step schedule, discarded) | 15 | 0.933 / 0.881 | 0.314 / 0.283 |
| Fix 4 at 10 / 20% | 60 / — | 0.734 / 0.764 acc | 0.441 / 0.422 acc |

The 10% and 20% runs of this cycle started after the config change below, so they already used the
corrected schedule. Cycle 3 re-ran them anyway: the 10% re-run reproduced every test number to four
decimals (in-domain 0.7339 / 0.5958, PlantDoc 0.4412 / 0.4284), so training here is deterministic for
a fixed seed.

Final numbers with CIs: `reports/tables_multiclass.md` (generated).

**Problem found in Fix 3 (DINOv2).** At batch 64 and 224 px (256 tokens) DINOv2 used 7.8 of 8 GB and
Windows spilled GPU memory into system RAM: the first epoch took 27 minutes (ViT-B/16: ~2 minutes).
**Change:** new option `model.grad_checkpointing` (recompute activations in the backward pass; the
gradients are identical, checked: max difference 0.0 on a ViT-Tiny), turned on in `dinov2_*.yaml` only.
The run was stopped and is redone in Cycle 3.

### Cycle 3: Fix 4 and DINOv2 redone, then analysis

Order: Fix 4 at 5/10/20% (min_steps 300) → DINOv2 (gradient checkpointing) → Grad-CAM on every
seed-42 run for PlantDoc and the lab test split → comparison figures → `build_benchmark.py` →
`report_tables.py`.

| Run (seed 42) | Epochs (best) | In-domain acc / F1 | PlantDoc acc / F1 (n = 102) |
|---|---|---|---|
| Fix 4, 5% PlantDoc (48 train / 13 val images) | 100 (43) | 0.737 / 0.579 | 0.343 / 0.319 |
| Fix 4, 10% (90 / 20) | 60 (51) | 0.734 / 0.596 | 0.441 / 0.428 |
| Fix 4, 20% (173 / 34; 2 skipped by the exclusion list) | 30 (15) | 0.764 / 0.627 | 0.422 / 0.401 |
| DINOv2 ViT-B/14 | 30 (28) | 0.999 / 0.999 | 0.373 / 0.287 |

DINOv2 with gradient checkpointing: 4.3 GB, ~3.4 min/epoch on AC power. (Two epochs ran on battery,
where the GPU is capped at ~50 W: up to 61 min for one epoch. Long runs need the laptop plugged in.)

**Problem found in Grad-CAM.** Every `gradcam_analysis.py` call failed with `KeyError: 'target'`:
under pandas 3.1, `groupby("target").apply(...)` drops the grouping column. **Change:** sample by
shuffling once and taking the first k images per class. The failed analyses were rerun.

**Problem found in Grad-CAM, Fix 2 run.** The leaf mask was built from the image the model saw,
which for the segmentation run already has its background removed, so its `leaf_area` differed
(0.519 vs. 0.529 on the lab set). **Change:** the mask is always built from the original photo;
`leaf_area` is now identical for every model. The segmentation run's analysis was rerun.

Grad-CAM: 8 test images per class (lab: 119, PlantDoc: 92), the same seeded images for every model,
colour-threshold leaf mask. Outputs: `reports/tables_multiclass.md` (main results with 95% bootstrap
CIs, paired Δ vs. ResNet-50, per-class F1, predictions per class, Grad-CAM, images and epochs),
`results/benchmark.md`, `reports/figures/{gap_multiclass,fewshot_multiclass,gradcam_compare_plantdoc,gradcam_compare_lab}.png`.
The per-class Grad-CAM grids (`results/runs/*/gradcam/*/grid_*.jpg`, 61 MB) are not committed;
regenerate them from the checkpoints.

### Cycle 4: seed repeats

Seeds 0 and 1 for every multi-class config (seed 42 = cycles 1–3). Fix 4 fine-tunes from the
baseline of the same seed. The few-shot subsets are the same for every seed (fixed `fewshot_q`), so
the spread reflects initialisation and data order only.

Run 2026-12-07 18:13, paused after the seed-0 baseline and Fix 4 runs, resumed 23:40 (finished runs
are skipped), done 2026-12-08 05:55. All 18 runs exited normally; no config changes in this cycle.

PlantDoc test macro-F1 (n = 102) per seed:

| Run | seed 42 | seed 0 | seed 1 | mean ± std |
|---|---|---|---|---|
| ResNet-50 | 0.204 | 0.233 | 0.245 | 0.227 ± 0.021 |
| EfficientNet-B0 | 0.216 | 0.187 | 0.280 | 0.228 ± 0.047 |
| + heavy augmentation | 0.298 | 0.410 | 0.359 | 0.356 ± 0.056 |
| + leaf segmentation | 0.327 | 0.310 | 0.276 | 0.305 ± 0.026 |
| ViT-B/16 | 0.299 | 0.326 | 0.347 | 0.324 ± 0.024 |
| DINOv2 ViT-B/14 | 0.287 | 0.319 | 0.315 | 0.307 ± 0.017 |
| Fix 4, 5% | 0.319 | 0.351 | 0.345 | 0.338 ± 0.017 |
| Fix 4, 10% | 0.428 | 0.335 | 0.452 | 0.405 ± 0.062 |
| Fix 4, 20% | 0.401 | 0.390 | 0.416 | 0.402 ± 0.013 |

Lab-test numbers and accuracy: `reports/tables_multiclass.md` (across-seeds table). The other tables
there and `results/benchmark.md` stay seed 42; `results/benchmark_long.csv` has every run.
Grad-CAM was not repeated for seeds 0 and 1.

### Figures, 2026-12-08

`gap_multiclass.png` and `fewshot_multiclass.png` now use all three seeds (bar or point = mean,
whisker = ±1 SD over seeds, dots = single seeds); `scripts/build_benchmark.py` draws them, and the
tables it writes are unchanged. `gap_multiclass.png` is now horizontal, uses the report's labels and
order (ViT-B/16 before DINOv2), and separates the runs fine-tuned on PlantDoc. The Grad-CAM figures
show readable class names; same images and predictions as before (seed 42 checkpoints):

```bash
R=results/runs
python scripts/gradcam_compare.py $R/baseline_resnet50_multiclass_seed42 $R/fix_heavy_aug_multiclass_seed42 \
  $R/fix_segmentation_multiclass_seed42 $R/fix_vit_b16_multiclass_seed42 $R/fix_dinov2_multiclass_seed42 \
  $R/fix_field_finetune_multiclass_plantdoc_20pct_seed42 --dataset plantdoc --n 6 \
  --labels "ResNet-50" "+ heavy aug." "+ leaf seg." "ViT-B/16" "DINOv2" "+ 20% PlantDoc" \
  --out reports/figures/gradcam_compare_plantdoc.png
python scripts/gradcam_compare.py $R/baseline_resnet50_multiclass_seed42 $R/fix_segmentation_multiclass_seed42 \
  $R/fix_dinov2_multiclass_seed42 --dataset plant_leaf_diseases --n 4 \
  --labels "ResNet-50" "+ leaf seg." "DINOv2" --out reports/figures/gradcam_compare_lab.png
```
