# Experiment plan and protocol

This turns the proposal's three stages into concrete runs. **Cross-domain accuracy is the main result; in-domain accuracy is a sanity check** (proposal, Why We're Different).

## Protocol (applies to every run)

| Item | Setting | Source |
|---|---|---|
| Input size | 224×224 | Proposal, Resources |
| Initialisation | ImageNet weights via timm (DINOv2: see [DECISIONS.md](DECISIONS.md)) | Proposal, Models |
| Training loop | our own (`src/lab2field/engine/trainer.py`) | Proposal, Resources |
| Splits | fixed per dataset, seed 42, generated in `data/splits/` and shared through the cluster (git-ignored) | Team workflow |
| Model selection | best validation macro-F1 on the *training* domain's val split (field val subset for Fix 4) | ours |
| Metrics | top-1 accuracy and macro-F1, in-domain and cross-domain | Proposal, Metrics |
| Uncertainty | bootstrap 95% CI over test images (1,000 resamples) | ours: PlantDoc test is 236 images |
| Field evaluation | always the field dataset's fixed **test** split | ours: makes Fix 4 comparable to the others |
| One change at a time | each fix differs from its baseline in one config block | Proposal, Fixes |

Hyperparameters in `configs/base.yaml` are placeholder defaults. Tune them on validation data only, and keep them the same across fixes unless a fix requires otherwise (transformers use a lower LR).

## Stage 1: Baseline (owner: Ariaan)

> Fine-tune a ResNet-50 on lab-style images and report in-domain accuracy, then accuracy on field images of the same diseases.

| Config | Train on | Evaluate on |
|---|---|---|
| `baseline/resnet50_binary.yaml` | leaves_binary | leaves_binary test · PlantDoc · Plant Pathology · Cassava |
| `baseline/resnet50_multiclass.yaml` | plant_leaf_diseases | plant_leaf_diseases test · PlantDoc (12 mapped classes) |
| `baseline/efficientnet_b0_binary.yaml` | leaves_binary | as above |
| `baseline/efficientnet_b0_multiclass.yaml` | plant_leaf_diseases | as above |

**Minimum goal check:** `resnet50_multiclass` (plant_leaf_diseases → PlantDoc) or `resnet50_binary` gives the "in-domain and cross-domain accuracy on at least one lab–field dataset pair."

### Smoke test before full runs

Run this after `dataset_loader.py` and before any full run, locally or on the cluster:

```bash
python scripts/smoke_test.py                       # both tasks, ResNet-50
python scripts/smoke_test.py --models resnet50 efficientnet_b0 --device cuda
```

For each baseline config it trains 1 epoch on at most 64 images per split, then evaluates in-domain and on every field target that has a split. It also runs Grad-CAM and builds the benchmark table, checking that each step produced sane output. A task whose lab training set has not been prepared is reported as SKIP. Smoke runs go to `results/smoke/` (git-ignored), carry `_debug<N>` in their run name, and are excluded from `build_benchmark.py`. The numbers mean nothing; only PASS/FAIL does.

## Stage 2: Fixes, one at a time

Each fix is compared to the ResNet-50 baseline of the same task.

| # | Fix (proposal wording) | Config(s) | The one change | Owner |
|---|---|---|---|---|
| 1 | Heavy augmentation (color jitter, random backgrounds, blur) | `fixes/heavy_aug_{binary,multiclass}.yaml` | `augment.policy: heavy` | Bhavpreet |
| 2 | Leaf segmentation to remove the background | `fixes/segmentation_{binary,multiclass}.yaml` | `segmentation.enabled: true` (train and test) | Bhavpreet |
| 3 | Pretrained ViT or DINOv2 backbone | `fixes/vit_b16_*.yaml`, `fixes/dinov2_*.yaml` | `model.name` (+ LR) | Arnav |
| 4 | Fine-tuning on a small share (5–20%) of field images | `fixes/field_finetune_{binary,multiclass}.yaml` | `field_data.*` | Ariaan |

**Minimum goal check:** any one row above, tested against the baseline.

### Fix 4 grid

Binary: 3 field datasets × {5%, 10%, 20%} = 9 runs. Multi-class: PlantDoc × {5%, 10%, 20%} = 3 runs. All of them start from the Stage 1 ResNet-50 checkpoint (`mode: finetune`). The proposal's abstract also says "mixing in a small amount of field data", so `mode: mix` (train from ImageNet on lab + field subset together) is available as a variant.

The subsets are nested and stratified (`fewshot_q` in the split CSVs). When you report Fix 4, keep the fine-tuned dataset apart from the unseen ones: `metrics.json` marks it `field_data_seen_in_training: true`. A Cassava-fine-tuned model scored on Cassava is no longer a pure cross-domain number.

Approximate subset sizes: PlantDoc train ≈ 1,990 images (5% ≈ 100); Cassava ≈ 14,980 (5% ≈ 750); Plant Pathology ≈ 13,040 (5% ≈ 650).

### Fix 2 variants

`segmentation.method: color_threshold` is the default. `sam` (Segment Anything, centre-point prompt) is the stronger option for field photos with cluttered backgrounds. Run the colour-threshold version first. Run SAM if the colour-threshold previews (`results/masks_preview/`) look bad on field images.

## Stage 2/3: Combined model (maximum goal)

`combined/combined_{binary,multiclass}.yaml` is left at the baseline on purpose. After all single-fix runs are in, **the team** decides which fixes to combine (proposal, AI Use Plan: AI is not used to choose experiments). "Beats the baseline by a clear margin" should mean the 95% CIs on the field test sets do not overlap, or another criterion the team agrees on before looking at the combined result.

## Stage 3: Analysis (owner: Arnav)

1. **Grad-CAM** (`scripts/gradcam_analysis.py`): for every model, the same seeded sample of test images per class, on each field dataset. Report `cam_in_leaf` (share of heatmap energy on the leaf) next to `leaf_area`. Also look at overlays to judge lesion vs. background, because there are no lesion masks, so that part is qualitative.
2. **Per-class errors**: `per_class` and `confusion_matrix` in `metrics.json`. Confusion figures come from `scripts/build_benchmark.py`.
3. Questions to answer:
   - Does the baseline's attention move off the leaf on field photos?
   - Does each fix's gain come with more attention on the leaf, or not (a different shortcut)?
   - Which classes break first in the field, and are they confused with healthy leaves or with each other?

## Run checklist

- [ ] Data ready: reviewed splits shared with teammates, overlap checks recorded in `docs/DATASETS.md`
- [ ] Stage 1: 4 baseline runs
- [ ] Fix 1: 2 runs (needs `data/backgrounds/`)
- [ ] Fix 2: 2 runs (+ SAM variant if needed)
- [ ] Fix 3: 4 runs (ViT-B/16, DINOv2 × 2 tasks)
- [ ] Fix 4: 12 runs
- [ ] Combined: up to 2 runs
- [ ] Grad-CAM on every run × field dataset
- [ ] `python scripts/build_benchmark.py` → `results/benchmark.md`
- [ ] Optional, if compute allows: repeat key runs with seeds 0, 1, 2 and report mean ± std
