# Experiment plan and protocol

This turns the proposal's three stages into concrete runs. **Cross-domain accuracy is the main result; in-domain accuracy is a sanity check** (proposal, Why We're Different).

## Protocol (applies to every run)

| Item | Setting | Source |
|---|---|---|
| Input size | 224×224 | Proposal, Resources |
| Initialisation | ImageNet weights via timm (DINOv2: see [DECISIONS.md](DECISIONS.md)) | Proposal, Models |
| Training loop | our own (`src/lab2field/engine/trainer.py`) | Proposal, Resources |
| Splits | fixed per dataset, seed 42, committed in `data/splits/` (with `plantdoc_exclude.csv`) | Team workflow |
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

The candidate uses our **self-implemented EfficientNet-B0**, heavy augmentation, color-threshold
segmentation, and a separate few-shot field fine-tuning stage. All network components live in
`src/lab2field/models/efficientnet_b0.py`. The existing `efficientnet_b0` alias and its historical
results still refer to timm; new runs use `efficientnet_b0_custom` and separate run names.

The optional ImageNet backbone weights are the same `efficientnet_b0.ra_in1k` weights used by the
library baseline. The implementation constructs its own stem, MBConv blocks, squeeze/excitation,
residual connections and classifier using PyTorch layers. Loading external pretrained weights is
separate from implementing the network. Architecture: [Tan & Le, 2019](https://proceedings.mlr.press/v97/tan19a.html);
weight compatibility reference: [timm EfficientNet](https://github.com/huggingface/pytorch-image-models/blob/main/timm/models/efficientnet.py).

This is an unmeasured candidate, not a claim of improvement. Select the recipe using validation;
reserve the test sets for the final comparison. Use paired bootstrap differences on identical test
IDs, training-seed repeats when feasible, per-class errors, and qualitative Grad-CAM review. A CI
for the paired difference is more informative than comparing two separate marginal CIs.

### Local setup and checks

Install the existing `requirements.txt` in your environment, with an appropriate PyTorch GPU build.
No extra requirements file or separate training framework is needed. The default worker count is
zero for Windows compatibility; increase `num_workers` through `--set` if appropriate.

```bash
# Metadata/path checks only: no model is built or run.
python scripts/train.py configs/experiments/combined/combined_multiclass.yaml --check-data

# Optional offline implementation checks, including a tiny synthetic-data training run.
python -m pytest tests/test_models_and_pipeline.py -q
```

If the path check reports old PlantDoc filenames, rebuild the processed images from the existing
raw download with `python dataset_loader.py --datasets plantdoc --reprocess --skip-download`.
The loader preserves the committed splits; do not use `--force-splits`. Repeat the path check.
For an external data location, use matching `splits_dir`, CSV path prefixes and `segmentation.masks_dir`.
Required exclusions are checked before training. Final adaptation on Cassava or Plant Pathology
also requires its reviewed `<dataset>_exclude.csv` (an empty, header-only file is valid after review).

Color-threshold masks are computed on demand, so precomputation is optional. Random-background
replacement is off because segmentation removes backgrounds: this recipe needs no DTD images.
Review mask previews for lost lesions before final experiments. For offline initialization, place
the published `efficientnet_b0_ra-3dd342df.pth` locally and pass
`--set model.pretrained_path=checkpoints/efficientnet_b0_ra-3dd342df.pth` on the lab-training commands.

### Three stages, starting with multiclass

Run these individually, in order, from the project root:

```bash
# A: own architecture with standard augmentation, for a controlled baseline.
python scripts/train.py configs/experiments/baseline/efficientnet_b0_custom_multiclass.yaml --device cuda

# B: train on lab images with heavy augmentation and segmentation.
python scripts/train.py configs/experiments/combined/combined_lab_multiclass.yaml --device cuda

# C: fine-tune B on 10% of mapped PlantDoc train, selecting on 10% of field val.
python scripts/train.py configs/experiments/combined/combined_multiclass.yaml --device cuda
```

Each stage saves `config.yaml`, `data.json` (counts and split/exclusion SHA-256 hashes), `history.csv`,
`train.log`, `best.pt`, `metrics_val.json`, and validation predictions. Checkpoints record the
implementation class, parameter count, best epoch and validation metrics. Existing run directories
are protected from accidental overwrite. Use a new `experiment.name` for a changed recipe.

The final stage starts from **B's own checkpoint**, not a ResNet checkpoint. `{seed}` in its path is
expanded automatically, so a seed-0 adaptation requires a seed-0 lab checkpoint. It uses batch 16,
at least 300 updates, no early stopping, LR 1e-4 and head LR multiplier 1. BatchNorm running
statistics stay fixed during field adaptation; affine parameters still learn. These differ from
the historical ResNet Fix 4 schedule and must be reported. The saved best checkpoint may precede
the final training update because selection uses validation macro-F1.

The three candidates use the same nested 10% field-validation subset for comparison; lab validation
is unchanged. Do not describe this as using no target-domain labels. To investigate another field
budget, set **both** `field_data.fraction` and `eval.val_fraction`, use a distinct run, and disclose
the validation-label budget. Tiny validation subsets make small score differences uncertain.

For the binary task, replace `multiclass` with `binary` in A, B and C. After B, repeat C with
`--set field_data.dataset=cassava` and `--set field_data.dataset=plant_pathology_2021` to cover all
three field datasets. Those runs have distinct dataset/fraction suffixes and start from the same
binary lab checkpoint. Review and share the binary splits/exclusions before doing this.

### Ablations for the combined-model analysis

B is already the **without-field-adaptation** comparison. To measure the other contributions,
train B and C with the same component disabled in both stages:

```bash
# Without heavy augmentation.
python scripts/train.py configs/experiments/combined/combined_lab_multiclass.yaml --set experiment.name=ablation_no_aug_lab_multiclass experiment.label=No_augmentation_lab augment.policy=standard
python scripts/train.py configs/experiments/combined/combined_multiclass.yaml --set experiment.name=ablation_no_aug_multiclass experiment.label=No_augmentation augment.policy=standard field_data.init_checkpoint=results/runs/ablation_no_aug_lab_multiclass_seed42/best.pt

# Without segmentation; random-background replacement remains off.
python scripts/train.py configs/experiments/combined/combined_lab_multiclass.yaml --set experiment.name=ablation_no_seg_lab_multiclass experiment.label=No_segmentation_lab segmentation.enabled=false
python scripts/train.py configs/experiments/combined/combined_multiclass.yaml --set experiment.name=ablation_no_seg_multiclass experiment.label=No_segmentation segmentation.enabled=false field_data.init_checkpoint=results/runs/ablation_no_seg_lab_multiclass_seed42/best.pt

# Field adaptation alone, starting from A; same field schedule as C.
python scripts/train.py configs/experiments/combined/combined_multiclass.yaml --set experiment.name=ablation_field_only_multiclass experiment.label=Field_only augment.policy=standard segmentation.enabled=false field_data.init_checkpoint=results/runs/baseline_efficientnet_b0_custom_multiclass_seed42/best.pt
```

Use the same seed, data, field fraction and training budget for the comparisons. Replace the
checkpoint seed in the ablation overrides when repeating with another seed. Repeat relevant
ablations for binary if resources permit; disclose any missing comparisons rather than inventing
them. `scripts/run_campaign.sh` still covers the historical individual-fix campaign; it does not
silently add these new, separately selected runs.

### Final test, figures, and demo

After selecting and freezing the recipe on validation, evaluate the selected runs and ablations
on the complete test sets. Test evaluation ignores `eval.val_fraction` and preserves `metrics_val.json`:

```bash
python scripts/evaluate.py results/runs/baseline_efficientnet_b0_custom_multiclass_seed42 results/runs/combined_lab_multiclass_seed42 results/runs/combined_multiclass_plantdoc_10pct_seed42 --splits test
python scripts/gradcam_analysis.py results/runs/combined_multiclass_plantdoc_10pct_seed42 --dataset plantdoc
python scripts/build_benchmark.py
python scripts/report_tables.py --task multiclass --out reports/tables_multiclass.md
# Additional paired comparison against our own architecture-only baseline:
python scripts/report_tables.py --task multiclass --baseline baseline_efficientnet_b0_custom_multiclass_seed42
python demo/app.py --checkpoint results/runs/combined_multiclass_plantdoc_10pct_seed42/best.pt
```

Pass the ablation run directories to `scripts/evaluate.py` too, and generate Grad-CAM for the
baseline and ablations using the same sample seed. For validation overlays before recipe freeze,
add `--split val`; these are stored separately and excluded from the final test tables. Prediction
comparisons use stable image IDs, so earlier Windows paths and new Linux paths can be compared.
Binary evaluation covers PlantDoc, Plant Pathology and Cassava; field-adapted datasets remain
marked as seen during training. Interpret Grad-CAM as a leaf-attention proxy, not a lesion annotation.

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
- [ ] Combined: own-architecture baselines, combined lab stages, field adaptations, and component ablations
- [ ] Grad-CAM on every run × field dataset
- [ ] `python scripts/build_benchmark.py` → `results/benchmark.md`
- [ ] Optional, if compute allows: repeat key runs with seeds 0, 1, 2 and report mean ± std
