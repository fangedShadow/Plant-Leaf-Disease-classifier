# Code package: From Lab to Field (CS 444, Fall 2026)

Ariaan Ghatate · Arnav Samdyan · Bhavpreet Singh

This folder holds the code behind our main result: the self-implemented EfficientNet-B0 combined
model (heavy augmentation + 10% field fine-tuning, segmentation off) and the data, training and
evaluation code that produced its numbers. The full, runnable project is on GitHub:
https://github.com/fangedShadow/Plant-Leaf-Disease-classifier

## What is here

| File | Contents | Runs on its own? |
|---|---|---|
| `04_efficientnet_b0.py` | The combined model's network: squeeze-and-excitation, MBConv blocks, seven stages and the classifier, built from basic PyTorch layers | Yes (needs only PyTorch) |
| `01_data_cleaning.py` | Cross-platform file names, image preprocessing, path and label audits | No, excerpt |
| `02_splits_and_labels.py` | Stratified frozen splits, nested few-shot subsets, label maps | No, excerpt |
| `03_duplicate_review.py` | pHash duplicate candidates, RGB verification, leakage exclusions | No, excerpt |
| `05_augmentation_and_segmentation.py` | Standard and heavy augmentation, random backgrounds, colour-threshold segmentation | No, excerpt |
| `06_training_and_evaluation.py` | Training loop (AMP-aware scheduler, min-steps, frozen BatchNorm for field fine-tuning) and evaluation | No, excerpt |
| `07_metrics_and_gradcam.py` | Accuracy, macro-F1, bootstrap CIs, Grad-CAM and the in-leaf attention measure | No, excerpt |
| `configs/` | The saved configurations of the six training runs behind the selected model's results | Read with the repository |

Files marked "excerpt" are copied from the source lines named in each `# Source:` comment; project
imports and constants are left out, so run them from the repository, not from this folder.
External pretrained weights, datasets, checkpoints and library code are not included.

## Selected model and its results

| Task | Runs (`configs/`) | Field test macro-F1 |
|---|---|---|
| Multiclass (15 classes), report Table 3 | `ablation_no_seg_lab_multiclass_seed42` → `ablation_no_seg_multiclass_plantdoc_10pct_seed42` | PlantDoc .407 (baseline .181) |
| Binary (healthy/diseased), report Table 4 | `ablation_no_seg_lab_binary_seed42` → `ablation_no_seg_binary_<dataset>_10pct_seed42` | PlantDoc .897, Plant Pathology .956, Cassava .759 |

In the code these runs are named `ablation_no_seg_*`: they are the combined recipe with
segmentation turned off, which is the variant we selected on validation data.

## Reproducing the selected multiclass model

From the repository root, after preparing the data as described in its README. The batch sizes
match the 4 GB laptop GPU the saved runs used:

```bash
python scripts/train.py configs/experiments/combined/combined_lab_multiclass.yaml --set experiment.name=ablation_no_seg_lab_multiclass experiment.label=No_segmentation_lab segmentation.enabled=false train.batch_size=16 eval.batch_size=32
python scripts/train.py configs/experiments/combined/combined_multiclass.yaml --set experiment.name=ablation_no_seg_multiclass experiment.label=No_segmentation segmentation.enabled=false train.batch_size=16 eval.batch_size=32 field_data.init_checkpoint=results/runs/ablation_no_seg_lab_multiclass_seed42/best.pt
python scripts/evaluate.py results/runs/ablation_no_seg_multiclass_plantdoc_10pct_seed42 --splits test
```

The binary models follow the same two steps; the second runs once per field dataset:

```bash
python scripts/train.py configs/experiments/combined/combined_lab_binary.yaml --set experiment.name=ablation_no_seg_lab_binary experiment.label=No_segmentation_lab segmentation.enabled=false train.batch_size=16 eval.batch_size=32
for ds in plantdoc plant_pathology_2021 cassava; do
  python scripts/train.py configs/experiments/combined/combined_binary.yaml --set experiment.name=ablation_no_seg_binary experiment.label=No_segmentation segmentation.enabled=false train.batch_size=16 eval.batch_size=32 field_data.dataset=$ds field_data.init_checkpoint=results/runs/ablation_no_seg_lab_binary_seed42/best.pt
  python scripts/evaluate.py results/runs/ablation_no_seg_binary_${ds}_10pct_seed42 --splits test
done
```
