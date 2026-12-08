#!/bin/bash
# End-to-end order of operations, stage by stage. Read before running; each block can be run
# on its own. On the cluster, swap `python scripts/train.py CFG` for `sbatch scripts/slurm/train.sbatch CFG`.
# To run stages 1-3 of one task unattended (data dir, several seeds, report tables at the end),
# use scripts/run_campaign.sh instead.
set -euo pipefail

# --- 0. Data (owner: Bhavpreet) -------------------------------------------------------
python dataset_loader.py --datasets all plantvillage
python scripts/check_overlap.py --a plant_leaf_diseases --b plantvillage
python scripts/check_overlap.py --a leaves_binary       --b plantvillage
for ds in leaves_binary plant_leaf_diseases plantdoc plant_pathology_2021 cassava; do
  python scripts/check_overlap.py --leakage "$ds"
done

# --- 1. Baseline (owner: Ariaan) ------------------------------------------------------
python scripts/smoke_test.py                 # 1 epoch, 64 images/split; must PASS before full runs
python scripts/train.py configs/experiments/baseline/resnet50_binary.yaml
python scripts/train.py configs/experiments/baseline/resnet50_multiclass.yaml
python scripts/train.py configs/experiments/baseline/efficientnet_b0_binary.yaml
python scripts/train.py configs/experiments/baseline/efficientnet_b0_multiclass.yaml

# --- 2. Fixes, one at a time ----------------------------------------------------------
# Fix 1: heavy augmentation (needs images in data/backgrounds/)
python scripts/train.py configs/experiments/fixes/heavy_aug_binary.yaml
python scripts/train.py configs/experiments/fixes/heavy_aug_multiclass.yaml
# Fix 2: background removal
python scripts/precompute_masks.py --method color_threshold --datasets all
python scripts/train.py configs/experiments/fixes/segmentation_binary.yaml
python scripts/train.py configs/experiments/fixes/segmentation_multiclass.yaml
# Fix 3: transformer backbones (owner: Arnav)
python scripts/train.py configs/experiments/fixes/vit_b16_binary.yaml
python scripts/train.py configs/experiments/fixes/vit_b16_multiclass.yaml
python scripts/train.py configs/experiments/fixes/dinov2_binary.yaml
python scripts/train.py configs/experiments/fixes/dinov2_multiclass.yaml
# Fix 4: 5/10/20% field fine-tuning (see scripts/slurm/sweep_field_finetune.sbatch)
for ds in plantdoc plant_pathology_2021 cassava; do
  for f in 0.05 0.10 0.20; do
    python scripts/train.py configs/experiments/fixes/field_finetune_binary.yaml \
      --set field_data.dataset=$ds field_data.fraction=$f
  done
done
for f in 0.05 0.10 0.20; do
  python scripts/train.py configs/experiments/fixes/field_finetune_multiclass.yaml --set field_data.fraction=$f
done

# --- 3. Analysis (owner: Arnav) -------------------------------------------------------
for run in results/runs/*_seed42; do
  for ds in plantdoc plant_pathology_2021 cassava; do
    python scripts/gradcam_analysis.py "$run" --dataset "$ds" || true   # multiclass runs only cover plantdoc
  done
done
python scripts/build_benchmark.py
