#!/bin/bash
# Fix 4 sweep as a job array: {plantdoc, plant_pathology_2021, cassava} x {5%, 10%, 20%}
# for the binary task (array 0-8) and PlantDoc x {5,10,20}% for the multi-class task (array 9-11).
#
#   sbatch scripts/slurm/sweep_field_finetune.sbatch
#
# Needs the Stage 1 ResNet-50 checkpoints (results/runs/baseline_resnet50_{binary,multiclass}_seed42/best.pt).
#SBATCH --job-name=l2f_fieldft
#SBATCH --partition=TODO_GPU_PARTITION
#SBATCH --account=TODO_ACCOUNT
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --array=0-11
#SBATCH --output=logs/slurm/%x_%A_%a.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/slurm

FRACTIONS=(0.05 0.10 0.20)
i=${SLURM_ARRAY_TASK_ID}
if (( i < 9 )); then
  DATASETS=(plantdoc plant_pathology_2021 cassava)
  CONFIG=configs/experiments/fixes/field_finetune_binary.yaml
  DS=${DATASETS[$(( i / 3 ))]}
  FRAC=${FRACTIONS[$(( i % 3 ))]}
else
  CONFIG=configs/experiments/fixes/field_finetune_multiclass.yaml
  DS=plantdoc
  FRAC=${FRACTIONS[$(( i - 9 ))]}
fi

python scripts/train.py "$CONFIG" --set field_data.dataset="$DS" field_data.fraction="$FRAC" \
  num_workers="${SLURM_CPUS_PER_TASK:-8}"
