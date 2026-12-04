#!/bin/bash
# One training + evaluation run on the campus GPU cluster.
#
#   sbatch scripts/slurm/train.sbatch configs/experiments/baseline/resnet50_binary.yaml
#   sbatch scripts/slurm/train.sbatch configs/experiments/fixes/field_finetune_binary.yaml \
#          field_data.dataset=cassava field_data.fraction=0.05
#
# TODO(team): fill in the partition/account for our cluster allocation and the module/conda
# lines for the environment. 224x224 inputs, so one GPU is enough (proposal, Resources).
#SBATCH --job-name=lab2field
#SBATCH --partition=TODO_GPU_PARTITION
#SBATCH --account=TODO_ACCOUNT
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/%x_%j.out

set -euo pipefail
CONFIG="$1"; shift || true

cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
mkdir -p logs/slurm
# module load anaconda3  # TODO(team)
# conda activate lab2field

nvidia-smi || true
python scripts/train.py "$CONFIG" --set num_workers="${SLURM_CPUS_PER_TASK:-8}" "$@"
