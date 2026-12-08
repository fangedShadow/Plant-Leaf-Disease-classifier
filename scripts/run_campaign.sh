#!/usr/bin/env bash
# Every Stage 1-3 run for one task, in dependency order, then the report tables.
#
#   DATA=/scratch/<project>/data TASK=multiclass bash scripts/run_campaign.sh
#   DATA=C:/l2f/data TASK=binary SEEDS="42 0 1" bash scripts/run_campaign.sh
#
# DATA   data directory used by dataset_loader.py (splits, processed images, masks, backgrounds)
# TASK   multiclass | binary
# SEEDS  training seeds (default 42). Grad-CAM and figures use seed 42.
# FIELD  binary only: field datasets for Fix 4 (default: plantdoc plant_pathology_2021 cassava)
#
# Before: dataset_loader.py for the task's datasets, check_overlap.py --leakage <field> --write-exclude,
# precompute_masks.py, and backgrounds in $DATA/backgrounds (data/backgrounds/README.md).
# This is the script behind docs/EXPERIMENT_LOG.md (the local multi-class campaign, 2026-12-07).
set -u
DATA=${DATA:-data}
TASK=${TASK:-multiclass}
SEEDS=${SEEDS:-42}
PY=${PY:-python}
COMMON="splits_dir=$DATA/splits segmentation.masks_dir=$DATA/processed/masks augment.heavy.random_background.backgrounds_dir=$DATA/backgrounds"
if [ "$TASK" = multiclass ]; then FIELD=plantdoc; else FIELD=${FIELD:-"plantdoc plant_pathology_2021 cassava"}; fi
mkdir -p logs

run() {  # run <config> [overrides...]; never stops the campaign, prints one line per run
  local cfg=$1; shift
  local tag; tag=$(basename "$cfg" .yaml)$(printf '_%s' "$@" | tr -c 'a-zA-Z0-9_.\n' '_' | cut -c1-80)
  echo "$(date +%T) START $cfg $*"
  $PY scripts/train.py "configs/experiments/$cfg" --set $COMMON "$@" > "logs/$tag.log" 2>&1
  local rc=$?
  echo "$(date +%T) END   $cfg exit=$rc $(grep -h 'in_domain\|cross_domain' "logs/$tag.log" | tr -s ' ' | cut -c20- | tr '\n' ' ')"
}

for S in $SEEDS; do
  run baseline/resnet50_$TASK.yaml seed=$S
  for ds in $FIELD; do
    for f in 0.05 0.10 0.20; do
      run fixes/field_finetune_$TASK.yaml seed=$S field_data.dataset=$ds field_data.fraction=$f \
          field_data.init_checkpoint=results/runs/baseline_resnet50_${TASK}_seed$S/best.pt
    done
  done
  run baseline/efficientnet_b0_$TASK.yaml seed=$S
  run fixes/heavy_aug_$TASK.yaml seed=$S
  run fixes/segmentation_$TASK.yaml seed=$S
  run fixes/vit_b16_$TASK.yaml seed=$S
  run fixes/dinov2_$TASK.yaml seed=$S
done

# Stage 3 on the seed-42 runs: Grad-CAM statistics on every field set and the lab test set.
LAB=$([ "$TASK" = multiclass ] && echo plant_leaf_diseases || echo leaves_binary)
for r in results/runs/*_${TASK}*_seed42; do
  for ds in $FIELD $LAB; do
    $PY scripts/gradcam_analysis.py "$r" --dataset "$ds" --per-class 8 2>&1 | grep "cam_in_leaf\|Error"
  done
done
$PY scripts/build_benchmark.py | tail -20
$PY scripts/report_tables.py --task "$TASK" --out "reports/tables_$TASK.md"
