# Results

```
results/
├── runs/<run_name>/          one directory per training run (git-ignored; lives on the cluster)
│   ├── config.yaml           fully resolved config
│   ├── history.csv           per-epoch train/val curves
│   ├── best.pt               best checkpoint on validation macro-F1
│   ├── data.json             images used per split after label mapping
│   ├── metrics.json          in-domain + cross-domain metrics with 95% CIs
│   ├── predictions/          per-image predictions for every eval set
│   └── gradcam/<dataset>/    overlays, cam_stats.csv, summary.json
├── overlap/                  PlantVillage overlap + train/test leakage summaries
├── benchmark_long.csv        one row per run x eval set          (scripts/build_benchmark.py)
├── benchmark.csv / .md       headline lab-to-field table
```

Run names are `<experiment.name>[_<field dataset>_<pct>pct]_seed<seed>`, e.g.
`fix_field_finetune_binary_cassava_05pct_seed42`.

Commit `benchmark*.csv`, `benchmark.md` and `overlap/*_summary.json`. Share checkpoints through
the cluster's shared project directory, not git.
