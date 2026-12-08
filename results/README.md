# Results

```
results/
├── runs/<run_name>/          one directory per training run (committed, except best.pt and Grad-CAM grid images)
│   ├── config.yaml           fully resolved config
│   ├── history.csv           per-epoch train/val curves
│   ├── best.pt               best checkpoint on validation macro-F1
│   ├── data.json             images used per split after label mapping
│   ├── metrics.json          in-domain + cross-domain metrics with 95% CIs
│   ├── predictions/          per-image predictions for every eval set
│   └── gradcam/<dataset>/    overlays, cam_stats.csv, summary.json
├── overlap/                  PlantVillage overlap + train/test leakage summaries
│   ├── review/               provisional split leakage summaries and local pair CSVs
│   └── previews/             generated contact sheets (git-ignored)
├── benchmark_long.csv        one row per run x eval set          (scripts/build_benchmark.py)
├── benchmark.csv / .md       headline lab-to-field table
```

Run names are `<experiment.name>[_<field dataset>_<pct>pct]_seed<seed>`, e.g.
`fix_field_finetune_binary_cassava_05pct_seed42`.

Commit `benchmark*.csv`, `benchmark.md`, `overlap/*_summary.json` and the run folders, so
`scripts/report_tables.py` and `scripts/build_benchmark.py` work from a fresh clone. Checkpoints
(`best.pt`, 94–343 MB) are too large for git: share them outside it (cluster project directory or a
GitHub Release asset).

The loader validates file paths, label coverage, and split integrity. Review perceptual duplicate candidates
separately before publishing fixed splits. Local preparation commands: [data/README.md](../data/README.md).
