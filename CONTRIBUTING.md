# Working in this repo

## Ground rules

1. **Splits are frozen for experiments.** Generate them with the same loader, source data, and seed 42. Once experiments begin, nobody regenerates or edits them. The split CSVs used for the reported runs are committed in `data/splits/` (seed 42, paths for `--data-dir data`); downloaded and processed images stay git-ignored.
2. **Every reported number comes from a config.** Put a new run in `configs/experiments/` (or use `--set` on an existing one). Never edit hyperparameters inside Python for a run you will report.
3. **One change per fix.** A fix config differs from its baseline in one block. If it needs more (e.g. transformers need a lower LR), say why in a comment.
4. **Field test data is for testing only.** Do not use it for tuning, backgrounds, or picking checkpoints.

## Branches and PRs

- `main` must always run. Work on `<name>/<topic>` branches, e.g. `bhavpreet/label-maps`, and open a PR.
- Each PR gets one teammate review. Run `pytest` and `ruff check .` before asking.
- Do not commit generated datasets or checkpoints. Run configs, metrics, predictions, and logs may be committed with the reported results.

## Naming

- Experiment configs: `<stage>/<what>_<task>.yaml`, e.g. `fixes/heavy_aug_binary.yaml`
- `experiment.name` matches the file: `fix_heavy_aug_binary`
- Run directory (automatic): `<experiment.name>[_<field ds>_<pct>pct]_seed<seed>`

## Adding things

| To add | Edit |
|---|---|
| A dataset | `configs/datasets.yaml` (+ an indexer in `dataset_loader.py` if the layout is new), both label maps, `docs/DATASETS.md` |
| A model | `MODEL_ZOO` and `gradcam_target_layers` in `src/lab2field/models/factory.py` |
| An augmentation | `src/lab2field/data/transforms.py` + a key under `augment` in `configs/base.yaml` |
| A metric | `src/lab2field/metrics.py` + a column in `src/lab2field/reporting.py` |

## Sharing results

- Checkpoints and run folders: the shared project directory on the cluster (TODO(team): path).
- Commit `results/benchmark*.csv`, `results/benchmark.md`, `results/overlap/*_summary.json` and `reports/figures/`.
- Bring `results/benchmark.md` to the weekly meeting.
