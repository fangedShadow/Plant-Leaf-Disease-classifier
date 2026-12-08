# Splits used for the reported runs

Frozen seed-42 splits from `dataset_loader.py` (generated 2026-12-03), plus the PlantDoc leakage
exclusion list. Every multi-class run in `results/runs/` used exactly these files. Do not regenerate
or edit them (`CONTRIBUTING.md`).

| File | Rows | Content |
|---|---|---|
| `plant_leaf_diseases.csv` | 19,012 | figshare lab set: train 13,308 / val 2,852 / test 2,852 |
| `plantdoc.csv` | 2,576 | PlantDoc: train 1,989 / val 351 / test 236 (official test split) |
| `plantdoc_exclude.csv` | 16 | PlantDoc train/val images within pHash distance 6 of a test image; skipped for training and validation, never removed from test (`check_overlap.py --leakage plantdoc --write-exclude`) |

Columns of a split file: `image_id` (path inside the dataset, the stable key), `path` (processed
image), `label` (original class name), `split`, `fewshot_q` (nested Fix 4 subsets: an image is in the
k% subset if `fewshot_q < k/100`).

`path` assumes the default `--data-dir data`. With the data elsewhere, either point `splits_dir` at a
copy whose `path` column uses your prefix, e.g.

```bash
sed 's#data/processed/#/scratch/<project>/data/processed/#' data/splits/plantdoc.csv > /scratch/<project>/data/splits/plantdoc.csv
```

Regenerating with `dataset_loader.py --data-dir <DATA>` uses the same seed, but compare `image_id`,
`split` and `fewshot_q` against these files before trusting it.

The binary-task datasets (`leaves_binary`, `plant_pathology_2021`, `cassava`) are not here yet.
