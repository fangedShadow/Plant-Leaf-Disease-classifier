# Data

Nothing in `raw/` or `processed/` is committed. `splits/*.csv` **is** committed: it holds the
fixed split every member trains and tests on.

```
data/
├── raw/<dataset>/            downloads, as published            (scripts/download_data.py)
├── processed/<dataset>/
│   ├── images/...            RGB copies, short side <= 320 px   (scripts/prepare_data.py)
│   └── index.csv             image_id, path, label, source_split
├── processed/masks/<method>/<dataset>/...  leaf masks (PNG)      (scripts/precompute_masks.py)
├── splits/<dataset>.csv      image_id, path, label, split, fewshot_q   (scripts/make_splits.py)
└── backgrounds/              images for random-background augmentation (see its README)
```

## The five datasets

| Dataset | Key | Setting | Size | Labels | Role |
|---|---|---|---|---|---|
| Leaves Healthy or Diseased (Kaggle) | `leaves_binary` | Lab-style | 4,502 images | Binary: healthy vs. diseased | Lab training, binary task |
| Plant Leaf Diseases (figshare, 2025) | `plant_leaf_diseases` | Lab-style | ~297 MB (19,012 images) | 15 classes, plant type + disease | Lab training, multi-class task |
| PlantDoc | `plantdoc` | Field, web-scraped | 2,598 images (paper) | 27 classes, 13 species | Main field test set |
| Plant Pathology 2021, FGVC8 | `plant_pathology_2021` | Field, apple orchard | 18,632 images | 6 classes, some multi-label | Field test on one crop |
| Cassava Leaf Disease | `cassava` | Field, farmer phone photos, Uganda | 21,397 images | 5 classes, imbalanced | Field test on a new crop |

PlantVillage (`plantvillage`) is downloaded only for the overlap check.

Per-dataset details, the label mappings and caveats are in [docs/DATASETS.md](../docs/DATASETS.md).

## Rules

- Splits are generated **once** (seed 42) and committed. `make_splits.py` refuses to overwrite
  them without `--force`. Don't use `--force` once anyone has trained on a split.
- Never put field val/test images anywhere training can see them (backgrounds, few-shot subsets,
  hyperparameter tuning).
- Few-shot subsets come from `fewshot_q`: `split == "train" & fewshot_q < 0.05` is the 5% subset.
  The subsets are nested (5% ⊂ 10% ⊂ 20%) and stratified by class.
