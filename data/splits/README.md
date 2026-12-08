# Splits used for the reported runs

Frozen seed-42 splits from `dataset_loader.py` (generated 2026-12-03), plus leakage
exclusion lists. The PlantDoc/figshare split CSVs and PlantDoc exclusions used by the completed
multi-class runs are unchanged. Do not regenerate or edit split assignments (`CONTRIBUTING.md`).

| File | Rows | Content |
|---|---|---|
| `plant_leaf_diseases.csv` | 19,012 | figshare lab set: train 13,308 / val 2,852 / test 2,852 |
| `plantdoc.csv` | 2,576 | PlantDoc: train 1,989 / val 351 / test 236 (official test split) |
| `plantdoc_exclude.csv` | 16 | historical PlantDoc train/val exclusions used by the completed multi-class runs; preserve this file rather than regenerate it with the new verifier |
| `leaves_binary.csv` | 4,502 | lab set: train 3,150 / val 676 / test 676 |
| `leaves_binary_exclude.csv` | 0 | no confirmed copies; the earlier 781 unverified exclusions were withdrawn |
| `plant_pathology_2021.csv` | 18,632 | field set: train 13,042 / val 2,795 / test 2,795 |
| `plant_pathology_2021_exclude.csv` | 24 | 23 train and 1 val copies; includes both test leakage and train/val overlap |
| `cassava.csv` | 21,397 | field set: train 14,977 / val 3,210 / test 3,210 |
| `cassava_exclude.csv` | 2 | confirmed train copies of test images |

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

## Reviewing duplicates before binary training

Do not delete downloaded images or reshuffle the splits. The training loader reads each
`<dataset>_exclude.csv`: a confirmed train/test or val/test copy is excluded on the train/val
side; a confirmed train/val copy is excluded on the train side. Test images always remain.

```bash
python scripts/check_overlap.py --leakage leaves_binary --write-exclude
```

The command now writes **all** cross-split pHash candidate pairs to
`results/overlap/leakage_<dataset>_pairs.csv`. Only identical decoded RGB pixels are confirmed
automatically; pHash equality alone is insufficient. Foreground SSIM ranks the previews in
`results/overlap/previews/<dataset>/` and is not an exclusion threshold.

For a visually inspected pair, change its `decision` to `duplicate` or `different` in the candidate
CSV, retain the image IDs and SHA256 columns, and rerun the command. Uninspected or ambiguous
pairs stay `unconfirmed` and are retained. `--reviewed-pairs <CSV>` also accepts a separate review
CSV containing a subset of the pairs. Stale image signatures are rejected. Decisions are reused
on rerun; confirmed decisions and image signatures travel with the shared exclusion CSV, even
when the ignored candidate files are absent on another machine. Previous exclusions are backed
up in the ignored preview directory before replacement.

The December 8 binary review confirmed all 24 Plant Pathology candidates (13 pixel-identical,
11 visually confirmed near-copies) and both Cassava candidates. Of 6,355 Leaves candidate
pairs, 61 inspected pairs were different leaves, none had identical RGB pixels, and 6,294 remain
unconfirmed. The empty Leaves exclusion list means **no confirmed exclusions**, not a guarantee
of duplicate-free data. See `docs/DATASETS.md` and the overlap summary JSONs.

The historical PlantDoc exclusion file remains frozen for the completed multi-class campaign;
the new verifier must not be used to silently change the data underlying those reported runs.
