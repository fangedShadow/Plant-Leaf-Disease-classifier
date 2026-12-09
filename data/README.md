# Data

Run the dataset loader from the repo after installing the existing requirements:

```bash
pip install -r requirements.txt
kaggle auth login
python dataset_loader.py
```

Accept the [Cassava competition rules](https://www.kaggle.com/competitions/cassava-leaf-disease-classification/rules)
once with the same Kaggle account. On a cluster without a browser, configure
`KAGGLE_API_TOKEN` or `~/.kaggle/access_token` instead.

The single `dataset_loader.py` contains the downloading, indexing, RGB conversion,
resizing, label checks, and split creation. Like the MP loaders, it reuses cached data.
The images stay on disk and the existing `LeafDataset` reads them using the split CSVs.

```
data/
├── raw/<dataset>/             original downloads
├── processed/<dataset>/
│   ├── images/                RGB images, short side at most 320 px
│   ├── index.csv              image IDs, paths, raw labels, source splits
│   └── processing_errors.csv  any unreadable images excluded during processing
├── splits/<dataset>.csv       fixed train/val/test assignments + few-shot quantiles
└── backgrounds/               random-background augmentation sources
```

By default, the loader prepares all five benchmark datasets: Leaves Healthy or Diseased,
Plant Leaf Diseases, PlantDoc, Plant Pathology 2021, and Cassava. PlantVillage is an
optional overlap reference and receives no training split.

```bash
# Include the overlap reference:
python dataset_loader.py --datasets all plantvillage

# Prepare just one dataset:
python dataset_loader.py --datasets plantdoc

# Cluster scratch storage:
python dataset_loader.py --data-dir /scratch/<your-project>/data --workers 8
python scripts/train.py configs/experiments/baseline/resnet50_binary.yaml \
    --set splits_dir=/scratch/<your-project>/data/splits

# Windows: keep paths under 260 characters (PlantDoc has deep, long file names):
python dataset_loader.py --data-dir C:/l2f/data
python scripts/smoke_test.py --data-dir C:/l2f/data

# Process existing raw downloads without network access:
python dataset_loader.py --skip-download
```

Splits use seed 42 and stratified 70/15/15 train/validation/test proportions. PlantDoc
keeps its official test images; 15% of the official training pool becomes validation.
Field fine-tuning uses nested 5/10/20% subsets of training/validation through `fewshot_q`.
The test split is always evaluated in full.

Existing split CSVs are preserved, including when a different seed is supplied.
`--force-splits` explicitly regenerates them; use it only before experiments begin.
`--reprocess --skip-download` rebuilds processed images from existing raw downloads.
`--short-side 0` keeps original resolution; changing image size requires reprocessing.
`--splits-dir` can save provisional splits elsewhere during duplicate review.

Downloads and processed images are git-ignored; the split CSVs and exclusion list in `data/splits/`
are committed (see `data/splits/README.md`). Keep seed 42 consistent across teammates. Never use field
validation/test images for training or augmentation backgrounds. Tune on validation only; keep test
images for final reporting. Duplicate
review is separate from downloading; `scripts/check_overlap.py` remains available.
Dataset details and pending review items: [docs/DATASETS.md](../docs/DATASETS.md).
