# From Lab to Field: Robust Plant Leaf Disease Classification

**CS 444 / ECE 494: Deep Learning for Computer Vision, final project**
Ariaan Ghatate · Arnav Samdyan · Bhavpreet Singh

Plant disease classifiers report near-perfect accuracy on lab photos. What happens on photos taken in the field? The best-known example: a CNN trained on PlantVillage scored 99.35% on its own curated test set, then 31.4% on images taken under different conditions ([Mohanty et al., 2016](https://arxiv.org/abs/1604.03169)).

This repo trains leaf disease classifiers on clean, lab-style datasets and measures how far they fall on field datasets. It then tests which fixes close the gap, **one fix at a time**:

1. stronger augmentation (colour jitter, random backgrounds, blur)
2. background removal (leaf segmentation)
3. pretrained vision transformers (ViT-B/16, DINOv2)
4. a small amount (5–20%) of field data

**Deliverables:** a benchmark of lab-to-field accuracy across five public datasets, plus the best model we can build for field photos. Cross-domain accuracy is the main result; in-domain accuracy is a sanity check.

---

## Datasets

| Dataset                                                                                                               | Setting                            | Size          | Labels                            | Role                           |
| --------------------------------------------------------------------------------------------------------------------- | ---------------------------------- | ------------- | --------------------------------- | ------------------------------ |
| [Leaves Healthy or Diseased](https://www.kaggle.com/datasets/prasanshasatpathy/leaves-healthy-or-diseased) (Kaggle)    | Lab-style                          | 4,502 images  | Binary: healthy vs. diseased      | Lab training, binary task      |
| [Plant Leaf Diseases](https://figshare.com/articles/dataset/Plant_leaf_diseases_Dataset_zip/30061279) (figshare, 2025) | Lab-style                          | 19,012 images | Multi-class, plant type + disease | Lab training, multi-class task |
| [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset)                                                            | Field, web-scraped                 | 2,576 prepared | 27 classes, 13 species            | Main field test set            |
| [Plant Pathology 2021, FGVC8](https://huggingface.co/datasets/timm/plant-pathology-2021)                               | Field, apple orchard               | 18,632 images | 6 classes, some multi-label       | Field test on one crop         |
| [Cassava Leaf Disease](https://www.kaggle.com/c/cassava-leaf-disease-classification)                                   | Field, farmer phone photos, Uganda | 21,397 images | 5 classes, imbalanced             | Field test on a new crop       |

There are two tasks, because the two lab sets have different label spaces:

- **Binary** (healthy vs. diseased): train on Leaves Healthy or Diseased; test on **all three** field datasets.
- **Multi-class** (15 pepper/potato/tomato classes): train on the figshare set; test on **PlantDoc** (12 of its classes map). Apple and cassava have no counterpart in the lab set.

Before training, both lab sets are checked for overlap with PlantVillage. The figshare set uses PlantVillage's exact folder names, so it is very likely derived from it. Details, label mappings and caveats: [docs/DATASETS.md](docs/DATASETS.md).

## Models and methods

- **Library comparisons:** pretrained ResNet-50, EfficientNet-B0, ViT-B/16 and DINOv2 ([MODEL_ZOO](src/lab2field/models/factory.py)).
- **Self-implemented combined model:** [EfficientNet-B0](src/lab2field/models/efficientnet_b0.py) with external ImageNet backbone weights, heavy augmentation and separate few-shot field fine-tuning. The selected recipe disables segmentation and random backgrounds. Commands and ablations: [combined-model protocol](docs/EXPERIMENTS.md#stage-23-combined-model-maximum-goal).
- **Methods:** transfer learning, augmentation, leaf segmentation (colour threshold; a Segment Anything option is implemented but not used in any reported run), few-shot fine-tuning on field data, Grad-CAM
- **Metrics:** top-1 accuracy and macro-F1, in-domain and cross-domain, with bootstrap 95% CIs

## Repository layout

```
├── configs/
│   ├── base.yaml                      shared defaults (224 px, optimiser, augmentation, eval)
│   ├── datasets.yaml                  the five datasets + PlantVillage: sources, sizes, split policy
│   ├── label_maps/{binary,multiclass}.yaml   raw labels -> task classes, per dataset
│   └── experiments/
│       ├── baseline/                  Stage 1: ResNet-50, EfficientNet-B0
│       ├── fixes/                     Stage 2: heavy_aug, segmentation, vit_b16, dinov2, field_finetune
│       └── combined/                  self-implemented combined lab + field stages
├── src/lab2field/
│   ├── config.py                      YAML + _base_ inheritance + --set overrides
│   ├── data/                          registry, split readers, label maps, transforms, dedup
│   ├── segmentation/                  colour-threshold and SAM leaf masks
│   ├── models/                        self-implemented EfficientNet-B0, library baselines, Grad-CAM hooks
│   ├── engine/                        our own training + evaluation loops
│   ├── metrics.py                     accuracy, macro-F1, per-class, bootstrap CIs
│   ├── explain/                       Grad-CAM, cam_in_leaf
│   └── reporting.py                   benchmark table and figures
├── dataset_loader.py                  download, process images, create train/val/test splits
├── scripts/                           training, evaluation, overlap checks, masks + Slurm jobs
├── demo/app.py                        upload a leaf photo -> diagnosis + Grad-CAM heatmap
├── data/                              downloads and processed images (git-ignored); splits/ is committed
├── results/                           run metadata, predictions, logs, and benchmark tables; checkpoints ignored
├── reports/                           report source, presentation, detailed tables and figures
├── submission_code/                   selected project code excerpts for instructor review
├── docs/                              DATASETS, EXPERIMENTS, DECISIONS, ROADMAP
└── tests/
```

## Setup

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # match the cluster's CUDA
pip install -e ".[dev]"            # add ,sam and/or ,demo for the optional extras
pytest
```

Run `kaggle auth login` for the Kaggle sources. For Cassava, also accept the competition rules on Kaggle first.

## Pipeline

```bash
# 0. Data
python dataset_loader.py --datasets all plantvillage     
python scripts/check_overlap.py  --a plant_leaf_diseases --b plantvillage
python scripts/check_overlap.py  --a leaves_binary       --b plantvillage

# 1. Baseline (smoke test first: 1 epoch, 64 images per split, results/smoke/)
python scripts/smoke_test.py
python scripts/train.py configs/experiments/baseline/resnet50_binary.yaml
python scripts/train.py configs/experiments/baseline/resnet50_multiclass.yaml

# 2. Fixes, one at a time
python scripts/train.py configs/experiments/fixes/heavy_aug_binary.yaml
python scripts/precompute_masks.py --method color_threshold --datasets all
python scripts/train.py configs/experiments/fixes/segmentation_binary.yaml
python scripts/train.py configs/experiments/fixes/dinov2_binary.yaml
python scripts/train.py configs/experiments/fixes/field_finetune_binary.yaml \
    --set field_data.dataset=cassava field_data.fraction=0.05

# 3. Analysis
python scripts/gradcam_analysis.py results/runs/baseline_resnet50_binary_seed42 --dataset plantdoc
python scripts/build_benchmark.py          # -> results/benchmark.md, reports/figures/

# Demo
python demo/app.py --checkpoint results/runs/<best_run>/best.pt
```

`scripts/run_campaign.sh` runs training, evaluation, Grad-CAM, and report tables for one task:

```bash
DATA=data TASK=binary SEEDS="42" bash scripts/run_campaign.sh
DATA=data TASK=multiclass SEEDS="42" bash scripts/run_campaign.sh
```

Prepare the reviewed splits and exclusions, segmentation masks, and augmentation backgrounds before starting a campaign. `scripts/slurm/` has the cluster jobs, including the 12-run Fix 4 sweep as a job array. The full protocol and run checklist are in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md).

The loader reuses existing images and splits. For cluster scratch storage, use
`python dataset_loader.py --data-dir /scratch/<your-project>/data`; pass the resulting split
directory to training with `--set splits_dir=/scratch/<your-project>/data/splits`.
See [data/README.md](data/README.md) for options and the split policy.

## Results and submission materials

- [Report source](reports/final_report.md): six main pages, followed by AI use, references and supplementary figures. AI-use and contribution statements are preserved for team confirmation.
- [Presentation](reports/presentation.pptx): updated slides with speaker notes paced for five minutes. The AI-use slide is unchanged; the narrated video still needs recording.
- Detailed results: [multiclass](reports/tables_multiclass.md) and [binary](reports/tables_binary.md). Historical combined campaigns and corrected-scheduler sweeps are separate comparisons.
- [Code selection](submission_code/): seven Python files containing project excerpts and the complete custom network. Excerpts omit dependency context and are for review; use the main source tree for execution. No datasets, weights or external library implementations are included. Zip this folder for code submission after review.

Each `results/runs/<run>/` contains resolved `config.yaml`, `data.json`, `history.csv`, logs, and saved predictions. `metrics_val.json` records validation selection; `metrics.json` records final test evaluation. Grad-CAM statistics and overlays live under `gradcam/<dataset>/`. Interrupted and superseded runs are excluded from accepted report results. Checkpoints (`best.pt`) and generated datasets remain git-ignored; share weights separately.

For the demo, install its optional dependencies and load a retained field checkpoint. The recorded demo uses the binary field model (own B0 + A + F, PlantDoc F1 0.897), shared with the team as `best.pt`:

```bash
pip install -e ".[demo]"
python demo/app.py --checkpoint results/runs/ablation_no_seg_binary_plantdoc_10pct_seed42/best.pt
```

The demo uses the checkpoint's evaluation transforms and shows class scores plus Grad-CAM. Multiclass predictions cover pepper/potato/tomato; binary checkpoints report healthy/diseased. `--share` creates a temporary public Gradio link. Optional `demo/examples/*.jpg` photos must be owned by the team or licensed for redistribution; they are ignored by default.

The demo slide shows app screenshots of two PlantDoc test bell pepper leaves for that model, listed in [demo/demo_picks.csv](demo/demo_picks.csv): one called healthy, and one that PlantDoc labels healthy but the model wrongly calls diseased. A standalone figure of one correct and one failed result can be rebuilt: copy those photos into `demo/examples/` (file name only), or keep them under `data/processed/plantdoc/images/`. With the checkpoint above in place, run:

```bash
python scripts/make_demo_figure.py
```

The script writes `reports/figures/demo_examples.png` using the demo app's own model and Grad-CAM code. It reads the run name from the checkpoint and checks each prediction against that run's saved PlantDoc predictions, where a mismatch usually means a different `best.pt`. Running it again replaces the figure. `--checkpoint` selects another binary or multiclass `best.pt`; other checkpoints may need different picks.

## Goals

- **Minimum:** a reproducible baseline with in-domain and cross-domain accuracy on at least one lab–field dataset pair, plus one fix tested against it.
- **Maximum:** all fixes tested across all five datasets, a combined model that beats the baseline on field images by a clear margin, and a simple demo where a user uploads a leaf photo and gets a diagnosis with a Grad-CAM heatmap.

Milestones and owners: [docs/ROADMAP.md](docs/ROADMAP.md). Open questions: [docs/DECISIONS.md](docs/DECISIONS.md).

## Team

| Member          | Role                                                                                       |
| --------------- | ------------------------------------------------------------------------------------------ |
| Ariaan Ghatate  | Training and evaluation pipeline, CNN baselines, cross-domain experiments                  |
| Bhavpreet Singh | Data: downloading, cleaning, mapping labels across datasets, augmentation and segmentation |
| Arnav Samdyan   | Transformer models, Grad-CAM analysis, demo                                                |

See [CONTRIBUTING.md](CONTRIBUTING.md) for the working rules (frozen splits, config-only runs, one change per fix).

## References

1. Mohanty, S. P., Hughes, D. P., and Salathé, M. [Using Deep Learning for Image-Based Plant Disease Detection](https://arxiv.org/abs/1604.03169). *Frontiers in Plant Science* 7:1419, 2016.
2. Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., and Batra, N. [PlantDoc: A Dataset for Visual Plant Disease Detection](https://arxiv.org/abs/1911.10317). CoDS-COMAD 2020.
3. Thapa, R., Snavely, N., Belongie, S., and Khan, A. [The Plant Pathology 2020 Challenge Dataset to Classify Foliar Disease of Apples](https://arxiv.org/abs/2004.11958). 2020. Dataset: Plant Pathology 2021, FGVC8, Kaggle.
4. Mwebaze, E., Gebru, T., Frome, A., Nsumba, S., and Tusubira, J. [iCassava 2019 Fine-Grained Visual Categorization Challenge](https://arxiv.org/abs/1908.02900). 2019. Dataset: Cassava Leaf Disease Classification, Kaggle, 2020.
5. Satpathy, P. [Leaves Healthy or Diseased](https://www.kaggle.com/datasets/prasanshasatpathy/leaves-healthy-or-diseased). Kaggle dataset.
6. Gokila, M. [Plant Leaf Diseases Dataset](https://figshare.com/articles/dataset/Plant_leaf_diseases_Dataset_zip/30061279). figshare, 2025.
