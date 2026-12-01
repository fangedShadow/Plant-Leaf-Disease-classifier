# Roadmap and ownership

## Goals (from the proposal)

**Minimum goal:** a reproducible baseline with in-domain and cross-domain accuracy on at least one lab–field dataset pair, plus one fix tested against it.

**Maximum goal:** all fixes tested across all five datasets, a combined model that beats the baseline on field images by a clear margin, and a simple demo where a user uploads a leaf photo and gets a diagnosis with a Grad-CAM heatmap.

## Owners (proposal, Member Roles)

| Member | Owns | Main code |
|---|---|---|
| Ariaan Ghatate | Training and evaluation pipeline, CNN baselines, cross-domain experiments | `src/lab2field/engine/`, `src/lab2field/metrics.py`, `src/lab2field/reporting.py`, `configs/experiments/baseline/`, Fix 4 |
| Bhavpreet Singh | Data: downloading, cleaning, mapping labels across datasets, augmentation and segmentation | `src/lab2field/data/`, `src/lab2field/segmentation/`, `configs/datasets.yaml`, `configs/label_maps/`, Fixes 1–2 |
| Arnav Samdyan | Transformer models, Grad-CAM analysis, demo | `src/lab2field/models/`, `src/lab2field/explain/`, `demo/`, Fix 3, Stage 3 |

Everyone shares the final report. Weekly meeting to review results; group chat in between.

## Milestones

### M0: Repo and data
- [ ] Everyone: environment installed (`pip install -e ".[dev]"`), `pytest` passes
- [ ] Bhavpreet: download all five datasets + PlantVillage on the cluster
- [ ] Bhavpreet: `prepare_data.py`; resolve every "raw labels not covered" warning
- [ ] Bhavpreet: confirm the ☐ items in `docs/DATASETS.md` (leaves folder names, "Tomato leaf yellow virus" mapping)
- [ ] Bhavpreet: PlantVillage overlap check + leakage checks, results in `docs/DATASETS.md`
- [ ] Bhavpreet: `make_splits.py`, **commit `data/splits/*.csv`**. After this point the splits are frozen.

### M1: Baseline (→ minimum goal, part 1)
- [ ] Ariaan: smoke test (`--set train.epochs=1`) on each task
- [ ] Ariaan: ResNet-50 binary + multi-class; EfficientNet binary + multi-class
- [ ] Ariaan: first `results/benchmark.md` with the lab-to-field gap

### M2: Fixes (→ minimum goal, part 2)
- [ ] Bhavpreet: choose and fill `data/backgrounds/` (D8); Fix 1 runs
- [ ] Bhavpreet: mask previews; Fix 2 runs (colour threshold, SAM if needed)
- [ ] Arnav: Fix 3 runs (ViT-B/16, DINOv2; settle D2)
- [ ] Ariaan: Fix 4 sweep (12 runs)

### M3: Analysis + maximum goal
- [ ] Arnav: Grad-CAM on every run × field dataset; `cam_in_leaf` table
- [ ] Ariaan: per-class error breakdown, confusion figures
- [ ] Team: choose the combined-model recipe (D10); train and evaluate
- [ ] Arnav: demo on the best field model

### M4: Report
- [ ] Everyone: final report, figures from `reports/figures/`, AI-use statement from `AI_USAGE.md`
