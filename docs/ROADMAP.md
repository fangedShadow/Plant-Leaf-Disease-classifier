# Roadmap and ownership

## Goals (from the proposal)

**Minimum goal:** a reproducible baseline with in-domain and cross-domain accuracy on at least one lab–field dataset pair, plus one fix tested against it.

**Maximum goal:** all fixes tested across all five datasets, a combined model that beats the baseline on field images by a clear margin, and a simple demo where a user uploads a leaf photo and gets a diagnosis with a Grad-CAM heatmap.

## Owners (proposal, Member Roles)

| Member          | Owns                                                                                       | Main code                                                                                                                         |
| --------------- | ------------------------------------------------------------------------------------------ | --------------------------------------------------------------------------------------------------------------------------------- |
| Ariaan Ghatate  | Training and evaluation pipeline, CNN baselines, cross-domain experiments                  | `src/lab2field/engine/`, `src/lab2field/metrics.py`, `src/lab2field/reporting.py`, `configs/experiments/baseline/`, Fix 4 |
| Bhavpreet Singh | Data: downloading, cleaning, mapping labels across datasets, augmentation and segmentation | `src/lab2field/data/`, `src/lab2field/segmentation/`, `configs/datasets.yaml`, `configs/label_maps/`, Fixes 1–2          |
| Arnav Samdyan   | Transformer models, Grad-CAM analysis, demo                                                | `src/lab2field/models/`, `src/lab2field/explain/`, `demo/`, Fix 3, Stage 3                                                  |

Everyone shares the final report. Weekly meeting to review results; group chat in between.

## Milestones

### M0: Repo and data

- [X] Everyone: environment installed (`pip install -e ".[dev]"`), `pytest` passes
- [X] Bhavpreet: download all five datasets + PlantVillage locally (2026-12-02); cluster copy pending
- [X] Bhavpreet: process all five datasets locally and pass label/path audits; intentional PlantDoc multiclass exclusions documented
- [ ] Bhavpreet: confirm the ☐ items in `docs/DATASETS.md` (leaves folder names, "Tomato leaf yellow virus" mapping)
- [X] Bhavpreet: PlantVillage overlap check + diagnostic leakage checks on tentative splits; results in `docs/DATASETS.md`
- [ ] Bhavpreet: review duplicate candidates and label ambiguity before publishing final splits
- [ ] Bhavpreet: review the splits in `data/splits/` (committed 2026-12-07, used for every reported run). They are frozen now that experiments have begun.

### M1: Baseline (→ minimum goal, part 1)

"Multi-class ✅" below means: run locally on 2026-12-07 on the provisional seed-42 splits
(`docs/EXPERIMENT_LOG.md`). If the splits change after M0 review, rerun with `scripts/run_campaign.sh`.

- [ ] Ariaan: smoke test (`scripts/smoke_test.py`) on each task. Multi-class ✅ (2026-12-03); binary waits for `leaves_binary` (Kaggle)
- [ ] Ariaan: ResNet-50 binary + multi-class; EfficientNet binary + multi-class. Multi-class ✅ (seed 42; seeds 0 and 1 running)
- [ ] Ariaan: first `results/benchmark.md` with the lab-to-field gap. Multi-class ✅; binary rows missing

### M2: Fixes (→ minimum goal, part 2)

- [ ] Bhavpreet: choose and fill `data/backgrounds/` (D8); Fix 1 runs. DTD used provisionally; multi-class ✅
- [ ] Bhavpreet: mask previews; Fix 2 runs (colour threshold, SAM if needed). Colour threshold, multi-class ✅
- [ ] Arnav: Fix 3 runs (ViT-B/16, DINOv2; settle D2). Multi-class ✅ (DINOv2 needs `grad_checkpointing` on 8 GB GPUs)
- [ ] Ariaan: Fix 4 sweep (12 runs). Multi-class 3 of 12 ✅; the 9 binary runs (3 field sets × 3 fractions) remain

### M3: Analysis + maximum goal

- [ ] Arnav: Grad-CAM on every run × field dataset; `cam_in_leaf` table. Multi-class statistics ✅; interpretation open
- [ ] Ariaan: per-class error breakdown, confusion figures. Multi-class tables ✅ (`reports/tables_multiclass.md`)
- [ ] Team: validate the self-implemented EfficientNet-B0 combined candidate (D10), run ablations, then final tests; code/configs and commands in `docs/EXPERIMENTS.md`
- [ ] Arnav: demo on the best field model

### M4: Report

- [ ] Everyone: final report and figures from `reports/figures/`.
  Draft: `reports/final_report.md` (sections marked [DRAFTED], [NUMBERS] or [TEAM])

## Handoff, 2026-12-07 (open items after the local multi-class campaign)

The multi-class task is run end to end. What is still open, by topic; whoever picks an item up says
so in the group chat. The binary task could not run on Ariaan's laptop (no Kaggle credentials
there), so it needs a machine with the Kaggle data.

**Data and binary task**

1. Kaggle data on the machine that will train: `kaggle auth login`, accept the Cassava competition
   rules on kaggle.com, then `python dataset_loader.py --datasets leaves_binary cassava plant_pathology_2021 --data-dir <DATA>`.
2. Leakage exclusions for the field sets (new in this branch; training skips the listed train/val images,
   the test set is unchanged):
   `python scripts/check_overlap.py --leakage <ds> --write-exclude --data-dir <DATA>` for
   `plantdoc`, `plant_pathology_2021`, `cassava`.
3. Masks and backgrounds: `python scripts/precompute_masks.py --datasets all --data-dir <DATA> --masks-dir <DATA>/processed/masks`,
   and the DTD images in `<DATA>/backgrounds` (`data/backgrounds/README.md`). Confirm D8 (DTD) or replace it.
4. Binary campaign: `DATA=<DATA> TASK=binary SEEDS="42 0 1" bash scripts/run_campaign.sh`
   (15 trainings per seed; DINOv2 is the slowest). Then add the binary rows to the report
   (`reports/tables_binary.md` is written at the end).
5. Open M0 items above: the ☐ items in `docs/DATASETS.md` (incl. the "Tomato leaf yellow virus" mapping),
   review the PlantDoc exclusion list (`<DATA>/splits/plantdoc_exclude.csv`: 10 of its 16 pairs
   have conflicting labels), and freeze the splits. Fill the PlantVillage overlap number in the report (`[[TODO: Bhavpreet]]`).

**Fix 3, Grad-CAM, demo**

1. Check the Fix 3 runs and settle D2. The DINOv2 config now turns on gradient checkpointing
   (same gradients, less memory; without it the run spilled out of an 8 GB GPU at 27 min/epoch).
2. Interpret the Grad-CAM statistics (`reports/tables_multiclass.md`, Grad-CAM table) and the figures
   `reports/figures/gradcam_compare_{plantdoc,lab}.png` for the report.
3. Demo on the best field model: `python demo/app.py --checkpoint results/runs/<best_run>/best.pt`.

**Report and combined model**

1. Results interpretation and §4 Discussion/Conclusions in `reports/final_report.md`.
2. D10: validate the implemented EfficientNet-B0 combination, then run ablations and final tests.
   Follow the three-stage commands in `docs/EXPERIMENTS.md`; field adaptation requires the combined lab checkpoint.
3. §5 Individual contributions.
4. Review PR `ariaan/stage1-2-experiments` (code: leakage exclusions, `min_steps`, `grad_checkpointing`,
   `report_tables.py`, `gradcam_compare.py`, `run_campaign.sh`).
