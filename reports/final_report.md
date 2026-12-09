<!--
DRAFT. Status of each section:
  [DRAFTED]  written with AI help from the proposal, the code and the configs; team must review and edit.
  [NUMBERS]  tables/figures filled from results/ by script or by hand; numbers are factual, no interpretation.
  [TEAM]     must be written by the team. The proposal's AI Use Plan says: "We will not use AI to
             choose experiments, interpret results, or write the analysis in the final report."
             These sections only list the facts and questions to address.
Target length: 6 pages in the CVPR two-column template, references excluded (Fall 2023 CS 444 project page;
check the current one). Trimmed 2026-12-08: in CVPR layout this draft fills about 3.7 pages, which leaves
about 2 pages for the [TEAM] text. Paste into the CVPR Overleaf template, or convert with pandoc.
-->

# From Lab to Field: How Far Do Plant Leaf Disease Classifiers Fall on Field Photos, and Which Fixes Help?

Ariaan Ghatate · Arnav Samdyan · Bhavpreet Singh — CS 444 / ECE 494, Fall 2026

## 1. Introduction [DRAFTED]

Plant disease classifiers routinely report near-perfect accuracy, but almost always on a held-out split of
the same curated dataset they were trained on. The best-known case is PlantVillage: a CNN trained on it
scored 99.35% on its own test set and 31.4% on images taken under different conditions [1]. A farmer's
photo is not a lab photo. It has a cluttered background, uneven light, several leaves, and the camera is
held at an angle. An in-domain score says little about whether a model works in that setting.

We make this lab-to-field gap the main quantity we measure: classifiers trained on lab-style images (one
leaf, plain background) are tested, with no field training data, on field photos of the same diseases. We
then test four fixes **one at a time**, so each one's effect is measured on its own: (1) heavy augmentation
(colour jitter, random backgrounds, blur), (2) leaf segmentation to remove
the background, (3) a pretrained vision transformer (ViT-B/16, DINOv2) instead of a CNN, and (4) fine-tuning
on a small share (5–20%) of labelled field images. Finally we use Grad-CAM [7] to check whether each model
attends to the leaf or to the background.

**Related work.** PlantVillage [1] has 54k lab images in 38 classes. PlantDoc [2] collected 2,598 web
images in 27 classes to
provide a field test set; its authors reported that fine-tuning on PlantDoc raised InceptionResNetV2 accuracy
from 39.87% to 70.53%. Plant Pathology [3] and Cassava [4] are field datasets from apple orchards and
farmers' phones. More generally, deep networks are known to exploit shortcuts such as background
statistics that do not transfer across domains [8]; random-background pasting is a form of domain
randomisation [9], and self-supervised features such as DINOv2 [10] are often reported to transfer better
than supervised ImageNet features. What is missing is a controlled comparison of these remedies on the same
lab→field pairs, which is what this project provides.

Every run follows one protocol (Section 2.5), and each fix differs from the ResNet-50 baseline in exactly one
configuration block. The main metric is macro-F1 on the field test split, with bootstrap 95% confidence
intervals; in-domain accuracy is a sanity check.

## 2. Approach [DRAFTED]

### 2.1 Tasks and datasets

The two lab sets have different label spaces, so there are two tasks (Table 1).

* **Multi-class (15 classes):** train on the figshare *Plant Leaf Diseases* set [6] (pepper, potato, tomato;
  PlantVillage folder names); test on PlantDoc, whose class names follow PlantVillage. 12 of the 15 lab
  classes have a PlantDoc counterpart; PlantDoc's other 15 classes (other crops) are excluded.
* **Binary (healthy vs. diseased):** train on *Leaves Healthy or Diseased* [5]; test on PlantDoc, Plant
  Pathology 2021 and Cassava, whose classes all map to healthy/diseased.

Table 1 — datasets after preparation (short side resized to 320 px).

| Dataset | Setting | Role | Images | Train / val / test | Classes used |
|---|---|---|---|---|---|
| Plant Leaf Diseases (figshare) [6] | lab | multi-class training | 19,012 | 13,308 / 2,852 / 2,852 | 15 |
| PlantDoc [2] | field, web | field test (both tasks); Fix 4 | 2,576 | 1,989 / 351 / 236 (official test) | 12 mapped (multi-class), 27 (binary) |
| Leaves Healthy or Diseased [5] | lab | binary training | 4,502 | 3,150 / 676 / 676 | 2 |
| Plant Pathology 2021 [3] | field, apple | binary field test | 18,632 | 13,042 / 2,795 / 2,795 | 2 |
| Cassava [4] | field, phone | binary field test | 21,397 | 14,977 / 3,210 / 3,210 | 2 |

In the multi-class task only 102 of PlantDoc's 236 official test images belong to a mapped class, so all
PlantDoc numbers carry wide confidence intervals.

### 2.2 Data checks

* **Overlap with PlantVillage.** The figshare set uses PlantVillage's exact folder names; a perceptual-hash
  check (64-bit pHash, Hamming distance ≤ 6) found a PlantVillage image with an identical hash for all
  19,012 of its images, i.e. it is a subset of PlantVillage, so our in-domain numbers are directly
  comparable to [1]. Within the figshare set, 101 of 2,852 test images (3.5%) have a near-duplicate in
  train/val (PlantVillage photographs the same leaf several times); this affects only in-domain numbers.
* **Lab ↔ field leakage.** Only 1 of 2,576 PlantDoc images (a *train* image) has a near-duplicate in the
  figshare set, so the cross-domain test is clean.
* **PlantDoc train/test leakage.** 15 of the 236 official test images have a near-duplicate in PlantDoc
  train/val. We keep the official test split (for comparability with [2]) and drop the 16 matching
  train/val images when PlantDoc is used for training (Fix 4). In 10 of the 16 pairs the copies carry
  *different* labels (e.g. potato early blight in test, tomato early blight in train), so PlantDoc's test
  labels are themselves noisy.

### 2.3 Models and training

All models come from timm with pretrained weights: ResNet-50 (`resnet50.a1_in1k`) and EfficientNet-B0
(`efficientnet_b0.ra_in1k`) as CNN baselines; ViT-B/16 (`vit_base_patch16_224.augreg2_in21k_ft_in1k`) and
DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`, self-supervised on LVD-142M rather than ImageNet) for
Fix 3. We wrote our own training loop: AdamW (weight decay 0.05, head
learning rate ×10), linear warm-up then cosine decay, mixed precision, gradient clipping at 1.0, up to 30
epochs with early stopping (patience 7) on **validation macro-F1 of the training domain**. Inputs are
224×224; training uses random resized crops and horizontal flips ("standard" policy). DINOv2 uses
gradient checkpointing to fit in 8 GB of GPU memory.

### 2.4 The four fixes

Each fix changes one configuration block relative to the ResNet-50 baseline of the same task.

1. **Heavy augmentation** (`augment.policy: heavy`): random resized crop (scale 0.3–1), rotation ±30°,
   colour jitter (brightness/contrast/saturation 0.4, hue 0.1), Gaussian blur, and with p = 0.5 the leaf is
   cut out with a colour-threshold mask and pasted onto a random crop of a background image. Backgrounds
   come from the Describable Textures Dataset [11] (5,640 images, all 47 categories); no field image is used.
2. **Leaf segmentation** (`segmentation.enabled: true`): a colour-threshold mask (Otsu threshold on HSV
   saturation, OR excess-green index, then morphological opening/closing, hole filling and the largest
   connected component; falls back to the full image if the mask covers < 2%) is applied to *train and
   test* images, and pixels outside the leaf are replaced by the ImageNet mean colour. Measured on the test
   splits, the mask covers on average 42% of a lab image but 62% of a PlantDoc image (median 66%), and 39%
   of PlantDoc test images keep more than 80% of the frame, because green foliage behind the target leaf
   passes the colour threshold.
3. **Transformer backbone** (`model.name`): ViT-B/16 (lr 5e-5) or DINOv2 ViT-B/14 (lr 2e-5); the lower
   learning rate, standard for fine-tuning transformers, is the only other change.
4. **Field fine-tuning** (`field_data`): start from the baseline checkpoint of the same seed and fine-tune
   (lr 1e-4, batch 16) on a nested, stratified 5%, 10% or 20% subset of PlantDoc *train* (48, 90 and 173
   mapped images), for at least 300 optimizer steps and without early stopping (100, 60 and 30 epochs); the
   checkpoint is selected on the same-fraction PlantDoc *val* subset (13, 20 and 34 images).

### 2.5 Evaluation protocol

* Every model is evaluated on the fixed **test** split of its training domain (in-domain) and of every
  field dataset that shares its label space (cross-domain). The field test split is never used for tuning.
* Metrics: top-1 accuracy and macro-F1 over the classes present in each test set. 95% confidence intervals
  come from 1,000 bootstrap resamples of the test images. Differences to the ResNet-50 baseline use a
  paired bootstrap (2,000 resamples of the same test images for both models). Repeats with seeds 0 and 1
  change only initialisation and data order (same splits, same few-shot subsets).
* Grad-CAM [7] on the last convolutional stage (CNNs) or the last block's tokens (ViTs), on a fixed seeded
  sample of test images per class. As there are no lesion masks, we report `cam_in_leaf`: the share of
  heatmap energy inside the colour-threshold leaf mask, next to the leaf's share of the image (`leaf_area`).
  A model that ignores the leaf has `cam_in_leaf ≈ leaf_area`.

## 3. Results

### 3.1 Experimental setup [NUMBERS]

The original multi-class benchmark contains nine
configurations (two baselines, heavy augmentation, segmentation, ViT-B/16, DINOv2, field fine-tuning at
5/10/20%), each trained with seed 42 and repeated with seeds 0 and 1 (27 runs). Hardware: one laptop GPU
(NVIDIA RTX 5060 Laptop, 8 GB), PyTorch 2.11, CUDA 12.8. Median time per epoch: EfficientNet-B0 29 s,
ResNet-50 50 s, ViT-B/16 119 s, DINOv2 204 s; a field fine-tuning run takes 1–2 minutes. Training is
deterministic for a fixed seed: rerunning the 10% fine-tuning run reproduced every test number to four
decimals. Multi-class tables use `reports/tables_multiclass.md`; binary tables use
`reports/tables_binary.md` (`scripts/report_tables.py`).

Six additional self-implemented EfficientNet-B0 configurations were completed with seed 42 on an
RTX 3050 Ti Laptop GPU (4 GB), PyTorch 2.11 and CUDA 12.8. Their test results, ablations and
validation/checkpoint summaries are listed separately in Section 3.6; these runs have no multi-seed
standard deviation.

### 3.2 The lab-to-field gap (Stage 1) [NUMBERS]

Table 2 — baselines, seed 42, test splits, 95% bootstrap CIs.

| Model | Lab acc | Lab macro-F1 | PlantDoc acc | PlantDoc macro-F1 |
|---|---|---|---|---|
| ResNet-50 | 0.995 [0.993, 0.998] | 0.985 [0.958, 0.997] | 0.255 [0.176, 0.333] | 0.204 [0.124, 0.268] |
| EfficientNet-B0 | 0.994 [0.991, 0.997] | 0.977 [0.945, 0.995] | 0.265 [0.176, 0.353] | 0.216 [0.139, 0.279] |

Across seeds (mean ± std, 3 seeds), PlantDoc macro-F1: ResNet-50 0.227 ± 0.021, EfficientNet-B0
0.228 ± 0.047 (lab macro-F1: 0.987 ± 0.004 and 0.987 ± 0.009).

[[TEAM: describe the size of the gap in your own words; compare with Mohanty et al. 31.4% and PlantDoc's 39.87%.]]

### 3.3 Fixes, one at a time (Stage 2) [NUMBERS]

Table 3 — each fix on PlantDoc test (n = 102), seed 42. Δ: paired bootstrap difference to the ResNet-50
baseline. † saw labelled PlantDoc *train* images.

| Model | Lab acc | PlantDoc acc | PlantDoc macro-F1 | Δ macro-F1 [95% CI] | Macro-F1, 3 seeds |
|---|---|---|---|---|---|
| ResNet-50 (baseline) | 0.995 | 0.255 | 0.204 | — | 0.227 ± 0.021 |
| + heavy augmentation | 0.996 | 0.353 | 0.298 | +0.093 [+0.014, +0.169] | 0.356 ± 0.056 |
| + leaf segmentation | 0.992 | 0.382 | 0.327 | +0.123 [+0.043, +0.201] | 0.305 ± 0.026 |
| ViT-B/16 | 0.994 | 0.363 | 0.299 | +0.094 [+0.003, +0.177] | 0.324 ± 0.024 |
| DINOv2 ViT-B/14 | 0.999 | 0.373 | 0.287 | +0.083 [+0.000, +0.162] | 0.307 ± 0.017 |
| + 5% PlantDoc † | 0.737 | 0.343 | 0.319 | +0.114 [+0.021, +0.199] | 0.338 ± 0.017 |
| + 10% PlantDoc † | 0.734 | 0.441 | 0.428 | +0.224 [+0.122, +0.313] | 0.405 ± 0.062 |
| + 20% PlantDoc † | 0.764 | 0.422 | 0.401 | +0.197 [+0.090, +0.286] | 0.402 ± 0.013 |

After field fine-tuning the lab test accuracy is 0.73–0.76 (macro-F1 0.58–0.63): the fine-tuned model is
trained on PlantDoc images only and is not re-trained on lab data.

![Lab-to-field gap](figures/gap_multiclass.png)
*Figure 1 — macro-F1 on the lab test split and on PlantDoc test. Bars: mean over seeds 42, 0 and 1; whiskers: ±1 SD over seeds; dots: single seeds. Test-set bootstrap 95% CIs (seed 42) are in Tables 2–3.*

![Few-shot curve](figures/fewshot_multiclass.png)
*Figure 2 — PlantDoc test macro-F1 against the share of PlantDoc train images used for fine-tuning (0% = the ResNet-50 baseline each fine-tuning run starts from). Mean ± 1 SD over 3 seeds; dots: single seeds.*

[[TEAM: which fixes help, by how much, and is the difference larger than the CI and the seed spread?]]

### 3.4 Where do the models look? (Stage 3) [NUMBERS]

Table 4 — Grad-CAM energy inside the colour-threshold leaf mask (`cam_in_leaf`), on 8 seeded test images
per class (lab: 119, PlantDoc: 92; the same images for every model). A heatmap spread uniformly over the
image would score `leaf_area`: 0.529 (lab) and 0.762 (PlantDoc).

| Model | Lab `cam_in_leaf` | PlantDoc `cam_in_leaf` | PlantDoc, correct / wrong predictions |
|---|---|---|---|
| ResNet-50 (baseline) | 0.782 | 0.811 | 0.890 / 0.785 |
| EfficientNet-B0 | 0.636 | 0.805 | 0.853 / 0.788 |
| + heavy augmentation | 0.822 | 0.857 | 0.927 / 0.824 |
| + leaf segmentation | 0.861 | 0.899 | 0.933 / 0.881 |
| ViT-B/16 | 0.667 | 0.821 | 0.889 / 0.786 |
| DINOv2 ViT-B/14 | 0.583 | 0.788 | 0.818 / 0.772 |
| + 5% PlantDoc | 0.785 | 0.867 | 0.946 / 0.829 |
| + 10% PlantDoc | 0.765 | 0.855 | 0.893 / 0.827 |
| + 20% PlantDoc | 0.759 | 0.852 | 0.916 / 0.809 |
| Self-implemented EfficientNet-B0 baseline | — | 0.800 | 0.851 / 0.784 |
| Self-implemented EfficientNet-B0 + A + F (selected) | — | 0.823 | 0.855 / 0.800 |

The two self-implemented rows use the same 92 PlantDoc test images (`leaf_area = 0.762`).
Lab Grad-CAM was not measured for these rows (—). A and F are defined in Section 3.6.

![Grad-CAM comparison](figures/gradcam_compare_plantdoc.png)
*Figure 3 — Grad-CAM on one PlantDoc test image per class (seeded), for six models; ✓/✗ = correct/wrong.*

[[TEAM: interpret; note the mask limitation from §2.4 (green foliage behind the leaf counts as leaf).]]

### 3.5 Per-class errors [NUMBERS]

Table 5 — per-class F1 on PlantDoc test, seed 42 (support = test images of the class).

| Class | n | R50 | EffB0 | +Aug | +Seg | ViT | DINOv2 | +5% | +10% | +20% | SelfB0 | Selected |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Pepper bacterial spot | 9 | 0.29 | 0.15 | 0.74 | 0.35 | 0.57 | 0.56 | 0.56 | 0.62 | 0.59 | 0.15 | 0.50 |
| Pepper healthy | 8 | 0.40 | 0.42 | 0.78 | 0.84 | 0.44 | 0.59 | 0.67 | 0.78 | 0.80 | 0.56 | 0.62 |
| Potato early blight | 8 | 0.15 | 0.31 | 0.33 | 0.40 | 0.33 | 0.00 | 0.20 | 0.29 | 0.40 | 0.33 | 0.44 |
| Potato late blight | 8 | 0.31 | 0.00 | 0.15 | 0.18 | 0.00 | 0.31 | 0.25 | 0.24 | 0.24 | 0.20 | 0.12 |
| Tomato bacterial spot | 9 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.18 | 0.12 | 0.25 | 0.22 | 0.00 | 0.11 |
| Tomato early blight | 9 | 0.43 | 0.34 | 0.33 | 0.40 | 0.44 | 0.48 | 0.43 | 0.40 | 0.38 | 0.28 | 0.62 |
| Tomato late blight | 10 | 0.12 | 0.21 | 0.26 | 0.38 | 0.40 | 0.38 | 0.27 | 0.33 | 0.29 | 0.24 | 0.20 |
| Tomato leaf mold | 6 | 0.00 | 0.25 | 0.00 | 0.17 | 0.25 | 0.00 | 0.13 | 0.50 | 0.50 | 0.00 | 0.40 |
| Tomato Septoria leaf spot | 11 | 0.39 | 0.41 | 0.61 | 0.48 | 0.50 | 0.40 | 0.46 | 0.53 | 0.52 | 0.00 | 0.58 |
| Tomato yellow leaf curl virus | 6 | 0.36 | 0.50 | 0.22 | 0.73 | 0.46 | 0.55 | 0.43 | 0.57 | 0.50 | 0.40 | 0.50 |
| Tomato mosaic virus | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.18 | 0.00 | 0.31 | 0.43 | 0.17 | 0.00 | 0.38 |
| Tomato healthy | 8 | 0.00 | 0.00 | 0.15 | 0.00 | 0.00 | 0.00 | 0.00 | 0.20 | 0.22 | 0.00 | 0.40 |

SelfB0 = self-implemented EfficientNet-B0 baseline; Selected = the same backbone with A + F (Section 3.6).

The ResNet-50 baseline assigns 76 of the 102 PlantDoc test images to three classes (tomato early blight
28, Septoria leaf spot 25, late blight 23; these classes have 30 test images together) and never predicts
tomato mosaic virus or tomato healthy. After fine-tuning on 10% PlantDoc the same three classes receive
39 predictions. Full counts: `reports/tables_multiclass.md`; confusion matrices: `reports/figures/confusion/`.

[[TEAM: interpret the per-class pattern.]]

### 3.6 Self-implemented combined model and ablations [NUMBERS]

All six variants use our self-implemented EfficientNet-B0 with pretrained ImageNet weights and seed 42.
A = heavy augmentation **without random-background replacement**; S = colour-threshold segmentation;
F = 10% PlantDoc field fine-tuning (90 mapped train images, 20 mapped validation images).
The selected recipe is A + F, with segmentation disabled; recipe selection used validation results
before the held-out test evaluation.

Table 6 — self-implemented EfficientNet-B0 test results and ablations. Lab test: n = 2,852;
PlantDoc test: n = 102. Brackets are 95% confidence intervals from 1,000 image bootstrap resamples.
All entries are single-seed results; the intervals do not measure variation across training seeds.

| Variant | Lab acc | Lab macro-F1 | PlantDoc acc [95% CI] | PlantDoc macro-F1 [95% CI] |
|---|---|---|---|---|
| Baseline | 0.999 | 0.999 | 0.235 [0.157, 0.314] | 0.181 [0.108, 0.243] |
| + A | 0.998 | 0.997 | 0.255 [0.167, 0.343] | 0.204 [0.121, 0.265] |
| + F | 0.979 | 0.979 | 0.324 [0.235, 0.412] | 0.302 [0.214, 0.372] |
| + A + S | 0.995 | 0.996 | 0.353 [0.255, 0.441] | 0.306 [0.221, 0.370] |
| + A + S + F | 0.967 | 0.947 | 0.353 [0.265, 0.451] | 0.343 [0.251, 0.415] |
| + A + F (selected) | 0.976 | 0.962 | 0.402 [0.304, 0.500] | 0.407 [0.300, 0.483] |

Table 7 — selected A + F minus each reference on the same 102 PlantDoc test images.
Paired bootstrap: 2,000 image resamples, RNG seed 0.

| Reference subtracted from selected + A + F | Δ accuracy [95% CI] | Δ macro-F1 [95% CI] |
|---|---|---|
| Self-implemented baseline | +0.167 [+0.059, +0.284] | +0.226 [+0.119, +0.317] |
| ResNet-50 baseline | +0.147 [+0.039, +0.255] | +0.202 [+0.098, +0.296] |
| + A (without field adaptation) | +0.147 [+0.039, +0.255] | +0.203 [+0.101, +0.295] |
| + F (without augmentation) | +0.078 [-0.020, +0.176] | +0.105 [+0.005, +0.196] |
| + A + S + F | +0.049 [-0.049, +0.147] | +0.064 [-0.028, +0.157] |

Table 8 — training duration and field-validation checkpoint results. PlantDoc validation uses
the same 20 mapped images for every row; these values are separate from the test results in Table 6.
Minutes sum recorded epoch durations and exclude final evaluation. Each field run starts from its
corresponding lab checkpoint, so its time excludes that preceding lab run.

| Variant | Epochs run | Best epoch | Minutes | PlantDoc val acc | PlantDoc val macro-F1 |
|---|---|---|---|---|---|
| Baseline | 30 | 27 | 35.66 | 0.150 | 0.092 |
| + A | 30 | 25 | 51.12 | 0.250 | 0.169 |
| + F | 60 | 27 | 0.71 | 0.350 | 0.385 |
| + A + S | 29 | 22 | 113.06 | 0.400 | 0.327 |
| + A + S + F | 60 | 9 | 2.21 | 0.450 | 0.373 |
| + A + F (selected) | 60 | 19 | 0.88 | 0.500 | 0.486 |

Full lab/test confidence intervals, validation confidence intervals and per-class counts
are in [the detailed result tables](tables_multiclass.md). Source artifacts are the
`metrics.json`, `metrics_val.json`, `history.csv` and `gradcam/plantdoc/summary.json` files
under each completed run in `results/runs/`.

### 3.7 Binary combined model and ablations [NUMBERS]

Eight seed-42 runs use the self-implemented EfficientNet-B0: a lab baseline, heavy augmentation
without random-background replacement (A), and field-only (F) or A + F adaptation separately
on each of the three field datasets. Segmentation is disabled. Each adaptation uses 10% of
that dataset's train/validation split; it starts from the corresponding lab checkpoint.
The A + F recipe was selected on validation before test evaluation. These are three separate
field-adapted models, rather than a single model trained on all three field datasets.

Table 9 — binary test results. F and A + F are adapted to the dataset named in each row;
the lab baseline and A use no field training. Brackets are 95% image-bootstrap confidence
intervals (1,000 resamples). All results use seed 42; intervals do not measure training-seed variation.

| Field test set | n | Baseline F1 | A F1 | F F1 | A + F macro-F1 [95% CI] | A + F accuracy [95% CI] |
|---|---|---|---|---|---|---|
| PlantDoc | 236 | 0.560 | 0.752 | 0.882 | 0.897 [0.859, 0.939] | 0.903 [0.864, 0.945] |
| Plant Pathology | 2,795 | 0.643 | 0.643 | 0.938 | 0.956 [0.947, 0.964] | 0.967 [0.960, 0.973] |
| Cassava | 3,210 | 0.519 | 0.209 | 0.714 | 0.759 [0.736, 0.782] | 0.894 [0.883, 0.904] |

Table 10 — paired test macro-F1 differences, A + F minus the named reference.
Each comparison uses the same test IDs and labels; 2,000 paired resamples, RNG seed 0.

| Adaptation/test dataset | A + F − baseline [95% CI] | A + F − F [95% CI] |
|---|---|---|
| PlantDoc | +0.337 [+0.260, +0.412] | +0.015 [-0.027, +0.060] |
| Plant Pathology | +0.313 [+0.293, +0.332] | +0.017 [+0.007, +0.027] |
| Cassava | +0.239 [+0.211, +0.268] | +0.045 [+0.020, +0.070] |

Table 11 — Grad-CAM energy inside the colour-threshold mask, using the same seeded eight
healthy and eight diseased test images per dataset for all four models (seed 0).
`leaf_area` is the image share covered by the mask; a uniform heatmap has that score.
The sample is balanced by binary class, rather than representative of test class proportions.

| Field test set | n | leaf_area | Baseline | A | F | A + F |
|---|---|---|---|---|---|---|
| PlantDoc | 16 | 0.740 | 0.660 | 0.735 | 0.757 | 0.763 |
| Plant Pathology | 16 | 0.989 | 0.987 | 0.984 | 0.997 | 0.987 |
| Cassava | 16 | 0.703 | 0.734 | 0.780 | 0.734 | 0.772 |

Lab test accuracy before adaptation is 0.984 (baseline) and 0.975 (A), on 676 Leaves images.
After A + F adaptation, it is 0.932 (PlantDoc), 0.858 (Plant Pathology) and 0.925 (Cassava).
The corresponding lab macro-F1 values are 0.984, 0.975, 0.932, 0.856 and 0.924.

Binary split exclusions contain 24 Plant Pathology images (23 train, one val) and two Cassava
train images; the historical 16-image PlantDoc exclusion list is unchanged. Leaves has no
confirmed exclusions: 61 inspected pHash candidate pairs were different leaves and 6,294 pairs
remain unconfirmed. The binary data review is incomplete. Split and exclusion SHA256 values
match the saved training manifests for these runs.

Full test confidence intervals, per-class scores, cross-dataset transfer results, and Grad-CAM
correct/wrong breakdowns are in [the binary tables](tables_binary.md). Each run retains separate
`metrics.json` (test) and `metrics_val.json` (validation), prediction CSVs, and Grad-CAM grids.
These eight runs cover augmentation and 10% fine-tuning. Additional binary single-fix
and corrected-scheduler few-shot results are reported in Section 3.8.

### 3.8 Binary single-fix comparisons and corrected few-shot sweep [NUMBERS]

Table 12 — binary test macro-F1 for the lab baseline, segmentation-only model and ViT-B/16.
All three train on Leaves with standard augmentation and no field training. Brackets are
95% image-bootstrap CIs (1,000 resamples); seed 42. Segmentation uses the self-implemented
EfficientNet-B0. ViT uses training batch 4, evaluation batch 8, gradient checkpointing and
lr 5e-5; the custom CNNs use training batch 16, evaluation batch 32 and lr 3e-4.

| Test set | n | Baseline F1 | Segmentation F1 [95% CI] | ViT-B/16 F1 [95% CI] |
|---|---|---|---|---|
| Leaves | 676 | 0.984 | 0.951 [0.933, 0.966] | 0.975 [0.962, 0.987] |
| PlantDoc | 236 | 0.560 | 0.737 [0.681, 0.791] | 0.438 [0.391, 0.488] |
| Plant Pathology | 2,795 | 0.643 | 0.613 [0.594, 0.631] | 0.457 [0.444, 0.471] |
| Cassava | 3,210 | 0.519 | 0.484 [0.468, 0.500] | 0.468 [0.465, 0.471] |

Table 13 — field-only binary fine-tuning on 5%, 10% or 20% of each target dataset.
Each run starts from the same custom EfficientNet-B0 lab baseline, with standard augmentation
and segmentation disabled. All three fractions are reported on the complete fixed test split;
no fraction is selected using test performance. Brackets are 95% image-bootstrap CIs
(1,000 resamples); seed 42.

| Adaptation/test dataset | 5% macro-F1 [95% CI] | 10% macro-F1 [95% CI] | 20% macro-F1 [95% CI] |
|---|---|---|---|
| PlantDoc | 0.853 [0.805, 0.900] | 0.871 [0.827, 0.913] | 0.890 [0.847, 0.933] |
| Plant Pathology | 0.935 [0.925, 0.946] | 0.946 [0.935, 0.955] | 0.953 [0.943, 0.960] |
| Cassava | 0.707 [0.682, 0.731] | 0.747 [0.723, 0.769] | 0.756 [0.735, 0.778] |

The sweep scheduler advances only after successful optimizer updates. Training runs for at
least 15 epochs and 300 successful updates, extending whole epochs when AMP skips batches.
PlantDoc 5% and 10% reached 301 and 305 updates. Other accepted sweep runs reached
359–2,797 updates. Checkpoint selection uses validation macro-F1 on the corresponding
fraction of field validation data; therefore both training and validation-label budgets vary.
Reported post-training validation scores use the common 10% field-validation subset.

Tables 9–11 retain the original eight-run binary campaign, which used the earlier scheduler
implementation. Table 13 is a separate corrected-scheduler campaign; its 10% checkpoints
replace the earlier field-only 10% checkpoints for this sweep. The A + F models have not
been rerun with the corrected scheduler. Comparisons across the two campaigns therefore
include a training-loop difference.

Accepted sweep run IDs, train/validation counts, update counts and validation records are
in [the binary tables](tables_binary.md). Interrupted runs and the 287-update PlantDoc 5%
run are excluded from Table 13. Grad-CAM for the new segmentation and ViT comparisons
has not yet been generated. Random-background replacement and the binary ResNet-50
baseline remain outside the reported binary experiments.

## 4. Discussion and conclusions [TEAM]

To be written by the team (AI Use Plan). Facts and questions to cover:

* [[TEAM]]

## 5. Statement of individual contributions [TEAM]

| Member | Contributions |
|---|---|
| Ariaan Ghatate | [[TEAM]] Planned role: training and evaluation pipeline, CNN baselines, cross-domain experiments. |
| Bhavpreet Singh | [[TEAM]] Planned role: data downloading, cleaning, label mapping, augmentation and segmentation. |
| Arnav Samdyan | [[TEAM]] Planned role: transformer models, Grad-CAM analysis, demo. |

## 6. Statement on AI use [DRAFTED — each member to check their own rows and add samples]

Our proposal committed to using AI assistants "for boilerplate code, debugging, and plotting" and not "to
choose experiments, interpret results, or write the analysis". This section documents AI assistance
for the final submission. Summary:

| Who | Tool | Used for | Not used for / human check |
|---|---|---|---|
| Team | Claude | Finding candidate datasets; drafting the proposal | Dataset facts checked against sources; text edited |
| Ariaan | Claude Code (Opus) | Repository skeleton generated from the proposal (package layout, configs transcribing the proposal's experiment list, training/eval loops, docs); smoke-test script; Windows-portable file names in the data loader; PlantDoc train/test leakage exclusion; running the experiment configs and filling result tables/figures; first draft of Sections 1–2 and the result tables of this report; trimming the report for length; layout, figures and numbers of the video slide deck (`reports/presentation.pptx`) | Experiment list fixed by the proposal; combined-model recipe chosen by the team (D10); Section 3 interpretation and Section 4 written by the team; all code covered by unit tests and reviewed |
| Bhavpreet | Codex | Data setup and debugging, consolidated download script, mask previews | Tests, checks on downloaded data, visual spot checks; duplicate/label review done by hand |
| Arnav | [[TEAM]] | [[TEAM]] | [[TEAM]] |

**Sample interactions** (verbatim prompts; responses summarised):

* Ariaan → Claude Code: *"based on the project proposal in this folder create a skeleton for this github
  repository. make it detailed and fleshed out and most importantly accurate to the original proposal"* →
  generated the package, configs and docs; each configuration cites the proposal sentence it implements.
* Ariaan → Claude Code: *"pull the latest changes to the git repo. what has been done? what is a logical
  next step for me to implement? implement that step."* → proposed and wrote the M1 smoke test; running it
  exposed that PlantDoc could not be prepared on Windows (illegal, case-colliding and over-long file names),
  which it fixed in the loader.
* Ariaan → Claude Code: *"…proceed to implement the codes based on the plans. iterate and evaluate in cycles.
  draft the final report."* → ran the Stage 1–2 configs, added the PlantDoc leakage exclusion after finding 16
  train/val near-duplicates of test images, and drafted this report's non-analysis sections. Per our AI Use
  Plan it left the interpretation and the combined-model choice to us.
* [[TEAM: add one sample each from Bhavpreet and Arnav]]

## References

1. S. P. Mohanty, D. P. Hughes, M. Salathé. Using Deep Learning for Image-Based Plant Disease Detection. *Frontiers in Plant Science* 7:1419, 2016. https://arxiv.org/abs/1604.03169
2. D. Singh, N. Jain, P. Jain, P. Kayal, S. Kumawat, N. Batra. PlantDoc: A Dataset for Visual Plant Disease Detection. CoDS-COMAD 2020. https://arxiv.org/abs/1911.10317 — data: https://github.com/pratikkayal/PlantDoc-Dataset
3. R. Thapa, N. Snavely, S. Belongie, A. Khan. The Plant Pathology 2020 Challenge Dataset to Classify Foliar Disease of Apples. 2020. https://arxiv.org/abs/2004.11958 — data (Plant Pathology 2021, FGVC8): https://huggingface.co/datasets/timm/plant-pathology-2021
4. E. Mwebaze, T. Gebru, A. Frome, S. Nsumba, J. Tusubira. iCassava 2019 Fine-Grained Visual Categorization Challenge. 2019. https://arxiv.org/abs/1908.02900 — data: https://www.kaggle.com/c/cassava-leaf-disease-classification
5. P. Satpathy. Leaves Healthy or Diseased. Kaggle. https://www.kaggle.com/datasets/prasanshasatpathy/leaves-healthy-or-diseased
6. M. Gokila. Plant Leaf Diseases Dataset. figshare, 2025. https://figshare.com/articles/dataset/Plant_leaf_diseases_Dataset_zip/30061279
7. R. R. Selvaraju, M. Cogswell, A. Das, R. Vedantam, D. Parikh, D. Batra. Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization. ICCV 2017. https://arxiv.org/abs/1610.02391 — code: https://github.com/jacobgil/pytorch-grad-cam
8. R. Geirhos, J.-H. Jacobsen, C. Michaelis, R. Zemel, W. Brendel, M. Bethge, F. A. Wichmann. Shortcut Learning in Deep Neural Networks. *Nature Machine Intelligence* 2:665–673, 2020. https://arxiv.org/abs/2004.07780
9. J. Tobin, R. Fong, A. Ray, J. Schneider, W. Zaremba, P. Abbeel. Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World. IROS 2017. https://arxiv.org/abs/1703.06907
10. M. Oquab et al. DINOv2: Learning Robust Visual Features without Supervision. TMLR 2024. https://arxiv.org/abs/2304.07193
11. M. Cimpoi, S. Maji, I. Kokkinos, S. Mohamed, A. Vedaldi. Describing Textures in the Wild. CVPR 2014. https://www.robots.ox.ac.uk/~vgg/data/dtd/
12. K. He, X. Zhang, S. Ren, J. Sun. Deep Residual Learning for Image Recognition. CVPR 2016. https://arxiv.org/abs/1512.03385
13. M. Tan, Q. V. Le. EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks. ICML 2019. https://arxiv.org/abs/1905.11946
14. A. Dosovitskiy et al. An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale. ICLR 2021. https://arxiv.org/abs/2010.11929
15. R. Wightman. PyTorch Image Models (timm). https://github.com/huggingface/pytorch-image-models
