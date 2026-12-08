<!--
DRAFT. Status of each section:
  [DRAFTED]  written with AI help from the proposal, the code and the configs; team must review and edit.
  [NUMBERS]  tables/figures filled from results/ by script or by hand; numbers are factual, no interpretation.
  [TEAM]     must be written by the team. The proposal's AI Use Plan says: "We will not use AI to
             choose experiments, interpret results, or write the analysis in the final report."
             These sections only list the facts and questions to address.
Target length: 6 pages. Convert with e.g. `pandoc final_report.md -o final_report.pdf` or paste into Overleaf.
-->

# From Lab to Field: How Far Do Plant Leaf Disease Classifiers Fall on Field Photos, and Which Fixes Help?

Ariaan Ghatate · Arnav Samdyan · Bhavpreet Singh — CS 444 / ECE 494, Fall 2026

## 1. Introduction [DRAFTED]

Plant disease classifiers routinely report near-perfect accuracy, but almost always on a held-out split of
the same curated dataset they were trained on. The best-known case is PlantVillage: a CNN trained on it
scored 99.35% on its own test set and 31.4% on images taken under different conditions [1]. A farmer's
photo is not a lab photo. It has a cluttered background, uneven light, several leaves, and the camera is
held at an angle. An in-domain score says little about whether a model works in that setting.

This project makes the lab-to-field gap the main quantity we measure. We train leaf disease classifiers on
lab-style images (one leaf, plain background) and test them, without any field training data, on field
photos of the same diseases. We then test four fixes **one at a time**, so each one's effect can be measured
on its own: (1) heavy augmentation (colour jitter, random backgrounds, blur), (2) leaf segmentation to remove
the background, (3) a pretrained vision transformer (ViT-B/16, DINOv2) instead of a CNN, and (4) fine-tuning
on a small share (5–20%) of labelled field images. Finally we use Grad-CAM [7] to check whether each model
attends to the leaf or to the background.

**Related work.** Mohanty et al. [1] trained CNNs on PlantVillage (54k lab images, 38 classes) and showed
the drop to 31.4% on differently-captured images. PlantDoc [2] collected 2,598 web images in 27 classes to
provide a field test set; its authors reported that fine-tuning on PlantDoc raised InceptionResNetV2 accuracy
from 39.87% to 70.53%. Plant Pathology [3] and Cassava [4] are field datasets from apple orchards and
farmers' phones. More generally, deep networks are known to exploit shortcuts such as background
statistics that do not transfer across domains [8]; random-background pasting is a form of domain
randomisation [9], and self-supervised features such as DINOv2 [10] are often reported to transfer better
than supervised ImageNet features. What is missing is a controlled comparison of these remedies on the same
lab→field pairs, which is what this project provides.

**Summary of approach.** One fixed protocol (Section 3.4) is applied to every run; each fix differs from
the ResNet-50 baseline in exactly one configuration block. Cross-domain macro-F1 on the field test split,
with bootstrap 95% confidence intervals, is the main metric; in-domain accuracy is a sanity check.

## 2. Approach [DRAFTED]

### 2.1 Tasks and datasets

The two lab sets have different label spaces, so there are two tasks (Table 1).

* **Multi-class (15 classes):** train on the figshare *Plant Leaf Diseases* set [6] (pepper, potato, tomato;
  PlantVillage folder names); test on PlantDoc, whose class names follow PlantVillage. 12 of the 15 lab
  classes have a PlantDoc counterpart (`configs/label_maps/multiclass.yaml`); PlantDoc's other 15 classes
  (other crops) are excluded.
* **Binary (healthy vs. diseased):** train on *Leaves Healthy or Diseased* [5]; test on PlantDoc, Plant
  Pathology 2021 and Cassava, whose classes all map to healthy/diseased.

Table 1 — datasets after preparation (`dataset_loader.py`, short side resized to 320 px).

| Dataset | Setting | Role | Images | Train / val / test | Classes used |
|---|---|---|---|---|---|
| Plant Leaf Diseases (figshare) [6] | lab | multi-class training | 19,012 | 13,308 / 2,852 / 2,852 | 15 |
| PlantDoc [2] | field, web | field test (both tasks); Fix 4 | 2,576 | 1,989 / 351 / 236 (official test) | 12 mapped (multi-class), 27 (binary) |
| Leaves Healthy or Diseased [5] | lab | binary training | [[TODO: needs Kaggle]] | | 2 |
| Plant Pathology 2021 [3] | field, apple | binary field test | [[TODO]] | | 2 |
| Cassava [4] | field, phone | binary field test | [[TODO: needs Kaggle]] | | 2 |

In the multi-class task only 102 of PlantDoc's 236 official test images belong to a mapped class, so all
PlantDoc numbers carry wide confidence intervals.

### 2.2 Data checks

* **Overlap with PlantVillage.** The figshare set uses PlantVillage's exact folder names; a perceptual-hash
  check (64-bit pHash, Hamming distance ≤ 6) found it to be PlantVillage images [[TODO: Bhavpreet — cite the
  number from docs/DATASETS.md]]. This does not invalidate the benchmark (PlantVillage is lab data) but
  makes our in-domain numbers directly comparable to [1].
* **Lab ↔ field leakage.** Only 1 of 2,576 PlantDoc images has a near-duplicate in the figshare set (a
  PlantDoc *train* image), so the cross-domain test is clean.
* **PlantDoc train/test leakage.** 15 of the 236 official test images have a near-duplicate in PlantDoc
  train/val. We keep the official test split (for comparability with [2]) and remove the 16 matching
  train/val images whenever PlantDoc is used for training (Fix 4). In 10 of those 16 pairs the two copies
  carry *different* labels (e.g. the same image labelled potato early blight in test and tomato early
  blight in train), so PlantDoc's test labels are themselves noisy.
* **Portable file names.** PlantDoc contains file names that are illegal or collide on Windows; the loader
  maps them deterministically so image IDs are identical on every OS.

### 2.3 Models and training

All models come from timm with pretrained weights: ResNet-50 (`resnet50.a1_in1k`) and EfficientNet-B0
(`efficientnet_b0.ra_in1k`) as CNN baselines; ViT-B/16 (`vit_base_patch16_224.augreg2_in21k_ft_in1k`) and
DINOv2 ViT-B/14 (`vit_base_patch14_dinov2.lvd142m`, self-supervised on LVD-142M rather than ImageNet) for
Fix 3. We wrote our own training loop (`src/lab2field/engine/trainer.py`): AdamW (weight decay 0.05, head
learning rate ×10), linear warm-up then cosine decay, mixed precision, gradient clipping at 1.0, up to 30
epochs with early stopping (patience 7) on **validation macro-F1 of the training domain**. Inputs are
224×224; training uses random resized crops and horizontal flips ("standard" policy).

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
   learning rate is the only other change, as is standard for fine-tuning transformers.
4. **Field fine-tuning** (`field_data`): start from the baseline checkpoint and fine-tune for up to 15
   epochs (lr 1e-4) on a nested, stratified 5%, 10% or 20% subset of PlantDoc *train*; the checkpoint is
   selected on the same-fraction PlantDoc *val* subset (a realistic setting: with 5% labelled field data,
   only 5% is available for validation too). The field *test* split is never used for training or selection.

### 2.5 Evaluation protocol

* Every model is evaluated on the fixed **test** split of its training domain (in-domain) and of every
  field dataset that shares its label space (cross-domain). The field test split is never used for tuning.
* Metrics: top-1 accuracy and macro-F1 over the classes present in each test set. 95% confidence intervals
  come from 1,000 bootstrap resamples of the test images.
* Grad-CAM [7] on the last convolutional stage (CNNs) or the last block's tokens (ViTs), on a fixed seeded
  sample of test images per class. As there are no lesion masks, we report `cam_in_leaf`: the share of
  heatmap energy inside the colour-threshold leaf mask, next to the leaf's share of the image (`leaf_area`).
  A model that ignores the leaf has `cam_in_leaf ≈ leaf_area`.

## 3. Results

### 3.1 Experimental setup [NUMBERS]

[[TODO: fill after runs — hardware, run time, number of runs, seeds]]

### 3.2 The lab-to-field gap (Stage 1) [NUMBERS]

[[TODO: Table 2 — baseline in-domain vs PlantDoc, accuracy and macro-F1 with 95% CIs]]

[[TEAM: describe the size of the gap in your own words; compare with Mohanty et al. 31.4% and PlantDoc's 39.87%.]]

### 3.3 Fixes, one at a time (Stage 2) [NUMBERS]

[[TODO: Table 3 — each fix vs baseline on PlantDoc; Figure — gap bars; Figure — few-shot curve]]

[[TEAM: which fixes help, by how much, and is the difference larger than the CI?]]

### 3.4 Where do the models look? (Stage 3) [NUMBERS]

[[TODO: Table 4 — cam_in_leaf vs leaf_area per model; Figure — Grad-CAM grid]]

### 3.5 Per-class errors [NUMBERS]

[[TODO: confusion matrix figure; per-class F1 table]]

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
choose experiments, interpret results, or write the analysis". Every AI-assisted change is logged in
`AI_USAGE.md` in the repository. Summary:

| Who | Tool | Used for | Not used for / human check |
|---|---|---|---|
| Team | Claude | Finding candidate datasets; drafting the proposal | Dataset facts checked against sources; text edited |
| Ariaan | Claude Code (Opus) | Repository skeleton generated from the proposal (package layout, configs transcribing the proposal's experiment list, training/eval loops, docs); smoke-test script; Windows-portable file names in the data loader; PlantDoc train/test leakage exclusion; running the experiment configs and filling result tables/figures; first draft of Sections 1–2 and the result tables of this report | Experiment list fixed by the proposal; combined-model recipe chosen by the team (D10); Section 3 interpretation and Section 4 written by the team; all code covered by unit tests and reviewed |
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
