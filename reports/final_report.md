# From Lab to Field: Self-Implemented EfficientNet-B0 and Few-Shot Adaptation for Leaf Disease Classification

Ariaan Ghatate · Arnav Samdyan · Bhavpreet Singh
CS 444 / ECE 494 · Fall 2026

## 1. Introduction

Although a model can effectively distinguish between a leaf and non-leaf background in laboratory conditions, performance degrades when used in field environments due to variations in light intensity, camera angle, additional plant material and plant type. We wish to assess the extent of this laboratory-to-field disparity and determine effective strategies that can alleviate it. Whilst Mohanty et al. achieved 99.35% accuracy on laboratory based leaf data, this fell to just 31.4% on separately gathered data [1]. This is of great interest to our research. Data, class distributions and train/test divisions differ and so an exact quantitative comparison is not feasible

We explore CNNs, image augmentation, colour based image segmentation together with compact supervised datasets. PlantDoc provides web sourced multi-background imagery [2] and Plant Pathology and Cassava generalise the original binary problem to additional crops [3-4]. Our work includes: a repeatable baseline; our own developed EfficientNet-B0; sub-component analysis; and a photo upload interface incorporating Grad-CAM. Performance is measured by the field performance gain over a corresponding laboratory trained baseline

**Related work and contribution.** EfficientNet well optimises both depth and width [13]. ViT and DINOv2 also offer alternative models [10,14]. Grad-CAM can deliver broad class specific visualisations [7]. We test these standard approaches on a static in-lab and in-field division. Our work involves both the coding of the published EfficientNet-B0 model and the comparison of different interventions following documented procedures

## 2. Approach

### 2.1 Tasks, labels and datasets

Multi-class classification is trained using 15 classes representing peppers, potatoes and tomatoes available on figshare. Of these, 12 classes overlap with PlantDoc, leaving 102 existing test images after label mapping. Leaves are used for binary training which discriminates between healthy and diseased for each of the three field data-sets. Plant Pathology has a multi-label annotations.Any disease label maps to diseased; healthy maps to healthy. Healthy cannot be simultaneously labelled as diseased. Consequently, binary transfer involves both domain and species shift. However, it does not result in an ability to recognise disease types in novel species

**Table 1. Prepared counts before training-side exclusions.** Train/validation/test assignments are frozen; PlantDoc retains its official test partition.

| Dataset                          | Role              |  Train |   Val |  Test |
| -------------------------------- | ----------------- | -----: | ----: | ----: |
| Figshare Plant Leaf Diseases [6] | Multiclass lab    | 13,308 | 2,852 | 2,852 |
| Leaves Healthy or Diseased [5]   | Binary lab        |  3,150 |   676 |   676 |
| PlantDoc [2]                     | Field, both tasks |  1,989 |   351 |   236 |
| Plant Pathology 2021 [3]         | Binary field      | 13,042 | 2,795 | 2,795 |
| Cassava [4]                      | Binary field      | 14,977 | 3,210 | 3,210 |

Images whose shorter side exceeds 320 pixels are downsampled while preserving aspect ratio. Training uses 224×224 random resized crops. Validation and test evaluation resize and centre-crop images to 224×224. Filenames are standardised and file and label pathways are checked. Labels are stratified if possible. If label groups are under-represented then stratification is replaced with random division seeded in the same manner. For nested few-shot subsets, the same random ordering is applied to each base label group during division, rather than re-drawing order for each sub-group

### 2.2 Self-implemented combined model

We use our own implementation of efficient net (EfficientNet-B0), along with strong data augmentations and 10% field fine-tuning. Segmentation and random background substitution are switched off. SE, MBConv building blocks, seven stages and a classifier are all implemented via basic pytorch modules [17]. No model or module builders from timm or torchvision are used. We implemented the published architecture ourselves, initialized the backbone using published RA ImageNet weights [16], and newly initialized the task-specific classification head. 

Stem is 32 channels. Stage channels are 16/24/40/80/112/192/320 with repetitions 1/2/2/3/3/4/1. Then the net incorporates a 1,280-channel head, followed by global average pooling and a task classifier. There are 4,026,763 parameters in the multi-class model. Expanded MBConv contains pointwise expansion, depthwise convolution, SE channel control, and linear projection. Stride and channel aligned blocks have a residual.

$$
u=\operatorname{SiLU}(\operatorname{BN}(\operatorname{DWConv}(\operatorname{SiLU}(\operatorname{BN}(\operatorname{PWConv}(x)))))),
$$

$$
g=\sigma(W_2\operatorname{SiLU}(W_1\operatorname{GAP}(u))),\qquad y=\operatorname{BN}(\operatorname{PWConv}(g\odot u))+x.
$$

Here, PWConv and DWConv denote pointwise and depthwise convolution, BN is BatchNorm, GAP is global average pooling, and $W_1,W_2$ are learned SE projections. No expansion is undertaken within this expansion-1 model. Residuals are added where strides and channels allow. The loader checks backbone tensor compatibility and rejects incompatible weights. Offline tests compare outputs with a reference implementation using identical weights.

**Pipeline:** frozen lab split → standard or heavy training transforms → custom B0 lab checkpoint → independent fine-tuning on one field dataset → validation-selected checkpoint → untouched test partition → predictions and Grad-CAM. Binary adaptation produces one separate checkpoint per target field dataset.

### 2.3 Interventions and learning

**Augmentation:** stronger crops, rotations, colour jitter and blur. The historical ResNet augmentation uses DTD textures with replacement probability 0.5 [11]. Custom-model augmentation (A) keeps replacement at zero, allowing a comparison with field adaptation without texture pasting. The binary ResNet DTD run completed 14 epochs in 23.2 minutes; epoch 7 was selected on lab validation. It uses all 5,640 DTD images across 47 categories, matching the standard ResNet baseline except for augmentation. Its test results appear in Table 5.

**Segmentation (S):** HSV saturation/Otsu and excess-green masks, morphological cleanup, hole filling and the largest component. Background pixels become the ImageNet mean at both training and evaluation. Masks below 2% coverage fall back to the full frame. Green background foliage can survive this mask. Our proposal allowed either Segment Anything (SAM) [20] or a colour-threshold mask. The repository includes a SAM option (one centre-point prompt, precomputed masks), but no reported run uses it: every segmentation result in this report uses the colour-threshold mask, so our segmentation conclusions apply to that mask only.

**Backbones and memory:** library comparisons use ResNet-50 [12], EfficientNet-B0 [13], ViT-B/16 and DINOv2 ViT-B/14 through timm [10,14–15]. DINOv2 pretraining is LVD-142M self-supervision, unlike the supervised ImageNet initializations. Binary ViT uses batch 4 and gradient checkpointing on the 4 GB GPU; custom B0 uses batch 16 and binary ResNet uses batch 8. These hardware-driven batch differences limit isolation of architecture effects.

**Fine-tuning (F):** initialize from the corresponding lab checkpoint and train on field images only. AdamW uses weight decay 0.05; lab lr is 3e-4, ViT 5e-5 and DINOv2 2e-5, with lab head lr ×10. Field lr is 1e-4; custom field runs use head multiplier 1 and frozen BatchNorm running statistics. Warm-up/cosine scheduling, mixed precision and norm clipping at 1.0 are shared. Lab training allows 30 epochs with patience 7; field training disables early stopping and selects the best validation macro-F1 checkpoint.

## 3. Results and experimental protocol

### 3.1 Protocol and uncertainty

The original multiclass benchmark evaluates nine configurations with seeds 42, 0 and 1 (27 runs). Those runs used an RTX 5060 Laptop 8 GB; custom-model and binary runs used an RTX 3050 Ti Laptop 4 GB, PyTorch 2.11/CUDA 12.8. Custom runs use seed 42 only. Checkpoints are selected on validation macro-F1. Final test evaluation writes separate metrics and predictions; configurations and split/exclusion hashes record provenance. Fractions are predefined; all sweep fractions are reported without choosing a winner on test data.

We report top-1 accuracy and macro-F1 over classes present in the evaluation ground truth. A prediction into an absent multiclass category still counts as an error for the true category. Confidence intervals use 1,000 test-image bootstrap resamples. Paired differences resample the same test IDs 2,000 times (seed 0). These intervals quantify image sampling, not variability across training seeds. Validation labels used for checkpoint selection count toward the adaptation budget.

### 3.2 Multiclass transfer and ablations

**Table 2. Three-seed multiclass benchmark.** PlantDoc test macro-F1, mean ± sample standard deviation (SD); n=102. Augmentation, segmentation and field adaptation use ResNet-50. Each method uses its configured learning rate and training budget.

| Model / intervention                    | PlantDoc macro-F1 |
| --------------------------------------- | ----------------: |
| ResNet-50 baseline                      |    0.227 ± 0.021 |
| Library EfficientNet-B0 baseline        |    0.228 ± 0.047 |
| Heavy augmentation + random backgrounds |    0.356 ± 0.056 |
| Colour-threshold segmentation           |    0.305 ± 0.026 |
| ViT-B/16                                |    0.324 ± 0.024 |
| DINOv2 ViT-B/14                         |    0.307 ± 0.017 |
| Field fine-tuning, 5%                   |    0.338 ± 0.017 |
| Field fine-tuning, 10%                  |    0.405 ± 0.062 |
| Field fine-tuning, 20%                  |    0.402 ± 0.013 |

ResNet's lab macro-F1 is 0.987 ± 0.004, compared with 0.227 ± 0.021 on field images. Interventions reduce but do not eliminate the gap. Table 2 uses the library EfficientNet baseline; Table 3 evaluates the separately trained custom implementation.

**Table 3. Custom B0 multiclass ablations, seed 42.** Lab test n=2,852; field test n=102. A means heavy augmentation without background replacement; F uses 90 mapped field training and 20 validation images. Recipe selection used field validation before test evaluation.

| Variant         | Lab accuracy | Field accuracy | Field macro-F1 |
| --------------- | -----------: | -------------: | -------------: |
| Custom baseline |        0.999 |          0.235 |          0.181 |
| A               |        0.998 |          0.255 |          0.204 |
| F               |        0.979 |          0.324 |          0.302 |
| A + S           |        0.995 |          0.353 |          0.306 |
| A + S + F       |        0.967 |          0.353 |          0.343 |
| A + F, selected |        0.976 |          0.402 |          0.407 |

Selected A+F has field F1 0.407 [0.300, 0.483], versus 0.181 [0.108, 0.243] for its baseline. The paired F1 gain is +0.226 [0.119, 0.317]. Compared with F alone it gains +0.105 [0.005, 0.196]; compared with A+S+F the gain is +0.064 [−0.028, 0.157], which does not establish a reliable segmentation penalty. The selected custom model also does not outperform the historical ResNet 10% result (seed-42 F1 0.428; three-seed mean 0.405). It achieves the baseline-improvement goal without being the best model in every comparison.

### 3.3 Binary field adaptation

**Table 4. Original binary campaign, seed 42.** F and A+F adapt separately to the dataset in each row using 10% of its train/validation partitions. Their train/validation counts are PlantDoc 209/46, Pathology 1,307/284 and Cassava 1,500/323, after applicable exclusions. The baseline and A use Leaves 3,150/676. All field test images are evaluated.

| Field test set (n) | Baseline F1 |  A F1 |  F F1 | A+F F1 [95% CI]      | A+F acc. |
| ------------------ | ----------: | ----: | ----: | -------------------- | -------: |
| PlantDoc (236)     |       0.560 | 0.752 | 0.882 | 0.897 [0.859, 0.939] |    0.903 |
| Pathology (2,795)  |       0.643 | 0.643 | 0.938 | 0.956 [0.947, 0.964] |    0.967 |
| Cassava (3,210)    |       0.519 | 0.209 | 0.714 | 0.759 [0.736, 0.782] |    0.894 |

Paired A+F-minus-baseline F1 gains are +0.337 [0.260, 0.412], +0.313 [0.293, 0.332] and +0.239 [0.211, 0.268], respectively. Against F alone, gains are +0.015 [−0.027, 0.060], +0.017 [0.007, 0.027] and +0.045 [0.020, 0.070]. Field adaptation supplies much of the improvement, while evidence for an additional augmentation benefit varies by dataset. After adaptation, lab accuracy falls from 0.984 to 0.932/0.858/0.925, respectively. Target-domain gains can therefore coincide with reduced lab-domain performance.

**Table 5. Binary models trained only on lab images.** Macro-F1, seed 42. Baselines use different backbones, and the ViT batch/lr differ as described in Section 2.3. No field fine-tuning is used in these rows. The DTD augmentation row is compared with the matching ResNet-50 baseline.

| Model                                | Leaves | PlantDoc | Pathology | Cassava |
| ------------------------------------ | -----: | -------: | --------: | ------: |
| Custom B0 baseline                   |  0.984 |    0.560 |     0.643 |   0.519 |
| Custom B0 + segmentation             |  0.951 |    0.737 |     0.613 |   0.484 |
| ViT-B/16                             |  0.975 |    0.438 |     0.457 |   0.468 |
| ResNet-50 baseline                   |  0.979 |    0.780 |     0.696 |   0.464 |
| ResNet-50 + heavy augmentation + DTD |  0.963 |    0.764 |     0.784 |   0.496 |

**Table 6. Corrected-scheduler field-only sweep.** Target test macro-F1, seed 42; each run starts from the original custom B0 lab checkpoint. Training/validation counts for 5/10/20% are PlantDoc 112/29, 209/46, 405/81; Pathology 657/144, 1,307/284, 2,609/562; Cassava 752/163, 1,500/323, 2,997/644. Subsets are stratified by original label; rounding makes their sizes approximate percentages of the original partitions.

| Target field test set |    5% |   10% |   20% |
| --------------------- | ----: | ----: | ----: |
| PlantDoc              | 0.853 | 0.871 | 0.890 |
| Pathology             | 0.935 | 0.946 | 0.953 |
| Cassava               | 0.707 | 0.747 | 0.756 |

The original loop advanced its scheduler even when AMP skipped weight updates. The corrected loop advances only after successful updates, records skipped steps, and extends training to achieve at least 15 epochs and 300 successful updates. Accepted PlantDoc 5/10% runs achieved 301/305 updates; other runs achieved 359–2,797. Validation selects the best checkpoint, which can precede the final update. Table 6 is a separate campaign from Table 4; its corrected 10% runs are not interchangeable with Table 4's historical ablations. Training/validation fractions and actual update counts vary, so this is not a constant-compute comparison.

Full confidence intervals (CIs), per-class scores, cross-target transfer, accepted run IDs and validation records are provided in `tables_multiclass.md` and `tables_binary.md`. Interrupted, superseded and under-budget attempts are excluded from the accepted sweep.

## 4. Discussion and conclusions

### 4.1 What transfers, and what fails?

**Field labels are the strongest intervention in this study.** Across the three binary targets, adaptation raises macro-F1 substantially above the custom lab baseline. The effect is consistent with learning target-specific appearance and class cues, but does not establish which cue changed. A+F's incremental advantage is small on PlantDoc and larger on Cassava. The corrected few-shot curve rises across the reported fractions, although increasing validation supervision and update budgets prevent attributing every gain solely to more training images.

**Augmentation is not uniformly beneficial.** Custom A increases PlantDoc binary F1 from 0.560 to 0.752 but reduces Cassava from 0.519 to 0.209. Separately, ResNet heavy augmentation with DTD changes F1 from 0.780 to 0.764 on PlantDoc, 0.696 to 0.784 on Pathology and 0.464 to 0.496 on Cassava. Its paired F1 intervals support gains on the latter two targets but include zero on PlantDoc. Geometry, colour, blur and backgrounds change together, so this does not isolate the effect of background replacement.

**Removing the background can also remove information.** Segmentation improves binary PlantDoc transfer but lowers Pathology and Cassava F1 and reduces lab accuracy. A green-background threshold can retain clutter or discard tissue, including low-saturation lesions. The multiclass A+S and A+S+F runs are useful negative controls. Better foreground masks (such as the untested SAM option), manual mask-quality annotations, or lesion-aware supervision are possible follow-up studies; we did not establish their benefit here.

**Transformer pretraining does not ensure transfer.** Binary ViT has 0.975 lab F1 but 0.438/0.457/0.468 on the field tests. On validation, it predicts diseased for 45/46 PlantDoc images, 283/284 Pathology images and all 323 Cassava images. These predominantly diseased predictions reveal a class-biased transfer failure. Crop/species shift and training choices are plausible contributors; a single run cannot distinguish them. Cassava's disease-majority test distribution also explains why high accuracy can coexist with low macro-F1.

### 4.2 What does Grad-CAM establish?

**Table 7. Binary Grad-CAM energy inside a colour-threshold leaf mask.** Same eight images per binary class, seed 0; n=16 per dataset. The mask's area is the uniform-heatmap reference. These balanced samples do not reflect test-set class proportions.

| Dataset   | Mask area | Baseline |   A+F |
| --------- | --------: | -------: | ----: |
| PlantDoc  |     0.740 |    0.660 | 0.763 |
| Pathology |     0.989 |    0.987 | 0.987 |
| Cassava   |     0.703 |    0.734 | 0.772 |

PlantDoc and Cassava show higher mean in-mask attention after adaptation, but Pathology's mask covers almost the whole image and provides little discrimination. Heatmaps are coarse associations with a score, not lesion annotations or proof of causal reasoning [7]. Figure 1 includes both a correct prediction and a failure; visually plausible attention does not guarantee correctness.

![PlantDoc binary A+F examples: one correct and one incorrect diseased-leaf prediction, with the saved Grad-CAM overlay. Examples illustrate behavior rather than estimate population performance.](figures/combined_binary_examples.png){width=90%}

### 4.3 Data validity and scope

Data cleaning is an important part of the result, not a guarantee that the benchmark is clean. Every figshare image has an identical nearest pHash in PlantVillage, consistent with substantial overlap; hash equality alone does not prove pixel identity, exact dataset inclusion or direct comparability with the published PlantVillage score. A lab/field pHash screen found one PlantDoc training candidate against figshare; this is a screen, not an exhaustive proof of no cross-dataset leakage.

The historical PlantDoc exclusion list removes 16 train/validation copies of 15 test images, retaining official test images. Ten matched copies have conflicting source labels. For binary training, RGB/visual review confirmed 24 Pathology exclusions (23 train, one validation) and two Cassava training copies; a conflicting-label Cassava pair retains its original test label. Effective full Pathology train/validation/test counts are 13,019/2,794/2,795; Cassava counts are 14,975/3,210/3,210.

Plain-background Leaves photos create pHash collisions between visibly different leaves, even at distance zero. We withdrew 781 unverified exclusions. There are no confirmed Leaves exclusions; 61 inspected pairs were different and 6,294 candidate pairs remain unconfirmed. Figshare also has unresolved within-lab cross-split candidates. We therefore describe our results as measurements on frozen, partially reviewed splits, not duplicate-free generalization estimates. Group-aware splitting after full review would require a new benchmark and retraining, rather than silently changing these results.

### 4.4 Conclusions, reproducibility and demonstration

The project documents a substantial lab-to-field gap and demonstrates that a self-implemented B0 combined with augmentation and limited field adaptation improves over its matching lab baseline. It also provides counterexamples: strong lab scores, augmentation, background removal and a transformer do not ensure field robustness. A high binary score is not evidence that a model can name unseen diseases or crops. The custom multiclass model reaches field F1 0.407, and the original ResNet adaptation remains competitive.

The original multiclass benchmark has three seeds; custom campaigns and binary models have one. Image-bootstrap CIs cannot substitute for seed repeats. The small multiclass field test, incomplete duplicate review, label noise, species shift, differing batch sizes and scheduler versions constrain comparisons. Grad-CAM offers qualitative checks with a weak mask proxy. These limitations narrow the claims but do not erase the measured effects.

We supply configs, per-image predictions, split/exclusion hashes and accepted-run IDs. The code-review folder contains the custom network and selected cleaning, splitting, training and evaluation code. Complete configurations remain in the retained run folders; external weights and library implementations are excluded from the code selection. Architecture parity and training/checkpoint tests support implementation correctness. We compared the custom architecture with the supplied MP materials, which did not contain EfficientNet; this does not imply algorithmic novelty.

The existing Gradio demo loads a selected checkpoint and returns class scores plus a Grad-CAM image. It is a closed-set educational demonstration: a multiclass checkpoint covers pepper/potato/tomato categories, while a binary checkpoint reports healthy/diseased only. It has no validated unknown-species rejection or probability calibration. Supported-class examples and failure cases illustrate its capabilities and limits; these experiments do not validate a real-world diagnostic service.

## 5. Statement of individual contributions

| Member          | Contributions                                                                                                                                                                                                                                                                                                                   |
| :-------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Ariaan Ghatate  | Repository and training/evaluation pipeline; smoke test and cross-platform data loader; PlantDoc leakage exclusions and frozen splits; historical multiclass benchmark (nine configurations, three seeds); analysis scripts, report tables and figures; first report draft; video slide deck.                                   |
| Bhavpreet Singh | Dataset download, preprocessing and duplicate review; self-implemented EfficientNet-B0 and the combined pipeline with its ablations; binary campaign (ResNet-50, DTD augmentation, ViT-B/16, segmentation); corrected-scheduler few-shot sweep; binary Grad-CAM analysis; results and discussion sections; code-review package. |
| Arnav Samdyan   | Review of the final results, checking every reported number against the saved run outputs; report length and layout; video deck edits and its demo segment; code-review package documentation and run configurations; Gradio demo in the video.                                                                                 |

\clearpage

## 6. Statement on AI use [DRAFTED — each member to check their own rows and add samples]

Our proposal committed to using AI assistants "for boilerplate code, debugging, and plotting" and not "to
choose experiments, interpret results, or write the analysis". This section documents AI assistance
for the final submission. Summary:

| Who       | Tool               | Used for                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Not used for / human check                                                                                                                                                                        |
| --------- | ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Team      | Claude             | Finding candidate datasets; drafting the proposal                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Dataset facts checked against sources; text edited                                                                                                                                                |
| Ariaan    | Claude Code (Opus) | Repository skeleton generated from the proposal (package layout, configs transcribing the proposal's experiment list, training/eval loops, docs); smoke-test script; Windows-portable file names in the data loader; PlantDoc train/test leakage exclusion; running the experiment configs and filling result tables/figures; first draft of Sections 1–2 and the result tables of this report; trimming the report for length; layout, figures and numbers of the video slide deck (`reports/presentation.pptx`) | Experiment list fixed by the proposal; combined-model recipe chosen by the team (D10); Section 3 interpretation and Section 4 written by the team; all code covered by unit tests and reviewed    |
| Bhavpreet | Codex              | Data setup and debugging, consolidated download script, mask previews; summarising newly pushed repository changes and completed versus remaining work                                                                                                                                                                                                                                                                                                                                                               | Tests, checks on downloaded data, visual spot checks; duplicate/label review done by hand; progress summaries checked against commits, files and the project plan; priorities decided by the team |
| Arnav     | Claude Code (Opus) | Checking the final results in Tables 2–7 against the saved run outputs; README for the code package; design and content depth check                                                                                                                                                                                                                                                                                                                                                                                 | Report and slide deck work; debugging and cross-checking done by hand                                                                                                                             |

**Sample interactions** (verbatim prompts unless marked as representative; responses summarised):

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
* Arnav → Claude Code: *"Review PR #3"* → ran the tests, checked every number in Tables 2–7 against the saved
  run outputs, and flagged that the video deck left no time for the demo and that forced page breaks could
  push the report past six pages.
* Bhavpreet → Codex (representative prompt): *"Give me the commands to download the data from Kaggle."*
  → provided commands for setting up Kaggle access and downloading the project datasets; downloaded data
  were checked before use.
* Bhavpreet → Codex (representative prompt): *"How do I fix this error that I am getting?"* (with the error
  message supplied) → suggested debugging steps and code or environment fixes; fixes were checked by
  rerunning the affected commands and inspecting the output.
* Bhavpreet → Codex (representative prompt): *"What new changes were pushed to the repository?"*
  → summarised recent commits and changed files so the team could review the latest updates; the summary
  was checked against the Git history and diffs.
* Bhavpreet → Codex (representative prompt): *"What has been done so far, and what is left to do?"*
  → summarised completed work and outstanding tasks against the project plan; the team checked the
  status against the code, saved outputs and documentation and decided the next priorities.

\clearpage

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
16. Published RA ImageNet backbone weights used by our custom implementation: https://github.com/rwightman/pytorch-image-models/releases/download/v0.1-weights/efficientnet_b0_ra-3dd342df.pth
17. PyTorch training and mixed precision: https://pytorch.org/ — https://docs.pytorch.org/docs/stable/amp.html
18. torchvision transforms/datasets: https://github.com/pytorch/vision — Gradio demo: https://github.com/gradio-app/gradio
19. Project source: https://github.com/fangedShadow/Plant-Leaf-Disease-classifier — supplied MP source: https://github.com/s-gupta/dlcv-fa26-mps
20. A. Kirillov et al. Segment Anything. ICCV 2023. https://arxiv.org/abs/2304.02643 (implemented as an option; not used in reported runs)

\clearpage

## Supplementary figures (outside the six-page main report)

\renewcommand{\thefigure}{S\arabic{figure}}
\setcounter{figure}{0}

![Historical multiclass lab-to-field macro-F1, mean and SD across seeds 42, 0 and 1.](figures/gap_multiclass.png){width=95%}

![Historical multiclass few-shot results; the zero-shot point uses the ResNet-50 lab baseline.](figures/fewshot_multiclass.png){width=85%}

\clearpage

![Historical multiclass PlantDoc Grad-CAM comparison on a fixed seeded sample; explanations concern the predicted class, including errors.](figures/gradcam_compare_plantdoc.png){width=100%}
