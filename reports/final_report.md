# From Lab to Field: Self-Implemented EfficientNet-B0 and Few-Shot Adaptation for Leaf Disease Classification

Ariaan Ghatate · Arnav Samdyan · Bhavpreet Singh
CS 444 / ECE 494 · Fall 2026

## 1. Introduction

A model that reliably spots leaf disease in clean lab photos can still struggle in the field, where lighting, camera angle, surrounding plant material and plant type all vary. We wish to assess the extent of this laboratory-to-field disparity and determine effective strategies that can alleviate it. Whilst Mohanty et al. achieved 99.35% accuracy on laboratory-based leaf data, this fell to just 31.4% on separately gathered data [1]. This is of great interest to our research. Data, class distributions and train/test divisions differ and so an exact quantitative comparison is not feasible.

**Motivation and context.** For an image upload application, it is important to assess whether a classifier can function using non-curated images of leaves. We analyse both the adaptation to ‘in the wild’ images and the effect of real-world intervention in minimising in-the-wild annotation. The comparison between unlabelled and partially labelled adaptation strategies highlights the balance between these two approaches. Here we seek to quantify and understand the robustness of classifiers, without necessarily asserting their suitability for agricultural application.

We explore CNNs, image augmentation, colour-based image segmentation together with compact supervised datasets. PlantDoc provides web-sourced multi-background imagery [2] and Plant Pathology and Cassava generalise the original binary problem to additional crops [3-4]. Our work includes: a repeatable baseline; our self-implemented EfficientNet-B0; sub-component analysis; and a photo upload interface incorporating Grad-CAM. Performance is measured by the field performance gain over a corresponding laboratory-trained baseline.

**Related work and contribution.** EfficientNet well optimises both depth and width [13]. ViT and DINOv2 also offer alternative models [10,14]. Grad-CAM can deliver broad class-specific visualisations [7]. We test these standard approaches on a static in-lab and in-field division. Our work involves both the coding of the published EfficientNet-B0 model and the comparison of different interventions following documented procedures.

## 2. Approach

### 2.1 Tasks, labels and datasets

Multi-class classification is trained using 15 classes representing peppers, potatoes and tomatoes available on figshare. Of these, 12 classes overlap with PlantDoc, leaving 102 existing test images after label mapping. Leaves are used for binary training which discriminates between healthy and diseased for each of the three field datasets. Plant Pathology has multi-label annotations. Any disease label maps to diseased; healthy maps to healthy. Healthy cannot be simultaneously labelled as diseased. Consequently, binary transfer involves both domain and species shift. However, it does not result in an ability to recognise disease types in novel species.

**Table 1. Prepared counts before training-side exclusions.** Train/validation/test assignments are frozen; PlantDoc retains its official test partition.

| Dataset                          | Role              |  Train |   Val |  Test |
| -------------------------------- | ----------------- | -----: | ----: | ----: |
| Figshare Plant Leaf Diseases [6] | Multiclass lab    | 13,308 | 2,852 | 2,852 |
| Leaves Healthy or Diseased [5]   | Binary lab        |  3,150 |   676 |   676 |
| PlantDoc [2]                     | Field, both tasks |  1,989 |   351 |   236 |
| Plant Pathology 2021 [3]         | Binary field      | 13,042 | 2,795 | 2,795 |
| Cassava [4]                      | Binary field      | 14,977 | 3,210 | 3,210 |

Images whose shorter side exceeds 320 pixels are downsampled while preserving aspect ratio. Training uses 224×224 random resized crops. Validation and test evaluation resize and centre-crop images to 224×224. Filenames are standardised and file and label paths are checked. Labels are stratified if possible. If label groups are under-represented then stratification is replaced with random division seeded in the same manner. For nested few-shot subsets, the same random ordering is applied to each base label group during division, rather than re-drawing order for each sub-group.

### 2.2 Self-implemented combined model

We use our own implementation of EfficientNet-B0, along with strong data augmentations and 10% field fine-tuning. Segmentation and random background substitution are switched off. SE, MBConv building blocks, seven stages and a classifier are all implemented via basic PyTorch modules [17]. No model or module builders from timm or torchvision are used. We implemented the published architecture ourselves, initialised the backbone using published RA ImageNet weights [16], and newly initialised the task-specific classification head.

The stem has 32 channels. Stage channels are 16/24/40/80/112/192/320 with repetitions 1/2/2/3/3/4/1. Then the net incorporates a 1,280-channel head, followed by global average pooling and a task classifier. There are 4,026,763 parameters in the multi-class model. Expanded MBConv contains pointwise expansion, depthwise convolution, SE channel control, and linear projection. Stride- and channel-aligned blocks have a residual.

$$
u=\operatorname{SiLU}(\operatorname{BN}(\operatorname{DWConv}(\operatorname{SiLU}(\operatorname{BN}(\operatorname{PWConv}(x)))))),
$$

$$
g=\sigma(W_2\operatorname{SiLU}(W_1\operatorname{GAP}(u))),\qquad y=\operatorname{BN}(\operatorname{PWConv}(g\odot u))+x.
$$

Here, PWConv and DWConv denote pointwise and depthwise convolution, BN is BatchNorm, GAP is global average pooling, and $W_1,W_2$ are learned SE projections. No expansion is undertaken within this expansion-1 model. Residuals are added where strides and channels allow. The loader checks backbone tensor compatibility and rejects incompatible weights. Offline tests compare outputs with a reference implementation using identical weights.

**Pipeline:** frozen lab split → standard or heavy training transforms → custom B0 lab checkpoint → independent fine-tuning on one field dataset → validation-selected checkpoint → untouched test partition → predictions and Grad-CAM. Binary adaptation produces one separate checkpoint per target field dataset.

### 2.3 Interventions and learning

**Augmentation:** stronger crops, rotations and colour jitter along with blurring are also applied. In the ResNet model, a historical method has been to add DTD textures into the training data, with a 0.5 probability of texture substitution [11]. Custom-model augmentation (A) does not perform substitution. This allows an investigation into model adaptation, separate from that caused by texture substitution. The binary ResNet DTD model trained for 14 epochs in 23.2 minutes; epoch 7 had the highest lab-validation macro-F1. The augmentation run uses all 5,640 DTD images across 47 texture categories; the standard ResNet baseline uses no DTD backgrounds.

**Segmentation (S):** HSV saturation/Otsu and excess green masks are used. Morphology is then applied (clean-up and hole filling). The largest connected component is returned. Background pixels in the images are replaced by the ImageNet mean. Masks with less than 2% area revert to the whole image. Background green vegetation can remain using this type of mask. The proposal allowed Segment Anything (SAM) [20] or colour thresholding. There is a SAM option in our repository (single point prompt, precomputed masks), but it was not evaluated. All reported segmentation experiments use colour thresholding, so our findings are specific to this method.

**Backbones and memory:** ResNet-50 [12], EfficientNet-B0 [13], ViT-B/16 and DINOv2 ViT-B/14 are all used for library comparison. Unlike supervised ImageNet initialisations, DINOv2 is pre-trained using LVD-142M self-supervision. The binary ViT runs on a 4GB GPU and uses batch size 4 and gradient checkpointing. Custom B0 and binary ResNet have batch sizes 16 and 8 respectively. These batch size variations are hardware dependent and therefore prevent definitive analysis of architecture impact.

**Fine-tuning (F):** Fine-tune using field data only, commencing from a pre-trained lab checkpoint. AdamW has a weight decay of 0.05. Lab training uses an lr of 3e-4. Lab training for ViT and DINOv2 is performed with 5e-5 and 2e-5 lrs. In the lab, the head lr is 10x larger than the base lr. The field lr is 1e-4. In custom-model field experiments, the head lr multiplier is reduced to 1. BatchNorm running stats are also locked. All experiments include warm-up, cosine lr decay, automatic mixed precision and gradient clipping to a norm of 1.0. Whereas lab experiments are trained for up to 30 epochs (with a 7-epoch patience), field experiments do not implement early stopping. Checkpoints are selected by the highest validation macro-F1: lab validation for lab training and target-field validation for field fine-tuning.

## 3. Results and experimental protocol

### 3.1 Protocol and uncertainty

Nine configurations are trained with seeds 42, 0 and 1, giving 27 runs. An RTX 5060 Laptop 8GB was used. Custom and binary models were trained using an RTX 3050 Ti Laptop 4GB, running PyTorch 2.11 and CUDA 12.8. Seed 42 is exclusively used to train custom models. The validation macro-F1 metric is used to decide which model to keep. Model testing is undertaken independently and outputs both metrics and predictions. Configuration and hash information for split and exclusion files is recorded to provide audit capability. Set proportions are static. Decisions relating to optimal proportion are not informed by the test set.

We supply both top-1 accuracy and macro-F1 metrics, with macro-F1 calculated over classes present in the evaluation ground truth. Predictions for classes not included within the evaluation ground truth are still deemed incorrect relative to the actual class. 95% confidence intervals are generated by resampling test images through bootstrapping (1000 iterations). To create paired difference confidence intervals, 2000 iterations (seed 0) are run, re-sampling identical test-image identifiers for each model. Pairing is maintained. The displayed confidence intervals illustrate inter-image variability rather than that arising from differing seeds. During model checkpointing, the validation labels are used. These are also incorporated within the labelled adaptation budget.

### 3.2 Multiclass transfer and ablations

**Table 2. Three-seed multiclass benchmark.** PlantDoc test macro-F1, mean ± sample standard deviation (SD); n=102. Augmentation, segmentation and field adaptation are all implemented using ResNet-50. For each of these techniques the relevant learning rate and training resource allocation were set.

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

ResNet has a high lab F1 score (0.987±0.004), whereas that for field images is much lower at 0.227±0.021. Although various interventions help to close this performance difference, it cannot be fully closed. Table 2 includes the library EfficientNet-B0 baseline; Table 3 evaluates our separately trained custom implementation.

**Table 3. Custom B0 multiclass ablations, seed 42.** Lab n=2,852, field n=102. A refers to strong augmentation but not background replacement. F is trained on 90 field-mapped images and validated on 20. Field validation was conducted for recipe selection.

| Variant         | Lab accuracy | Field accuracy | Field macro-F1 |
| --------------- | -----------: | -------------: | -------------: |
| Custom baseline |        0.999 |          0.235 |          0.181 |
| A               |        0.998 |          0.255 |          0.204 |
| F               |        0.979 |          0.324 |          0.302 |
| A + S           |        0.995 |          0.353 |          0.306 |
| A + S + F       |        0.967 |          0.353 |          0.343 |
| A + F, selected |        0.976 |          0.402 |          0.407 |

The validation-selected A+F model has an F1 score of 0.407 (0.300, 0.483) and so has an F1 improvement of +0.226 (0.119, 0.317) over the baseline. Compared to the F model only, there is an improvement of +0.105 (0.005, 0.196). There is also an improvement of +0.064 (-0.028, 0.157) on A+S+F but this does not provide a consistent segmentation disadvantage. Furthermore, the selected custom model does not exceed the historical ResNet 10% seed-42 result (F1 0.428) and performs similarly to its three-seed mean (0.405). Thus, although it has improved upon the baseline, it is not always the best-performing model.

### 3.3 Binary field adaptation

**Table 4. Original binary campaign, seed 42.** F and A+F individually tune themselves on 10% of the training and validation data of each row. The numbers of training and validation data are PlantDoc 209/46, Pathology 1,307/284 and Cassava 1,500/323, following relevant filtering. Baseline and A are trained and validated on Leaves 3,150/676. All test images are analysed.

| Field test set (n) | Baseline F1 |  A F1 |  F F1 | A+F F1 [95% CI]      | A+F acc. |
| ------------------ | ----------: | ----: | ----: | -------------------- | -------: |
| PlantDoc (236)     |       0.560 | 0.752 | 0.882 | 0.897 [0.859, 0.939] |    0.903 |
| Pathology (2,795)  |       0.643 | 0.643 | 0.938 | 0.956 [0.947, 0.964] |    0.967 |
| Cassava (3,210)    |       0.519 | 0.209 | 0.714 | 0.759 [0.736, 0.782] |    0.894 |

A+F vs. baseline shows F1 improvements of +0.337 [0.260, 0.412], +0.313 [0.293, 0.332] and +0.239 [0.211, 0.268]. Relative to F, these are +0.015 [−0.027, 0.060], +0.017 [0.007, 0.027] and +0.045 [0.020, 0.070]. Adaptation is largely responsible for performance enhancement. There is mixed support for an additional benefit from augmentation. Following adaptation, lab accuracy falls from 0.984 to 0.932/0.858/0.925. Thus, improvements can occur in the target domain at the expense of lab performance.

**Table 5. Binary models trained only on lab images.** Macro-F1, seed 42. Various models are used as backbones. Batch/lr for ViT follows that given in Section 2.3. There is no field-specific fine-tuning. The DTD-augmented row is contrasted against the equivalent ResNet-50 baseline.

| Model                                | Leaves | PlantDoc | Pathology | Cassava |
| ------------------------------------ | -----: | -------: | --------: | ------: |
| Custom B0 baseline                   |  0.984 |    0.560 |     0.643 |   0.519 |
| Custom B0 + segmentation             |  0.951 |    0.737 |     0.613 |   0.484 |
| ViT-B/16                             |  0.975 |    0.438 |     0.457 |   0.468 |
| ResNet-50 baseline                   |  0.979 |    0.780 |     0.696 |   0.464 |
| ResNet-50 + heavy augmentation + DTD |  0.963 |    0.764 |     0.784 |   0.496 |

**Table 6. Corrected-scheduler field-only sweep.** Target test macro-F1, seed 42. Each run starts from the original custom B0 lab checkpoint and is evaluated on the corresponding held-out field test set. Numbers for training and validation sets for 5/10/20% are PlantDoc 112/29, 209/46, 405/81; Pathology 657/144, 1,307/284, 2,609/562; Cassava 752/163, 1,500/323, 2,997/644. The sub-samples are proportionally divided according to initial class distribution. Rounding has been used to give sample sizes that are roughly proportional to the initial divisions.

| Target field test set |    5% |   10% |   20% |
| --------------------- | ----: | ----: | ----: |
| PlantDoc              | 0.853 | 0.871 | 0.890 |
| Pathology             | 0.935 | 0.946 | 0.953 |
| Cassava               | 0.707 | 0.747 | 0.756 |

In contrast to the original algorithm, the improved algorithm waits for a successful update before progressing through the schedule. The improved algorithm also logs missed updates. Training continues until at least 15 epochs and 300 successful optimizer updates have been completed. The accepted PlantDoc 5% and 10% runs completed 301 and 305 successful updates, respectively; the remaining runs completed 359–2,797. The optimal checkpoint is identified via validation and this can occur prior to the last update. Table 6 forms a distinct experiment from Table 4. Furthermore, the improved 10% experiments cannot be directly compared to the historic ablations in Table 4. As such, neither the proportions of training and validation data nor the number of successful updates is fixed and so this is not a like-for-like computation comparison.

Full CIs, class-wise results, cross-target generalisation, accepted run IDs and validation information can be found in `tables_multiclass.md` and `tables_binary.md`. Interrupted, superseded and under-budget attempts are excluded from the accepted sweep.

## 4. Discussion and conclusions

### 4.1 What transfers, and what fails?

**Field labels are the strongest intervention in this study.** Adaptation leads to a large boost in macro-F1 compared to the lab-only setting. This suggests that models can learn target-specific visual and category information. However, it does not show which of these was learnt. Compared with F alone, A+F gives a smaller gain on PlantDoc and a larger gain on Cassava; the PlantDoc paired confidence interval includes zero. Although the corrected few-shot curve increases across the fractions, validation-subset size and training compute also vary, so not all improvements can be directly linked to additional training data.

**Augmentation is not uniformly beneficial.** Custom A improves PlantDoc F1 to 0.752 (from 0.560) and reduces Cassava to 0.209 (from 0.519). Separate results show that ResNet with DTD-intensive data augmentation gives a PlantDoc F1 of 0.764 (from 0.780), 0.784 (from 0.696) for Pathology and 0.496 (from 0.464) for Cassava. The paired F1 difference confidence intervals support improvements on Pathology and Cassava, while the PlantDoc interval includes zero. The data augmentation alters geometry, colours, blurring and backdrops simultaneously. Consequently, it is not possible to isolate the impact of replacing backdrops.

**Removing the background can also remove information.** Segmentation is beneficial for binary PlantDoc but detrimental for Pathology and Cassava F1 and affects laboratory accuracy. The green background classification may be used to either keep or remove material, and can include hypopigmented regions. Multi-class A+S and A+S+F are component ablations. Further investigations could include exploring improved foreground segmentation (for example, the as yet untested SAM method), hand-labelled data on mask quality and/or region-sensitive guidance. We have not assessed whether these are advantageous.

**Transformer pretraining does not ensure transfer.** Binary ViT achieves 0.975 lab F1 but under-performs in the field (0.438/0.457/0.468). It predicts diseased for 45/46, 283/284 and all 323 PlantDoc, Pathology and Cassava validation images, respectively; these predictions are not necessarily correct. Such mostly-diseased outputs reflect a biased transfer issue. While crop and species adaptation and training may both be involved, further experimentation is required to ascertain which. Furthermore, given that Cassava’s test set is largely composed of diseased samples, it is unsurprising that high accuracy can occur alongside poor macro-F1.

### 4.2 What does Grad-CAM establish?

**Table 7. Binary Grad-CAM energy inside a colour-threshold leaf mask.** The same fixed sample of eight healthy and eight diseased test images per dataset was selected using sampling seed 0 (n=16 per dataset) and evaluated across models. Mask area gives the expected in-mask energy under a uniform heatmap. The balanced sample does not represent the test-set class distribution.

| Dataset   | Mask area | Baseline |   A+F |
| --------- | --------: | -------: | ----: |
| PlantDoc  |     0.740 |    0.660 | 0.763 |
| Pathology |     0.989 |    0.987 | 0.987 |
| Cassava   |     0.703 |    0.734 | 0.772 |

Adapted PlantDoc and Cassava have increased average intra-mask focus. However, Pathology has an extensive mask and limited differentiating ability. Grad-CAM heatmaps provide coarse class-specific attribution and are neither lesion labels nor evidence of causal inference [7]. Both accurate and inaccurate predictions are shown in Figure 1. Whilst visually appropriate focus can occur, this does not always result in accurate predictions.

![PlantDoc binary A+F examples: one correct and one incorrect diseased-leaf prediction, with the saved Grad-CAM overlay. Examples illustrate behaviour rather than estimate population performance.](figures/combined_binary_examples.png){width=90%}

### 4.3 Data validity and scope

Cleaning is integral in data analysis. Every figshare image (19,012 of 19,012) has an identical pHash match in PlantVillage, so the figshare set is very likely derived from it. However, matching pHash values cannot conclusively confirm that images are the same, that they have been incorporated into the dataset and/or that they can be directly compared to values in PlantVillage. Within a lab and field setting a pHash comparison was undertaken and identified one PlantDoc training image which was also present on figshare. Note, however, that this does not fully establish that there is no data leakage between datasets.

PlantDoc has an exclusion list that removes 16 train/validation copies; its test partition remains unchanged. Ten duplicate images have discrepant annotations. Binary training data excludes 24 Pathology images (23 train and 1 validation), together with 2 Cassava train duplicates. The Cassava duplicate pair also keeps the original test annotation. Actual total numbers are: 13,019/2,794/2,795 for Pathology train/validation/test and 14,975/3,210/3,210 for Cassava.

Plain-background leaves generate pHash-colliding pairs of visually distinct leaves. We removed 781 unverified leaf exclusions. No verified exclusions exist for Leaves. Of those examined, 61 pairs were found to be distinct. Additionally, there are as yet unverified inter-split intra-lab candidate pairs. Thus we have analysed (not fully generalised) data from frozen, incompletely reviewed splits. Completing duplicate review and rebuilding splits with duplicate-group-aware splitting would require retraining and reporting a new benchmark. The current results should not be treated as results on those newly cleaned splits.

### 4.4 Conclusions, reproducibility and demonstration

Lab and field results can sometimes differ. Our system, which utilises image augmentation and field adaptation, outperforms a purely lab-based system. High lab-based results do not always translate into high field-based ones. Individual analyses were carried out on image augmentation, background removal and the transformer model. Despite good binary results, it is still not certain that our system will successfully identify new diseases and crops. Our multi-class model delivers an F1 score in the field of 0.407. By comparison, a field-adapted ResNet had a score of 0.428 for seed 42 and an average score across 3 separate seeds of 0.405.

The original multiclass benchmark used three training seeds. Single initialisation seeds were used to train both the custom and binary models. Image bootstrapping does not quantify variation between initialisation seeds and so multiple training runs are still required. Comparisons are limited by the small multiclass test set, incomplete duplicate review, label noise, and collection and crop/species shifts. Different batch and training methods are also applied. Grad-CAM can be used for visual inspection. An approximate leaf segmentation was applied in our quantitative localisation study. Taken together, these factors impact our analysis of model enhancements.

In addition to settings, outputs, hash values and run titles, code for the network and its pre-processing along with splitting and training and testing is also provided. Alongside each run there is specific configuration. System and training / checkpoint validation assists in ensuring appropriate implementation.

Gradio not only allows for checkpoints to be loaded but also offers an option to overlay a Grad-CAM image analysis. There are multi-class checkpoints which analyse peppers, potatoes and tomatoes and recognise 15 different disease and healthy classes. Binary checkpoints classify leaf images as healthy or diseased. Neither checkpoint type provides validated unknown-input rejection or calibrated probabilities. Both successful and unsuccessful examples of the models’ predictions are given and discussed. This is by no means perfect for confirming a genuine diagnostic tool.

## 5. Statement of individual contributions

| Member          | Contributions                                                                                                                                                                                                                                                                                                                   |
| :-------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Ariaan Ghatate  | Repository and training/evaluation pipeline; smoke test and cross-platform data loader; PlantDoc leakage exclusions and frozen splits; historical multiclass benchmark (nine configurations, three seeds); analysis scripts, report tables and figures; first report draft; video slide deck.                                   |
| Bhavpreet Singh | Dataset download, preprocessing and duplicate review; self-implemented EfficientNet-B0 and the combined pipeline with its ablations; binary campaign (ResNet-50, DTD augmentation, ViT-B/16, segmentation); corrected-scheduler few-shot sweep; binary Grad-CAM analysis; results and discussion sections; code-review package. |
| Arnav Samdyan   | Review of the final results, checking every reported number against the saved run outputs; report length and layout; video deck edits and its demo segment; code-review package documentation and run configurations; Gradio demo in the video.                                                                                 |

\clearpage

## 6. Statement on AI use

Our proposal committed to using AI assistants "for boilerplate code, debugging, and plotting" and not "to choose experiments, interpret results, or write the analysis". This section documents AI assistance for the final submission. Summary:

| Who       | Tool               | Used for                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                             | Not used for / human check                                                                                                                                                                        |
| --------- | ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Team      | Claude             | Finding candidate datasets; drafting the proposal                                                                                                                                                                                                                                                                                                                                                                                                                                                                    | Dataset facts checked against sources; text edited                                                                                                                                                |
| Ariaan    | Claude Code (Opus) | Repository skeleton generated from the proposal (package layout, configs transcribing the proposal's experiment list, training/eval loops, docs); smoke-test script; Windows-portable file names in the data loader; PlantDoc train/test leakage exclusion; running the experiment configs and filling result tables/figures; first draft of Sections 1–2 and the result tables of this report; trimming the report for length; layout, figures and numbers of the video slide deck (`reports/presentation.pptx`) | Experiment list fixed by the proposal; combined-model recipe chosen by the team (D10); Section 3 interpretation and Section 4 written by the team; all code covered by unit tests and reviewed    |
| Bhavpreet | Codex              | Data setup and debugging, consolidated download script, mask previews; summarising newly pushed repository changes and completed versus remaining work                                                                                                                                                                                                                                                                                                                                                               | Tests, checks on downloaded data, visual spot checks; duplicate/label review done by hand; progress summaries checked against commits, files and the project plan; priorities decided by the team |
| Arnav     | Claude Code (Opus) | Checking the final results in Tables 2–7 against the saved run outputs; README for the code package; design and content depth check                                                                                                                                                                                                                                                                                                                                                                                 | Report and slide deck work; debugging and cross-checking done by hand                                                                                                                             |

**Sample interactions** (verbatim prompts unless marked as representative; responses summarised):

* Ariaan → Claude Code: *"based on the project proposal in this folder create a skeleton for this github
  repository. Accuracy to the proposal is most important. Explain design/structural choices"* →
  generated the package, configs and docs; each configuration cites the proposal sentence it implements.
* Ariaan → Claude Code: *"pull the latest changes to the git repo. what has been done? by who? what is the logical
  next step for me to implement? what are the most important things I need to review?"* → proposed a detailed outline for the M1 smoke test; running it exposed that PlantDoc could not be prepared on Windows (illegal, case-colliding and over-long file names),
  which it fixed in the loader.
* Ariaan → Claude Code: *"I am going to sleep. Run those 4 commands as I specified earlier. If you encounter an error, fix it, keep running, then tell me in the morning what went wrong and EXACTLY what you did to fix the error. When one command finishes save the results and automatically start the next one without my input. When I prompt you tomorrow morning, give me a detailed explanation of everything that happened."* → ran the Stage 1–2 configs, added the PlantDoc leakage exclusion after finding 16 train/val near-duplicates of test images.
* Arnav → Claude Code: *"Review PR #3"* → ran the tests, checked every number in Tables 2–7 against the saved run outputs, and flagged that the video deck left no time for the demo and that forced page breaks could push the report past six pages.
* Bhavpreet → Codex (representative prompt): *"Give me the commands to download the data from Kaggle."* → provided commands for setting up Kaggle access and downloading the project datasets; downloaded data were checked before use.
* Bhavpreet → Codex (representative prompt): *"How do I fix this error that I am getting?"* (with the error message supplied) → suggested debugging steps and code or environment fixes; fixes were checked by rerunning the affected commands and inspecting the output.
* Bhavpreet → Codex (representative prompt): *"What new changes were pushed to the repository?"*
  → summarised recent commits and changed files so the team could review the latest updates; the summary was checked against the Git history and diffs.
* Bhavpreet → Codex (representative prompt): *"What has been done so far, and what is left to do?"* → summarised completed work and outstanding tasks against the project plan; the team checked the status against the code, saved outputs and documentation and decided the next priorities.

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
19. Project source: https://github.com/fangedShadow/Plant-Leaf-Disease-classifier
20. A. Kirillov et al. Segment Anything. ICCV 2023. https://arxiv.org/abs/2304.02643 (implemented as an option; not used in reported runs)

\clearpage

## Supplementary figures (outside the six-page main report)

\renewcommand{\thefigure}{S\arabic{figure}}
\setcounter{figure}{0}

![Historical multiclass lab-to-field macro-F1, mean and SD across seeds 42, 0 and 1.](figures/gap_multiclass.png){width=95%}

![Historical multiclass few-shot results; the zero-shot point uses the ResNet-50 lab baseline.](figures/fewshot_multiclass.png){width=85%}

\clearpage

![Historical multiclass PlantDoc Grad-CAM comparison on a fixed seeded sample; explanations concern the predicted class, including errors.](figures/gradcam_compare_plantdoc.png){width=100%}
