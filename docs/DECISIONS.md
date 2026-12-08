# Decisions and open questions

This file records places where the proposal leaves something open, or where the data forced a choice. Each entry says what the skeleton currently does and whether the team still has to confirm it.

| # | Topic | Status |
|---|---|---|
| D1 | Multi-class cross-domain testing only on PlantDoc | Forced by data |
| D2 | DINOv2 weights are not ImageNet weights | **Team to confirm** |
| D3 | EfficientNet variant | B0 selected |
| D4 | Train/val/test instead of train/test | Default chosen |
| D5 | PlantDoc: official test split, drop spider-mites class | Default chosen |
| D6 | Multi-label Plant Pathology images | Default chosen |
| D7 | Field fine-tuning: `finetune` vs. `mix` | Both implemented |
| D8 | Background source for random-background augmentation | **Team to choose** |
| D9 | Lesion vs. background without lesion masks | Default chosen |
| D10 | Combined-model recipe | Candidate implemented; validation pending |
| D11 | Demo framework | Default chosen |
| D12 | Image pre-resizing | Default chosen |

---

**D1. Multi-class cross-domain testing only on PlantDoc.** The figshare lab set has 15 pepper/potato/tomato classes. Plant Pathology (apple) and Cassava have no class in common with it. They are therefore scored only in the binary task, and the multi-class task is tested on the 12 PlantDoc classes that map (`configs/label_maps/multiclass.yaml`).

**D2. DINOv2 weights.** The proposal says "all initialized from ImageNet weights". Official DINOv2 weights are self-supervised on LVD-142M, not ImageNet. Options:
(a) keep `vit_base_patch14_dinov2.lvd142m` and state the exception in the report (current default);
(b) use only ViT-B/16 (ImageNet-21k→1k) as the transformer, since the proposal says "ViT-B/16 *or* DINOv2".

**D3. EfficientNet variant.** The proposal says "EfficientNet" without a size. The skeleton uses `efficientnet_b0.ra_in1k` (5.3M params, native 224 px). B3/B4 are closer to ResNet-50 in compute but were trained at larger input sizes.

**D4. Validation split.** The proposal says "a fixed train/test split per dataset". We also carve a validation split out of train (15% of the dataset), because checkpoint selection and early stopping need held-out data that is not the test set.

**D5. PlantDoc split.** We keep the authors' `test/` folder as test, so our numbers are comparable to Singh et al. (2020), and carve val from `train/`. The 2-image `Tomato two spotted spider mites leaf` folder exists only in `train/` and is not one of the paper's 27 classes, so it is dropped.

**D6. Multi-label Plant Pathology images.** For the binary task, an image maps if all its labels land in the same task class. That is always true in practice: `healthy` never co-occurs with a disease. Splits stratify on the full label combination; combinations with fewer than 6 images are pooled.

**D7. Field data: fine-tune vs. mix.** Stage 2 of the proposal says "fine-tuning on a small share (5–20%) of field images", and the abstract says "mixing in a small amount of field data". `field_data.mode: finetune` (start from the lab baseline, train on the field subset) is the default. `mode: mix` (lab + field subset from ImageNet) is available. Model selection for `finetune` uses the same-fraction field val subset (`val_source: field`), which is realistic: if you only have 5% labelled field data, you only have 5% for validation too.

**D8. Random-background source.** The proposal lists "random backgrounds" but not where they come from. Field val/test images must never be used. See `data/backgrounds/README.md` for options.

**D9. Lesion vs. background.** None of the datasets has lesion masks. The quantitative proxy is `cam_in_leaf`: the share of Grad-CAM energy inside the leaf mask, compared with the leaf's share of the image. Lesion focus is judged qualitatively from overlays.

**D10. Combined model.** The candidate uses self-implemented EfficientNet-B0, heavy augmentation,
color-threshold segmentation, and separate 10% field fine-tuning. Random-background replacement
is disabled because segmentation removes backgrounds. Compare the architecture-only baseline,
lab-only combination and component ablations using validation before freezing the final recipe.
Implementation, local commands and final evaluation protocol: `EXPERIMENTS.md`, Combined model.

**D11. Demo framework.** The proposal names no framework. The skeleton uses Gradio (`demo/app.py`) because image upload, label output and heatmap output are each one line.

**D12. Pre-resizing.** `dataset_loader.py` downscales every image so its short side is at most 320 px. Several sources are multi-megapixel (Leaves: 7.3 GB for ~4.5k images; Plant Pathology: 16 GB), and the models see 224 px crops anyway. Use `--short-side 0` to keep the originals.
