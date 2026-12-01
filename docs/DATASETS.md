# Datasets

**Owner:** Bhavpreet Singh (downloading, cleaning, mapping labels across datasets).

The proposal pairs two lab-style datasets (given) with three field datasets (new), "so every model is tested on a different kind of image than it was trained on." This file records what each dataset actually contains and how its labels map into our two tasks. Facts marked ✅ were checked against the source on 2026-12-01. Items marked ☐ still need a check after download.

## Summary

| Key | Domain | Images | Classes | Task(s) it serves | Split policy |
|---|---|---|---|---|---|
| `leaves_binary` | lab | 4,502 | 2 | binary (train) | stratified 70/15/15 |
| `plant_leaf_diseases` | lab | 19,012 | 15 | multi-class (train) | stratified 70/15/15 |
| `plantdoc` | field | 2,578 in repo (2,598 in paper) | 27 | binary + multi-class (test) | official test; 15% of train → val |
| `plant_pathology_2021` | field | 18,632 | 6 (multi-label) | binary (test) | stratified on label set 70/15/15 |
| `cassava` | field | 21,397 | 5 | binary (test) | stratified 70/15/15 |

## Which field sets each task can be tested on

| Task | PlantDoc | Plant Pathology 2021 | Cassava |
|---|---|---|---|
| Binary (healthy / diseased) | ✔ all 27 classes | ✔ all 6 classes | ✔ all 5 classes |
| Multi-class (15 lab classes) | ✔ 12 classes (102 test images) | ✘ apple only | ✘ cassava only |

The binary task is the only label space all five datasets share. The figshare lab set covers only pepper, potato and tomato. So **multi-class cross-domain results exist only for PlantDoc**. This follows from the datasets in the proposal; it is not a choice we made.

---

## Leaves Healthy or Diseased (`leaves_binary`)

- Source: Kaggle [`prasanshasatpathy/leaves-healthy-or-diseased`](https://www.kaggle.com/datasets/prasanshasatpathy/leaves-healthy-or-diseased). Ref [5] in the proposal.
- ✅ Two folders (healthy / diseased). 7.3 GB of full-resolution images. The Kaggle description says "more than 4500 images"; the proposal says 4,502.
- ✅ Kaggle says it was built from Chouhan et al. 2019, *A Database of Leaf Images: Practice towards Plant Conservation with Plant Pathology* (Mendeley Data), regrouped into two classes. It is therefore **not** obviously PlantVillage-derived, but we still run the overlap check.
- ⚠️ Its species are different from all three field datasets. Cross-domain binary results therefore combine a species shift with the lab→field shift. Say this in the report.
- ☐ Exact folder names. Update `configs/label_maps/binary.yaml` if they are not `healthy` / `diseased`.
- ☐ Species list and per-class counts after download.

## Plant Leaf Diseases, figshare 2025 (`plant_leaf_diseases`)

- Source: [figshare 30061279](https://figshare.com/articles/dataset/Plant_leaf_diseases_Dataset_zip/30061279), DOI 10.6084/m9.figshare.30061279.v1, CC BY 4.0. Ref [6].
- ✅ One file, `Dataset.zip`, 311,598,883 bytes (297 MiB). MD5 `df8ed75712668e43b8e6166b9f97eaea` is checked by the download script.
- ✅ Layout `Dataset/<class>/<image>.jpg`: 19,012 images, 15 classes.

| Class folder | Images | PlantDoc counterpart |
|---|---:|---|
| Pepper__bell___Bacterial_spot | 997 | Bell_pepper leaf spot |
| Pepper__bell___healthy | 1,478 | Bell_pepper leaf |
| Potato___Early_blight | 1,000 | Potato leaf early blight |
| Potato___Late_blight | 1,000 | Potato leaf late blight |
| Potato___healthy | 152 | (none) |
| Tomato_Bacterial_spot | 2,127 | Tomato leaf bacterial spot |
| Tomato_Early_blight | 1,000 | Tomato Early blight leaf |
| Tomato_Late_blight | 1,909 | Tomato leaf late blight |
| Tomato_Leaf_Mold | 952 | Tomato mold leaf |
| Tomato_Septoria_leaf_spot | 1,771 | Tomato Septoria leaf spot |
| Tomato_Spider_mites_Two_spotted_spider_mite | 50 | (2 train images in PlantDoc, class dropped) |
| Tomato__Target_Spot | 1,404 | (none) |
| Tomato__Tomato_YellowLeaf__Curl_Virus | 3,208 | Tomato leaf yellow virus ☐ |
| Tomato__Tomato_mosaic_virus | 373 | Tomato leaf mosaic virus |
| Tomato_healthy | 1,591 | Tomato leaf |

- ⚠️ These are exactly the PlantVillage pepper/potato/tomato folder names, so this set is very likely drawn from PlantVillage. The overlap check (`scripts/check_overlap.py --a plant_leaf_diseases --b plantvillage`) should confirm it. If it does, the multi-class baseline is effectively "PlantVillage → PlantDoc", the same setting as Mohanty et al.'s 31.4% field result and Singh et al.'s PlantDoc experiments.
- ⚠️ Imbalanced: 50 spider-mite images vs. 3,208 YLCV.

## PlantDoc (`plantdoc`)

- Source: [github.com/pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset). Paper: Singh et al., CoDS-COMAD 2020 ([arXiv 1911.10317](https://arxiv.org/abs/1911.10317)). Ref [2].
- ✅ Repo layout `{train,test}/<class>/<image>`: 2,342 train + 236 test = 2,578 files. The paper reports 2,598.
- ✅ `train/` has 28 folders. `Tomato two spotted spider mites leaf` (2 images) is not one of the paper's 27 classes and is absent from `test/`, so we drop it (`drop_classes` in `configs/datasets.yaml`).
- ✅ 27 classes, 13 species: 10 healthy, 17 diseased.
- ✅ The official test split is small: 4–12 images per class. **Always report bootstrap CIs.** With the multi-class mapping only 102 test images remain.
- We keep the official test split so our numbers are comparable to Singh et al. Their reference points: InceptionResNetV2 39.87% before and 70.53% after fine-tuning on PlantDoc.
- ☐ Some PlantDoc images are web-scraped and may be near-duplicates across train/test: run `check_overlap.py --leakage plantdoc`.

## Plant Pathology 2021, FGVC8 (`plant_pathology_2021`)

- Source: Hugging Face [`timm/plant-pathology-2021`](https://huggingface.co/datasets/timm/plant-pathology-2021) (Apache-2.0), the link in the proposal. Paper: Thapa et al. 2020 ([arXiv 2004.11958](https://arxiv.org/abs/2004.11958)). Ref [3].
- ✅ Parquet shards: train 16,768 + validation 1,864 = 18,632 images (16.1 GB). The competition's test labels are hidden, so we build our own fixed test split from these 18,632.
- ✅ Labels: `complex, frog_eye_leaf_spot, healthy, powdery_mildew, rust, scab`. Some images carry several labels (e.g. `scab frog_eye_leaf_spot`). `prepare_data.py` stores them space-separated, like the original `train.csv`.
- Binary mapping: `healthy` → healthy, any disease label → diseased. `healthy` never co-occurs with a disease, so every image maps.
- Not in the multi-class task (apple is not a figshare class).

## Cassava Leaf Disease (`cassava`)

- Source: Kaggle competition [`cassava-leaf-disease-classification`](https://www.kaggle.com/c/cassava-leaf-disease-classification). The proposal links a solution repo ([AkashSDas/cassava-leaf-disease-classification](https://github.com/AkashSDas/cassava-leaf-disease-classification)), but the data itself comes from Kaggle. You must accept the competition rules before downloading. Paper: Mwebaze et al. 2019 ([arXiv 1908.02900](https://arxiv.org/abs/1908.02900)). Ref [4].
- ✅ 21,397 labelled training images (`train.csv`: `image_id,label`). The test labels are hidden.
- ✅ Classes: 0 CBB, 1 CBSD, 2 CGM, 3 CMD, 4 Healthy. Heavily imbalanced (CMD is the majority), which is why macro-F1 is a headline metric.
- Binary mapping: Healthy → healthy, the four diseases → diseased.
- Phone photos often carry EXIF rotation; `prepare_data.py` applies `exif_transpose`.

## PlantVillage (`plantvillage`, overlap check only)

- Source: [github.com/spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset), `raw/color` (sparse checkout). Paper: Mohanty et al. 2016 ([arXiv 1604.03169](https://arxiv.org/abs/1604.03169)). Ref [1].
- Not used for training or testing.

## Overlap check results

☐ Fill in after running `scripts/check_overlap.py`:

| Check | Images checked | With near-duplicate (pHash ≤ 6) | Notes |
|---|---:|---:|---|
| plant_leaf_diseases vs. PlantVillage | | | |
| leaves_binary vs. PlantVillage | | | |
| Leakage: plantdoc train+val vs. test | | | |
| Leakage: plant_pathology_2021 | | | |
| Leakage: cassava | | | |
| Leakage: leaves_binary | | | |
| Leakage: plant_leaf_diseases | | | |

If a lab set has near-duplicates *within itself* across our train/test split, the in-domain number is inflated. Either drop the duplicates before `make_splits.py` or group them into the same split, and note it here.
