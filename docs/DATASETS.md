# Datasets

**Owner:** Bhavpreet Singh (downloading, cleaning, mapping labels across datasets).

The proposal pairs two lab-style datasets (given) with three field datasets (new), "so every model is tested on a different kind of image than it was trained on." This file records what each dataset actually contains and how its labels map into our two tasks. Facts marked ✅ were checked against the source on 2026-12-01. Items marked ☐ still need a check after download.

## Summary

| Key | Domain | Images | Classes | Task(s) it serves | Split policy |
|---|---|---|---|---|---|
| `leaves_binary` | lab | 4,502 | 2 | binary (train) | stratified 70/15/15 |
| `plant_leaf_diseases` | lab | 19,012 | 15 | multi-class (train) | stratified 70/15/15 |
| `plantdoc` | field | 2,576 retained; 2,578 source files (2,598 in paper) | 27 | binary + multi-class (test) | official test; 15% of train → val |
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
- ✅ Download inspected locally on 2026-12-02: `leaves_healthy_or_diseased/healthy/` (2,277 images) and `diseased/` (2,225), totaling 4,502. All raw labels map to the binary task without changes.
- ☐ Species list: the regrouped binary folders do not encode species labels.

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

- Local check on 2026-12-02: all 19,012 processed images have an identical 64-bit perceptual hash to an image in the downloaded PlantVillage color set. This supports PlantVillage derivation; folder names differ in punctuation and underscores. Hash equality is not a byte-for-byte identity check. Our class subset, splits, and model protocol still differ from published benchmarks.
- ⚠️ Imbalanced: 50 spider-mite images vs. 3,208 YLCV.

## PlantDoc (`plantdoc`)

- Source: [github.com/pratikkayal/PlantDoc-Dataset](https://github.com/pratikkayal/PlantDoc-Dataset). Paper: Singh et al., CoDS-COMAD 2020 ([arXiv 1911.10317](https://arxiv.org/abs/1911.10317)). Ref [2].
- ✅ Repo layout `{train,test}/<class>/<image>`: 2,342 train + 236 test = 2,578 files. The paper reports 2,598.
- ✅ `train/` has 28 folders. `Tomato two spotted spider mites leaf` (2 images) is not one of the paper's 27 classes and is absent from `test/`, so we drop it (`drop_classes` in `configs/datasets.yaml`). Local processing retained 2,576 images: 2,340 official train and 236 official test, with all 27 classes covered by the binary map.
- ✅ 27 classes, 13 species: 10 healthy, 17 diseased.
- ✅ The official test split is small: 4–12 images per class. **Always report bootstrap CIs.** With the multi-class mapping only 102 test images remain.
- We keep the official test split so our numbers are comparable to Singh et al. Their reference points: InceptionResNetV2 39.87% before and 70.53% after fine-tuning on PlantDoc.
- Local review found duplicate candidates across the official train/test boundary, including visually matching images with conflicting corn disease labels. Preserve the official test split while reviewing training-side exclusions. No final split is published yet; details below.
- ✅ File names are not portable (found 2026-12-03 on Windows). 87 contain characters that are illegal on Windows (`IMG_1629.JPG?1507122477.jpg`), 6 pairs differ only in case (`CAR1.jpg` / `car1.jpg`, different images), and 49 are longer than 100 characters (up to 237). A plain `git clone` fails on Windows. The loader clones without checkout, writes files under portable names, and uses the same mapping (`portable_relpaths` in `dataset_loader.py`) for processed image IDs on every OS: reserved characters → `_`, the second of a case-only pair gets `__2`, and long names become a 91-character prefix + 8-character hash. All 2,576 images are kept. On Windows, use a short `--data-dir` (e.g. `C:/l2f/data`) because paths must stay under 260 characters.

## Plant Pathology 2021, FGVC8 (`plant_pathology_2021`)

- Source: Hugging Face [`timm/plant-pathology-2021`](https://huggingface.co/datasets/timm/plant-pathology-2021) (Apache-2.0), the link in the proposal. Paper: Thapa et al. 2020 ([arXiv 2004.11958](https://arxiv.org/abs/2004.11958)). Ref [3].
- ✅ Parquet shards: train 16,768 + validation 1,864 = 18,632 images (16.1 GB). The competition's test labels are hidden, so we build our own fixed test split from these 18,632.
- ✅ Labels: `complex, frog_eye_leaf_spot, healthy, powdery_mildew, rust, scab`. Some images carry several labels (e.g. `scab frog_eye_leaf_spot`). `dataset_loader.py` stores them space-separated, like the original `train.csv`.
- Binary mapping: `healthy` → healthy, any disease label → diseased. `healthy` never co-occurs with a disease, so every image maps.
- Not in the multi-class task (apple is not a figshare class).

## Cassava Leaf Disease (`cassava`)

- Source: Kaggle competition [`cassava-leaf-disease-classification`](https://www.kaggle.com/c/cassava-leaf-disease-classification). The proposal links a solution repo ([AkashSDas/cassava-leaf-disease-classification](https://github.com/AkashSDas/cassava-leaf-disease-classification)), but the data itself comes from Kaggle. You must accept the competition rules before downloading. Paper: Mwebaze et al. 2019 ([arXiv 1908.02900](https://arxiv.org/abs/1908.02900)). Ref [4].
- ✅ 21,397 labelled training images (`train.csv`: `image_id,label`). The test labels are hidden.
- ✅ Classes: 0 CBB, 1 CBSD, 2 CGM, 3 CMD, 4 Healthy. Heavily imbalanced (CMD is the majority), which is why macro-F1 is a headline metric.
- Binary mapping: Healthy → healthy, the four diseases → diseased.
- Phone photos often carry EXIF rotation; `dataset_loader.py` applies `exif_transpose`.

## PlantVillage (`plantvillage`, overlap check only)

- Source: [github.com/spMohanty/PlantVillage-Dataset](https://github.com/spMohanty/PlantVillage-Dataset), `raw/color` (sparse checkout). Paper: Mohanty et al. 2016 ([arXiv 1604.03169](https://arxiv.org/abs/1604.03169)). Ref [1].
- Not used for training or testing.

## Overlap check results

Completed overlap checks and outstanding checks:

| Check | Images checked | With near-duplicate (pHash ≤ 6) | Notes |
|---|---:|---:|---|
| plant_leaf_diseases vs. PlantVillage | 19,012 vs. 54,305 | 19,012 (100%) | All nearest matches have identical pHash; see `results/overlap/plant_leaf_diseases_vs_plantvillage_summary.json` |
| leaves_binary vs. PlantVillage | 4,502 vs. 54,305 | 22 candidates (0.49%) | No identical pHash matches; visually inspected examples were different leaves, so do not infer PlantVillage overlap from this count |
| Lab vs. field: plantdoc vs. plant_leaf_diseases | 2,576 vs. 19,012 | 1 (0.04%) | One PlantDoc *train* image (`TomatoLateBlightTop.jpg`, Hamming 6); no test image. Cross-domain numbers are not inflated by lab overlap (2026-12-07) |
| Leakage: plantdoc train+val vs. test | 236 vs. 2,340 | 15 test images (6.4%) | 13 identical hashes. 16 train/val images are within the threshold of a test image; **10 of them carry a different label from their test copy** (e.g. tomato vs. potato early blight). They are listed in `<splits_dir>/plantdoc_exclude.csv` (`check_overlap.py --leakage plantdoc --write-exclude`) and skipped for training/validation; the official test split is unchanged (2026-12-07) |
| Leakage: plant_leaf_diseases train+val vs. test | 2,852 vs. 16,160 | 101 test images (3.5%) | 2 identical hashes; PlantVillage photographs the same leaf several times. Affects only the in-domain sanity check; not excluded (2026-12-07) |
| Leakage: plant_pathology_2021 | 18,632 | 12 test candidates; 12 val candidates | December 8 RGB/visual review: 13 pixel-identical pairs plus 11 near-copies. Exclude 23 train and 1 val images; test unchanged. Effective train/val/test: 13,019 / 2,794 / 2,795. |
| Leakage: cassava | 21,397 | 2 test candidates; 0 val candidates | Both visually confirmed as near-copies of test photos. Exclude 2 train images; effective train/val/test: 14,975 / 3,210 / 3,210. One pair has conflicting binary labels; preserve the original test label. |
| Leakage: leaves_binary | 4,502 | 247 test candidates; 234 val candidates | The initial 781 train/val exclusions were based on pHash alone and were withdrawn. All-pairs review finds 6,355 candidate pairs: no identical RGB images; 61 inspected pairs are different leaves; 6,294 remain unconfirmed and retained. Train/val/test remain 3,150 / 676 / 676. This is not a duplicate-free certification. |

Confirmed copies across splits can inflate evaluation. For the new binary campaign, keep the frozen
assignments and use reviewed exclusion lists with priority test > validation > training. The new
`check_overlap.py --write-exclude` verifies identical RGB pixels and accepts explicit visual decisions;
it no longer excludes images merely because pHash distance is small. Unconfirmed candidates stay
available and are counted separately. The completed multi-class campaign's exclusions and metrics
are unchanged. Review workflow and shared files: [split README](../data/splits/README.md).

## Local preparation review (2026-12-02)

Source revisions downloaded for reproducibility:

- PlantDoc: `5467f6012d78d1c446145d5f582da6096f852ae8`.
- PlantVillage: `7b7ecc7e1eaca78107e3affe7cb5abd9427e139a`; 54,305 color images indexed.
- Figshare archive: MD5 verified against `df8ed75712668e43b8e6166b9f97eaea`; 19,012 images across all 15 configured classes.
- Plant Pathology Hugging Face revision: `ce9371685ebc24cf250bd02a8e0f6274b0c775d3`. Extracted metadata contains 18,632 images and 12 label combinations; the binary map covers all of them (4,624 healthy, 14,008 diseased).

The initial diagnostic seed-42 assignments are produced by `dataset_loader.py`
under `data/splits/` (committed since 2026-12-07; see `data/splits/README.md`). Local images and generated review
outputs were cleared on 2026-12-02 for a manual fresh-start test; the counts below
record the earlier run. Duplicate and label review remain pending after reloading.

| Dataset | Tentative train / val / test | Test images with pHash candidate in train+val | Val images with pHash candidate in train |
|---|---|---|---|
| leaves_binary | 3,150 / 676 / 676 | 247 (4 with identical pHash) | 234 (4 with identical pHash) |
| plant_leaf_diseases | 13,308 / 2,852 / 2,852 | 101 (2 with identical pHash) | 71 (3 with identical pHash) |
| plantdoc | 1,989 / 351 / 236 | 15 (13 with identical pHash) | 17 (13 with identical pHash) |
| plant_pathology_2021 | 13,042 / 2,795 / 2,795 | 12 (7 with identical pHash) | 12 (6 with identical pHash) |
| cassava | 14,977 / 3,210 / 3,210 | 2 | 0 |

These are candidate counts at distance <= 6, not verified duplicate counts. Visual spot checks
show both duplicates and false positives, particularly among lab images with similar leaf
silhouettes. Earlier contact sheets and pair CSVs were cleared with the local data
for the manual rerun.

A direct PlantDoc-vs-figshare check found one candidate at pHash distance 6 (no identical
pHash matches). Inspect any regenerated candidate pair before calling it a cross-domain duplicate.

Color-threshold masks were generated for the 19,012 figshare and 2,576 PlantDoc images.
Earlier previews were cleared for the manual rerun. Inspection found masks that
remove leaf tissue or lesions, and field backgrounds that remain inside the mask. Treat
these as initial masks for review, not validated segmentation outputs. No segmentation
settings were tuned on test outcomes.

The earlier local run processed all five benchmark datasets: 66,119 images total. The label/path
and tentative-split integrity checks passed for every dataset; these checks now run
inside `dataset_loader.py`. This does not certify duplicate-free splits or label semantics.

Remaining data work: review label ambiguity for PlantDoc's Tomato Yellow Virus; resolve cross-split candidates;
check lab-to-field duplicates directly; then publish the fixed splits. The
[PlantDoc paper](https://arxiv.org/pdf/1911.10317), Figure 2, calls that class Tomato Yellow
Virus but does not explicitly confirm the longer Yellow Leaf Curl Virus name used in our map.
