### Main results (test splits; 95% bootstrap CI)

| Model | plant_leaf_diseases acc | plant_leaf_diseases macro-F1 | plantdoc acc | plantdoc macro-F1 |
|---|---|---|---|---|
| ResNet-50 (baseline) | 0.995 [0.993, 0.998] | 0.985 [0.958, 0.997] | 0.255 [0.176, 0.333] | 0.204 [0.124, 0.268] |
| EfficientNet-B0 | 0.994 [0.991, 0.997] | 0.977 [0.945, 0.995] | 0.265 [0.176, 0.353] | 0.216 [0.139, 0.279] |
| + heavy augmentation | 0.996 [0.994, 0.999] | 0.991 [0.978, 0.998] | 0.353 [0.265, 0.451] | 0.298 [0.219, 0.360] |
| + leaf segmentation | 0.992 [0.988, 0.995] | 0.981 [0.957, 0.995] | 0.382 [0.294, 0.471] | 0.327 [0.249, 0.389] |
| DINOv2 ViT-B/14 | 0.999 [0.998, 1.000] | 0.999 [0.999, 1.000] | 0.373 [0.284, 0.471] | 0.287 [0.208, 0.359] |
| ViT-B/16 | 0.994 [0.991, 0.997] | 0.995 [0.992, 0.997] | 0.363 [0.275, 0.451] | 0.299 [0.207, 0.367] |
| + field fine-tuning (5% plantdoc) | 0.737 [0.719, 0.754] | 0.579 [0.562, 0.595] | 0.343 [0.245, 0.441] † | 0.319 [0.226, 0.389] † |
| + field fine-tuning (10% plantdoc) | 0.734 [0.718, 0.750] | 0.596 [0.573, 0.617] | 0.441 [0.353, 0.539] † | 0.428 [0.321, 0.506] † |
| + field fine-tuning (20% plantdoc) | 0.764 [0.750, 0.779] | 0.627 [0.607, 0.647] | 0.422 [0.333, 0.520] † | 0.401 [0.303, 0.485] † |

n per test set: plant_leaf_diseases/test = 2852, plantdoc/test = 102. † the model saw a few labelled images from this dataset's *train* split.

### Difference to ResNet-50 (baseline) on field test sets (paired bootstrap, 2000 resamples)

| Model | Set | Δ accuracy [95% CI] | Δ macro-F1 [95% CI] |
|---|---|---|---|
| EfficientNet-B0 | plantdoc | +0.010 [-0.078, +0.098] | +0.012 [-0.082, +0.102] |
| + heavy augmentation | plantdoc | +0.098 [+0.000, +0.196] | +0.093 [+0.014, +0.169] |
| + leaf segmentation | plantdoc | +0.127 [+0.029, +0.216] | +0.123 [+0.043, +0.201] |
| DINOv2 ViT-B/14 | plantdoc | +0.118 [+0.020, +0.216] | +0.083 [+0.000, +0.162] |
| ViT-B/16 | plantdoc | +0.108 [+0.010, +0.196] | +0.094 [+0.003, +0.177] |
| + field fine-tuning (5% plantdoc) | plantdoc | +0.088 [-0.010, +0.186] | +0.114 [+0.021, +0.199] |
| + field fine-tuning (10% plantdoc) | plantdoc | +0.186 [+0.088, +0.284] | +0.224 [+0.122, +0.313] |
| + field fine-tuning (20% plantdoc) | plantdoc | +0.167 [+0.059, +0.265] | +0.197 [+0.090, +0.286] |

### Per-class F1 on plantdoc/test (support = test images of the class)

| Class | support | ResNet-50 (baseline) | EfficientNet-B0 | + heavy augmentation | + leaf segmentation | DINOv2 ViT-B/14 | ViT-B/16 | + field fine-tuning (5% plantdoc) | + field fine-tuning (10% plantdoc) | + field fine-tuning (20% plantdoc) |
|---|---|---|---|---|---|---|---|---|---|---|
| Pepper__bell___Bacterial_spot | 9 | 0.29 | 0.15 | 0.74 | 0.35 | 0.56 | 0.57 | 0.56 | 0.62 | 0.59 |
| Pepper__bell___healthy | 8 | 0.40 | 0.42 | 0.78 | 0.84 | 0.59 | 0.44 | 0.67 | 0.78 | 0.80 |
| Potato___Early_blight | 8 | 0.15 | 0.31 | 0.33 | 0.40 | 0.00 | 0.33 | 0.20 | 0.29 | 0.40 |
| Potato___Late_blight | 8 | 0.31 | 0.00 | 0.15 | 0.18 | 0.31 | 0.00 | 0.25 | 0.24 | 0.24 |
| Tomato_Bacterial_spot | 9 | 0.00 | 0.00 | 0.00 | 0.00 | 0.18 | 0.00 | 0.12 | 0.25 | 0.22 |
| Tomato_Early_blight | 9 | 0.43 | 0.34 | 0.33 | 0.40 | 0.48 | 0.44 | 0.43 | 0.40 | 0.38 |
| Tomato_Late_blight | 10 | 0.12 | 0.21 | 0.26 | 0.38 | 0.38 | 0.40 | 0.27 | 0.33 | 0.29 |
| Tomato_Leaf_Mold | 6 | 0.00 | 0.25 | 0.00 | 0.17 | 0.00 | 0.25 | 0.13 | 0.50 | 0.50 |
| Tomato_Septoria_leaf_spot | 11 | 0.39 | 0.41 | 0.61 | 0.48 | 0.40 | 0.50 | 0.46 | 0.53 | 0.52 |
| Tomato__Tomato_YellowLeaf__Curl_Virus | 6 | 0.36 | 0.50 | 0.22 | 0.73 | 0.55 | 0.46 | 0.43 | 0.57 | 0.50 |
| Tomato__Tomato_mosaic_virus | 10 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.18 | 0.31 | 0.43 | 0.17 |
| Tomato_healthy | 8 | 0.00 | 0.00 | 0.15 | 0.00 | 0.00 | 0.00 | 0.00 | 0.20 | 0.22 |

### Number of plantdoc/test test images predicted as each class

| Class | support | ResNet-50 (baseline) | EfficientNet-B0 | + heavy augmentation | + leaf segmentation | DINOv2 ViT-B/14 | ViT-B/16 | + field fine-tuning (5% plantdoc) | + field fine-tuning (10% plantdoc) | + field fine-tuning (20% plantdoc) |
|---|---|---|---|---|---|---|---|---|---|---|
| Pepper__bell___Bacterial_spot | 9 | 5 | 4 | 10 | 8 | 9 | 12 | 9 | 7 | 8 |
| Pepper__bell___healthy | 8 | 2 | 11 | 10 | 11 | 19 | 19 | 13 | 10 | 12 |
| Potato___Early_blight | 8 | 5 | 5 | 4 | 12 | 0 | 4 | 2 | 6 | 7 |
| Potato___Late_blight | 8 | 5 | 0 | 5 | 3 | 5 | 3 | 16 | 9 | 9 |
| Potato___healthy (not in test set) | 0 | 0 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Tomato_Bacterial_spot | 9 | 2 | 1 | 0 | 1 | 2 | 4 | 8 | 7 | 9 |
| Tomato_Early_blight | 9 | 28 | 20 | 15 | 16 | 24 | 18 | 5 | 6 | 7 |
| Tomato_Late_blight | 10 | 23 | 29 | 37 | 22 | 27 | 15 | 12 | 14 | 11 |
| Tomato_Leaf_Mold | 6 | 2 | 2 | 1 | 6 | 1 | 2 | 9 | 10 | 10 |
| Tomato_Septoria_leaf_spot | 11 | 25 | 23 | 12 | 18 | 9 | 17 | 15 | 19 | 16 |
| Tomato_Spider_mites_Two_spotted_spider_mite (not in test set) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Tomato__Target_Spot (not in test set) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Tomato__Tomato_YellowLeaf__Curl_Virus | 6 | 5 | 6 | 3 | 5 | 5 | 7 | 8 | 8 | 10 |
| Tomato__Tomato_mosaic_virus | 10 | 0 | 0 | 0 | 0 | 1 | 1 | 3 | 4 | 2 |
| Tomato_healthy | 8 | 0 | 0 | 5 | 0 | 0 | 0 | 2 | 2 | 1 |

### Grad-CAM: share of heatmap energy inside the colour-threshold leaf mask

| Model | Test set | n | cam_in_leaf | leaf_area | difference | cam_in_leaf (correct) | cam_in_leaf (wrong) |
|---|---|---|---|---|---|---|---|
| ResNet-50 (baseline) | plant_leaf_diseases | 119 | 0.782 | 0.529 | +0.253 | 0.785 | 0.712 |
| ResNet-50 (baseline) | plantdoc | 92 | 0.811 | 0.762 | +0.049 | 0.890 | 0.785 |
| EfficientNet-B0 | plant_leaf_diseases | 119 | 0.636 | 0.529 | +0.108 | 0.644 | 0.353 |
| EfficientNet-B0 | plantdoc | 92 | 0.805 | 0.762 | +0.043 | 0.853 | 0.788 |
| + heavy augmentation | plant_leaf_diseases | 119 | 0.822 | 0.529 | +0.293 | 0.822 | — |
| + heavy augmentation | plantdoc | 92 | 0.857 | 0.762 | +0.095 | 0.927 | 0.824 |
| + leaf segmentation | plant_leaf_diseases | 119 | 0.861 | 0.529 | +0.332 | 0.862 | 0.792 |
| + leaf segmentation | plantdoc | 92 | 0.899 | 0.762 | +0.138 | 0.933 | 0.881 |
| DINOv2 ViT-B/14 | plant_leaf_diseases | 119 | 0.583 | 0.529 | +0.054 | 0.583 | — |
| DINOv2 ViT-B/14 | plantdoc | 92 | 0.788 | 0.762 | +0.026 | 0.818 | 0.772 |
| ViT-B/16 | plant_leaf_diseases | 119 | 0.667 | 0.529 | +0.138 | 0.667 | — |
| ViT-B/16 | plantdoc | 92 | 0.821 | 0.762 | +0.059 | 0.889 | 0.786 |
| + field fine-tuning (5% plantdoc) | plant_leaf_diseases | 119 | 0.785 | 0.529 | +0.256 | 0.822 | 0.725 |
| + field fine-tuning (5% plantdoc) | plantdoc | 92 | 0.867 | 0.762 | +0.105 | 0.946 | 0.829 |
| + field fine-tuning (10% plantdoc) | plant_leaf_diseases | 119 | 0.765 | 0.529 | +0.236 | 0.790 | 0.711 |
| + field fine-tuning (10% plantdoc) | plantdoc | 92 | 0.855 | 0.762 | +0.093 | 0.893 | 0.827 |
| + field fine-tuning (20% plantdoc) | plant_leaf_diseases | 119 | 0.759 | 0.529 | +0.230 | 0.793 | 0.684 |
| + field fine-tuning (20% plantdoc) | plantdoc | 92 | 0.852 | 0.762 | +0.091 | 0.916 | 0.809 |

leaf_area is what a uniform heatmap would score. Same seeded images for every model; — = no wrong predictions among them.

### Images and epochs per run

| Model | train images | val images | train/val skipped (test near-duplicates) | epochs run | best epoch |
|---|---|---|---|---|---|
| ResNet-50 (baseline) | 13308 | 2852 | 0 | 28 | 21 |
| EfficientNet-B0 | 13308 | 2852 | 0 | 18 | 11 |
| + heavy augmentation | 13308 | 2852 | 0 | 30 | 25 |
| + leaf segmentation | 13308 | 2852 | 0 | 30 | 27 |
| DINOv2 ViT-B/14 | 13308 | 2852 | 0 | 30 | 28 |
| ViT-B/16 | 13308 | 2852 | 0 | 16 | 9 |
| + field fine-tuning (5% plantdoc) | 48 | 13 | 0 | 100 | 43 |
| + field fine-tuning (10% plantdoc) | 90 | 20 | 0 | 60 | 51 |
| + field fine-tuning (20% plantdoc) | 173 | 34 | 2 | 30 | 15 |

### Across seeds: mean ± standard deviation over training seeds

| Model | seeds | plant_leaf_diseases acc | plant_leaf_diseases macro-F1 | plantdoc acc | plantdoc macro-F1 |
|---|---|---|---|---|---|
| ResNet-50 (baseline) | 0, 1, 42 | 0.996 ± 0.001 | 0.987 ± 0.004 | 0.275 ± 0.020 | 0.227 ± 0.021 |
| EfficientNet-B0 | 0, 1, 42 | 0.996 ± 0.001 | 0.987 ± 0.009 | 0.278 ± 0.032 | 0.228 ± 0.047 |
| + heavy augmentation | 0, 1, 42 | 0.990 ± 0.010 | 0.980 ± 0.022 | 0.399 ± 0.044 | 0.356 ± 0.056 |
| + leaf segmentation | 0, 1, 42 | 0.989 ± 0.003 | 0.977 ± 0.006 | 0.376 ± 0.011 | 0.305 ± 0.026 |
| DINOv2 ViT-B/14 | 0, 1, 42 | 0.996 ± 0.006 | 0.991 ± 0.011 | 0.386 ± 0.015 | 0.307 ± 0.017 |
| ViT-B/16 | 0, 1, 42 | 0.997 ± 0.002 | 0.995 ± 0.002 | 0.389 ± 0.037 | 0.324 ± 0.024 |
| + field fine-tuning (5% plantdoc) | 0, 1, 42 | 0.724 ± 0.024 | 0.593 ± 0.018 | 0.359 ± 0.015 | 0.338 ± 0.017 |
| + field fine-tuning (10% plantdoc) | 0, 1, 42 | 0.736 ± 0.029 | 0.600 ± 0.033 | 0.415 ± 0.054 | 0.405 ± 0.062 |
| + field fine-tuning (20% plantdoc) | 0, 1, 42 | 0.753 ± 0.029 | 0.622 ± 0.040 | 0.412 ± 0.017 | 0.402 ± 0.013 |
