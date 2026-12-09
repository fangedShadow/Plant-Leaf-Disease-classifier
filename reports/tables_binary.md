### Main results (test splits; 95% bootstrap CI)

| Model | leaves_binary acc | leaves_binary macro-F1 | cassava acc | cassava macro-F1 | plant_pathology_2021 acc | plant_pathology_2021 macro-F1 | plantdoc acc | plantdoc macro-F1 |
|---|---|---|---|---|---|---|---|---|
| EfficientNet-B0 (self-implemented) | 0.984 [0.973, 0.993] | 0.984 [0.973, 0.993] | 0.791 [0.777, 0.804] | 0.519 [0.501, 0.537] | 0.670 [0.653, 0.689] | 0.643 [0.624, 0.662] | 0.623 [0.564, 0.682] | 0.560 [0.492, 0.627] |
| Field_only (10% cassava) | 0.957 [0.941, 0.972] | 0.957 [0.941, 0.972] | 0.896 [0.885, 0.907] † | 0.714 [0.686, 0.738] † | 0.440 [0.421, 0.459] | 0.439 [0.421, 0.458] | 0.631 [0.568, 0.691] | 0.579 [0.521, 0.643] |
| Field_only (10% plant_pathology_2021) | 0.956 [0.938, 0.970] | 0.956 [0.938, 0.970] | 0.876 [0.864, 0.886] | 0.514 [0.496, 0.534] | 0.955 [0.947, 0.962] † | 0.938 [0.928, 0.949] † | 0.712 [0.657, 0.767] | 0.620 [0.550, 0.689] |
| Field_only (10% plantdoc) | 0.957 [0.942, 0.972] | 0.957 [0.942, 0.972] | 0.724 [0.707, 0.740] | 0.544 [0.525, 0.562] | 0.776 [0.761, 0.791] | 0.566 [0.545, 0.587] | 0.890 [0.852, 0.928] † | 0.882 [0.839, 0.922] † |
| No_segmentation (10% cassava) | 0.925 [0.904, 0.947] | 0.924 [0.903, 0.947] | 0.894 [0.883, 0.904] † | 0.759 [0.736, 0.782] † | 0.690 [0.673, 0.707] | 0.669 [0.651, 0.686] | 0.775 [0.720, 0.826] | 0.754 [0.693, 0.809] |
| No_segmentation (10% plant_pathology_2021) | 0.858 [0.833, 0.885] | 0.856 [0.830, 0.884] | 0.875 [0.863, 0.886] | 0.558 [0.535, 0.583] | 0.967 [0.960, 0.973] † | 0.956 [0.947, 0.964] † | 0.801 [0.742, 0.847] | 0.754 [0.687, 0.812] |
| No_segmentation (10% plantdoc) | 0.932 [0.913, 0.950] | 0.932 [0.913, 0.950] | 0.726 [0.710, 0.741] | 0.566 [0.546, 0.584] | 0.863 [0.851, 0.876] | 0.831 [0.816, 0.847] | 0.903 [0.864, 0.945] † | 0.897 [0.859, 0.939] † |
| No_segmentation_lab | 0.975 [0.963, 0.987] | 0.975 [0.963, 0.987] | 0.210 [0.197, 0.224] | 0.209 [0.196, 0.223] | 0.708 [0.690, 0.725] | 0.643 [0.624, 0.663] | 0.754 [0.699, 0.809] | 0.752 [0.695, 0.805] |

n per test set: leaves_binary/test = 676, cassava/test = 3210, plant_pathology_2021/test = 2795, plantdoc/test = 236. † the model saw a few labelled images from this dataset's *train* split.

### Difference to EfficientNet-B0 (self-implemented) on field test sets (paired bootstrap, 2000 resamples)

| Model | Set | Δ accuracy [95% CI] | Δ macro-F1 [95% CI] |
|---|---|---|---|
| Field_only (10% cassava) | cassava | +0.105 [+0.092, +0.120] | +0.194 [+0.165, +0.224] |
| Field_only (10% plant_pathology_2021) | cassava | +0.085 [+0.073, +0.097] | -0.005 [-0.029, +0.020] |
| Field_only (10% plantdoc) | cassava | -0.067 [-0.084, -0.050] | +0.025 [+0.001, +0.048] |
| No_segmentation (10% cassava) | cassava | +0.103 [+0.087, +0.119] | +0.239 [+0.211, +0.268] |
| No_segmentation (10% plant_pathology_2021) | cassava | +0.084 [+0.072, +0.097] | +0.038 [+0.010, +0.069] |
| No_segmentation (10% plantdoc) | cassava | -0.065 [-0.084, -0.045] | +0.046 [+0.021, +0.072] |
| No_segmentation_lab | cassava | -0.581 [-0.603, -0.559] | -0.310 [-0.332, -0.287] |
| Field_only (10% cassava) | plant_pathology_2021 | -0.231 [-0.250, -0.210] | -0.203 [-0.222, -0.183] |
| Field_only (10% plant_pathology_2021) | plant_pathology_2021 | +0.284 [+0.265, +0.303] | +0.296 [+0.275, +0.315] |
| Field_only (10% plantdoc) | plant_pathology_2021 | +0.106 [+0.081, +0.130] | -0.077 [-0.105, -0.049] |
| No_segmentation (10% cassava) | plant_pathology_2021 | +0.020 [-0.003, +0.040] | +0.027 [+0.006, +0.046] |
| No_segmentation (10% plant_pathology_2021) | plant_pathology_2021 | +0.296 [+0.277, +0.315] | +0.313 [+0.293, +0.332] |
| No_segmentation (10% plantdoc) | plant_pathology_2021 | +0.193 [+0.174, +0.212] | +0.189 [+0.169, +0.208] |
| No_segmentation_lab | plant_pathology_2021 | +0.037 [+0.019, +0.056] | +0.000 [-0.020, +0.020] |
| Field_only (10% cassava) | plantdoc | +0.008 [-0.059, +0.076] | +0.019 [-0.066, +0.103] |
| Field_only (10% plant_pathology_2021) | plantdoc | +0.089 [+0.025, +0.157] | +0.060 [-0.029, +0.146] |
| Field_only (10% plantdoc) | plantdoc | +0.267 [+0.199, +0.331] | +0.322 [+0.250, +0.400] |
| No_segmentation (10% cassava) | plantdoc | +0.153 [+0.076, +0.225] | +0.194 [+0.106, +0.278] |
| No_segmentation (10% plant_pathology_2021) | plantdoc | +0.178 [+0.106, +0.250] | +0.194 [+0.099, +0.285] |
| No_segmentation (10% plantdoc) | plantdoc | +0.280 [+0.208, +0.352] | +0.337 [+0.260, +0.412] |
| No_segmentation_lab | plantdoc | +0.131 [+0.051, +0.208] | +0.192 [+0.109, +0.273] |

### Per-class F1 on cassava/test (support = test images of the class)

| Class | support | EfficientNet-B0 (self-implemented) | Field_only (10% cassava) | Field_only (10% plant_pathology_2021) | Field_only (10% plantdoc) | No_segmentation (10% cassava) | No_segmentation (10% plant_pathology_2021) | No_segmentation (10% plantdoc) | No_segmentation_lab |
|---|---|---|---|---|---|---|---|---|---|
| healthy | 387 | 0.16 | 0.49 | 0.10 | 0.26 | 0.58 | 0.18 | 0.30 | 0.18 |
| diseased | 2823 | 0.88 | 0.94 | 0.93 | 0.83 | 0.94 | 0.93 | 0.83 | 0.24 |

### Number of cassava/test test images predicted as each class

| Class | support | EfficientNet-B0 (self-implemented) | Field_only (10% cassava) | Field_only (10% plant_pathology_2021) | Field_only (10% plantdoc) | No_segmentation (10% cassava) | No_segmentation (10% plant_pathology_2021) | No_segmentation (10% plantdoc) | No_segmentation_lab |
|---|---|---|---|---|---|---|---|---|---|
| healthy | 387 | 410 | 260 | 54 | 808 | 422 | 105 | 873 | 2716 |
| diseased | 2823 | 2800 | 2950 | 3156 | 2402 | 2788 | 3105 | 2337 | 494 |

### Per-class F1 on plant_pathology_2021/test (support = test images of the class)

| Class | support | EfficientNet-B0 (self-implemented) | Field_only (10% cassava) | Field_only (10% plant_pathology_2021) | Field_only (10% plantdoc) | No_segmentation (10% cassava) | No_segmentation (10% plant_pathology_2021) | No_segmentation (10% plantdoc) | No_segmentation_lab |
|---|---|---|---|---|---|---|---|---|---|
| healthy | 694 | 0.54 | 0.45 | 0.91 | 0.26 | 0.59 | 0.93 | 0.76 | 0.49 |
| diseased | 2101 | 0.74 | 0.43 | 0.97 | 0.87 | 0.75 | 0.98 | 0.90 | 0.79 |

### Number of plant_pathology_2021/test test images predicted as each class

| Class | support | EfficientNet-B0 (self-implemented) | Field_only (10% cassava) | Field_only (10% plant_pathology_2021) | Field_only (10% plantdoc) | No_segmentation (10% cassava) | No_segmentation (10% plant_pathology_2021) | No_segmentation (10% plantdoc) | No_segmentation_lab |
|---|---|---|---|---|---|---|---|---|---|
| healthy | 694 | 1323 | 2162 | 671 | 155 | 1400 | 703 | 884 | 913 |
| diseased | 2101 | 1472 | 633 | 2124 | 2640 | 1395 | 2092 | 1911 | 1882 |

### Per-class F1 on plantdoc/test (support = test images of the class)

| Class | support | EfficientNet-B0 (self-implemented) | Field_only (10% cassava) | Field_only (10% plant_pathology_2021) | Field_only (10% plantdoc) | No_segmentation (10% cassava) | No_segmentation (10% plant_pathology_2021) | No_segmentation (10% plantdoc) | No_segmentation_lab |
|---|---|---|---|---|---|---|---|---|---|
| healthy | 90 | 0.39 | 0.43 | 0.43 | 0.85 | 0.68 | 0.65 | 0.87 | 0.73 |
| diseased | 146 | 0.73 | 0.73 | 0.81 | 0.91 | 0.83 | 0.86 | 0.92 | 0.77 |

### Number of plantdoc/test test images predicted as each class

| Class | support | EfficientNet-B0 (self-implemented) | Field_only (10% cassava) | Field_only (10% plant_pathology_2021) | Field_only (10% plantdoc) | No_segmentation (10% cassava) | No_segmentation (10% plant_pathology_2021) | No_segmentation (10% plantdoc) | No_segmentation_lab |
|---|---|---|---|---|---|---|---|---|---|
| healthy | 90 | 57 | 63 | 30 | 86 | 77 | 43 | 93 | 126 |
| diseased | 146 | 179 | 173 | 206 | 150 | 159 | 193 | 143 | 110 |

### Grad-CAM: share of heatmap energy inside the colour-threshold leaf mask

| Model | Test set | n | cam_in_leaf | leaf_area | difference | cam_in_leaf (correct) | cam_in_leaf (wrong) |
|---|---|---|---|---|---|---|---|
| EfficientNet-B0 (self-implemented) | cassava | 16 | 0.734 | 0.703 | +0.031 | 0.784 | 0.670 |
| EfficientNet-B0 (self-implemented) | plant_pathology_2021 | 16 | 0.987 | 0.989 | -0.002 | 0.990 | 0.981 |
| EfficientNet-B0 (self-implemented) | plantdoc | 16 | 0.660 | 0.740 | -0.080 | 0.754 | 0.565 |
| Field_only (10% cassava) | cassava | 16 | 0.734 | 0.703 | +0.032 | 0.758 | 0.683 |
| Field_only (10% plant_pathology_2021) | plant_pathology_2021 | 16 | 0.997 | 0.989 | +0.009 | 0.997 | — |
| Field_only (10% plantdoc) | plantdoc | 16 | 0.757 | 0.740 | +0.018 | 0.747 | 0.800 |
| No_segmentation (10% cassava) | cassava | 16 | 0.772 | 0.703 | +0.069 | 0.811 | 0.686 |
| No_segmentation (10% plant_pathology_2021) | plant_pathology_2021 | 16 | 0.987 | 0.989 | -0.001 | 0.989 | 0.974 |
| No_segmentation (10% plantdoc) | plantdoc | 16 | 0.763 | 0.740 | +0.023 | 0.763 | 0.763 |
| No_segmentation_lab | cassava | 16 | 0.780 | 0.703 | +0.078 | 0.750 | 0.803 |
| No_segmentation_lab | plant_pathology_2021 | 16 | 0.984 | 0.989 | -0.004 | 0.988 | 0.979 |
| No_segmentation_lab | plantdoc | 16 | 0.735 | 0.740 | -0.004 | 0.660 | 0.959 |

leaf_area is what a uniform heatmap would score. Same seeded images for every model; — = no wrong predictions among them.

### Images and epochs per run

| Model | train images | val images | train/val skipped (test near-duplicates) | epochs run | best epoch |
|---|---|---|---|---|---|
| EfficientNet-B0 (self-implemented) | 3150 | 676 | 0 | 30 | 25 |
| Field_only (10% cassava) | 1500 | 323 | 0 | 15 | 8 |
| Field_only (10% plant_pathology_2021) | 1307 | 284 | 2 | 15 | 5 |
| Field_only (10% plantdoc) | 209 | 46 | 0 | 24 | 14 |
| No_segmentation (10% cassava) | 1500 | 323 | 0 | 15 | 14 |
| No_segmentation (10% plant_pathology_2021) | 1307 | 284 | 2 | 15 | 10 |
| No_segmentation (10% plantdoc) | 209 | 46 | 0 | 24 | 13 |
| No_segmentation_lab | 3150 | 676 | 0 | 27 | 20 |

### Binary validation and training record (seed 42; separate from test)

Field validation uses the same nested 10% subsets: PlantDoc 46, Plant Pathology 284, Cassava 323; lab validation uses 676 images. Minutes sum epoch durations and exclude evaluation and any preceding lab training.

| Run | Epochs | Best epoch | Minutes | Lab val F1 | PlantDoc val F1 | Pathology val F1 | Cassava val F1 |
|---|---|---|---|---|---|---|---|
| `baseline_efficientnet_b0_custom_binary_seed42` | 30 | 25 | 10.22 | 0.981 | 0.732 | 0.637 | 0.499 |
| `ablation_no_seg_lab_binary_seed42` | 27 | 20 | 12.08 | 0.982 | 0.507 | 0.663 | 0.254 |
| `ablation_field_only_binary_plantdoc_10pct_seed42` | 24 | 14 | 0.75 | 0.961 | 0.924 | 0.491 | 0.537 |
| `ablation_no_seg_binary_plantdoc_10pct_seed42` | 24 | 13 | 0.94 | 0.933 | 0.927 | 0.835 | 0.572 |
| `ablation_field_only_binary_plant_pathology_2021_10pct_seed42` | 15 | 5 | 2.33 | 0.951 | 0.635 | 0.966 | 0.530 |
| `ablation_no_seg_binary_plant_pathology_2021_10pct_seed42` | 15 | 10 | 3.04 | 0.876 | 0.586 | 0.976 | 0.523 |
| `ablation_field_only_binary_cassava_10pct_seed42` | 15 | 8 | 2.71 | 0.939 | 0.673 | 0.458 | 0.752 |
| `ablation_no_seg_binary_cassava_10pct_seed42` | 15 | 14 | 3.58 | 0.916 | 0.588 | 0.668 | 0.781 |

### A + F minus matched field-only model: test macro-F1 (2,000 paired resamples; seed 0)

| Dataset | A + F − baseline [95% CI] | A + F − F [95% CI] |
|---|---|---|
| PlantDoc | +0.337 [+0.260, +0.412] | +0.015 [-0.027, +0.060] |
| Plant Pathology | +0.313 [+0.293, +0.332] | +0.017 [+0.007, +0.027] |
| Cassava | +0.239 [+0.211, +0.268] | +0.045 [+0.020, +0.070] |

### Additional binary single-fix test comparisons (seed 42)

| Test set | n | Baseline F1 | Segmentation F1 [95% CI] | ViT-B/16 F1 [95% CI] |
|---|---|---|---|---|
| Leaves | 676 | 0.984 | 0.951 [0.933, 0.966] | 0.975 [0.962, 0.987] |
| PlantDoc | 236 | 0.560 | 0.737 [0.681, 0.791] | 0.438 [0.391, 0.488] |
| Plant Pathology | 2,795 | 0.643 | 0.613 [0.594, 0.631] | 0.457 [0.444, 0.471] |
| Cassava | 3,210 | 0.519 | 0.484 [0.468, 0.500] | 0.468 [0.465, 0.471] |

### Accepted corrected-scheduler few-shot sweep (seed 42)

Supersedes earlier field-only sweep runs for the 5/10/20% curve. Historical combined-model and ablation tables above remain a separate campaign with the original scheduler. AMP skip counts and optimizer updates cover the full run, not just the best epoch. Val F1 below uses the common post-training 10% validation subset; checkpoint selection uses the configured field fraction.

| Run | Train n | Checkpoint val n | Epochs | Best epoch | Successful updates | AMP skips | Target test accuracy [95% CI] | Target test F1 [95% CI] | Target val F1 |
|---|---|---|---|---|---|---|---|---|---|
| `ablation_field_only_scheduler_checked_binary_plantdoc_05pct_seed42` | 112 | 29 | 45 | 16 | 301 | 14 | 0.860 [0.814, 0.907] | 0.853 [0.805, 0.900] | 0.927 |
| `ablation_field_only_scheduler_checked_binary_plantdoc_10pct_seed42` | 209 | 46 | 25 | 21 | 305 | 20 | 0.877 [0.835, 0.919] | 0.871 [0.827, 0.913] | 0.901 |
| `ablation_field_only_scheduler_fixed_binary_plantdoc_20pct_seed42` | 405 | 81 | 15 | 7 | 359 | 16 | 0.898 [0.860, 0.936] | 0.890 [0.847, 0.933] | 0.901 |
| `ablation_field_only_scheduler_fixed_binary_plant_pathology_2021_05pct_seed42` | 657 | 144 | 15 | 11 | 609 | 6 | 0.953 [0.946, 0.961] | 0.935 [0.925, 0.946] | 0.956 |
| `ablation_field_only_scheduler_checked_binary_plant_pathology_2021_10pct_seed42` | 1307 | 284 | 15 | 10 | 1207 | 8 | 0.959 [0.951, 0.966] | 0.946 [0.935, 0.955] | 0.952 |
| `ablation_field_only_scheduler_fixed_binary_plant_pathology_2021_20pct_seed42` | 2609 | 562 | 15 | 5 | 2438 | 7 | 0.964 [0.956, 0.970] | 0.953 [0.943, 0.960] | 0.972 |
| `ablation_field_only_scheduler_fixed_binary_cassava_05pct_seed42` | 752 | 163 | 15 | 13 | 695 | 10 | 0.890 [0.879, 0.900] | 0.707 [0.682, 0.731] | 0.719 |
| `ablation_field_only_scheduler_checked_binary_cassava_10pct_seed42` | 1500 | 323 | 15 | 6 | 1389 | 6 | 0.889 [0.878, 0.900] | 0.747 [0.723, 0.769] | 0.746 |
| `ablation_field_only_scheduler_fixed_binary_cassava_20pct_seed42` | 2997 | 644 | 15 | 5 | 2797 | 8 | 0.895 [0.884, 0.905] | 0.756 [0.735, 0.778] | 0.781 |

### ResNet-50 DTD augmentation: validation only

Lab training uses 3,150 Leaves images, batch 8; field training is disabled. Both variants share evaluation batch 16 and the same 10% field-validation subsets. The DTD variant uses all 47 categories for random-background replacement at probability 0.5, plus the heavy augmentation policy. Its completed test metrics are listed separately below; the validation rows remain unchanged.

| Validation set | n | Standard baseline accuracy | Baseline macro-F1 | DTD augmentation accuracy | DTD augmentation macro-F1 [95% CI] |
|---|---|---|---|---|---|
| leaves_binary | 676 | 0.975 | 0.975 | 0.966 | 0.966 [0.951, 0.978] |
| plantdoc | 46 | 0.717 | 0.659 | 0.630 | 0.626 [0.474, 0.760] |
| plant_pathology_2021 | 284 | 0.803 | 0.718 | 0.838 | 0.808 [0.758, 0.857] |
| cassava | 323 | 0.805 | 0.446 | 0.582 | 0.459 [0.409, 0.514] |

Run: `fix_heavy_aug_binary_seed42`; 14 epochs, best epoch 7, 23.18 summed epoch minutes. Full checkpoint remains in the run folder.

### ResNet-50 DTD augmentation: completed test comparison

Both seed-42 ResNet models train on Leaves only. DTD replacement is part of the full heavy augmentation bundle, so this comparison does not isolate random-background replacement. Best epochs were selected on lab validation before test evaluation.

| Test set | n | Standard accuracy | Standard macro-F1 | DTD accuracy [95% CI] | DTD macro-F1 [95% CI] |
|---|---|---|---|---|---|
| leaves_binary | 676 | 0.979 | 0.979 | 0.963 [0.948, 0.976] | 0.963 [0.948, 0.976] |
| plantdoc | 236 | 0.797 | 0.780 | 0.767 [0.716, 0.818] | 0.764 [0.711, 0.814] |
| plant_pathology_2021 | 2795 | 0.796 | 0.696 | 0.816 [0.801, 0.830] | 0.784 [0.767, 0.799] |
| cassava | 3210 | 0.824 | 0.464 | 0.625 [0.607, 0.642] | 0.496 [0.479, 0.513] |

Paired test macro-F1 differences, DTD augmentation minus standard ResNet: 2,000 resamples over matching image IDs/labels, RNG seed 0. These intervals reflect image sampling, not training-seed variability.

| Field test set | Δ macro-F1 [95% CI] |
|---|---|
| PlantDoc | −0.017 [−0.091, +0.059] |
| Plant Pathology | +0.088 [+0.064, +0.111] |
| Cassava | +0.032 [+0.012, +0.052] |
