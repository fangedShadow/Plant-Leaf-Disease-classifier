# Notebooks

Use notebooks for exploration and plotting only. Anything that produces a reported number goes
through `scripts/` so it is reproducible from a config.

Suggested notebooks. None exist yet; create them as needed:

| Notebook | Owner | Purpose |
|---|---|---|
| `01_dataset_overview.ipynb` | Bhavpreet | Class counts, image sizes, sample grids per dataset, lab vs. field side by side |
| `02_label_mapping_check.ipynb` | Bhavpreet | Look at mapped PlantDoc images per multi-class label; confirm the TODO(verify) mappings |
| `03_mask_quality.ipynb` | Bhavpreet | Colour-threshold vs. SAM masks on lab and field images |
| `04_baseline_errors.ipynb` | Ariaan | Per-class errors and confusion pairs of the baseline on each field set |
| `05_gradcam_comparison.ipynb` | Arnav | Same images across all models, `cam_in_leaf` distributions |

Clear outputs before committing large notebooks (`jupyter nbconvert --clear-output`).
