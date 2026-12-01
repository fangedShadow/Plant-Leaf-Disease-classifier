# Demo

**Owner:** Arnav Samdyan. **Proposal goal:** this is part of the *maximum* goal. A user uploads a leaf photo and gets a diagnosis with a Grad-CAM heatmap.

```bash
pip install -e ".[demo]"
python demo/app.py --checkpoint results/runs/<best_field_run>/best.pt
```

- It uses the same eval transform as testing, and removes the background if the run was trained with segmentation.
- It shows the top-3 classes and a Grad-CAM overlay for the top prediction.
- `--share` gives a temporary public Gradio link for the final presentation.

## Examples

`demo/examples/*.jpg` appear as clickable examples. Use only images you took yourself or images from a field dataset's **test** split. Check each dataset's license before adding any to the repo.

## TODO

- [ ] Choose the checkpoint after the combined model is chosen. Use the best macro-F1 on PlantDoc test.
- [ ] Decide which task to show. The binary model works on any crop. The multi-class model only covers pepper, potato and tomato.
- [ ] Optionally show a warning when the top probability is low ("not confident; retake photo").
