import numpy as np
import pandas as pd
import pytest
from PIL import Image

from lab2field.data.dedup import apply_pair_review, leakage_candidates, leakage_exclusions
from lab2field.metrics import classification_metrics
from lab2field.segmentation import apply_mask, color_threshold_mask


def test_macro_f1_averages_only_present_classes():
    # 3 classes exist in the model, only 0 and 1 occur in this (field) test set.
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 2, 1, 1])  # one prediction into the absent class 2
    m = classification_metrics(y_true, y_pred, ["a", "b", "c"], n_boot=200)
    assert m["accuracy"] == 0.75
    assert m["classes_present"] == ["a", "b"]
    assert m["macro_f1"] == pytest.approx(5 / 6)
    lo, hi = m["macro_f1_ci95"]
    assert lo <= m["macro_f1"] <= hi
    assert m["per_class"]["c"]["n_predicted"] == 1
    assert np.array(m["confusion_matrix"]).sum() == 4


def test_color_threshold_finds_the_leaf(make_leaf):
    img = make_leaf(lesion=True)
    mask = color_threshold_mask(img)
    truth = np.any(np.asarray(img) != 200, axis=-1)
    iou = (mask & truth).sum() / (mask | truth).sum()
    assert iou > 0.9  # lesion inside the leaf is kept (holes filled)
    out = np.asarray(apply_mask(img, mask, (0, 0, 0)))
    assert (out[~mask] == 0).all()
    assert color_threshold_mask(np.full((64, 64, 3), 128, np.uint8)).all()


def test_duplicate_review_preserves_false_hash_matches_and_protects_test_val(tmp_path):
    # All solid-colour images have the same pHash, but different RGB pixels.
    rows = []
    for name, split, colour in (("test", "test", "red"), ("a", "train", "red"),
                                ("b", "train", "green"), ("v", "val", "blue"),
                                ("c", "train", "blue"), ("v2", "val", "red")):
        path = tmp_path / f"{name}.png"
        Image.new("RGB", (64, 64), colour).save(path)
        rows.append(dict(image_id=name, split=split, label=name, path=str(path)))
    pairs = leakage_candidates(pd.DataFrame(rows), workers=1)
    false_match = pairs.query("image_id == 'b' and reference_image_id == 'test'")
    assert len(false_match) == 1 and false_match.iloc[0].hamming == 0
    assert false_match.iloc[0].decision == "unconfirmed"
    out = leakage_exclusions(pairs)
    assert set(out.image_id) == {"a", "v2", "c"}  # ALL copies, including val/train leakage
    assert set(out.query("reference_split == 'val'").image_id) == {"c"}
    assert not out.split.eq("test").any()
    assert set(out.verification) == {"identical_pixels"}

    review = false_match.copy()
    review["decision"] = "different"
    reviewed = apply_pair_review(pairs, review)
    assert set(leakage_exclusions(reviewed).image_id) == {"a", "v2", "c"}
    review["decision"] = "duplicate"  # explicit visual confirmation, e.g. a re-encoded photograph
    assert "b" in set(leakage_exclusions(apply_pair_review(pairs, review)).image_id)
    review["pixel_sha256"] = "stale image contents"
    with pytest.raises(ValueError, match="stale"):
        apply_pair_review(pairs, review)
