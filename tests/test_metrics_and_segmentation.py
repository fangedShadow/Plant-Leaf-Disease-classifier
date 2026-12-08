import numpy as np
import pandas as pd
import pytest

from lab2field.data.dedup import leakage_exclusions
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


def test_leakage_exclusions_lists_every_train_val_copy_of_a_test_image():
    frame = pd.DataFrame({
        "image_id": ["t0", "t1", "a", "b", "c", "d"],
        "split": ["test", "test", "train", "train", "val", "train"],
        "label": ["x", "y", "x", "z", "x", "y"],
        "path": [""] * 6,
    })
    #                  t0      t1        a (=t0)  b (far)  c (~t0)  d (~t1)
    hashes = np.array([0, 0xFFFF0000, 0, 0x0F0F0F0F0F0F, 0b111, 0xFFFF0001], dtype=np.uint64)
    out = leakage_exclusions(frame, threshold=6, hashes=hashes)
    assert out["image_id"].tolist() == ["a", "c", "d"]  # every copy, not just the closest one
    assert out["test_image_id"].tolist() == ["t0", "t0", "t1"]
    assert out["hamming"].tolist() == [0, 3, 1]
