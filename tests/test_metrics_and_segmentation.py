import numpy as np

from lab2field.data.dedup import find_near_duplicates, hamming_matrix
from lab2field.metrics import classification_metrics, macro_f1
from lab2field.segmentation import apply_mask, color_threshold_mask


def test_macro_f1_averages_only_present_classes():
    # 3 classes exist in the model, only 0 and 1 occur in this (field) test set.
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 2, 1, 1])  # one prediction into the absent class 2
    m = classification_metrics(y_true, y_pred, ["a", "b", "c"], n_boot=200)
    assert m["accuracy"] == 0.75
    assert m["classes_present"] == ["a", "b"]
    assert m["macro_f1"] == macro_f1(y_true, y_pred, [0, 1])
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


def test_color_threshold_never_blanks_image():
    flat = np.full((64, 64, 3), 128, np.uint8)
    assert color_threshold_mask(flat).all()


def test_hamming_and_duplicates():
    a = np.array([0, 0b1111], dtype=np.uint64)
    b = np.array([0b1, 2**64 - 1], dtype=np.uint64)
    assert hamming_matrix(a, b).tolist() == [[1, 64], [3, 60]]
    pairs = find_near_duplicates(a, b, threshold=3)
    assert pairs[["idx_a", "idx_b", "hamming"]].values.tolist() == [[0, 0, 1], [1, 0, 3]]
