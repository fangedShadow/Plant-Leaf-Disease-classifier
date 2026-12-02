import numpy as np
import pandas as pd

from dataset_loader import make_splits
from lab2field.data.registry import get_spec
from lab2field.data.splits import select


def fake_index(n_per_class=(200, 60, 15), source_split=None):
    rows = []
    for c, n in enumerate(n_per_class):
        for i in range(n):
            rows.append({"image_id": f"c{c}/{i}.jpg", "path": f"data/processed/x/images/c{c}/{i}.jpg",
                         "label": f"class_{c}", "source_split": source_split(i) if source_split else ""})
    return pd.DataFrame(rows)


def test_random_split_is_disjoint_stratified_and_deterministic():
    spec = get_spec("cassava")
    idx = fake_index()
    a = make_splits(idx, spec, seed=42)
    b = make_splits(idx, spec, seed=42)
    pd.testing.assert_frame_equal(a, b)
    assert a["image_id"].is_unique and len(a) == len(idx)
    frac = a["split"].value_counts(normalize=True)
    assert abs(frac["test"] - 0.15) < 0.02 and abs(frac["val"] - 0.15) < 0.02
    for _, g in a.groupby("label"):  # every class appears in every split
        assert set(g["split"]) == {"train", "val", "test"}


def test_official_test_split_is_kept():
    spec = get_spec("plantdoc")
    idx = fake_index(source_split=lambda i: "test" if i % 10 == 0 else "train")
    out = make_splits(idx, spec)
    merged = out.merge(idx, on="image_id")
    assert ((merged["split"] == "test") == (merged["source_split"] == "test")).all()


def test_fewshot_subsets_are_nested_and_cover_every_class():
    out = make_splits(fake_index(), get_spec("cassava"))
    s05, s10, s20 = (set(select(out, "train", f)["image_id"]) for f in (0.05, 0.10, 0.20))
    assert s05 < s10 < s20
    sub = select(out, "train", 0.05)
    assert sub["label"].nunique() == 3
    n_train = (out["split"] == "train").sum()
    assert abs(len(s20) / n_train - 0.20) < 0.03
    assert np.isnan(out.loc[out["split"] == "test", "fewshot_q"]).all()
