import numpy as np
import pandas as pd

from dataset_loader import make_splits, portable_relpaths
from lab2field.data.registry import get_spec
from lab2field.data.splits import select


def fake_index(n_per_class=(200, 60, 15), source_split=None):
    rows = []
    for c, n in enumerate(n_per_class):
        for i in range(n):
            rows.append({"image_id": f"c{c}/{i}.jpg", "path": f"data/processed/x/images/c{c}/{i}.jpg",
                         "label": f"class_{c}", "source_split": source_split(i) if source_split else ""})
    return pd.DataFrame(rows)


def test_fixed_splits_and_nested_fewshot():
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
    subsets = [select(a, "train", f) for f in (0.05, 0.10, 0.20)]
    s05, s10, s20 = (set(s["image_id"]) for s in subsets)
    assert s05 < s10 < s20
    assert subsets[0]["label"].nunique() == idx["label"].nunique()
    assert np.isnan(a.loc[a["split"] == "test", "fewshot_q"]).all()


def test_official_test_split_is_kept():
    spec = get_spec("plantdoc")
    idx = fake_index(source_split=lambda i: "test" if i % 10 == 0 else "train")
    out = make_splits(idx, spec)
    merged = out.merge(idx, on="image_id")
    assert ((merged["split"] == "test") == (merged["source_split"] == "test")).all()


def test_portable_paths_preserve_unique_image_ids():
    paths = ["train/CAR1.jpg", "train/car1.jpg", "test/IMG.JPG?1.jpg", "test/IMG.JPG_1.jpg",
             "test/" + "long-name-" * 20 + ".jpg"]
    out = portable_relpaths(paths)
    assert all("?" not in p and len(p.rsplit("/", 1)[-1]) <= 100 for p in out)
    assert len({p.lower() for p in out}) == len(out)
    assert portable_relpaths(list(reversed(paths))) == list(reversed(out))
    assert portable_relpaths(out) == out
