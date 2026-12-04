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


def test_portable_relpath_handles_plantdoc_names():
    from dataset_loader import portable_relpath

    assert portable_relpath("test/Bell_pepper leaf/IMG_1629.JPG?1507122477.jpg") == \
        "test/Bell_pepper leaf/IMG_1629.JPG_1507122477.jpg"
    assert portable_relpath('a/b<c>:d"e|f*g' + "\\" + "h.jpg") == "a/b_c__d_e_f_g_h.jpg"
    assert portable_relpath("Tomato_healthy/x.jpg") == "Tomato_healthy/x.jpg"  # unchanged when already safe
    assert portable_relpath("dir./name. ") == "dir/name"
    long_name = "why-are-my-pepper-plants-yellow-" * 6 + ".jpg"
    short = portable_relpath(f"test/Bell_pepper leaf/{long_name}").rsplit("/", 1)[1]
    assert len(short) == 100 and short.endswith(".jpg") and short.startswith("why-are-my-pepper")
    assert portable_relpath(short) == short  # idempotent
    assert portable_relpath(long_name.replace("yellow", "Yellow", 1)) != short  # hash keeps distinct names apart


def test_portable_relpaths_separates_case_only_duplicates():
    from dataset_loader import portable_relpaths

    paths = ["train/Apple rust leaf/car1.jpg", "train/Apple rust leaf/CAR1.jpg", "train/x/a.jpg",
             "test/p/IMG.JPG?1.jpg", "test/p/IMG.JPG_1.jpg", "train/x/A__2.jpg"]
    out = portable_relpaths(paths)
    assert out == ["train/Apple rust leaf/car1__2.jpg", "train/Apple rust leaf/CAR1.jpg", "train/x/a.jpg",
                   "test/p/IMG.JPG_1__2.jpg", "test/p/IMG.JPG_1.jpg", "train/x/A__2.jpg"]
    assert len({p.lower() for p in out}) == len(out)
    assert portable_relpaths(list(reversed(paths))) == list(reversed(out))  # order of the listing does not matter
    assert portable_relpaths(out) == out  # idempotent: Windows export then prepare gives the same IDs
