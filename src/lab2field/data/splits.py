"""Fixed train/val/test splits, one per dataset.

The proposal: "We will keep one GitHub repo with a fixed train/test split per dataset, so
results from different members are comparable." Splits are generated once with a fixed seed
by ``scripts/make_splits.py`` and **committed** to ``data/splits/<name>.csv``. Nobody
regenerates them after experiments start.

Columns of ``data/splits/<name>.csv``:

    image_id, path, label, split, fewshot_q

``fewshot_q`` (train and val rows only) is a per-class random quantile in [0, 1). The field
fine-tuning fix uses ``split == "train" & fewshot_q < fraction``, so the 5% subset is inside
the 10% subset, which is inside the 20% subset, and every class keeps at least one image.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from lab2field.config import resolve_path
from lab2field.data.registry import DatasetSpec
from lab2field.utils import get_logger

log = get_logger()

SPLIT_COLUMNS = ["image_id", "path", "label", "split", "fewshot_q"]


def stratify_key(labels: pd.Series, min_count: int = 6) -> pd.Series:
    """Stratify by label (or label combination); rare labels are pooled so sklearn can split them."""
    counts = labels.value_counts()
    rare = counts[counts < min_count].index
    return labels.where(~labels.isin(rare), "__rare__")


def _split_off(df: pd.DataFrame, frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (rest, held_out) with ``frac`` of ``df`` held out, stratified when possible."""
    if frac <= 0:
        return df, df.iloc[0:0]
    key = stratify_key(df["label"])
    try:
        rest, held = train_test_split(df, test_size=frac, random_state=seed, stratify=key)
    except ValueError as exc:  # e.g. a pooled "__rare__" group with a single image
        log.warning("Stratified split failed (%s); falling back to a random split", exc)
        rest, held = train_test_split(df, test_size=frac, random_state=seed)
    return rest, held


def add_fewshot_quantiles(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Per (split, class) random quantile in [0, 1) for nested few-shot subsets."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["fewshot_q"] = np.nan
    for split in ("train", "val"):
        part = df[df["split"] == split]
        for _, idx in part.groupby(stratify_key(part["label"], min_count=1)).groups.items():
            idx = np.asarray(idx)
            order = rng.permutation(len(idx))
            df.loc[idx[order], "fewshot_q"] = np.arange(len(idx)) / len(idx)
    return df


def make_splits(index: pd.DataFrame, spec: DatasetSpec, seed: int = 42) -> pd.DataFrame:
    """Assign every indexed image to train / val / test."""
    index = index.reset_index(drop=True)
    val_frac = float(spec.split.get("val", 0.15))
    test_frac = float(spec.split.get("test", 0.15))

    if spec.get("official_test_split"):
        # PlantDoc: keep the authors' test set so our numbers line up with Singh et al. (2020).
        test = index[index["source_split"] == "test"]
        pool = index[index["source_split"] != "test"]
        train, val = _split_off(pool, val_frac, seed)
    else:
        pool, test = _split_off(index, test_frac, seed)
        # val_frac is a share of the whole dataset, so rescale it to the remaining pool
        train, val = _split_off(pool, val_frac / (1.0 - test_frac), seed)

    out = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    out = add_fewshot_quantiles(out.sort_values("image_id").reset_index(drop=True), seed)
    return out[SPLIT_COLUMNS]


def split_path(name: str, splits_dir: str | Path = "data/splits") -> Path:
    return resolve_path(splits_dir) / f"{name}.csv"


def save_splits(df: pd.DataFrame, name: str, splits_dir: str | Path = "data/splits") -> Path:
    path = split_path(name, splits_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, float_format="%.6f")
    return path


def load_splits(name: str, splits_dir: str | Path = "data/splits") -> pd.DataFrame:
    path = split_path(name, splits_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/make_splits.py --datasets {name}")
    return pd.read_csv(path, keep_default_na=False, na_values={"fewshot_q": [""]})


def select(df: pd.DataFrame, split: str, fraction: float | None = None) -> pd.DataFrame:
    """Rows of one split, optionally restricted to the nested few-shot subset."""
    out = df[df["split"] == split]
    if fraction is not None and fraction < 1.0:
        if split == "test":
            raise ValueError("Few-shot fractions apply to train/val only; the test split is always used in full")
        out = out[out["fewshot_q"] < fraction]
    return out.reset_index(drop=True)


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    """Label x split count table (for data/README and sanity checks)."""
    return df.pivot_table(index="label", columns="split", values="image_id", aggfunc="count", fill_value=0)
