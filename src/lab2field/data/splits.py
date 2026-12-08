"""Read the fixed splits created by dataset_loader.py for training and evaluation.

Split creation lives in the root loader. This module only reads and selects rows.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from lab2field.config import resolve_path


def split_path(name: str, splits_dir: str | Path = "data/splits") -> Path:
    return resolve_path(splits_dir) / f"{name}.csv"


def load_splits(name: str, splits_dir: str | Path = "data/splits") -> pd.DataFrame:
    path = split_path(name, splits_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run python dataset_loader.py --datasets {name}")
    return pd.read_csv(path, keep_default_na=False, na_values={"fewshot_q": [""]})


def exclude_path(name: str, splits_dir: str | Path = "data/splits") -> Path:
    """Optional list of train/val images to skip (written by check_overlap.py --write-exclude)."""
    return resolve_path(splits_dir) / f"{name}_exclude.csv"


def load_exclusions(name: str, splits_dir: str | Path = "data/splits") -> set[str]:
    path = exclude_path(name, splits_dir)
    if not path.exists():
        return set()
    return set(pd.read_csv(path)["image_id"].astype(str))


def select(df: pd.DataFrame, split: str, fraction: float | None = None) -> pd.DataFrame:
    """Rows of one split, optionally restricted to the nested few-shot subset."""
    out = df[df["split"] == split]
    if fraction is not None and fraction < 1.0:
        if split == "test":
            raise ValueError("Few-shot fractions apply to train/val only; the test split is always used in full")
        out = out[out["fewshot_q"] < fraction]
    return out.reset_index(drop=True)
