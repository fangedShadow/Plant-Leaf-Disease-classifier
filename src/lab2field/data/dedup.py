"""Near-duplicate detection with perceptual hashes.

Two uses, both from the proposal's data plan:

1. "Before training, we will check whether the two given datasets overlap with PlantVillage,
   since many Kaggle leaf datasets are drawn from it."  (lab set vs. PlantVillage)
2. Leakage checks between our own train and test splits of the same dataset.

A 64-bit pHash survives resizing and JPEG re-encoding; Hamming distance <= ~6 is a
near-duplicate. Treat the threshold as something to eyeball on a sample of matched pairs.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from tqdm import tqdm

from lab2field.config import REPO_ROOT

_POPCOUNT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def phash64(path: str | Path) -> int:
    import imagehash

    with Image.open(path) as im:
        h = imagehash.phash(im.convert("RGB"), hash_size=8)
    return int(str(h), 16)


def hash_paths(paths: list[str], workers: int = 8, desc: str = "phash") -> np.ndarray:
    """pHash every path (relative to the repo root). Returns uint64 array."""
    full = [REPO_ROOT / p for p in paths]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        hashes = list(tqdm(pool.map(phash64, full), total=len(full), desc=desc))
    return np.array(hashes, dtype=np.uint64)


def hamming_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Hamming distances between two uint64 hash arrays (len(a) x len(b))."""
    x = np.bitwise_xor(a[:, None], b[None, :])
    return _POPCOUNT[x.view(np.uint8)].reshape(*x.shape, 8).sum(-1, dtype=np.uint8)


def find_near_duplicates(a: np.ndarray, b: np.ndarray, threshold: int = 6, chunk: int = 256) -> pd.DataFrame:
    """All pairs (i, j) with hamming(a[i], b[j]) <= threshold, keeping the closest match for each i."""
    rows = []
    if len(a) == 0 or len(b) == 0:
        return pd.DataFrame(rows, columns=["idx_a", "idx_b", "hamming"])
    for start in tqdm(range(0, len(a), chunk), desc="compare"):
        d = hamming_matrix(a[start:start + chunk], b)
        j = d.argmin(axis=1)
        dist = d[np.arange(len(j)), j]
        for k in np.nonzero(dist <= threshold)[0]:
            rows.append((start + k, int(j[k]), int(dist[k])))
    return pd.DataFrame(rows, columns=["idx_a", "idx_b", "hamming"])


def overlap_report(paths_a: list[str], paths_b: list[str], threshold: int = 6,
                   workers: int = 8) -> tuple[pd.DataFrame, dict]:
    """Match every image in A to its nearest neighbour in B. Returns (pairs, summary)."""
    ha = hash_paths(paths_a, workers, "hash A")
    hb = hash_paths(paths_b, workers, "hash B")
    pairs = find_near_duplicates(ha, hb, threshold)
    pairs["path_a"] = [paths_a[i] for i in pairs["idx_a"]]
    pairs["path_b"] = [paths_b[j] for j in pairs["idx_b"]]
    summary = {
        "n_a": len(paths_a),
        "n_b": len(paths_b),
        "threshold": threshold,
        "n_a_with_match": int(pairs["idx_a"].nunique()),
        "frac_a_with_match": float(pairs["idx_a"].nunique() / max(len(paths_a), 1)),
        "n_exact_hash_matches": int((pairs["hamming"] == 0).sum()),
    }
    return pairs, summary


def split_overlap_report(frame: pd.DataFrame, threshold: int = 6, workers: int = 8) -> tuple[pd.DataFrame, dict]:
    """Check test against train+val, and validation against training; hash each image once."""
    hashes = hash_paths(frame["path"].tolist(), workers)

    def compare(a_split: str, b_splits: list[str]):
        a = frame["split"].eq(a_split).to_numpy()
        b = frame["split"].isin(b_splits).to_numpy()
        paths_a, paths_b = frame.loc[a, "path"].tolist(), frame.loc[b, "path"].tolist()
        pairs = find_near_duplicates(hashes[a], hashes[b], threshold)
        pairs["path_a"] = [paths_a[int(i)] for i in pairs["idx_a"]]
        pairs["path_b"] = [paths_b[int(j)] for j in pairs["idx_b"]]
        pairs["comparison"] = f"{a_split}_vs_{'_'.join(b_splits)}"
        summary = {"n_a": len(paths_a), "n_b": len(paths_b), "threshold": threshold,
                   "n_a_with_match": len(pairs), "frac_a_with_match": len(pairs) / max(len(paths_a), 1),
                   "n_exact_hash_matches": int((pairs["hamming"] == 0).sum())}
        return pairs, summary

    test_pairs, summary = compare("test", ["train", "val"])
    val_pairs, summary["val_vs_train"] = compare("val", ["train"])
    summary["n_split_images_with_match"] = len(test_pairs) + len(val_pairs)
    return pd.concat([test_pairs, val_pairs], ignore_index=True), summary


def leakage_exclusions(frame: pd.DataFrame, threshold: int = 6, workers: int = 8,
                       hashes: np.ndarray | None = None) -> pd.DataFrame:
    """Train/val images that are near-duplicates of *any* test image (the test split is kept).

    Unlike ``split_overlap_report`` (closest match per test image), this lists every train/val
    image within ``threshold`` of some test image, so none of them can be used for training or
    checkpoint selection. Columns: image_id, split, hamming, test_image_id, test_label, label.
    """
    if hashes is None:
        hashes = hash_paths(frame["path"].tolist(), workers)
    test = frame["split"].eq("test").to_numpy()
    rest = ~test
    cols = ["image_id", "split", "label", "hamming", "test_image_id", "test_label"]
    if not test.any() or not rest.any():
        return pd.DataFrame(columns=cols)
    d = hamming_matrix(hashes[rest], hashes[test])  # (n_rest, n_test)
    nearest = d.argmin(axis=1)
    dist = d[np.arange(len(nearest)), nearest]
    hit = dist <= threshold
    rest_rows, test_rows = frame[rest].reset_index(drop=True), frame[test].reset_index(drop=True)
    out = rest_rows.loc[hit, ["image_id", "split", "label"]].reset_index(drop=True)
    out["hamming"] = dist[hit].astype(int)
    out["test_image_id"] = test_rows["image_id"].to_numpy()[nearest[hit]]
    out["test_label"] = test_rows["label"].to_numpy()[nearest[hit]]
    return out[cols]
