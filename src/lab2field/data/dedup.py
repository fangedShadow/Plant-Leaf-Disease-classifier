"""Near-duplicate detection with perceptual hashes.

Two uses, both from the proposal's data plan:

1. "Before training, we will check whether the two given datasets overlap with PlantVillage,
   since many Kaggle leaf datasets are drawn from it."  (lab set vs. PlantVillage)
2. Leakage checks between our own train and test splits of the same dataset.

A 64-bit pHash supplies candidate matches across resizing and JPEG re-encoding.
Even distance zero can match different leaves. Verify RGB pixels or inspect the pair
before calling it a duplicate or excluding it from an experiment.
"""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.ndimage import gaussian_filter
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
    """Closest candidate per image in A, provided its Hamming distance is <= threshold."""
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


def leakage_candidates(frame: pd.DataFrame, threshold: int = 6, workers: int = 8) -> pd.DataFrame:
    """All cross-split pHash candidates, with RGB verification and a review decision.

    An identical pHash is not proof: different leaves on the same background can collide.
    Only identical decoded RGB pixels are automatically confirmed. Foreground SSIM ranks
    the remaining pairs for visual review; it never decides whether to exclude an image.
    Priority is test > validation > training; split assignments are never changed.
    """
    import imagehash

    def signature(path):
        with Image.open(REPO_ROOT / path) as source:
            rgb = ImageOps.exif_transpose(source).convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            phash = int(str(imagehash.phash(rgb, hash_size=8)), 16)
        return phash, digest

    with ThreadPoolExecutor(workers) as pool:
        signatures = list(tqdm(pool.map(signature, frame["path"]), total=len(frame), desc="RGB + phash"))
    hashes = np.array([s[0] for s in signatures], dtype=np.uint64)
    candidates = []
    for reference, lower in (("test", ["train", "val"]), ("val", ["train"])):
        ia = np.flatnonzero(frame["split"].eq(reference))
        ib = np.flatnonzero(frame["split"].isin(lower))
        # Keep ALL candidate pairs, including a second match that the nearest-only
        # diagnostic can hide. Chunking avoids a dataset-sized distance matrix.
        for start in range(0, len(ia), 256):
            d = hamming_matrix(hashes[ia[start:start + 256]], hashes[ib])
            a, b = np.nonzero(d <= threshold)
            candidates.extend((int(ib[j]), int(ia[start + i]), int(d[i, j])) for i, j in zip(a, b, strict=True))

    @lru_cache(maxsize=256)
    def features(i):
        with Image.open(REPO_ROOT / frame.iloc[i].path) as source:
            x = np.asarray(ImageOps.exif_transpose(source).convert("RGB").resize((96, 96)), dtype=np.float32) / 255
        mean = gaussian_filter(x, (1.5, 1.5, 0))
        var = np.maximum(gaussian_filter(x * x, (1.5, 1.5, 0)) - mean * mean, 0)
        mask = (x.max(-1) - x.min(-1) > .08) & (x.max(-1) > .12)
        return x, mean, var, mask

    def score(candidate):
        i, j, distance = candidate
        a, b = frame.iloc[i], frame.iloc[j]
        _, sha = signatures[i]
        _, ref_sha = signatures[j]
        x, ux, vx, mx = features(i)
        y, uy, vy, my = features(j)
        cov = gaussian_filter(x * y, (1.5, 1.5, 0)) - ux * uy
        ssim = ((2 * ux * uy + .01**2) * (2 * cov + .03**2)
                / ((ux * ux + uy * uy + .01**2) * (vx + vy + .03**2)))
        # Avoid letting a shared plain grey background dominate the review ranking.
        mask = mx | my
        similarity = float(ssim[mask].mean() if mask.sum() > 100 else ssim.mean())
        return [a.image_id, a.split, a.label, a.path, b.image_id, b.split, b.label, b.path,
                distance, sha, ref_sha, similarity, "duplicate" if sha == ref_sha else "unconfirmed",
                "identical_pixels" if sha == ref_sha else "unconfirmed"]

    columns = ["image_id", "split", "label", "path", "reference_image_id", "reference_split",
               "reference_label", "reference_path", "hamming", "pixel_sha256", "reference_pixel_sha256",
               "foreground_ssim", "decision", "verification"]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(tqdm(pool.map(score, candidates), total=len(candidates), desc="verify pairs"))
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["foreground_ssim", "image_id", "reference_image_id"], ascending=[False, True, True]).reset_index(drop=True)


def apply_pair_review(pairs: pd.DataFrame, reviewed: pd.DataFrame) -> pd.DataFrame:
    """Apply explicit visual decisions, rejecting stale or unrelated review rows."""
    keys = ["image_id", "reference_image_id", "pixel_sha256", "reference_pixel_sha256"]
    if not set(keys + ["decision"]).issubset(reviewed.columns):
        raise ValueError("Review CSV must retain pair IDs, pixel SHA256 columns and decision")
    if reviewed.duplicated(keys[:2]).any():
        raise ValueError("Repeated pair in review CSV")
    lookup = {tuple(row[k] for k in keys): i for i, row in pairs.iterrows()}
    out = pairs.copy()
    for _, row in reviewed.iterrows():
        key = tuple(row[k] for k in keys)
        if key not in lookup:
            raise ValueError("Review pair is stale, changed, or absent from current candidates")
        decision = str(row["decision"])
        if decision not in {"duplicate", "different", "unconfirmed"}:
            raise ValueError("Review decision must be duplicate, different, or unconfirmed")
        i = lookup[key]
        if out.at[i, "verification"] == "identical_pixels":
            if decision == "different":
                raise ValueError("Cannot mark identical decoded pixels as different")
            continue
        verification = "visual_review" if decision != "unconfirmed" else "unconfirmed"
        out.loc[i, ["decision", "verification"]] = [decision, verification]
    return out


def leakage_exclusions(pairs: pd.DataFrame) -> pd.DataFrame:
    """Exclude only pixel-identical or explicitly reviewed duplicate pairs.

    For test/train or test/val pairs, drop the train/val copy. For val/train
    pairs, drop the train copy. Test images and source files are never deleted.
    """
    confirmed = pairs[pairs["decision"].eq("duplicate")].copy()
    if not confirmed.empty:
        valid = ((confirmed["reference_split"].eq("test") & confirmed["split"].isin(["train", "val"]))
                 | (confirmed["reference_split"].eq("val") & confirmed["split"].eq("train")))
        if not valid.all() or not confirmed["verification"].isin(["identical_pixels", "visual_review"]).all():
            raise ValueError("Exclusions need verified pairs with priority test > val > train")
    confirmed["priority"] = confirmed["reference_split"].map({"test": 0, "val": 1})
    confirmed = confirmed.sort_values(["priority", "hamming"]).drop_duplicates("image_id")
    return confirmed[["image_id", "split", "label", "hamming", "reference_image_id",
                      "reference_split", "reference_label", "verification", "pixel_sha256",
                      "reference_pixel_sha256"]].reset_index(drop=True)
