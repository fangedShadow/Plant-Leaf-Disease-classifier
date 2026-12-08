"""PyTorch dataset over the fixed splits, in a task's label space."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

from lab2field.config import REPO_ROOT
from lab2field.data.label_maps import LabelMap
from lab2field.data.registry import get_spec
from lab2field.data.splits import load_exclusions, load_splits, select
from lab2field.data.transforms import IMAGENET_MEAN, RandomBackground
from lab2field.segmentation import apply_mask, get_mask
from lab2field.utils import get_logger

log = get_logger()

FILL_COLORS = {
    "mean": tuple(int(round(255 * m)) for m in IMAGENET_MEAN),
    "black": (0, 0, 0),
    "white": (255, 255, 255),
}


@dataclass
class FrameStats:
    dataset: str
    split: str
    total: int       # rows in the split (after any few-shot fraction)
    mapped: int      # rows that map into the task's label space
    excluded: int    # rows dropped because their label has no counterpart
    used: int = -1   # rows actually used (< mapped only when a debug image limit is set)
    leakage_excluded: int = 0  # train/val rows skipped as near-duplicates of test images

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def limit_images(frame: pd.DataFrame, max_images: int | None, seed: int = 0) -> pd.DataFrame:
    """Deterministic subset of at most ``max_images`` rows for smoke tests.

    Classes are taken round-robin (one image per class in turn, in a seeded random order), so a
    tiny subset still covers as many classes as possible. This balances classes; it does not keep
    the split's class proportions, so never report metrics from a limited run.
    """
    if not max_images or len(frame) <= max_images:
        return frame
    shuffled = frame.sample(frac=1.0, random_state=seed)
    rank = shuffled.groupby("target").cumcount().to_numpy()
    order = np.lexsort((np.arange(len(shuffled)), rank))
    return shuffled.iloc[order[:max_images]].reset_index(drop=True)


def load_task_frame(dataset: str, split: str, label_map: LabelMap, splits_dir: str = "data/splits",
                    fraction: float | None = None, max_images: int | None = None,
                    seed: int = 0) -> tuple[pd.DataFrame, FrameStats]:
    """Rows of ``dataset``/``split`` with an integer ``target`` column in ``label_map``'s space.

    ``max_images`` (smoke tests only, from ``debug.max_images_per_split``) caps the rows returned.
    """
    spec = get_spec(dataset)
    df = select(load_splits(dataset, splits_dir), split, fraction)
    leaked = 0
    if split != "test":  # train/val near-duplicates of test images (check_overlap.py --write-exclude)
        drop = df["image_id"].astype(str).isin(load_exclusions(dataset, splits_dir))
        leaked = int(drop.sum())
        df = df[~drop]
        if leaked:
            log.info("%s/%s: %d images skipped as near-duplicates of test images", dataset, split, leaked)
    df = df.assign(target=label_map.map_series(dataset, df["label"], spec.is_multilabel))
    mapped = df.dropna(subset=["target"]).astype({"target": int}).reset_index(drop=True)
    used = limit_images(mapped, max_images, seed)
    stats = FrameStats(dataset, split, len(df), len(mapped), len(df) - len(mapped), len(used), leaked)
    if stats.excluded:
        log.info("%s/%s: %d of %d images have no %s class and are excluded",
                 dataset, split, stats.excluded, stats.total, label_map.name)
    if len(used) < len(mapped):
        log.warning("%s/%s: debug limit, using %d of %d images", dataset, split, len(used), len(mapped))
    return used, stats


class LeafDataset(Dataset):
    """Images + task targets, with optional background removal (Fix 2) or random backgrounds (Fix 1)."""

    def __init__(self, frame: pd.DataFrame, transform, segmentation: dict | None = None,
                 random_background: RandomBackground | None = None,
                 random_background_mask_method: str = "color_threshold",
                 return_path: bool = False):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform
        self.seg = segmentation if (segmentation and segmentation.get("enabled")) else None
        self.random_background = random_background
        self.rb_mask_method = random_background_mask_method
        self.return_path = return_path
        if self.seg and self.random_background:
            log.warning("Segmentation removes the background, so random backgrounds are turned off for this dataset")
            self.random_background = None

    def __len__(self) -> int:
        return len(self.frame)

    @property
    def targets(self) -> np.ndarray:
        return self.frame["target"].to_numpy()

    def load_pil(self, idx: int) -> Image.Image:
        row = self.frame.iloc[idx]
        img = Image.open(REPO_ROOT / row["path"]).convert("RGB")
        if self.seg:
            mask = get_mask(row["path"], self.seg.get("method", "color_threshold"), self.seg.get("masks_dir"), img)
            img = apply_mask(img, mask, FILL_COLORS[self.seg.get("fill", "mean")])
        elif self.random_background is not None and row.get("domain", "lab") == "lab":
            # Only lab images: their plain backgrounds give clean masks. Field rows (mix mode) keep
            # their real backgrounds.
            mask = get_mask(row["path"], self.rb_mask_method, None, img)
            img = self.random_background(img, mask)
        return img

    def __getitem__(self, idx: int):
        img = self.load_pil(idx)
        x = self.transform(img) if self.transform else img
        y = torch.tensor(int(self.frame.at[idx, "target"]), dtype=torch.long)
        if self.return_path:
            return x, y, self.frame.at[idx, "path"]
        return x, y
