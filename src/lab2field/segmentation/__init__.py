"""Leaf segmentation (Fix 2: remove the background) and mask storage.

Masks are stored as PNGs that mirror the processed image tree:

    data/processed/<dataset>/images/<rel>.jpg  ->  <masks_dir>/<method>/<dataset>/images/<rel>.png

``get_mask`` reads a precomputed mask if present. Colour-threshold masks are cheap, so a
missing one is computed on the fly; SAM masks must be precomputed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from lab2field.config import REPO_ROOT, resolve_path
from lab2field.segmentation.color_threshold import color_threshold_mask

DEFAULT_MASKS_DIR = "data/processed/masks"
METHODS = ("color_threshold", "sam")


def mask_path(image_path: str, method: str, masks_dir: str | Path | None = None) -> Path:
    rel = Path(image_path)
    parts = rel.parts
    if rel.is_absolute() and "processed" in parts:
        rel = Path(*parts[parts.index("processed") + 1:])
    elif parts[:2] == ("data", "processed"):
        rel = Path(*parts[2:])
    return resolve_path(masks_dir or DEFAULT_MASKS_DIR) / method / rel.with_suffix(".png")


def save_mask(mask: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8) * 255).save(path)


def load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as m:
        return np.asarray(m.convert("L")) > 127


def get_mask(image_path: str, method: str = "color_threshold", masks_dir: str | Path | None = None,
             img: Image.Image | None = None) -> np.ndarray:
    """Leaf mask for a processed image (path relative to the repo root)."""
    if method not in METHODS:
        raise ValueError(f"Unknown segmentation method {method!r}; choose from {METHODS}")
    path = mask_path(image_path, method, masks_dir)
    if path.exists():
        mask = load_mask(path)
        if img is None or mask.shape == (img.height, img.width):
            return mask
    if method == "color_threshold":
        if img is None:
            img = Image.open(REPO_ROOT / image_path).convert("RGB")
        return color_threshold_mask(img)
    raise FileNotFoundError(
        f"No {method} mask at {path}. Run: python scripts/precompute_masks.py --method {method} --datasets ...")


def apply_mask(img: Image.Image, mask: np.ndarray, fill: tuple[int, int, int] = (124, 116, 104)) -> Image.Image:
    """Replace background pixels with a constant colour (default: ImageNet mean)."""
    rgb = np.asarray(img.convert("RGB")).copy()
    rgb[~mask] = fill
    return Image.fromarray(rgb)


__all__ = ["METHODS", "apply_mask", "color_threshold_mask", "get_mask", "load_mask", "mask_path", "save_mask"]
