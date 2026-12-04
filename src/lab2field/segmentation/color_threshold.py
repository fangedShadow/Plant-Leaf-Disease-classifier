"""Simple colour-threshold leaf mask (proposal: "a simple color-threshold mask").

Leaves, healthy or diseased, are more saturated than the plain grey/white/black backgrounds of
lab photos, and healthy tissue is green. The mask is

    (saturation > max(Otsu(S), s_min) AND value > v_min)  OR  ExG > exg_min

followed by morphological clean-up, hole filling and keeping the largest connected component
(lesions inside the leaf are kept because holes are filled).

This works well on lab images. On field photos with grass, weeds or other leaves behind the
subject it will keep green background, which is exactly why Segment Anything is the alternative.
"""

from __future__ import annotations

import numpy as np
from PIL import Image
from scipy import ndimage as ndi


def otsu_threshold(channel: np.ndarray) -> float:
    """Otsu's threshold for a uint8 channel."""
    hist = np.bincount(channel.ravel(), minlength=256).astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 0.0
    levels = np.arange(256)
    w0 = np.cumsum(hist)
    w1 = total - w0
    m0 = np.cumsum(hist * levels)
    mt = m0[-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        between = (mt * w0 / total - m0) ** 2 / (w0 * w1 / total)
    between = np.nan_to_num(between)
    return float(np.argmax(between))


def excess_green(rgb: np.ndarray) -> np.ndarray:
    """ExG = 2g - r - b on chromaticity-normalised channels, in [-1, 2]."""
    x = rgb.astype(np.float32)
    s = x.sum(-1, keepdims=True) + 1e-6
    r, g, b = np.moveaxis(x / s, -1, 0)
    return 2 * g - r - b


def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, n = ndi.label(mask)
    if n <= 1:
        return mask
    sizes = ndi.sum(mask, labels, index=np.arange(1, n + 1))
    return labels == (1 + int(np.argmax(sizes)))


def color_threshold_mask(img: Image.Image | np.ndarray, s_min: int = 40, v_min: int = 30,
                         exg_min: float = 0.1, keep_largest: bool = True, close_iter: int = 2,
                         min_area_frac: float = 0.02) -> np.ndarray:
    """Boolean HxW leaf mask. Falls back to all-True if nothing plausible is found."""
    pil = img if isinstance(img, Image.Image) else Image.fromarray(img)
    pil = pil.convert("RGB")
    rgb = np.asarray(pil)
    hsv = np.asarray(pil.convert("HSV"))
    s, v = hsv[..., 1], hsv[..., 2]

    s_thr = max(otsu_threshold(s), s_min)
    mask = ((s > s_thr) & (v > v_min)) | (excess_green(rgb) > exg_min)

    structure = np.ones((3, 3), bool)
    mask = ndi.binary_opening(mask, structure=structure, iterations=1)
    mask = ndi.binary_closing(mask, structure=structure, iterations=close_iter)
    mask = ndi.binary_fill_holes(mask)
    if keep_largest:
        mask = largest_component(mask)

    if mask.mean() < min_area_frac:  # segmentation failed; do not blank the image
        return np.ones_like(mask, dtype=bool)
    return mask.astype(bool)
