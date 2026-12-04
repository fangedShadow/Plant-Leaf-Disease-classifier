"""Image transforms: standard (baseline) and heavy augmentation (Fix 1).

Heavy augmentation follows the proposal's list: colour jitter, random backgrounds and blur,
plus the usual crops/flips/rotations. Random backgrounds need a leaf mask, so they are applied
on the PIL image inside ``LeafDataset`` (see ``RandomBackground``) before these transforms run.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter
from torchvision import transforms as T

from lab2field.config import get, resolve_path
from lab2field.utils import is_image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def eval_transform(image_size: int, mean: Sequence[float], std: Sequence[float]) -> T.Compose:
    """Resize the short side to size/0.875, then centre-crop (standard ImageNet evaluation)."""
    return T.Compose([
        T.Resize(int(round(image_size / 0.875)), interpolation=T.InterpolationMode.BICUBIC),
        T.CenterCrop(image_size),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def standard_train_transform(image_size: int, mean, std) -> T.Compose:
    """Baseline augmentation: mild crops and flips only."""
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.6, 1.0), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def heavy_train_transform(image_size: int, mean, std, heavy: dict) -> T.Compose:
    """Fix 1: heavy augmentation (colour jitter, blur, stronger geometry)."""
    cj = heavy.get("color_jitter", {})
    gb = heavy.get("gaussian_blur", {})
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=tuple(heavy.get("random_resized_crop_scale", (0.3, 1.0))),
                            interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.RandomRotation(heavy.get("rotation_degrees", 30)),
        T.RandomApply([T.ColorJitter(cj.get("brightness", 0.4), cj.get("contrast", 0.4),
                                     cj.get("saturation", 0.4), cj.get("hue", 0.1))], p=cj.get("p", 0.8)),
        T.RandomApply([T.GaussianBlur(gb.get("kernel_size", 9), sigma=tuple(gb.get("sigma", (0.1, 3.0))))],
                      p=gb.get("p", 0.5)),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


def build_transforms(cfg: dict, train: bool, mean=IMAGENET_MEAN, std=IMAGENET_STD) -> T.Compose:
    size = int(cfg.get("image_size", 224))
    if not train:
        return eval_transform(size, mean, std)
    policy = get(cfg, "augment.policy", "standard")
    if policy == "standard":
        return standard_train_transform(size, mean, std)
    if policy == "heavy":
        return heavy_train_transform(size, mean, std, get(cfg, "augment.heavy", {}))
    raise ValueError(f"Unknown augment.policy {policy!r}")


class RandomBackground:
    """Paste the segmented leaf onto a random background photo (part of Fix 1).

    Lab images have plain backgrounds, so a colour-threshold mask isolates the leaf well.
    Backgrounds come from ``augment.heavy.random_background.backgrounds_dir``. That folder must
    NOT contain images from any field dataset's val/test split, or the cross-domain numbers leak.
    """

    def __init__(self, backgrounds_dir: str | Path, p: float = 0.5, feather_radius: float = 2.0):
        root = resolve_path(backgrounds_dir)
        self.paths = sorted(p for p in root.rglob("*") if p.is_file() and is_image(p))
        if not self.paths:
            raise FileNotFoundError(
                f"No background images in {root}. See data/backgrounds/README.md, or set "
                "augment.heavy.random_background.p=0 to turn random backgrounds off.")
        self.p = p
        self.feather_radius = feather_radius

    def _background(self, size: tuple[int, int]) -> Image.Image:
        with Image.open(random.choice(self.paths)) as bg:
            bg = bg.convert("RGB")
            w, h = size
            scale = max(w / bg.width, h / bg.height) * random.uniform(1.0, 1.5)
            bg = bg.resize((max(w, int(bg.width * scale)), max(h, int(bg.height * scale))), Image.BILINEAR)
            x = random.randint(0, bg.width - w)
            y = random.randint(0, bg.height - h)
            return bg.crop((x, y, x + w, y + h))

    def __call__(self, img: Image.Image, mask: np.ndarray) -> Image.Image:
        if random.random() >= self.p or mask.sum() == 0:
            return img
        alpha = Image.fromarray(mask.astype(np.uint8) * 255)  # 2-D uint8 -> mode "L"
        if self.feather_radius > 0:
            alpha = alpha.filter(ImageFilter.GaussianBlur(self.feather_radius))
        return Image.composite(img, self._background(img.size), alpha)
