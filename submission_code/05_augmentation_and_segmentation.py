"""Code review excerpts; source locations below. Project imports/constants are omitted."""
from __future__ import annotations


# Source: src/lab2field/data/transforms.py:35
def standard_train_transform(image_size: int, mean, std) -> T.Compose:
    """Baseline augmentation: mild crops and flips only."""
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.6, 1.0), interpolation=T.InterpolationMode.BICUBIC),
        T.RandomHorizontalFlip(),
        T.RandomVerticalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])


# Source: src/lab2field/data/transforms.py:46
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


# Source: src/lab2field/data/transforms.py:65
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


# Source: src/lab2field/data/transforms.py:77
class RandomBackground:
    """Paste the segmented leaf onto a random background photo (part of Fix 1)."""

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
        alpha = Image.fromarray(mask.astype(np.uint8) * 255)
        if self.feather_radius > 0:
            alpha = alpha.filter(ImageFilter.GaussianBlur(self.feather_radius))
        return Image.composite(img, self._background(img.size), alpha)


# Source: src/lab2field/segmentation/color_threshold.py:22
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


# Source: src/lab2field/segmentation/color_threshold.py:39
def excess_green(rgb: np.ndarray) -> np.ndarray:
    """ExG = 2g - r - b on chromaticity-normalised channels, in [-1, 2]."""
    x = rgb.astype(np.float32)
    s = x.sum(-1, keepdims=True) + 1e-6
    r, g, b = np.moveaxis(x / s, -1, 0)
    return 2 * g - r - b


# Source: src/lab2field/segmentation/color_threshold.py:47
def largest_component(mask: np.ndarray) -> np.ndarray:
    labels, n = ndi.label(mask)
    if n <= 1:
        return mask
    sizes = ndi.sum(mask, labels, index=np.arange(1, n + 1))
    return labels == (1 + int(np.argmax(sizes)))


# Source: src/lab2field/segmentation/color_threshold.py:55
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


# Source: src/lab2field/segmentation/__init__.py:63
def apply_mask(img: Image.Image, mask: np.ndarray, fill: tuple[int, int, int] = (124, 116, 104)) -> Image.Image:
    """Replace background pixels with a constant colour (default: ImageNet mean)."""
    rgb = np.asarray(img.convert("RGB")).copy()
    rgb[~mask] = fill
    return Image.fromarray(rgb)
