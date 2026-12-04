import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))


def leaf_image(size: int = 96, color=(40, 140, 50), bg=(200, 200, 200), lesion: bool = False) -> Image.Image:
    """Synthetic 'lab photo': a green ellipse (optionally with a brown spot) on a plain grey background."""
    yy, xx = np.mgrid[:size, :size]
    leaf = ((xx - size / 2) / (size * 0.35)) ** 2 + ((yy - size / 2) / (size * 0.25)) ** 2 <= 1
    img = np.empty((size, size, 3), np.uint8)
    img[:] = bg
    img[leaf] = color
    if lesion:
        spot = (xx - size / 2) ** 2 + (yy - size / 2) ** 2 <= (size * 0.08) ** 2
        img[spot] = (110, 70, 30)
    return Image.fromarray(img)


@pytest.fixture
def make_leaf():
    return leaf_image
