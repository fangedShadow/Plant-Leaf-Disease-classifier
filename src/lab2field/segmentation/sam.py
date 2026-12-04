"""Segment Anything leaf masks (proposal: "Segment Anything or a simple color-threshold mask").

Prompting: the proposal's use case is "one photo of a leaf", so we prompt SAM with one
foreground point at the image centre and keep the highest-scoring of its three masks.
Masks are expensive, so precompute them once with ``scripts/precompute_masks.py --method sam``.

Install (optional extra):  pip install -e ".[sam]"
Checkpoint (ViT-B, ~375 MB): https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from lab2field.config import resolve_path

DEFAULT_CHECKPOINT = "checkpoints/sam/sam_vit_b_01ec64.pth"
CHECKPOINT_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"


class SamLeafSegmenter:
    def __init__(self, checkpoint: str | Path = DEFAULT_CHECKPOINT, model_type: str = "vit_b",
                 device: str | None = None):
        try:
            from segment_anything import SamPredictor, sam_model_registry
        except ImportError as exc:
            raise ImportError('Segment Anything is not installed: pip install -e ".[sam]"') from exc
        import torch

        checkpoint = resolve_path(checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(f"SAM checkpoint not found at {checkpoint}. Download it from {CHECKPOINT_URL}")
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        sam = sam_model_registry[model_type](checkpoint=str(checkpoint)).to(device)
        self.predictor = SamPredictor(sam)

    def __call__(self, img: Image.Image | np.ndarray) -> np.ndarray:
        rgb = np.asarray(img.convert("RGB") if isinstance(img, Image.Image) else img)
        h, w = rgb.shape[:2]
        self.predictor.set_image(rgb)
        masks, scores, _ = self.predictor.predict(
            point_coords=np.array([[w / 2, h / 2]]),
            point_labels=np.array([1]),
            multimask_output=True,
        )
        return masks[int(np.argmax(scores))].astype(bool)
