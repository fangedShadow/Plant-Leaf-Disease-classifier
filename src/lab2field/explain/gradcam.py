"""Grad-CAM analysis (proposal, Stage 3: "Use Grad-CAM to check whether each model looks at
the lesion or at the background").

We have no lesion annotations, so the quantitative check is a proxy: the share of Grad-CAM
energy that falls inside the leaf mask (``cam_in_leaf``). Low values mean the model relies on
the background, i.e. a shortcut. Whether the in-leaf energy sits on the lesion itself is judged
by eye from the saved overlays.

Uses pytorch-grad-cam (``pip install grad-cam``).
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from lab2field.models import gradcam_target_layers, reshape_transform_for


class GradCamExplainer:
    def __init__(self, model: nn.Module, model_name: str, method: str = "gradcam"):
        from pytorch_grad_cam import GradCAM, GradCAMPlusPlus

        cam_cls = {"gradcam": GradCAM, "gradcam++": GradCAMPlusPlus}[method]
        self.model = model.eval()
        self.cam = cam_cls(model=model, target_layers=gradcam_target_layers(model, model_name),
                           reshape_transform=reshape_transform_for(model, model_name))

    def __call__(self, x: torch.Tensor, target_classes: list[int] | None = None) -> np.ndarray:
        """Heatmaps (B, H, W) in [0, 1]. ``target_classes=None`` explains the predicted class."""
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        targets = [ClassifierOutputTarget(int(c)) for c in target_classes] if target_classes is not None else None
        return self.cam(input_tensor=x, targets=targets)


def denormalize(x: torch.Tensor, mean, std) -> np.ndarray:
    """(C, H, W) normalised tensor -> (H, W, 3) float RGB in [0, 1] for overlays."""
    m = torch.tensor(mean).view(3, 1, 1)
    s = torch.tensor(std).view(3, 1, 1)
    return (x.detach().cpu() * s + m).clamp(0, 1).permute(1, 2, 0).numpy()


def overlay(rgb: np.ndarray, cam: np.ndarray, alpha: float = 0.5) -> np.ndarray:
    """uint8 heatmap overlay (jet colormap)."""
    from pytorch_grad_cam.utils.image import show_cam_on_image

    return show_cam_on_image(rgb.astype(np.float32), cam, use_rgb=True, image_weight=1 - alpha)


def cam_in_leaf(cam: np.ndarray, mask: np.ndarray) -> float:
    """Share of total CAM energy inside the leaf mask (mask resized to the CAM if needed)."""
    if mask.shape != cam.shape:
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(cam.shape[::-1], Image.NEAREST)) > 127
    total = float(cam.sum())
    return float(cam[mask].sum() / total) if total > 0 else float("nan")


def leaf_area(mask: np.ndarray) -> float:
    """Fraction of the image covered by the leaf. ``cam_in_leaf`` above this value means the
    model attends to the leaf more than a uniform heatmap would."""
    return float(mask.mean())
