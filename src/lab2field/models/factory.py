"""Model zoo (proposal, Models).

"ResNet-50 and EfficientNet as CNN baselines, ViT-B/16 or DINOv2 as a transformer comparison,
all initialized from ImageNet weights." The exact pretrained tags are
pinned here so every member trains from the same starting point.

Each entry also knows its Grad-CAM target layer, and, for ViTs, how to turn patch tokens back
into a 2-D map.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ModelEntry:
    timm_name: str
    family: str                       # "cnn" | "vit"
    kwargs: dict = field(default_factory=dict)
    pretraining: str = "ImageNet-1k"


MODEL_ZOO: dict[str, ModelEntry] = {
    # CNN baselines
    "resnet50": ModelEntry("resnet50.a1_in1k", "cnn"),
    "efficientnet_b0": ModelEntry("efficientnet_b0.ra_in1k", "cnn"),
    "efficientnet_b0_custom": ModelEntry("efficientnet_b0_custom", "cnn"),
    # Transformer comparison
    "vit_b16": ModelEntry("vit_base_patch16_224.augreg2_in21k_ft_in1k", "vit",
                          pretraining="ImageNet-21k, fine-tuned on ImageNet-1k"),
    # DINOv2 is self-supervised on LVD-142M, not ImageNet; see docs/DECISIONS.md.
    # Patch 14 at 224x224 gives a 16x16 token grid; timm interpolates the position embeddings.
    "dinov2_vitb14": ModelEntry("vit_base_patch14_dinov2.lvd142m", "vit", {"img_size": 224},
                                pretraining="LVD-142M (self-supervised)"),
}


def resolve_entry(name: str) -> ModelEntry:
    """Zoo alias, or any raw timm model name (treated as a CNN unless it looks like a ViT)."""
    if name in MODEL_ZOO:
        return MODEL_ZOO[name]
    return ModelEntry(name, "vit" if name.startswith(("vit_", "deit", "eva")) else "cnn", pretraining="see timm")


def build_model(name: str, num_classes: int, pretrained: bool = True, drop_rate: float = 0.0,
                freeze_backbone: bool = False, pretrained_path: str | None = None) -> nn.Module:
    if name == "efficientnet_b0_custom":
        from lab2field.models.efficientnet_b0 import EfficientNetB0

        model = EfficientNetB0(num_classes=num_classes, drop_rate=drop_rate)
        if pretrained:
            model.load_imagenet_weights(pretrained_path)
    else:
        if pretrained_path:
            raise ValueError("model.pretrained_path is supported only by efficientnet_b0_custom")
        import timm

        entry = resolve_entry(name)
        model = timm.create_model(entry.timm_name, pretrained=pretrained, num_classes=num_classes,
                                  drop_rate=drop_rate, **entry.kwargs)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.get_classifier().parameters():
            p.requires_grad = True
    return model


def normalization(model: nn.Module) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Mean/std the pretrained weights expect (they differ: ViT augreg uses 0.5/0.5)."""
    cfg = getattr(model, "pretrained_cfg", {}) or {}
    mean = tuple(cfg.get("mean", (0.485, 0.456, 0.406)))
    std = tuple(cfg.get("std", (0.229, 0.224, 0.225)))
    return mean, std


def param_groups(model: nn.Module, lr: float, weight_decay: float, head_lr_mult: float = 1.0) -> list[dict]:
    """AdamW groups: no weight decay on biases/norms; optional higher LR for the new head."""
    head_ids = {id(p) for p in model.get_classifier().parameters()}
    groups: dict[tuple[bool, bool], list] = {}
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_head = id(p) in head_ids
        no_decay = p.ndim <= 1 or n.endswith(".bias") or "pos_embed" in n or "cls_token" in n
        groups.setdefault((is_head, no_decay), []).append(p)
    return [
        {"params": ps, "lr": lr * (head_lr_mult if is_head else 1.0), "weight_decay": 0.0 if nd else weight_decay}
        for (is_head, nd), ps in groups.items()
    ]


# --------------------------------------------------------------------------------------
# Grad-CAM hooks
# --------------------------------------------------------------------------------------

def gradcam_target_layers(model: nn.Module, name: str) -> list[nn.Module]:
    """Layer whose activations Grad-CAM weights (last conv stage / last transformer block)."""
    entry = resolve_entry(name)
    if entry.family == "vit":
        return [model.blocks[-1].norm1]
    if hasattr(model, "layer4"):            # ResNet
        return [model.layer4[-1]]
    if hasattr(model, "conv_head"):         # EfficientNet
        return [model.conv_head]
    raise ValueError(f"Don't know the Grad-CAM target layer for {name}; add it to gradcam_target_layers")


def vit_reshape_transform(model: nn.Module) -> Callable[[torch.Tensor], torch.Tensor]:
    """Drop the CLS/register tokens and reshape (B, N, C) patch tokens to (B, C, H, W)."""
    n_prefix = getattr(model, "num_prefix_tokens", 1)
    grid_h, grid_w = model.patch_embed.grid_size

    def reshape(tokens: torch.Tensor) -> torch.Tensor:
        x = tokens[:, n_prefix:, :]
        x = x.reshape(x.size(0), grid_h, grid_w, x.size(2))
        return x.permute(0, 3, 1, 2)

    return reshape


def reshape_transform_for(model: nn.Module, name: str):
    return vit_reshape_transform(model) if resolve_entry(name).family == "vit" else None
