"""Checkpoint save/load. A checkpoint carries everything needed to rebuild the model."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.nn as nn

from lab2field.config import resolve_path
from lab2field.models import build_model


def save_checkpoint(path: str | Path, model: nn.Module, model_name: str, class_names: list[str],
                    cfg: dict, epoch: int, val_metrics: dict) -> None:
    torch.save({
        "model_name": model_name,
        "implementation": f"{type(model).__module__}.{type(model).__qualname__}",
        "num_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "num_classes": len(class_names),
        "class_names": list(class_names),
        "state_dict": model.state_dict(),
        "epoch": epoch,
        "val_metrics": val_metrics,
        "config": cfg,
    }, path)


def load_checkpoint(path: str | Path, device: str | torch.device = "cpu") -> tuple[nn.Module, dict]:
    """Rebuild the model from a checkpoint (no download of pretrained weights needed)."""
    ckpt = torch.load(resolve_path(path), map_location="cpu", weights_only=False)
    model = build_model(ckpt["model_name"], ckpt["num_classes"], pretrained=False,
                        drop_rate=ckpt.get("config", {}).get("model", {}).get("drop_rate", 0.0))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
