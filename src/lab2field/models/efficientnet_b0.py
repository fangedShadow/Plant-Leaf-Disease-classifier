"""EfficientNet-B0 implemented with basic PyTorch layers in one file.

Architecture: Tan & Le, https://proceedings.mlr.press/v97/tan19a.html.
Module names match timm's ``efficientnet_b0.ra_in1k`` weights, so both
implementations can start from the same pretrained backbone. No library model
or block is constructed here. ImageNet pretraining is external, not our training.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

PRETRAINED_URL = (
    "https://github.com/rwightman/pytorch-image-models/releases/download/"
    "v0.1-weights/efficientnet_b0_ra-3dd342df.pth"
)


class SqueezeExcitation(nn.Module):
    """Learn channel weights from spatially averaged features."""

    def __init__(self, channels: int, squeeze_channels: int):
        super().__init__()
        self.conv_reduce = nn.Conv2d(channels, squeeze_channels, 1)
        self.conv_expand = nn.Conv2d(squeeze_channels, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = x.mean(dim=(2, 3), keepdim=True)
        gate = self.conv_expand(F.silu(self.conv_reduce(gate)))
        return x * gate.sigmoid()


class MBConv(nn.Module):
    """Expansion, depthwise convolution, SE, linear projection, and a residual."""

    def __init__(self, in_channels: int, out_channels: int, kernel: int, stride: int,
                 expansion: int, drop_path_rate: float = 0.0):
        super().__init__()
        self.expansion = expansion
        self.has_skip = stride == 1 and in_channels == out_channels
        self.drop_path_rate = drop_path_rate
        hidden = in_channels * expansion
        if expansion != 1:
            self.conv_pw = nn.Conv2d(in_channels, hidden, 1, bias=False)
            self.bn1 = nn.BatchNorm2d(hidden)
        self.conv_dw = nn.Conv2d(hidden, hidden, kernel, stride, kernel // 2, groups=hidden, bias=False)
        self.se = SqueezeExcitation(hidden, max(1, in_channels // 4))
        if expansion == 1:
            self.bn1 = nn.BatchNorm2d(hidden)
            self.conv_pw = nn.Conv2d(hidden, out_channels, 1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_channels)
        else:
            self.bn2 = nn.BatchNorm2d(hidden)
            self.conv_pwl = nn.Conv2d(hidden, out_channels, 1, bias=False)
            self.bn3 = nn.BatchNorm2d(out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        if self.expansion == 1:
            x = self.se(F.silu(self.bn1(self.conv_dw(x))))
            x = self.bn2(self.conv_pw(x))
        else:
            x = F.silu(self.bn1(self.conv_pw(x)))
            x = self.se(F.silu(self.bn2(self.conv_dw(x))))
            x = self.bn3(self.conv_pwl(x))
        if self.has_skip:
            if self.training and self.drop_path_rate:
                keep = 1.0 - self.drop_path_rate
                mask = (torch.rand((x.shape[0], 1, 1, 1), device=x.device) < keep).to(x.dtype)
                x = x * mask / keep
            x = x + residual
        return x


class EfficientNetB0(nn.Module):
    """B0: a 32-channel stem, seven MBConv stages, and a 1280-channel pooled head."""

    # repeats, output channels, expansion, kernel, first stride
    STAGES = ((1, 16, 1, 3, 1), (2, 24, 6, 3, 2), (2, 40, 6, 5, 2),
              (3, 80, 6, 3, 2), (3, 112, 6, 5, 1), (4, 192, 6, 5, 2), (1, 320, 6, 3, 1))

    def __init__(self, num_classes: int = 1000, drop_rate: float = 0.0,
                 drop_path_rate: float = 0.0):
        super().__init__()
        if num_classes < 1 or not 0 <= drop_rate < 1 or not 0 <= drop_path_rate < 1:
            raise ValueError("num_classes must be positive; dropout rates must be in [0, 1)")
        self.num_classes = num_classes
        self.num_features = 1280
        self.drop_rate = drop_rate
        self.pretrained_cfg = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225),
                               "input_size": (3, 224, 224), "url": PRETRAINED_URL}
        self.conv_stem = nn.Conv2d(3, 32, 3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        stages, in_channels, block_index = [], 32, 0
        total_blocks = sum(s[0] for s in self.STAGES)
        for repeats, out_channels, expansion, kernel, stride in self.STAGES:
            blocks = []
            for repeat in range(repeats):
                blocks.append(MBConv(in_channels, out_channels, kernel, stride if repeat == 0 else 1,
                                     expansion, drop_path_rate * block_index / total_blocks))
                in_channels = out_channels
                block_index += 1
            stages.append(nn.Sequential(*blocks))
        self.blocks = nn.Sequential(*stages)
        self.conv_head = nn.Conv2d(320, self.num_features, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(self.num_features)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Linear(self.num_features, num_classes)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for layer in self.modules():
            if isinstance(layer, nn.Conv2d):
                fan_out = layer.kernel_size[0] * layer.kernel_size[1] * layer.out_channels / layer.groups
                nn.init.normal_(layer.weight, std=math.sqrt(2.0 / fan_out))
                if layer.bias is not None:
                    nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.BatchNorm2d):
                nn.init.ones_(layer.weight)
                nn.init.zeros_(layer.bias)
            elif isinstance(layer, nn.Linear):
                bound = 1 / math.sqrt(layer.out_features)
                nn.init.uniform_(layer.weight, -bound, bound)
                nn.init.zeros_(layer.bias)

    def load_imagenet_weights(self, path: str | Path | None = None) -> None:
        """Load the RA ImageNet backbone; leave the task head newly initialized.

        Downloaded weights are checked against the published filename hash. A
        local copy of that same checkpoint supports offline training. Missing or
        incompatible backbone tensors raise an error instead of silently leaving
        random features in place.
        """
        state = (torch.load(path, map_location="cpu", weights_only=True) if path is not None
                 else torch.hub.load_state_dict_from_url(PRETRAINED_URL, map_location="cpu",
                                                        check_hash=True, weights_only=True))
        state = dict(state.get("state_dict_ema", state.get("state_dict", state)))
        if self.num_classes != 1000:
            state.pop("classifier.weight", None)
            state.pop("classifier.bias", None)
        incompatible = self.load_state_dict(state, strict=False)
        expected = {"classifier.weight", "classifier.bias"} if self.num_classes != 1000 else set()
        if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
            raise RuntimeError(f"Incompatible EfficientNet-B0 weights: {incompatible}")

    def get_classifier(self) -> nn.Module:
        return self.classifier

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = F.silu(self.bn1(self.conv_stem(x)))
        x = self.blocks(x)
        return F.silu(self.bn2(self.conv_head(x)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.global_pool(self.forward_features(x)).flatten(1)
        return self.classifier(F.dropout(x, p=self.drop_rate, training=self.training))
