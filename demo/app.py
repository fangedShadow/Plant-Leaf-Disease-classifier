#!/usr/bin/env python
"""Leaf diagnosis demo (proposal, Maximum goal: "a simple demo where a user uploads a leaf
photo and gets a diagnosis with a Grad-CAM heatmap").

    pip install -e ".[demo]"
    python demo/app.py --checkpoint results/runs/<best_field_run>/best.pt
    python demo/app.py --checkpoint ... --share      # temporary public link for the presentation

Pipeline: same eval transform as testing (and background removal if the run used it), then
the top-k classes and a Grad-CAM overlay for the top prediction.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

# Gradio renders in the browser; prevent desktop GTK/Qt backend auto-detection.
matplotlib.use("Agg")

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.data.dataset import FILL_COLORS  # noqa: E402
from lab2field.data.transforms import build_transforms  # noqa: E402
from lab2field.engine import load_checkpoint  # noqa: E402
from lab2field.explain import GradCamExplainer, denormalize, overlay  # noqa: E402
from lab2field.models import normalization  # noqa: E402
from lab2field.segmentation import apply_mask, color_threshold_mask  # noqa: E402
from lab2field.utils import get_device  # noqa: E402


def pretty(name: str) -> str:
    return " ".join(name.replace("___", " ").replace("__", " ").replace("_", " ").split())


class Diagnoser:
    def __init__(self, checkpoint: str, device: str | None = None, top_k: int = 3):
        self.device = get_device(device)
        self.model, ckpt = load_checkpoint(checkpoint, self.device)
        self.cfg = ckpt["config"]
        self.classes = ckpt["class_names"]
        self.mean, self.std = normalization(self.model)
        self.tf = build_transforms(self.cfg, train=False, mean=self.mean, std=self.std)
        seg = self.cfg.get("segmentation") or {}
        self.seg = seg if seg.get("enabled") else None
        if self.seg and self.seg.get("method", "color_threshold") != "color_threshold":
            raise ValueError("This demo supports color_threshold segmentation; SAM requires a separate predictor")
        self.explainer = GradCamExplainer(self.model, ckpt["model_name"])
        self.top_k = min(top_k, len(self.classes))

    def __call__(self, img: Image.Image):
        if img is None:
            return {}, None
        img = img.convert("RGB")
        if self.seg:  # the demo uses the colour-threshold mask; SAM would need its checkpoint loaded here
            img = apply_mask(img, color_threshold_mask(img), FILL_COLORS[self.seg.get("fill", "mean")])
        x = self.tf(img).unsqueeze(0).to(self.device)
        with torch.no_grad():
            probs = self.model(x).softmax(1)[0].cpu().numpy()
        top = np.argsort(-probs)[: self.top_k]
        cam = self.explainer(x, [int(top[0])])[0]
        heat = overlay(denormalize(x[0], self.mean, self.std), cam)
        return {pretty(self.classes[i]): float(probs[i]) for i in top}, heat


def main() -> None:
    import gradio as gr

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--device", default=None)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()

    diagnose = Diagnoser(args.checkpoint, args.device)
    training_domain = "lab images and a small field subset" if diagnose.cfg.get("field_data", {}).get("enabled") \
        else "lab images"
    examples_dir = Path(__file__).parent / "examples"
    examples = sorted(str(p) for p in examples_dir.glob("*.jpg")) if examples_dir.exists() else None

    demo = gr.Interface(
        fn=diagnose,
        inputs=gr.Image(type="pil", label="Leaf photo"),
        outputs=[gr.Label(num_top_classes=diagnose.top_k, label="Diagnosis"),
                 gr.Image(label="Grad-CAM: where the model looked")],
        title="From Lab to Field: Leaf Disease Diagnosis",
        description=(f"Upload one photo of a single leaf. The model was trained on {training_domain}; "
                     "the heatmap shows which pixels drove the top prediction. Not a substitute for an agronomist."),
        examples=examples,
        flagging_mode="never",
    )
    demo.launch(share=args.share, server_port=args.port)


if __name__ == "__main__":
    main()
