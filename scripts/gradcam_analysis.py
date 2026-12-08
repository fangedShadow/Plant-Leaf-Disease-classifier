#!/usr/bin/env python
"""Stage 3 analysis: Grad-CAM overlays and the "lesion or background?" check.

    python scripts/gradcam_analysis.py results/runs/baseline_resnet50_binary_seed42 --dataset plantdoc
    python scripts/gradcam_analysis.py results/runs/fix_dinov2_binary_seed42 --dataset cassava --per-class 8

For a fixed, seeded sample of test images (the same images for every run, so models can be
compared side by side) this saves:

    results/runs/<run>/gradcam/<dataset>/
        grid_<class>.jpg   image | overlay pairs, captioned with true/pred
        cam_stats.csv      per image: true, pred, correct, cam_in_leaf, leaf_area
        summary.json       mean cam_in_leaf overall / correct / wrong, per class

``cam_in_leaf`` = share of Grad-CAM energy inside the leaf mask. Compare it with ``leaf_area``
(what a uniform heatmap would score). Masks come from --mask-method (SAM is more reliable on
cluttered field photos; precompute with scripts/precompute_masks.py).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.config import get, resolve_path  # noqa: E402
from lab2field.data.dataset import LeafDataset, load_task_frame  # noqa: E402
from lab2field.data.label_maps import LabelMap  # noqa: E402
from lab2field.data.transforms import build_transforms  # noqa: E402
from lab2field.engine import load_checkpoint  # noqa: E402
from lab2field.explain import GradCamExplainer, cam_in_leaf, denormalize, leaf_area, overlay  # noqa: E402
from lab2field.models import normalization  # noqa: E402
from lab2field.segmentation import get_mask  # noqa: E402
from lab2field.utils import get_device, save_json  # noqa: E402


def caption(img: np.ndarray, text: str) -> Image.Image:
    im = Image.fromarray(img)
    ImageDraw.Draw(im).rectangle([0, 0, im.width, 14], fill=(0, 0, 0))
    ImageDraw.Draw(im).text((3, 1), text, fill=(255, 255, 255))
    return im


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-class", type=int, default=6)
    ap.add_argument("--method", default="gradcam", choices=["gradcam", "gradcam++"])
    ap.add_argument("--mask-method", default="color_threshold", choices=["color_threshold", "sam"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    run_dir = resolve_path(args.run_dir)
    cfg = yaml.safe_load(open(run_dir / "config.yaml", encoding="utf-8"))
    device = get_device(args.device)
    model, ckpt = load_checkpoint(run_dir / "best.pt", device)
    label_map = LabelMap.from_yaml(get(cfg, "task.label_map"))
    mean, std = normalization(model)

    field_val = args.split == "val" and args.dataset != get(cfg, "task.train_dataset")
    fraction = get(cfg, "eval.val_fraction") if field_val else None
    frame, _ = load_task_frame(args.dataset, args.split, label_map, cfg.get("splits_dir", "data/splits"),
                               fraction=fraction)
    # Up to --per-class random images per class. (groupby().apply() drops the "target" column in
    # pandas >= 2.2/3.0, so shuffle once and take the first k of each class instead.)
    sample = (frame.sample(frac=1, random_state=args.seed).groupby("target").head(args.per_class)
              .sort_values("target", kind="stable").reset_index(drop=True))
    ds = LeafDataset(sample, build_transforms(cfg, False, mean, std), cfg.get("segmentation"), return_path=True)
    explainer = GradCamExplainer(model, ckpt["model_name"], args.method)

    out_dir = run_dir / "gradcam" / (args.dataset if args.split == "test" else f"{args.dataset}_{args.split}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rows, tiles = [], {}
    for i in range(len(ds)):
        x, y, path = ds[i]
        xb = x.unsqueeze(0).to(device)
        with torch.no_grad():
            pred = int(model(xb).argmax(1).item())
        cam = explainer(xb)[0]  # explains the predicted class
        rgb = denormalize(x, mean, std)
        # Mask of the same eval crop: build it on the original photo (not ds.load_pil, which has the
        # background already removed for Fix 2 runs), then apply the eval resize/crop.
        raw = Image.open(resolve_path(path)).convert("RGB")
        mask_full = get_mask(path, args.mask_method, None, raw)
        mask_rgb = Image.fromarray(mask_full.astype(np.uint8) * 255).convert("RGB")
        mask_img = build_transforms(cfg, False, (0, 0, 0), (1, 1, 1))(mask_rgb)
        mask = mask_img[0].numpy() > 0.5
        rows.append({"path": path, "true": label_map.classes[int(y)], "pred": label_map.classes[pred],
                     "correct": pred == int(y), "cam_in_leaf": cam_in_leaf(cam, mask), "leaf_area": leaf_area(mask)})
        pair = np.concatenate([(rgb * 255).astype(np.uint8), overlay(rgb, cam)], axis=1)
        tiles.setdefault(label_map.classes[int(y)], []).append(
            caption(pair, f"T:{label_map.classes[int(y)][:18]} P:{label_map.classes[pred][:18]}"))

    for cls, ims in tiles.items():
        w, h = ims[0].size
        grid = Image.new("RGB", (w, h * len(ims)))
        for k, im in enumerate(ims):
            grid.paste(im, (0, k * h))
        grid.save(out_dir / f"grid_{cls.replace(' ', '_').replace('/', '-')}.jpg", quality=90)

    stats = pd.DataFrame(rows)
    stats.to_csv(out_dir / "cam_stats.csv", index=False)
    summary = {
        "run": run_dir.name, "dataset": args.dataset, "split": args.split, "n": len(stats),
        "mask_method": args.mask_method, "cam_method": args.method,
        "cam_in_leaf_mean": stats["cam_in_leaf"].mean(), "leaf_area_mean": stats["leaf_area"].mean(),
        "cam_in_leaf_correct": stats.loc[stats["correct"], "cam_in_leaf"].mean(),
        "cam_in_leaf_wrong": stats.loc[~stats["correct"], "cam_in_leaf"].mean(),
        "per_class": stats.groupby("true")[["cam_in_leaf", "leaf_area", "correct"]].mean().to_dict(orient="index"),
    }
    save_json(summary, out_dir / "summary.json")
    print(f"cam_in_leaf {summary['cam_in_leaf_mean']:.3f} vs leaf_area {summary['leaf_area_mean']:.3f} -> {out_dir}")


if __name__ == "__main__":
    main()
