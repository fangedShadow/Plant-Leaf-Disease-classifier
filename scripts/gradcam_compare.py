#!/usr/bin/env python
"""Report figure: the same field test images explained by several models, side by side.

    python scripts/gradcam_compare.py results/runs/baseline_resnet50_multiclass_seed42 \
        results/runs/fix_segmentation_multiclass_seed42 --dataset plantdoc --n 6 \
        --out reports/figures/gradcam_compare_multiclass.png

Rows are a seeded sample of test images (at most one per class, so the classes are spread out);
the first column is the image as the first run sees it, then one Grad-CAM overlay per run,
captioned with that run's prediction. Each run uses its own eval preprocessing, so a
segmentation run shows the masked image it actually classified.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lab2field.config import get, resolve_path  # noqa: E402
from lab2field.data.dataset import LeafDataset, load_task_frame  # noqa: E402
from lab2field.data.label_maps import LabelMap  # noqa: E402
from lab2field.data.transforms import build_transforms  # noqa: E402
from lab2field.engine import load_checkpoint  # noqa: E402
from lab2field.explain import GradCamExplainer, denormalize, overlay  # noqa: E402
from lab2field.models import normalization  # noqa: E402
from lab2field.utils import get_device  # noqa: E402


def short(name: str) -> str:
    return name.replace("Tomato__Tomato_", "Tomato_").replace("Pepper__bell___", "Pepper_").replace("___", "_")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--n", type=int, default=6, help="number of images (rows)")
    ap.add_argument("--labels", nargs="*", help="column titles (default: run names)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    device = get_device(args.device)

    runs = [resolve_path(r) for r in args.run_dirs]
    cfgs = [yaml.safe_load(open(r / "config.yaml", encoding="utf-8")) for r in runs]
    label_map = LabelMap.from_yaml(get(cfgs[0], "task.label_map"))
    frame, _ = load_task_frame(args.dataset, args.split, label_map, cfgs[0].get("splits_dir", "data/splits"))
    rng = np.random.default_rng(args.seed)
    per_class = frame.groupby("target").sample(1, random_state=args.seed)
    sample = per_class.iloc[rng.permutation(len(per_class))[:args.n]].reset_index(drop=True)

    columns = []  # per run: list of (rgb, overlay, pred)
    for run, cfg in zip(runs, cfgs, strict=True):
        model, ckpt = load_checkpoint(run / "best.pt", device)
        mean, std = normalization(model)
        ds = LeafDataset(sample, build_transforms(cfg, False, mean, std), cfg.get("segmentation"))
        explainer = GradCamExplainer(model, ckpt["model_name"])
        col = []
        for i in range(len(ds)):
            x, _ = ds[i]
            xb = x.unsqueeze(0).to(device)
            with torch.no_grad():
                pred = int(model(xb).argmax(1).item())
            rgb = denormalize(x, mean, std)
            col.append((rgb, overlay(rgb, explainer(xb)[0]), label_map.classes[pred]))
        columns.append(col)
        del model, explainer
        if device.type == "cuda":
            torch.cuda.empty_cache()

    titles = args.labels or [r.name for r in runs]
    n_rows, n_cols = len(sample), len(runs) + 1
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(1.9 * n_cols, 2.05 * n_rows), squeeze=False)
    for i in range(n_rows):
        truth = label_map.classes[int(sample.loc[i, "target"])]
        axes[i, 0].imshow(columns[0][i][0])
        axes[i, 0].set_title(f"true: {short(truth)}", fontsize=6.5)
        for j, col in enumerate(columns, start=1):
            _, ov, pred = col[i]
            axes[i, j].imshow(ov)
            ok = pred == truth
            axes[i, j].set_title(("✓ " if ok else "✗ ") + short(pred), fontsize=6.5,
                                 color="#1a7f37" if ok else "#b42318")
        for ax in axes[i]:
            ax.axis("off")
    for j, t in enumerate(["input"] + titles):
        axes[0, j].annotate(t, (0.5, 1.28), xycoords="axes fraction", ha="center", fontsize=8, weight="bold")
    fig.tight_layout()
    out = resolve_path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
