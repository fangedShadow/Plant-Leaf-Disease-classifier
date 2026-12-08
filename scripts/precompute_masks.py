#!/usr/bin/env python
"""Precompute leaf masks for Fix 2 (background removal) and for the Grad-CAM analysis.

    python scripts/precompute_masks.py --method color_threshold --datasets all
    python scripts/precompute_masks.py --method sam --datasets plantdoc
    (SAM reads its checkpoint from --sam-checkpoint, default checkpoints/sam/sam_vit_b_01ec64.pth)

Masks are written to data/processed/masks/<method>/<dataset>/images/<rel>.png.
--preview N also saves N side-by-side previews per dataset to results/masks_preview/, which
you should eyeball before trusting a method on field photos.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.config import REPO_ROOT, resolve_path  # noqa: E402
from lab2field.data.registry import expand_datasets, get_spec, load_index  # noqa: E402
from lab2field.segmentation import apply_mask, color_threshold_mask, mask_path, save_mask  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", choices=["color_threshold", "sam"], default="color_threshold")
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--data-dir", help="data location used by dataset_loader.py")
    ap.add_argument("--masks-dir", default="data/processed/masks")
    ap.add_argument("--sam-checkpoint", default="checkpoints/sam/sam_vit_b_01ec64.pth")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--preview", type=int, default=16)
    args = ap.parse_args()
    try:
        names = expand_datasets(args.datasets)
    except ValueError as exc:
        ap.error(str(exc))

    if args.method == "sam":
        from lab2field.segmentation.sam import SamLeafSegmenter
        segment = SamLeafSegmenter(args.sam_checkpoint)
    else:
        segment = color_threshold_mask

    for name in names:
        paths = load_index(get_spec(name, args.data_dir))["path"].tolist()
        preview = set(random.Random(0).sample(paths, min(args.preview, len(paths))))
        prev_dir = resolve_path("results/masks_preview") / args.method / name
        for p in tqdm(paths, desc=f"{args.method} {name}"):
            out = mask_path(p, args.method, args.masks_dir)
            if out.exists() and not args.overwrite and p not in preview:
                continue
            img = Image.open(REPO_ROOT / p).convert("RGB")
            mask = segment(img)
            save_mask(mask, out)
            if p in preview:
                prev_dir.mkdir(parents=True, exist_ok=True)
                side = np.concatenate([np.asarray(img), np.asarray(apply_mask(img, mask))], axis=1)
                # short name: PlantDoc stems reach 100 characters, too long for Windows paths here
                Image.fromarray(side).save(prev_dir / (Path(p).stem[:60] + ".jpg"))


if __name__ == "__main__":
    main()
