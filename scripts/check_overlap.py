#!/usr/bin/env python
"""Near-duplicate checks with perceptual hashes.

1) Lab sets vs. PlantVillage (proposal: "Before training, we will check whether the two given
   datasets overlap with PlantVillage, since many Kaggle leaf datasets are drawn from it"):

    python dataset_loader.py --datasets plantvillage
    python scripts/check_overlap.py --a plant_leaf_diseases --b plantvillage
    python scripts/check_overlap.py --a leaves_binary       --b plantvillage

2) Train/test leakage inside one dataset (run after dataset_loader.py):

    python scripts/check_overlap.py --leakage leaves_binary --write-exclude

Only identical decoded RGB images are automatically excluded. Inspect the generated
*_pairs.csv/previews, set decision to duplicate/different for reviewed pairs, then apply:

    python scripts/check_overlap.py --leakage leaves_binary --write-exclude \
        --reviewed-pairs results/overlap/leakage_leaves_binary_pairs.csv

Unconfirmed pHash candidates are retained, never silently treated as duplicates.
Existing split assignments and test images are unchanged. Do not overwrite exclusions
used by already completed experiments; use this review before new campaigns.

Results go to results/overlap/. Record the outcome in docs/DATASETS.md: overlap with
PlantVillage does not invalidate the lab-to-field benchmark (PlantVillage is lab data too), but
it has to be reported, and it matters if the 99.35% / 31.4% numbers of Mohanty et al. are
compared with ours.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.config import resolve_path  # noqa: E402
from lab2field.data.dedup import (  # noqa: E402
    apply_pair_review,
    leakage_candidates,
    leakage_exclusions,
    overlap_report,
    split_overlap_report,
)
from lab2field.data.registry import get_spec, load_index  # noqa: E402
from lab2field.data.splits import exclude_path, load_splits  # noqa: E402
from lab2field.utils import get_logger, save_json  # noqa: E402

log = get_logger()


def preview_pairs(pairs: pd.DataFrame, directory: Path, count: int) -> None:
    """Local contact sheets for the highest-ranked unconfirmed pairs; IDs match CSV rows."""
    for old in directory.glob("pairs_*.jpg"):
        old.unlink()  # only previews produced by this function, never dataset images
    pending = pairs[pairs["decision"].eq("unconfirmed")].head(count)
    for start in range(0, len(pending), 8):
        page = pending.iloc[start:start + 8]
        canvas = Image.new("RGB", (1000, 260 * ((len(page) + 1) // 2)), "white")
        draw = ImageDraw.Draw(canvas)
        for k, (idx, row) in enumerate(page.iterrows()):
            x, y = (k % 2) * 500, (k // 2) * 260
            title = f"CSV row {idx + 2}, h={row.hamming}, score={row.foreground_ssim:.3f}"
            draw.text((x + 4, y + 3), title, fill="black")
            for j, (path, split, label) in enumerate(((row.path, row.split, row.label),
                                                    (row.reference_path, row.reference_split, row.reference_label))):
                with Image.open(resolve_path(path)) as source:
                    tile = ImageOps.contain(ImageOps.exif_transpose(source).convert("RGB"), (240, 210))
                    canvas.paste(tile, (x + 5 + j * 250, y + 23))
                draw.text((x + 5 + j * 250, y + 237), f"{split}: {label}"[:34], fill="black")
        directory.mkdir(parents=True, exist_ok=True)
        canvas.save(directory / f"pairs_{start // 8 + 1:03d}.jpg")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", help="dataset to check (each image gets its nearest match in --b)")
    ap.add_argument("--b", help="reference dataset")
    ap.add_argument("--leakage", help="check test vs. train+val, and val vs. train")
    ap.add_argument("--write-exclude", action="store_true",
                    help="exclude only pixel-identical or visually confirmed copies; priority test > val > train")
    ap.add_argument("--reviewed-pairs", help="candidate CSV with duplicate/different decisions from visual review")
    ap.add_argument("--preview", type=int, default=24, help="highest-ranked unconfirmed pairs to preview (0 disables)")
    ap.add_argument("--splits-dir", help="defaults to <data-dir>/splits")
    ap.add_argument("--data-dir", help="data location used by dataset_loader.py")
    ap.add_argument("--threshold", type=int, default=6, help="max Hamming distance of 64-bit pHash")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/overlap")
    args = ap.parse_args()
    if args.reviewed_pairs and not args.leakage:
        ap.error("--reviewed-pairs requires --leakage")
    if args.write_exclude and not args.leakage:
        ap.error("--write-exclude requires --leakage")
    # Read before replacing the generated CSV, so that it can be used as its own review input.
    reviewed = pd.read_csv(resolve_path(args.reviewed_pairs), keep_default_na=False) if args.reviewed_pairs else None
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.leakage:
        previous_pairs = out / f"leakage_{args.leakage}_pairs.csv"
        if reviewed is None and previous_pairs.exists():
            previous = pd.read_csv(previous_pairs, keep_default_na=False)
            if {"pixel_sha256", "reference_pixel_sha256", "decision"}.issubset(previous.columns):
                reviewed = previous
                log.info("Preserving decisions from %s", previous_pairs)
        splits_dir = args.splits_dir or resolve_path(args.data_dir or "data") / "splits"
        df = load_splits(args.leakage, splits_dir)
        target = exclude_path(args.leakage, splits_dir)
        # Shared exclusion CSVs retain enough evidence to replay confirmed decisions
        # even on a teammate's checkout without the ignored candidate/preview files.
        if target.exists():
            existing = pd.read_csv(target, keep_default_na=False)
            keys = ["image_id", "reference_image_id", "pixel_sha256", "reference_pixel_sha256"]
            if set(keys + ["verification"]).issubset(existing.columns):
                restored = existing[keys].assign(decision="duplicate")
                reviewed = (restored if reviewed is None else pd.concat([restored, reviewed], ignore_index=True)
                            .drop_duplicates(keys[:2], keep="last"))
        pairs, summary = split_overlap_report(df, args.threshold, args.workers)
        tag = f"leakage_{args.leakage}"
        if args.write_exclude or reviewed is not None:
            pairs = leakage_candidates(df, args.threshold, args.workers)
            if reviewed is not None:
                pairs = apply_pair_review(pairs, reviewed)
            excl = leakage_exclusions(pairs)
            summary["exclusion_policy"] = "identical RGB pixels or explicit visual confirmation; test > val > train"
            summary["n_candidate_pairs"] = len(pairs)
            summary["pair_decisions"] = pairs["decision"].value_counts().to_dict()
            summary["review_complete"] = not pairs["decision"].eq("unconfirmed").any()
            summary["n_train_val_excluded"] = len(excl)
            summary["exclusions_by_split"] = excl["split"].value_counts().to_dict()
            kept = df.loc[~df["image_id"].isin(excl["image_id"])]
            summary["effective_split_sizes"] = kept["split"].value_counts().to_dict()
            if args.write_exclude:
                backup = out / "previews" / args.leakage / "previous_exclude.csv"
                if target.exists() and not backup.exists():
                    backup.parent.mkdir(parents=True, exist_ok=True)
                    backup.write_bytes(target.read_bytes())
                excl.to_csv(target, index=False)
                log.info("%s: %d confirmed copies excluded -> %s; images and split assignments unchanged",
                         args.leakage, len(excl), target)
            preview_pairs(pairs, out / "previews" / args.leakage, max(0, args.preview))
            log.info("Pair decisions: %s. Unconfirmed pairs are retained; this does not certify duplicate-free splits.",
                     summary["pair_decisions"])
    elif args.a and args.b:
        pa = load_index(get_spec(args.a, args.data_dir))["path"].tolist()
        pb = load_index(get_spec(args.b, args.data_dir))["path"].tolist()
        pairs, summary = overlap_report(pa, pb, args.threshold, args.workers)
        tag = f"{args.a}_vs_{args.b}"
    else:
        ap.error("give --a and --b, or --leakage")

    pairs.to_csv(out / f"{tag}_pairs.csv", index=False)
    save_json(summary, out / f"{tag}_summary.json")
    log.info("%s: %d / %d images (%.1f%%) have a pHash candidate (hamming <= %d)", tag,
             summary["n_a_with_match"], summary["n_a"], 100 * summary["frac_a_with_match"], args.threshold)
    log.info("Inspect a sample of %s before trusting the threshold.", out / f"{tag}_pairs.csv")
    if "val_vs_train" in summary:
        val = summary["val_vs_train"]
        log.info("Validation vs. train: %d / %d images have a pHash candidate",
                 val["n_a_with_match"], val["n_a"])


if __name__ == "__main__":
    main()
