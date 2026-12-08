#!/usr/bin/env python
"""Near-duplicate checks with perceptual hashes.

1) Lab sets vs. PlantVillage (proposal: "Before training, we will check whether the two given
   datasets overlap with PlantVillage, since many Kaggle leaf datasets are drawn from it"):

    python dataset_loader.py --datasets plantvillage
    python scripts/check_overlap.py --a plant_leaf_diseases --b plantvillage
    python scripts/check_overlap.py --a leaves_binary       --b plantvillage

2) Train/test leakage inside one dataset (run after dataset_loader.py):

    python scripts/check_overlap.py --leakage plantdoc --write-exclude

Results go to results/overlap/. Record the outcome in docs/DATASETS.md: overlap with
PlantVillage does not invalidate the lab-to-field benchmark (PlantVillage is lab data too), but
it has to be reported, and it matters if the 99.35% / 31.4% numbers of Mohanty et al. are
compared with ours.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.config import resolve_path  # noqa: E402
from lab2field.data.dedup import leakage_exclusions, overlap_report, split_overlap_report  # noqa: E402
from lab2field.data.registry import get_spec, load_index  # noqa: E402
from lab2field.data.splits import exclude_path, load_splits  # noqa: E402
from lab2field.utils import get_logger, save_json  # noqa: E402

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", help="dataset to check (each image gets its nearest match in --b)")
    ap.add_argument("--b", help="reference dataset")
    ap.add_argument("--leakage", help="check test vs. train+val, and val vs. train")
    ap.add_argument("--write-exclude", action="store_true",
                    help="with --leakage: write <splits_dir>/<name>_exclude.csv listing train/val images that "
                         "near-duplicate a test image; training then skips them (the test split is unchanged)")
    ap.add_argument("--splits-dir", help="defaults to <data-dir>/splits")
    ap.add_argument("--data-dir", help="data location used by dataset_loader.py")
    ap.add_argument("--threshold", type=int, default=6, help="max Hamming distance of 64-bit pHash")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", default="results/overlap")
    args = ap.parse_args()
    out = resolve_path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.leakage:
        splits_dir = args.splits_dir or resolve_path(args.data_dir or "data") / "splits"
        df = load_splits(args.leakage, splits_dir)
        pairs, summary = split_overlap_report(df, args.threshold, args.workers)
        tag = f"leakage_{args.leakage}"
        if args.write_exclude:
            excl = leakage_exclusions(df, args.threshold, args.workers)
            excl.to_csv(exclude_path(args.leakage, splits_dir), index=False)
            summary["n_train_val_excluded"] = len(excl)
            log.info("%s: %d train/val images near-duplicate a test image -> %s (dropped from training)",
                     args.leakage, len(excl), exclude_path(args.leakage, splits_dir))
    elif args.a and args.b:
        pa = load_index(get_spec(args.a, args.data_dir))["path"].tolist()
        pb = load_index(get_spec(args.b, args.data_dir))["path"].tolist()
        pairs, summary = overlap_report(pa, pb, args.threshold, args.workers)
        tag = f"{args.a}_vs_{args.b}"
    else:
        ap.error("give --a and --b, or --leakage")

    pairs.to_csv(out / f"{tag}_pairs.csv", index=False)
    save_json(summary, out / f"{tag}_summary.json")
    log.info("%s: %d / %d images (%.1f%%) have a near-duplicate (hamming <= %d)", tag,
             summary["n_a_with_match"], summary["n_a"], 100 * summary["frac_a_with_match"], args.threshold)
    log.info("Inspect a sample of %s before trusting the threshold.", out / f"{tag}_pairs.csv")
    if "val_vs_train" in summary:
        val = summary["val_vs_train"]
        log.info("Validation vs. train: %d / %d images have a near-duplicate",
                 val["n_a_with_match"], val["n_a"])


if __name__ == "__main__":
    main()
