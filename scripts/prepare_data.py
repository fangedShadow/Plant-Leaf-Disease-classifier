#!/usr/bin/env python
"""Index each raw download and write processed (downscaled) copies plus index.csv.

    python scripts/prepare_data.py --datasets all
    python scripts/prepare_data.py --datasets leaves_binary --short-side 320

Output: data/processed/<name>/images/... and data/processed/<name>/index.csv

Images are downscaled so the short side is at most --short-side (default 320; training uses
224 crops). Several sources are multi-megapixel (Leaves Healthy or Diseased is ~7 GB for
4.5k images; Plant Pathology 2021 ~16 GB), and decoding them every epoch would bottleneck the
GPU. Masks, splits and training all read the processed copies, so everyone uses the same pixels.

Also prints raw labels the label maps do not cover, which catches folder-name typos early.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.data.label_maps import LabelMap  # noqa: E402
from lab2field.data.registry import BENCHMARK_DATASETS, load_registry  # noqa: E402
from lab2field.data.sources import prepare_dataset  # noqa: E402
from lab2field.utils import get_logger  # noqa: E402

log = get_logger()
LABEL_MAPS = ["configs/label_maps/binary.yaml", "configs/label_maps/multiclass.yaml"]


def main() -> None:
    registry = load_registry()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--short-side", type=int, default=320, help="0 keeps original resolution")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    names = list(BENCHMARK_DATASETS) if args.datasets == ["all"] else args.datasets

    maps = [LabelMap.from_yaml(p) for p in LABEL_MAPS]
    for name in names:
        spec = registry[name]
        index = prepare_dataset(spec, args.short_side or None, args.overwrite, args.workers)
        print(index["label"].value_counts().to_string(), "\n")
        for lm in maps:
            if lm.supports(name):
                missing = lm.unmapped(name, index["label"], spec.is_multilabel)
                if len(missing):
                    log.warning("%s: %d raw labels not covered by %s label map:\n%s",
                                name, len(missing), lm.name, missing.to_string())


if __name__ == "__main__":
    main()
