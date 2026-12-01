#!/usr/bin/env python
"""Create the fixed train/val/test split for each dataset and write data/splits/<name>.csv.

    python scripts/make_splits.py --datasets all

Run this ONCE, commit data/splits/*.csv, and never regenerate after experiments start
(proposal: "one GitHub repo with a fixed train/test split per dataset, so results from
different members are comparable"). The script refuses to overwrite an existing split unless
you pass --force.

Policy (see configs/datasets.yaml -> split):
  - PlantDoc: official test/ folder is the test split; 15% of train/ becomes val.
  - Everything else: stratified 70 / 15 / 15 (Plant Pathology stratifies on the full
    label combination; combinations with fewer than 6 images are pooled).
  - fewshot_q gives nested, stratified 5/10/20% subsets of train (and val) for Fix 4.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.data.registry import BENCHMARK_DATASETS, get_spec  # noqa: E402
from lab2field.data.sources import load_index  # noqa: E402
from lab2field.data.splits import make_splits, save_splits, split_path, summarize  # noqa: E402
from lab2field.utils import get_logger  # noqa: E402

log = get_logger()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["all"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--splits-dir", default="data/splits")
    ap.add_argument("--force", action="store_true", help="overwrite an existing committed split")
    args = ap.parse_args()
    names = list(BENCHMARK_DATASETS) if args.datasets == ["all"] else args.datasets

    for name in names:
        path = split_path(name, args.splits_dir)
        if path.exists() and not args.force:
            log.warning("%s exists; skipping (use --force only before any experiment has used it)", path)
            continue
        spec = get_spec(name)
        df = make_splits(load_index(spec), spec, args.seed)
        save_splits(df, name, args.splits_dir)
        counts = df["split"].value_counts().to_dict()
        log.info("%s -> %s  %s", name, path, counts)
        print(summarize(df).to_string(), "\n")


if __name__ == "__main__":
    main()
