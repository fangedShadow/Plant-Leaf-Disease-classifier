#!/usr/bin/env python
"""(Re-)evaluate trained runs in-domain and cross-domain.

    python scripts/evaluate.py results/runs/baseline_resnet50_binary_seed42
    python scripts/evaluate.py results/runs/*binary* --targets plantdoc cassava
    python scripts/evaluate.py results/runs/baseline_resnet50_multiclass_seed42 --splits val test

Each run gets metrics.json (accuracy, macro-F1, bootstrap 95% CIs, per-class breakdown,
confusion matrix, lab-to-field gap) and predictions/<dataset>_<split>.csv.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.engine import evaluate_run  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--targets", nargs="*", default=None, help="override eval.targets from the run's config")
    ap.add_argument("--splits", nargs="*", default=None, help="default: eval.splits (test)")
    ap.add_argument("--bootstrap", type=int, default=None)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    for run_dir in args.run_dirs:
        if not (Path(run_dir) / "best.pt").exists():
            print(f"skip {run_dir}: no best.pt")
            continue
        evaluate_run(run_dir, targets=args.targets, splits=args.splits, n_boot=args.bootstrap, device=args.device)


if __name__ == "__main__":
    main()
