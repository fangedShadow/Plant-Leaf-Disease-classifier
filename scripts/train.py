#!/usr/bin/env python
"""Train one experiment, then (by default) evaluate it in-domain and cross-domain.

    python scripts/train.py configs/experiments/baseline/resnet50_binary.yaml
    python scripts/train.py configs/experiments/fixes/field_finetune_binary.yaml \
        --set field_data.dataset=cassava field_data.fraction=0.05
    python scripts/train.py configs/experiments/baseline/resnet50_binary.yaml --set seed=1 train.epochs=2

Writes results/runs/<run_name>/ (see lab2field.engine.trainer for the layout).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.config import load_config  # noqa: E402
from lab2field.engine import evaluate_run, train, validate_training_data  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="config overrides")
    ap.add_argument("--device", default=None)
    ap.add_argument("--no-eval", action="store_true", help="skip the evaluation after training")
    ap.add_argument("--check-data", action="store_true", help="check split paths/exclusions only; no model or training")
    args = ap.parse_args()

    cfg = load_config(args.config, args.set)
    if args.check_data:
        validate_training_data(cfg)
        print("Data paths and required exclusions are valid; no model was built or run.")
        return
    run_dir = train(cfg, device=args.device)
    if not args.no_eval:
        evaluate_run(run_dir, device=args.device)


if __name__ == "__main__":
    main()
