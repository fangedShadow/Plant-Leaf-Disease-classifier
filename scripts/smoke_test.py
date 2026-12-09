#!/usr/bin/env python
"""M1 smoke test: run the Stage 1 baselines end to end on real data, on a tiny subset.

    python scripts/smoke_test.py                                 # both tasks, ResNet-50, 64 images/split
    python scripts/smoke_test.py --tasks multiclass --device cpu
    python scripts/smoke_test.py --models resnet50 efficientnet_b0 --max-images 128
    python scripts/smoke_test.py --data-dir /scratch/<project>/data   # splits made with dataset_loader.py --data-dir

For each (task, model) baseline config it:
  1. checks that dataset_loader.py has produced the split CSVs it needs; a task whose lab
     training set is missing is SKIPPED, and missing field targets are dropped from that run
  2. trains for --epochs on at most --max-images images per split (pretrained ImageNet weights)
  3. evaluates in-domain and cross-domain (metrics.json, predictions/*.csv)
  4. runs Grad-CAM on a couple of in-domain test images
  5. builds the benchmark table from the smoke runs

It checks that each step produced sane output, not that the numbers are good: one epoch
on 64 images says nothing about accuracy. Smoke runs go to results/smoke/ with a
"_debug<N>" run name and are excluded from scripts/build_benchmark.py.

Exit code: 0 if every run that was not skipped passed, 1 if any failed, 2 if all were skipped.
"""

from __future__ import annotations

import argparse
import math
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.config import REPO_ROOT, get, load_config, resolve_path  # noqa: E402
from lab2field.data.splits import split_path  # noqa: E402
from lab2field.utils import get_logger, load_json, save_json  # noqa: E402

log = get_logger()
CONFIG = "configs/experiments/baseline/{model}_{task}.yaml"


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def _gradcam_check(run_dir: Path, cfg: dict, device: str | None) -> float:
    """Grad-CAM on two in-domain test images; returns the mean heatmap value."""
    import torch

    from lab2field.data.dataset import LeafDataset, load_task_frame
    from lab2field.data.label_maps import LabelMap
    from lab2field.data.transforms import build_transforms
    from lab2field.engine import load_checkpoint
    from lab2field.explain import GradCamExplainer
    from lab2field.models import normalization
    from lab2field.utils import get_device

    dev = get_device(device)
    model, ckpt = load_checkpoint(run_dir / "best.pt", dev)
    frame, _ = load_task_frame(get(cfg, "task.train_dataset"), "test", LabelMap.from_yaml(get(cfg, "task.label_map")),
                               cfg["splits_dir"], max_images=2, seed=0)
    mean, std = normalization(model)
    ds = LeafDataset(frame, build_transforms(cfg, False, mean, std))
    x = torch.stack([ds[i][0] for i in range(len(ds))]).to(dev)
    cams = GradCamExplainer(model, ckpt["model_name"])(x)
    _check(cams.shape == (len(ds), cfg["image_size"], cfg["image_size"]), f"unexpected CAM shape {cams.shape}")
    _check(bool(((cams >= 0) & (cams <= 1)).all()), "CAM values outside [0, 1]")
    return float(cams.mean())


def run_one(task: str, model: str, args: argparse.Namespace) -> dict:
    from lab2field.engine import evaluate_run, train

    config = CONFIG.format(model=model, task=task)
    row = {"task": task, "model": model, "config": config, "status": "SKIP", "detail": "", "run_dir": ""}
    splits_dir = (resolve_path(args.data_dir) / "splits") if args.data_dir else resolve_path("data/splits")
    base = load_config(config)

    lab = get(base, "task.train_dataset")
    if not split_path(lab, splits_dir).exists():
        row["detail"] = f"no split for {lab}; run: python dataset_loader.py --datasets {lab}"
        return row
    targets = [t for t in get(base, "eval.targets", []) if split_path(t, splits_dir).exists()]
    missing = [t for t in get(base, "eval.targets", []) if t not in targets]

    overrides = [
        f"output_dir={Path(args.out).as_posix()}",
        f"splits_dir={splits_dir.as_posix()}",
        f"debug.max_images_per_split={args.max_images}",
        f"train.epochs={args.epochs}",
        f"train.batch_size={args.batch_size}",
        "train.warmup_epochs=0",
        "train.overwrite=true",
        "eval.splits=[test]",  # debug results only; keep the existing smoke artifact checks
        f"eval.batch_size={args.batch_size}",
        f"eval.targets=[{', '.join(targets)}]",
        f"eval.bootstrap={args.bootstrap}",
        f"num_workers={args.workers}",
        f"model.pretrained={'false' if args.no_pretrained else 'true'}",
    ]
    cfg = load_config(config, overrides)
    t0 = time.time()
    try:
        run_dir = train(cfg, device=args.device)
        row["run_dir"] = str(Path(run_dir).relative_to(REPO_ROOT)) if Path(run_dir).is_relative_to(REPO_ROOT) \
            else str(run_dir)
        _check((run_dir / "best.pt").exists(), "best.pt was not written")
        hist = pd.read_csv(run_dir / "history.csv")
        _check(len(hist) == args.epochs, f"history.csv has {len(hist)} rows, expected {args.epochs}")
        _check(hist["train_loss"].map(math.isfinite).all(), "non-finite training loss")

        res = evaluate_run(run_dir, device=args.device, num_workers=args.workers)
        saved = load_json(run_dir / "metrics.json")
        _check(saved.get("debug_max_images_per_split") == args.max_images, "metrics.json does not mark the debug limit")
        expected = [f"{lab}/test"] + [f"{t}/test" for t in targets]
        for key in expected:
            _check(key in res["eval"], f"no metrics for {key}")
            ev = res["eval"][key]
            _check(ev["n"] > 0, f"{key}: evaluated 0 images")
            _check(0.0 <= ev["accuracy"] <= 1.0 and 0.0 <= ev["macro_f1"] <= 1.0, f"{key}: metric out of range")
            _check((run_dir / "predictions" / f"{key.replace('/', '_')}.csv").exists(), f"{key}: no predictions")
        cross = [k for k in expected[1:] if "gap_macro_f1" in res["eval"][k]]
        _check(len(cross) == len(targets), "lab-to-field gap missing for a field target")

        cam_mean = None if args.no_gradcam else _gradcam_check(run_dir, cfg, args.device)
        row["status"] = "PASS"
        parts = [f"{k.split('/')[0]} n={res['eval'][k]['n']}" for k in expected]
        if missing:
            parts.append(f"targets skipped (no split): {', '.join(missing)}")
        if cam_mean is not None:
            parts.append(f"grad-cam ok (mean {cam_mean:.2f})")
        row["detail"] = "; ".join(parts)
    except Exception as exc:  # report and continue with the other runs
        row["status"] = "FAIL"
        row["detail"] = f"{type(exc).__name__}: {exc}"
        log.error("%s / %s failed:\n%s", task, model, traceback.format_exc())
    row["seconds"] = round(time.time() - t0, 1)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", nargs="+", default=["binary", "multiclass"], choices=["binary", "multiclass"])
    ap.add_argument("--models", nargs="+", default=["resnet50"],
                    choices=["resnet50", "efficientnet_b0", "efficientnet_b0_custom"])
    ap.add_argument("--max-images", type=int, default=64, help="cap per train/val/test split")
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--bootstrap", type=int, default=50)
    ap.add_argument("--workers", type=int, default=0, help="DataLoader workers (0 is safest on Windows)")
    ap.add_argument("--device", default=None, help="cuda | cpu | mps (default: best available)")
    ap.add_argument("--data-dir", default=None, help="the --data-dir given to dataset_loader.py")
    ap.add_argument("--out", default="results/smoke")
    ap.add_argument("--no-pretrained", action="store_true", help="skip downloading ImageNet weights")
    ap.add_argument("--no-gradcam", action="store_true")
    args = ap.parse_args()

    rows = [run_one(task, model, args) for task in args.tasks for model in args.models]

    from lab2field.reporting import benchmark_table, collect_runs, to_markdown

    long = collect_runs(args.out, include_debug=True)
    if not long.empty:
        print("\nBenchmark table built from smoke runs (meaningless numbers, checks the reporting path):")
        print(to_markdown(benchmark_table(long)))

    summary = pd.DataFrame(rows)
    print("\nSmoke test summary")
    print(summary[["task", "model", "status", "seconds", "detail"]].astype(object).fillna("").to_string(index=False))
    save_json({"args": vars(args), "runs": rows}, resolve_path(args.out) / "smoke_summary.json")

    statuses = set(summary["status"])
    if "FAIL" in statuses:
        sys.exit(1)
    if statuses == {"SKIP"}:
        sys.exit(2)


if __name__ == "__main__":
    main()
