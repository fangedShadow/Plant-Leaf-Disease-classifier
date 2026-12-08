"""Evaluation: in-domain (lab test split) and cross-domain (each field test split).

The proposal treats cross-domain accuracy as the main result and in-domain accuracy as a
sanity check. ``evaluate_run`` writes ``metrics.json`` and one predictions CSV per eval set:

    results/runs/<run>/metrics.json
    results/runs/<run>/predictions/<dataset>_<split>.csv
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

from lab2field.config import get, resolve_path
from lab2field.data.dataset import LeafDataset, load_task_frame
from lab2field.data.label_maps import LabelMap
from lab2field.data.transforms import build_transforms
from lab2field.metrics import classification_metrics, domain_gap
from lab2field.models import normalization
from lab2field.utils import get_device, get_logger, save_json

log = get_logger()


@torch.no_grad()
def predict(model: torch.nn.Module, loader: DataLoader, device: torch.device, amp: bool = True,
            criterion: torch.nn.Module | None = None) -> dict:
    """Run the model over a loader. Batches may be (x, y) or (x, y, path)."""
    model.eval()
    ys, preds, probs, paths, loss_sum, n = [], [], [], [], 0.0, 0
    for batch in loader:
        x, y = batch[0].to(device, non_blocking=True), batch[1].to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
            logits = model(x)
        logits = logits.float()
        if criterion is not None:
            loss_sum += criterion(logits, y).item() * len(y)
        p = logits.softmax(1)
        ys.append(y.cpu())
        preds.append(p.argmax(1).cpu())
        probs.append(p.cpu())
        if len(batch) > 2:
            paths.extend(batch[2])
        n += len(y)
    return {
        "y_true": torch.cat(ys).numpy() if ys else np.array([], dtype=int),
        "y_pred": torch.cat(preds).numpy() if preds else np.array([], dtype=int),
        "probs": torch.cat(probs).numpy() if probs else np.zeros((0, 0)),
        "paths": paths,
        "loss": loss_sum / max(n, 1) if criterion is not None else None,
    }


def evaluate_run(run_dir: str | Path, targets: list[str] | None = None, splits: list[str] | None = None,
                 n_boot: int | None = None, device: str | None = None, num_workers: int | None = None) -> dict:
    from lab2field.engine.checkpoint import load_checkpoint

    run_dir = resolve_path(run_dir)
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = get_device(device)
    model, ckpt = load_checkpoint(run_dir / "best.pt", device)
    label_map = LabelMap.from_yaml(get(cfg, "task.label_map"))
    mean, std = normalization(model)
    tf = build_transforms(cfg, train=False, mean=mean, std=std)
    seg = cfg.get("segmentation")  # background removal is applied at test time too
    splits = splits or get(cfg, "eval.splits", ["test"])
    targets = targets if targets is not None else get(cfg, "eval.targets", [])
    n_boot = get(cfg, "eval.bootstrap", 1000) if n_boot is None else n_boot
    workers = cfg.get("num_workers", 4) if num_workers is None else num_workers
    lab = get(cfg, "task.train_dataset")
    field_seen = get(cfg, "field_data.dataset") if get(cfg, "field_data.enabled") else None
    max_images = get(cfg, "debug.max_images_per_split")

    eval_sets = ([(lab, "in_domain")] if get(cfg, "eval.in_domain", True) else []) + \
                [(t, "cross_domain") for t in targets if t != lab]
    results = {
        "run": run_dir.name,
        "experiment": cfg.get("experiment", {}),
        "task": get(cfg, "task.name"),
        "model": ckpt["model_name"],
        "implementation": ckpt.get("implementation"),
        "num_parameters": ckpt.get("num_parameters"),
        "best_validation": ckpt.get("val_metrics"),
        "best_epoch": ckpt.get("epoch"),
        "field_data": cfg.get("field_data") if field_seen else None,
        "debug_max_images_per_split": max_images,  # set only for smoke tests; never report these runs
        "evaluation_splits": splits,
        "val_fraction": get(cfg, "eval.val_fraction"),
        "eval": {},
    }
    pred_dir = run_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)

    for dataset, domain in eval_sets:
        if not label_map.supports(dataset):
            log.warning("Label map %s has no mapping for %s; skipping", label_map.name, dataset)
            continue
        for split in splits:
            fraction = get(cfg, "eval.val_fraction") if split == "val" and domain == "cross_domain" else None
            frame, stats = load_task_frame(dataset, split, label_map, cfg.get("splits_dir", "data/splits"),
                                           fraction=fraction, max_images=max_images, seed=cfg.get("seed", 0))
            if frame.empty:
                raise ValueError(f"{dataset}/{split}: no mapped images remain for evaluation")
            loader = DataLoader(LeafDataset(frame, tf, seg, return_path=True),
                                batch_size=get(cfg, "eval.batch_size", 128), shuffle=False, num_workers=workers)
            out = predict(model, loader, device)
            m = classification_metrics(out["y_true"], out["y_pred"], label_map.classes, n_boot=n_boot)
            m.update({"domain": domain, "excluded": stats.excluded, "total_in_split": stats.total,
                      "used_in_split": stats.used,
                      "field_data_seen_in_training": dataset == field_seen})
            results["eval"][f"{dataset}/{split}"] = m
            pd.DataFrame({
                "image_id": frame["image_id"].tolist(),
                "path": out["paths"],
                "label": [label_map.classes[i] for i in out["y_true"]],
                "pred": [label_map.classes[i] for i in out["y_pred"]],
                "confidence": out["probs"].max(1) if len(out["probs"]) else [],
            }).to_csv(pred_dir / f"{dataset}_{split}.csv", index=False)
            log.info("%-24s %-6s %-12s n=%-5d acc=%.4f macro-F1=%.4f", dataset, split, domain,
                     m["n"], m["accuracy"], m["macro_f1"])

    in_key = next((k for k, v in results["eval"].items() if v["domain"] == "in_domain"), None)
    if in_key:
        for v in results["eval"].values():
            if v["domain"] == "cross_domain":
                v["gap_accuracy"] = domain_gap(results["eval"][in_key], v, "accuracy")
                v["gap_macro_f1"] = domain_gap(results["eval"][in_key], v, "macro_f1")

    # Keep validation decisions separate from the final test artifacts and benchmark.
    filename = "metrics.json" if "test" in splits else "metrics_" + "_".join(splits) + ".json"
    save_json(results, run_dir / filename)
    return results
