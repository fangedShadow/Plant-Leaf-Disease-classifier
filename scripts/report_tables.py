#!/usr/bin/env python
"""Markdown tables for the final report, generated from results/runs/*/metrics.json.

    python scripts/report_tables.py --task multiclass --out reports/tables_multiclass.md

Tables (numbers only, no interpretation):
    1. main results: in-domain and every field set, accuracy and macro-F1 with 95% CIs
    2. difference to the ResNet-50 baseline on each field set, with a paired bootstrap 95% CI
       (same test images resampled for both runs)
    3. per-class F1 on each field set, one column per run
    4. predictions per class on each field set (to see whether a model collapses onto a few classes)
    5. Grad-CAM: cam_in_leaf vs. leaf_area (if scripts/gradcam_analysis.py has run)
    6. images and epochs per run (data.json, history.csv)
    7. mean ± standard deviation over training seeds, for configs run with more than one seed
Tables 1-6 use the runs of --seed (default 42).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.config import resolve_path  # noqa: E402
from lab2field.metrics import classification_metrics  # noqa: E402

ORDER = ["none", "heavy_aug", "segmentation", "transformer", "field_finetune", "combined"]


def label(m: dict) -> str:
    exp = m["experiment"]
    name = {"baseline_resnet50": "ResNet-50 (baseline)", "baseline_efficientnet_b0": "EfficientNet-B0",
            "fix_heavy_aug": "+ heavy augmentation", "fix_segmentation": "+ leaf segmentation",
            "fix_vit_b16": "ViT-B/16", "fix_dinov2": "DINOv2 ViT-B/14",
            "fix_field_finetune": "+ field fine-tuning"}
    base = exp.get("label") or next((v for k, v in name.items() if exp["name"].startswith(k)), exp["name"])
    fd = m.get("field_data") or {}
    if fd:
        base += f" ({int(round(100 * float(fd['fraction'])))}% {fd['dataset']})"
    return base


def load_runs(runs_dir: Path, task: str) -> list[dict]:
    runs = []
    for p in sorted(runs_dir.glob("*/metrics.json")):
        m = json.loads(p.read_text(encoding="utf-8"))
        if m.get("debug_max_images_per_split") or m.get("task") != task:
            continue
        m["_dir"] = p.parent
        seed = re.search(r"_seed(\d+)$", m["run"])
        m["_seed"] = int(seed.group(1)) if seed else None
        m["_config"] = m["run"][:seed.start()] if seed else m["run"]
        m["_label"] = label(m)
        runs.append(m)
    fd = lambda m: float((m.get("field_data") or {}).get("fraction", 0))  # noqa: E731
    runs.sort(key=lambda m: (ORDER.index(m["experiment"].get("fix", "none")) if m["experiment"].get("fix") in ORDER
                             else 99, not m["experiment"]["name"].startswith("baseline_resnet50"),
                             m["experiment"]["name"], fd(m)))
    return runs


def ci(v: float, lo_hi: list[float]) -> str:
    return f"{v:.3f} [{lo_hi[0]:.3f}, {lo_hi[1]:.3f}]"


def opt3(v: float | None) -> str:
    """3 decimals, or a dash when there was nothing to average (e.g. no wrong predictions)."""
    return "—" if v is None or v != v else f"{v:.3f}"


def predictions(m: dict, key: str) -> pd.DataFrame:
    ds, split = key.split("/")
    return pd.read_csv(m["_dir"] / "predictions" / f"{ds}_{split}.csv")


def paired_diff(a: pd.DataFrame, b: pd.DataFrame, classes: list[str], n_boot: int = 2000, seed: int = 0):
    """macro-F1 and accuracy of b minus a, bootstrap over the same test images.

    ``classes`` is the model's full class list; macro-F1 averages over the classes present in the
    (resampled) ground truth, as in lab2field.metrics.
    """
    def keyed(frame):
        frame = frame.copy()
        # Earlier runs saved only machine-specific paths; newer runs save stable IDs too.
        frame["_image_id"] = frame["image_id"] if "image_id" in frame else frame["path"].map(
            lambda p: str(p).replace("\\", "/").split("/images/", 1)[-1])
        assert frame["_image_id"].is_unique, "duplicate image IDs in predictions"
        return frame.sort_values("_image_id").reset_index(drop=True)

    a, b = keyed(a), keyed(b)
    assert a["_image_id"].equals(b["_image_id"]), "runs were scored on different images"
    assert a["label"].equals(b["label"]), "runs were scored with different ground-truth labels"
    idx = {c: i for i, c in enumerate(classes)}
    yt = a["label"].map(idx).to_numpy()
    pa, pb = a["pred"].map(idx).to_numpy(), b["pred"].map(idx).to_numpy()

    def f1(y, p):
        return classification_metrics(y, p, classes, n_boot=0)["macro_f1"]

    rng = np.random.default_rng(seed)
    d_f1, d_acc = [], []
    for _ in range(n_boot):
        i = rng.integers(0, len(yt), len(yt))
        d_f1.append(f1(yt[i], pb[i]) - f1(yt[i], pa[i]))
        d_acc.append((pb[i] == yt[i]).mean() - (pa[i] == yt[i]).mean())
    point_f1, point_acc = f1(yt, pb) - f1(yt, pa), (pb == yt).mean() - (pa == yt).mean()
    return point_acc, np.percentile(d_acc, [2.5, 97.5]), point_f1, np.percentile(d_f1, [2.5, 97.5])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="multiclass")
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--baseline", default="baseline_resnet50_{task}_seed{seed}")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--out", help="write here (UTF-8) instead of stdout")
    ap.add_argument("--seed", type=int, default=42, help="seed of the runs in tables 1-6; table 7 pools all seeds")
    args = ap.parse_args()
    all_runs = load_runs(resolve_path(args.runs_dir), args.task)
    runs = [m for m in all_runs if m["_seed"] == args.seed]
    if not runs:
        raise SystemExit("no runs")
    out = []

    # 1. main table
    keys = sorted({k for m in runs for k in m["eval"]}, key=lambda k: (m_dom(runs, k) != "in_domain", k))
    out.append("### Main results (test splits; 95% bootstrap CI)\n")
    head = ["Model"] + [f"{k.split('/')[0]} {met}" for k in keys for met in ("acc", "macro-F1")]
    out.append("| " + " | ".join(head) + " |")
    out.append("|" + "---|" * len(head))
    for m in runs:
        cells = [m["_label"]]
        for k in keys:
            e = m["eval"].get(k)
            if e is None:
                cells += ["", ""]
                continue
            mark = " †" if e.get("field_data_seen_in_training") else ""
            cells += [ci(e["accuracy"], e["accuracy_ci95"]) + mark, ci(e["macro_f1"], e["macro_f1_ci95"]) + mark]
        out.append("| " + " | ".join(cells) + " |")
    ns = {k: next(m["eval"][k]["n"] for m in runs if k in m["eval"]) for k in keys}
    out.append("\nn per test set: " + ", ".join(f"{k} = {v}" for k, v in ns.items())
               + ". † the model saw a few labelled images from this dataset's *train* split.\n")

    # 2. paired differences to the baseline on field sets
    base_name = args.baseline.format(task=args.task, seed=args.seed)
    base = next((m for m in runs if m["_dir"].name == base_name), None)
    field_keys = [k for k in keys if m_dom(runs, k) == "cross_domain"]
    if base is not None:
        out.append(f"### Difference to {base['_label']} on field test sets "
                   f"(paired bootstrap, {args.n_boot} resamples)\n")
        out.append("| Model | Set | Δ accuracy [95% CI] | Δ macro-F1 [95% CI] |")
        out.append("|---|---|---|---|")
        for k in field_keys:
            pa = predictions(base, k)
            classes = list(base["eval"][k]["per_class"].keys())
            for m in runs:
                if m is base or k not in m["eval"]:
                    continue
                da, da_ci, df, df_ci = paired_diff(pa, predictions(m, k), classes, args.n_boot)
                out.append(f"| {m['_label']} | {k.split('/')[0]} | {da:+.3f} [{da_ci[0]:+.3f}, {da_ci[1]:+.3f}] "
                           f"| {df:+.3f} [{df_ci[0]:+.3f}, {df_ci[1]:+.3f}] |")
        out.append("")

    # 3./4. per-class F1 and prediction counts on field sets
    for k in field_keys:
        classes = runs[0]["eval"][k]["classes_present"]
        all_classes = list(runs[0]["eval"][k]["per_class"].keys())
        out.append(f"### Per-class F1 on {k} (support = test images of the class)\n")
        out.append("| Class | support | " + " | ".join(m["_label"] for m in runs if k in m["eval"]) + " |")
        out.append("|---|---|" + "---|" * sum(k in m["eval"] for m in runs))
        for c in classes:
            sup = runs[0]["eval"][k]["per_class"][c]["support"]
            out.append(f"| {c} | {sup} | " + " | ".join(f"{m['eval'][k]['per_class'][c]['f1']:.2f}"
                                                       for m in runs if k in m["eval"]) + " |")
        out.append(f"\n### Number of {k} test images predicted as each class\n")
        out.append("| Class | support | " + " | ".join(m["_label"] for m in runs if k in m["eval"]) + " |")
        out.append("|---|---|" + "---|" * sum(k in m["eval"] for m in runs))
        for c in all_classes:
            sup = runs[0]["eval"][k]["per_class"][c]["support"]
            out.append(f"| {c}{'' if c in classes else ' (not in test set)'} | {sup} | "
                       + " | ".join(str(m["eval"][k]["per_class"][c]["n_predicted"]) for m in runs if k in m["eval"])
                       + " |")
        out.append("")

    # 5. Grad-CAM
    rows = []
    for m in runs:
        for sj in sorted((m["_dir"] / "gradcam").glob("*/summary.json")):
            s = json.loads(sj.read_text(encoding="utf-8"))
            if s.get("split", "test") != "test":
                continue
            rows.append(f"| {m['_label']} | {s['dataset']} | {s['n']} | {s['cam_in_leaf_mean']:.3f} | "
                        f"{s['leaf_area_mean']:.3f} | {s['cam_in_leaf_mean'] - s['leaf_area_mean']:+.3f} | "
                        f"{opt3(s['cam_in_leaf_correct'])} | {opt3(s['cam_in_leaf_wrong'])} |")
    if rows:
        out.append("### Grad-CAM: share of heatmap energy inside the colour-threshold leaf mask\n")
        out.append("| Model | Test set | n | cam_in_leaf | leaf_area | difference | cam_in_leaf (correct) "
                   "| cam_in_leaf (wrong) |")
        out.append("|---|---|---|---|---|---|---|---|")
        out += rows
        out.append("\nleaf_area is what a uniform heatmap would score. Same seeded images for every model; "
                   "— = no wrong predictions among them.\n")

    # 6. data and epochs
    out.append("### Images and epochs per run\n")
    out.append("| Model | train images | val images | train/val skipped (test near-duplicates) | epochs run "
               "| best epoch |")
    out.append("|---|---|---|---|---|---|")
    for m in runs:
        d = json.loads((m["_dir"] / "data.json").read_text(encoding="utf-8"))
        def used(suffix: str, d: dict = d) -> int:
            return sum(v.get("used", v.get("mapped", 0)) for kk, v in d.items()
                       if kk.endswith(suffix) and isinstance(v, dict))
        tr, va = used("train"), used("val")
        leak = sum(v.get("leakage_excluded", 0) for v in d.values() if isinstance(v, dict))
        hist = pd.read_csv(m["_dir"] / "history.csv")
        out.append(f"| {m['_label']} | {tr} | {va} | {leak} | {len(hist)} | {m.get('best_epoch')} |")
    # 7. across seeds
    groups: dict[str, list[dict]] = {}
    for m in all_runs:
        groups.setdefault(m["_config"], []).append(m)
    multi = [g for g in groups.values() if len(g) > 1]
    if multi:
        order = {m["_config"]: i for i, m in enumerate(runs)}
        multi.sort(key=lambda g: order.get(g[0]["_config"], 99))
        out.append("\n### Across seeds: mean ± standard deviation over training seeds\n")
        out.append("| Model | seeds | " + " | ".join(f"{k.split('/')[0]} {met}" for k in keys
                                                    for met in ("acc", "macro-F1")) + " |")
        out.append("|---|---|" + "---|" * (2 * len(keys)))
        for g in multi:
            g = sorted(g, key=lambda m: m["_seed"])
            cells = [g[0]["_label"], ", ".join(str(m["_seed"]) for m in g)]
            for k in keys:
                for met in ("accuracy", "macro_f1"):
                    v = np.array([m["eval"][k][met] for m in g if k in m["eval"]])
                    cells.append(f"{v.mean():.3f} ± {v.std(ddof=1):.3f}" if len(v) > 1 else "")
            out.append("| " + " | ".join(cells) + " |")

    text = "\n".join(out) + "\n"
    if args.out:
        resolve_path(args.out).write_text(text, encoding="utf-8")
        print(f"wrote {resolve_path(args.out)}")
    else:
        sys.stdout.buffer.write(text.encode("utf-8"))


def m_dom(runs: list[dict], key: str) -> str:
    return next(m["eval"][key]["domain"] for m in runs if key in m["eval"])


if __name__ == "__main__":
    main()
