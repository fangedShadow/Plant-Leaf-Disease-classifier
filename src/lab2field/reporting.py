"""Benchmark table and figures (proposal, deliverable: "a benchmark of lab-to-field accuracy
across five public datasets").

``collect_runs`` flattens every ``results/runs/*/metrics.json`` into one long table (one row
per run x eval set). ``benchmark_table`` pivots it to the headline view: one row per run,
in-domain columns, then a pair of (accuracy, macro-F1) columns per field dataset.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from lab2field.config import resolve_path
from lab2field.utils import load_json

FIX_ORDER = ["none", "heavy_aug", "segmentation", "transformer", "field_finetune", "combined"]
MODEL_NAMES = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "vit_b16": "ViT-B/16",
               "dinov2_vitb14": "DINOv2", "efficientnet_b0_custom": "EfficientNet-B0 (self-implemented)"}


def short_label(row: pd.Series) -> str:
    """Figure label for a run, e.g. 'ResNet-50', '+Segmentation', 'DINOv2', '+10% plantdoc'."""
    if pd.notna(row.get("label")) and row.get("label"):
        label = row["label"]
        if pd.notna(row.get("field_fraction")):
            label += f" ({100 * float(row['field_fraction']):g}% {row['field_dataset']})"
        return label
    model = MODEL_NAMES.get(row["model"], row["model"])
    fix = row["fix"]
    if fix == "heavy_aug":
        return "+Heavy aug"
    if fix == "segmentation":
        return "+Segmentation"
    if fix == "field_finetune":
        return f"+{int(round(100 * float(row['field_fraction'])))}% {row['field_dataset']}"
    if fix == "combined":
        return "Combined"
    return model


def collect_runs(runs_dir: str | Path = "results/runs", include_debug: bool = False) -> pd.DataFrame:
    """Flatten metrics.json files. Smoke-test runs (debug image limit) are skipped unless asked for."""
    rows = []
    for path in sorted(resolve_path(runs_dir).glob("*/metrics.json")):
        m = load_json(path)
        if m.get("debug_max_images_per_split") and not include_debug:
            continue
        exp = m.get("experiment", {})
        fd = m.get("field_data") or {}
        for key, ev in m["eval"].items():
            dataset, split = key.split("/")
            rows.append({
                "run": m["run"], "task": m["task"], "model": m["model"],
                "stage": exp.get("stage"), "fix": exp.get("fix"),
                "label": exp.get("label"),
                "field_dataset": fd.get("dataset"), "field_fraction": fd.get("fraction"), "field_mode": fd.get("mode"),
                "eval_dataset": dataset, "split": split, "domain": ev["domain"], "n": ev["n"],
                "excluded": ev.get("excluded"), "accuracy": ev["accuracy"], "macro_f1": ev["macro_f1"],
                "accuracy_lo": (ev.get("accuracy_ci95") or [np.nan, np.nan])[0],
                "accuracy_hi": (ev.get("accuracy_ci95") or [np.nan, np.nan])[1],
                "macro_f1_lo": (ev.get("macro_f1_ci95") or [np.nan, np.nan])[0],
                "macro_f1_hi": (ev.get("macro_f1_ci95") or [np.nan, np.nan])[1],
                "seen_in_training": ev.get("field_data_seen_in_training", False),
            })
    return pd.DataFrame(rows)


def benchmark_table(long: pd.DataFrame, split: str = "test") -> pd.DataFrame:
    """Wide table: run x (in-domain, each field dataset) x (accuracy, macro-F1)."""
    if long.empty:
        return long
    df = long[long["split"] == split].copy()
    df["column"] = np.where(df["domain"] == "in_domain", "in_domain", df["eval_dataset"])
    wide = df.pivot_table(index=["task", "fix", "model", "run"], columns="column",
                          values=["accuracy", "macro_f1"], aggfunc="first")
    wide = wide.swaplevel(0, 1, axis=1).sort_index(axis=1)
    order = {f: i for i, f in enumerate(FIX_ORDER)}
    wide = wide.reset_index()
    wide["_o"] = wide[("fix", "")].map(order).fillna(len(order))
    return wide.sort_values([("task", ""), ("_o", ""), ("run", "")]).drop(columns=[("_o", "")])


def to_markdown(wide: pd.DataFrame, digits: int = 3) -> str:
    flat = wide.copy()
    flat.columns = [" ".join(c for c in col if c).strip() if isinstance(col, tuple) else col for col in flat.columns]
    return flat.round(digits).to_markdown(index=False)


def plot_gap(long: pd.DataFrame, task: str, metric: str = "macro_f1", out: str | Path | None = None):
    """Grouped bars: per run, the in-domain score next to each field dataset's score, with 95% CIs."""
    import matplotlib.pyplot as plt

    df = long[(long["task"] == task) & (long["split"] == "test")]
    if df.empty:
        return None
    meta = df.drop_duplicates("run").copy()
    meta["_o"] = meta["fix"].map({f: i for i, f in enumerate(FIX_ORDER)}).fillna(len(FIX_ORDER))
    meta["_base"] = ~((meta["fix"] == "none") & (meta["model"] == "resnet50"))  # ResNet-50 baseline first
    meta = meta.sort_values(["_o", "_base", "field_fraction", "run"])
    runs = list(meta["run"])
    labels = [short_label(r) for _, r in meta.iterrows()]
    sets = ["in_domain"] + sorted(df.loc[df["domain"] == "cross_domain", "eval_dataset"].unique())
    width = 0.8 / len(sets)
    fig, ax = plt.subplots(figsize=(max(6, 0.9 * len(runs)), 3.5))
    for k, s in enumerate(sets):
        sub = df[df["domain"] == "in_domain"] if s == "in_domain" else df[df["eval_dataset"] == s]
        sub = sub.set_index("run").reindex(runs)
        y = sub[metric].to_numpy()
        err = np.vstack([y - sub[f"{metric}_lo"].to_numpy(), sub[f"{metric}_hi"].to_numpy() - y])
        ax.bar(np.arange(len(runs)) + k * width, y, width, yerr=np.nan_to_num(err), capsize=2, label=s)
    ax.set_xticks(np.arange(len(runs)) + width * (len(sets) - 1) / 2, labels, rotation=30, ha="right")
    ax.set_ylabel(metric.replace("_", "-"))
    ax.set_ylim(0, 1)
    ax.set_title(f"Lab-to-field gap ({task})")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
    return fig


def plot_fewshot_curve(long: pd.DataFrame, task: str, metric: str = "macro_f1", out: str | Path | None = None):
    """Field score vs. share of field training images (0% = the baseline run)."""
    import matplotlib.pyplot as plt

    df = long[(long["task"] == task) & (long["split"] == "test") & (long["domain"] == "cross_domain")]
    ft = df[(df["fix"] == "field_finetune") & df["seen_in_training"]]
    base = df[(df["fix"] == "none") & (df["model"] == "resnet50")]
    if ft.empty:
        return None
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for ds, g in ft.groupby("eval_dataset"):
        g = g.sort_values("field_fraction")
        x = [0.0] + list(100 * g["field_fraction"])
        b = base[base["eval_dataset"] == ds][metric]
        y = [b.iloc[0] if len(b) else np.nan] + list(g[metric])
        ax.plot(x, y, marker="o", label=ds)
    ax.set_xlabel("% of field train split used")
    ax.set_ylabel(metric.replace("_", "-"))
    ax.set_title(f"Few-shot field fine-tuning ({task})")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
    return fig


def plot_confusion(cm: list[list[int]], class_names: list[str], title: str = "", out: str | Path | None = None,
                   normalize: bool = True):
    """Confusion matrix for the per-class error breakdown (Stage 3)."""
    import matplotlib.pyplot as plt

    cm = np.asarray(cm, dtype=float)
    keep = (cm.sum(1) > 0) | (cm.sum(0) > 0)  # hide classes absent from this eval set
    cm, names = cm[keep][:, keep], [n for n, k in zip(class_names, keep, strict=True) if k]
    if normalize:
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(0.45 * len(names) + 3, 0.45 * len(names) + 2.5))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(names)), names, rotation=90, fontsize=7)
    ax.set_yticks(range(len(names)), names, fontsize=7)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
    return fig
