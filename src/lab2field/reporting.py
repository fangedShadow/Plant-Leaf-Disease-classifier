"""Benchmark table and figures (proposal, deliverable: "a benchmark of lab-to-field accuracy
across five public datasets").

``collect_runs`` flattens every ``results/runs/*/metrics.json`` into one long table (one row
per run x eval set). ``benchmark_table`` pivots it to the headline view: one row per run,
in-domain columns, then a pair of (accuracy, macro-F1) columns per field dataset.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from lab2field.config import resolve_path
from lab2field.utils import load_json

FIX_ORDER = ["none", "heavy_aug", "segmentation", "transformer", "field_finetune", "combined"]
MODEL_ORDER = ["resnet50", "efficientnet_b0", "vit_b16", "dinov2_vitb14"]  # as in the report tables
MODEL_NAMES = {"resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0", "vit_b16": "ViT-B/16",
               "dinov2_vitb14": "DINOv2 ViT-B/14","efficientnet_b0_custom": "EfficientNet-B0 (self-implemented)"}
DATASET_NAMES = {"plant_leaf_diseases": "Plant Leaf Diseases", "leaves_binary": "Leaves Healthy or Diseased",
                 "plantdoc": "PlantDoc", "plant_pathology_2021": "Plant Pathology 2021", "cassava": "Cassava"}
CLASS_NAMES = {
    "Pepper__bell___Bacterial_spot": "Pepper bacterial spot", "Pepper__bell___healthy": "Pepper healthy",
    "Potato___Early_blight": "Potato early blight", "Potato___Late_blight": "Potato late blight",
    "Potato___healthy": "Potato healthy", "Tomato_Bacterial_spot": "Tomato bacterial spot",
    "Tomato_Early_blight": "Tomato early blight", "Tomato_Late_blight": "Tomato late blight",
    "Tomato_Leaf_Mold": "Tomato leaf mold", "Tomato_Septoria_leaf_spot": "Tomato Septoria leaf spot",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Tomato spider mites", "Tomato__Target_Spot": "Tomato target spot",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Tomato yellow leaf curl virus",
    "Tomato__Tomato_mosaic_virus": "Tomato mosaic virus", "Tomato_healthy": "Tomato healthy",
}

# Figure style: categorical colours in a fixed order (first = in-domain test, then one per field
# dataset), recessive ink, grid and axes. Light background only: the figures go into a printed report.
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK_2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEED_RE = re.compile(r"_seed(\d+)$")


def pretty_class(name: str) -> str:
    """Readable class name, e.g. 'Tomato__Tomato_mosaic_virus' -> 'Tomato mosaic virus'."""
    return CLASS_NAMES.get(name, " ".join(name.replace("_", " ").split()))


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
        return "+ heavy augmentation"
    if fix == "segmentation":
        return "+ leaf segmentation"
    if fix == "field_finetune":
        ds = DATASET_NAMES.get(row["field_dataset"], row["field_dataset"])
        return f"+ {int(round(100 * float(row['field_fraction'])))}% {ds} train"
    if fix == "combined":
        return "Combined"
    if fix == "none" and row["model"] == "resnet50":
        return f"{model} (baseline)"
    return model


def _style_axes(ax, grid_axis: str = "y") -> None:
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelcolor=INK, labelsize=8, length=3)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def _with_config(df: pd.DataFrame) -> pd.DataFrame:
    """Add 'config' (run name without the seed suffix) and 'seed' columns."""
    df = df.copy()
    df["config"] = df["run"].str.replace(SEED_RE, "", regex=True)
    df["seed"] = df["run"].str.extract(SEED_RE, expand=False)
    return df


def _seed_summary(sub: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Per config: mean over seeds, the error bar (SD over seeds; the bootstrap CI if one seed) and the values."""
    rows = {}
    for config, g in sub.groupby("config"):
        v = g[metric].to_numpy(dtype=float)
        if len(v) > 1:
            lo = hi = v.std(ddof=1)
        else:
            lo, hi = v[0] - g[f"{metric}_lo"].iloc[0], g[f"{metric}_hi"].iloc[0] - v[0]
        rows[config] = {"mean": v.mean(), "err_lo": lo, "err_hi": hi, "values": v}
    return pd.DataFrame.from_dict(rows, orient="index")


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


METRIC_NAMES = {"macro_f1": "Macro-F1", "accuracy": "Accuracy"}


def _eval_set_name(s: str) -> str:
    return "Lab test (in-domain)" if s == "in_domain" else f"{DATASET_NAMES.get(s, s)} test"


def plot_gap(long: pd.DataFrame, task: str, metric: str = "macro_f1", out: str | Path | None = None):
    """Horizontal grouped bars: per configuration, the in-domain test score next to each field test score.

    With several seeds per configuration: bar = mean, whisker = ±1 SD over seeds, dots = single seeds.
    With one seed: whisker = 95% bootstrap CI over test images.
    """
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    df = long[(long["task"] == task) & (long["split"] == "test")]
    if df.empty:
        return None
    df = _with_config(df)
    meta = df.drop_duplicates("config").copy()
    meta["_o"] = meta["fix"].map({f: i for i, f in enumerate(FIX_ORDER)}).fillna(len(FIX_ORDER))
    meta["_m"] = meta["model"].map({m: i for i, m in enumerate(MODEL_ORDER)}).fillna(len(MODEL_ORDER))
    meta = meta.sort_values(["_o", "_m", "field_fraction", "config"])
    configs = list(meta["config"])
    labels = [short_label(r) for _, r in meta.iterrows()]
    sets = ["in_domain"] + sorted(df.loc[df["domain"] == "cross_domain", "eval_dataset"].unique())
    multi_seed = df.groupby("config")["run"].nunique().max() > 1

    slot = 0.84 / len(sets)
    y_pos = np.arange(len(configs), dtype=float)
    fig, ax = plt.subplots(figsize=(6.5, 0.17 * len(sets) * len(configs) + 0.9))
    for k, s in enumerate(sets):
        sub = df[df["domain"] == "in_domain"] if s == "in_domain" else df[df["eval_dataset"] == s]
        summ = _seed_summary(sub, metric).reindex(configs)
        ok = summ["mean"].notna().to_numpy()
        y = y_pos + (k - (len(sets) - 1) / 2) * slot
        ax.barh(y[ok], summ["mean"][ok], height=slot - 0.05, color=SERIES[k % len(SERIES)],
                edgecolor="white", linewidth=0.8, label=_eval_set_name(s), zorder=2)
        ax.errorbar(summ["mean"][ok], y[ok], xerr=[summ["err_lo"][ok], summ["err_hi"][ok]], fmt="none",
                    ecolor=INK, elinewidth=0.8, capsize=2, zorder=3)
        if multi_seed:
            for yi, vals in zip(y[ok], summ["values"][ok], strict=True):
                ax.scatter(vals, np.full(len(vals), yi), s=7, color=INK, alpha=0.55, linewidths=0, zorder=4)

    ft = [i for i, f in enumerate(meta["fix"]) if f == "field_finetune"]
    if ft and ft[0] > 0:  # separate the runs that saw labelled field images
        ax.axhline(ft[0] - 0.5, color=AXIS, linewidth=0.8, linestyle=(0, (4, 3)), zorder=1)
        ax.text(1.0, ft[0] - 0.42, "fine-tuned on labelled field images", ha="right", va="top",
                fontsize=7, color=INK_2, style="italic")

    ax.set_yticks(y_pos, labels)
    ax.set_ylim(len(configs) - 0.5, -0.5)  # first configuration on top
    ax.set_xlim(0, 1)
    ax.set_xlabel(f"{METRIC_NAMES.get(metric, metric)} on the test split", fontsize=8, color=INK_2)
    _style_axes(ax, grid_axis="x")
    ax.tick_params(axis="y", length=0)
    handles, names = ax.get_legend_handles_labels()
    if multi_seed:
        handles.append(Line2D([], [], marker="o", linestyle="none", markersize=3, color=INK, alpha=0.55))
        names.append("single seeds (whisker ±1 SD)")
    ax.legend(handles, names, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=len(handles), frameon=False,
              fontsize=7.5, labelcolor=INK_2, handlelength=1.2, columnspacing=1.2, borderaxespad=0.3)
    fig.tight_layout()
    if out:
        fig.savefig(out, dpi=200)
    return fig


def plot_fewshot_curve(long: pd.DataFrame, task: str, metric: str = "macro_f1", out: str | Path | None = None):
    """Field test score vs. share of the field train split used for fine-tuning (0% = the ResNet-50 baseline).

    With several seeds: line through the means, whisker = ±1 SD over seeds, dots = single seeds.
    With one seed: whisker = 95% bootstrap CI over test images.
    """
    import matplotlib.pyplot as plt

    df = long[(long["task"] == task) & (long["split"] == "test") & (long["domain"] == "cross_domain")]
    ft = df[(df["fix"] == "field_finetune") & df["seen_in_training"]]
    base = df[(df["fix"] == "none") & (df["model"] == "resnet50")]
    if ft.empty:
        return None
    field_sets = sorted(df["eval_dataset"].unique())  # same colour per dataset as in plot_gap
    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ymax, xs = 0.0, set()
    for ds, g in ft.groupby("eval_dataset"):
        pts = pd.concat([base[base["eval_dataset"] == ds].assign(field_fraction=0.0), g])
        pct = (100 * pts["field_fraction"].astype(float)).round().astype(int)
        grp = pts.groupby(pct)
        mean = grp[metric].mean()
        if grp.size().max() > 1:
            err = np.vstack([grp[metric].std(ddof=1).fillna(0).to_numpy()] * 2)
        else:
            first = grp.first()
            err = np.vstack([mean - first[f"{metric}_lo"], first[f"{metric}_hi"] - mean])
        color = SERIES[(1 + field_sets.index(ds)) % len(SERIES)]
        ax.errorbar(mean.index, mean, yerr=err, color=color, marker="o", markersize=5, linewidth=2,
                    elinewidth=0.9, ecolor=INK, capsize=3, label=f"{DATASET_NAMES.get(ds, ds)} test", zorder=2)
        if grp.size().max() > 1:
            ax.scatter(pct, pts[metric], s=9, color=INK, alpha=0.5, linewidths=0, zorder=3)
        ymax = max(ymax, float(np.nanmax(pts[metric])), float(np.nanmax(mean + err[1])))
        xs.update(mean.index)
    xs = sorted(xs)
    ax.set_xticks(xs, ["0\n(baseline)" if x == 0 else f"{x}%" for x in xs])
    ax.set_xlim(-1.5, max(xs) + 1.5)
    ax.set_ylim(0, min(1.0, np.ceil((ymax + 0.05) * 10) / 10))
    ax.set_xlabel("Share of the field train split used for fine-tuning", fontsize=8, color=INK_2)
    only = ft["eval_dataset"].unique()
    target = f"{DATASET_NAMES.get(only[0], only[0])} test" if len(only) == 1 else "the field test split"
    ax.set_ylabel(f"{METRIC_NAMES.get(metric, metric)} on {target}", fontsize=8, color=INK_2)
    _style_axes(ax, grid_axis="y")
    if ft["eval_dataset"].nunique() > 1:
        ax.legend(frameon=False, fontsize=7.5, labelcolor=INK_2)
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
