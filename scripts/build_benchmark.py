#!/usr/bin/env python
"""Aggregate every run into the lab-to-field benchmark table and figures.

    python scripts/build_benchmark.py

Writes:
    results/benchmark_long.csv       one row per run x eval set (with CIs)
    results/benchmark.csv / .md      one row per run: in-domain + each field dataset
    reports/figures/gap_<task>.png   in-domain vs. field macro-F1 per configuration (all seeds)
    reports/figures/fewshot_<task>.png   field macro-F1 vs. share of field train data (all seeds)
    reports/figures/confusion/<run>__<dataset>.png   per-class error breakdown (Stage 3)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from lab2field.config import resolve_path  # noqa: E402
from lab2field.reporting import benchmark_table, collect_runs, plot_confusion, plot_fewshot_curve, plot_gap, to_markdown  # noqa: E402
from lab2field.utils import load_json  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="results/runs")
    ap.add_argument("--metric", default="macro_f1", choices=["macro_f1", "accuracy"])
    ap.add_argument("--no-confusion", action="store_true")
    ap.add_argument("--seed", type=int, default=42,
                    help="seed of the runs in benchmark.md and the figures (benchmark_long.csv keeps every run)")
    args = ap.parse_args()

    results = resolve_path("results")
    figs = resolve_path("reports/figures")
    figs.mkdir(parents=True, exist_ok=True)

    long = collect_runs(args.runs_dir)
    if long.empty:
        raise SystemExit(f"No metrics.json under {args.runs_dir}; train and evaluate some runs first")
    long.to_csv(results / "benchmark_long.csv", index=False)
    one_seed = long[long["run"].str.endswith(f"_seed{args.seed}")]  # one seed per table; spread: report_tables.py
    wide = benchmark_table(one_seed)
    wide.to_csv(results / "benchmark.csv", index=False)
    (results / "benchmark.md").write_text(to_markdown(wide), encoding="utf-8")
    print(to_markdown(wide))

    # The figures use every seed: mean over seeds, ±1 SD whiskers and one dot per seed.
    for task in sorted(long["task"].unique()):
        for name, fn in (("gap", plot_gap), ("fewshot", plot_fewshot_curve)):
            fig = fn(long, task, args.metric, figs / f"{name}_{task}.png")
            if fig is not None:
                plt.close(fig)

    if not args.no_confusion:
        cdir = figs / "confusion"
        cdir.mkdir(exist_ok=True)
        for mpath in sorted(resolve_path(args.runs_dir).glob("*/metrics.json")):
            m = load_json(mpath)
            if not m["run"].endswith(f"_seed{args.seed}"):
                continue
            for key, ev in m["eval"].items():
                if "confusion_matrix" in ev:
                    names = list(ev["per_class"].keys())
                    fig = plot_confusion(ev["confusion_matrix"], names, f"{m['run']} | {key}",
                                         cdir / f"{m['run']}__{key.replace('/', '_')}.png")
                    plt.close(fig)


if __name__ == "__main__":
    main()
