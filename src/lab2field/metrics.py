"""Metrics (proposal: "top-1 accuracy and macro-F1 (the field datasets are imbalanced),
reported both in-domain and cross-domain").

Macro-F1 is averaged over the classes that actually occur in ``y_true`` for that evaluation
set. In the multi-class task the model can predict all 15 lab classes, but PlantDoc only
contains 12 of them: predicting one of the other 3 counts as an error for the true class,
and the 3 absent classes are not averaged in.

Field test sets are small (PlantDoc test: 236 images; 102 in the multi-class mapping), so
every headline number gets a bootstrap 95% confidence interval.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(accuracy_score(y_true, y_pred))


def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int] | None = None) -> float:
    labels = sorted(np.unique(y_true)) if labels is None else labels
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


def bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray, fn: Callable[[np.ndarray, np.ndarray], float],
                 n_boot: int = 1000, alpha: float = 0.05, seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap CI over test images."""
    if n_boot <= 0 or len(y_true) == 0:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = np.empty(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        stats[b] = fn(y_true[idx], y_pred[idx])
    return float(np.quantile(stats, alpha / 2)), float(np.quantile(stats, 1 - alpha / 2))


def classification_metrics(y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str],
                           n_boot: int = 1000, seed: int = 0) -> dict:
    """Headline metrics, CIs, per-class breakdown and confusion matrix for one evaluation set."""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    present = sorted(np.unique(y_true).tolist())
    out = {
        "n": int(len(y_true)),
        "accuracy": accuracy(y_true, y_pred),
        "macro_f1": macro_f1(y_true, y_pred, present),
        "classes_present": [class_names[i] for i in present],
    }
    if len(y_true) == 0:
        return out

    out["accuracy_ci95"] = bootstrap_ci(y_true, y_pred, accuracy, n_boot, seed=seed)
    out["macro_f1_ci95"] = bootstrap_ci(y_true, y_pred, lambda t, p: macro_f1(t, p, present), n_boot, seed=seed)

    all_labels = list(range(len(class_names)))
    prec, rec, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=all_labels, zero_division=0)
    out["per_class"] = {
        name: {"precision": float(prec[i]), "recall": float(rec[i]), "f1": float(f1[i]),
               "support": int(support[i]), "n_predicted": int((y_pred == i).sum())}
        for i, name in enumerate(class_names)
    }
    out["confusion_matrix"] = confusion_matrix(y_true, y_pred, labels=all_labels).tolist()
    return out


def domain_gap(in_domain: dict, cross_domain: dict, key: str = "macro_f1") -> float:
    """In-domain minus cross-domain score (positive = drop when moving from lab to field)."""
    return float(in_domain[key] - cross_domain[key])
