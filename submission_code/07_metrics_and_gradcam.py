"""Code review excerpts; source locations below. Project imports/constants are omitted."""
from __future__ import annotations


# Source: src/lab2field/metrics.py:21
def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(accuracy_score(y_true, y_pred))


# Source: src/lab2field/metrics.py:25
def macro_f1(y_true: np.ndarray, y_pred: np.ndarray, labels: Sequence[int] | None = None) -> float:
    labels = sorted(np.unique(y_true)) if labels is None else labels
    return float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))


# Source: src/lab2field/metrics.py:30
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


# Source: src/lab2field/metrics.py:44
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


# Source: src/lab2field/explain/gradcam.py:22
class GradCamExplainer:
    def __init__(self, model: nn.Module, model_name: str, method: str = "gradcam"):
        from pytorch_grad_cam import GradCAM, GradCAMPlusPlus

        cam_cls = {"gradcam": GradCAM, "gradcam++": GradCAMPlusPlus}[method]
        self.model = model.eval()
        self.cam = cam_cls(model=model, target_layers=gradcam_target_layers(model, model_name),
                           reshape_transform=reshape_transform_for(model, model_name))

    def __call__(self, x: torch.Tensor, target_classes: list[int] | None = None) -> np.ndarray:
        """Heatmaps (B, H, W) in [0, 1]. ``target_classes=None`` explains the predicted class."""
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        targets = [ClassifierOutputTarget(int(c)) for c in target_classes] if target_classes is not None else None
        return self.cam(input_tensor=x, targets=targets)


# Source: src/lab2field/explain/gradcam.py:53
def cam_in_leaf(cam: np.ndarray, mask: np.ndarray) -> float:
    """Share of total CAM energy inside the leaf mask (mask resized to the CAM if needed)."""
    if mask.shape != cam.shape:
        mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(cam.shape[::-1], Image.NEAREST)) > 127
    total = float(cam.sum())
    return float(cam[mask].sum() / total) if total > 0 else float("nan")


# Source: src/lab2field/explain/gradcam.py:61
def leaf_area(mask: np.ndarray) -> float:
    """Fraction of the image covered by the leaf. ``cam_in_leaf`` above this value means the"""
    return float(mask.mean())
