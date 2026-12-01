from pathlib import Path

import pytest

from lab2field.config import REPO_ROOT, apply_override, deep_merge, load_config
from lab2field.data.label_maps import LabelMap
from lab2field.data.registry import FIELD_DATASETS, load_registry

EXPERIMENTS = sorted(p for p in (REPO_ROOT / "configs" / "experiments").rglob("*.yaml") if not p.name.startswith("_"))


def test_deep_merge_and_override():
    merged = deep_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}})
    assert merged == {"a": {"b": 1, "c": 3}}
    cfg = {"train": {"lr": 1.0}}
    apply_override(cfg, "train.lr=1e-4")
    apply_override(cfg, "field_data.dataset=cassava")
    assert cfg["train"]["lr"] == pytest.approx(1e-4)
    assert cfg["field_data"]["dataset"] == "cassava"


@pytest.mark.parametrize("path", EXPERIMENTS, ids=lambda p: p.relative_to(REPO_ROOT).as_posix())
def test_experiment_configs_resolve(path: Path):
    from lab2field.models.factory import MODEL_ZOO

    cfg = load_config(path)
    registry = load_registry()
    assert cfg["image_size"] == 224
    assert cfg["experiment"]["name"] != "unnamed"
    assert cfg["model"]["name"] in MODEL_ZOO
    lm = LabelMap.from_yaml(cfg["task"]["label_map"])
    assert lm.supports(cfg["task"]["train_dataset"])
    assert registry[cfg["task"]["train_dataset"]].domain == "lab"
    for target in cfg["eval"]["targets"]:
        assert target in FIELD_DATASETS
        assert lm.supports(target), f"{path.name}: {target} has no mapping in {lm.name}"
    if cfg["field_data"]["enabled"]:
        assert cfg["field_data"]["dataset"] in FIELD_DATASETS
        assert 0 < cfg["field_data"]["fraction"] <= 0.2


def test_every_fix_differs_from_baseline_in_few_blocks():
    """Proposal: 'Try one fix at a time'. Fix configs only change the block(s) the fix needs."""
    allowed = {"experiment", "model", "train", "augment", "segmentation", "field_data", "_meta"}
    for task in ("binary", "multiclass"):
        base = load_config(REPO_ROOT / f"configs/experiments/baseline/resnet50_{task}.yaml")
        for fix in (REPO_ROOT / "configs/experiments/fixes").glob(f"*_{task}.yaml"):
            cfg = load_config(fix)
            changed = {k for k in cfg if cfg[k] != base.get(k)}
            assert changed <= allowed, f"{fix.name} changes {changed - allowed}"
