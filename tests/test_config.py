from lab2field.config import REPO_ROOT, load_config
from lab2field.data.label_maps import LabelMap
from lab2field.data.registry import FIELD_DATASETS, load_registry

EXPERIMENTS = sorted(p for p in (REPO_ROOT / "configs" / "experiments").rglob("*.yaml") if not p.name.startswith("_"))


def test_experiment_configs_resolve():
    """All run configs inherit defaults, accept overrides, and use compatible label maps."""
    registry = load_registry()
    for path in EXPERIMENTS:
        cfg = load_config(path, ["train.lr=1e-4"])
        assert cfg["train"]["lr"] == 1e-4, path
        assert cfg["experiment"]["name"] != "unnamed", path
        lm = LabelMap.from_yaml(cfg["task"]["label_map"])
        assert lm.supports(cfg["task"]["train_dataset"]), path
        assert registry[cfg["task"]["train_dataset"]].domain == "lab", path
        for target in cfg["eval"]["targets"]:
            assert target in FIELD_DATASETS and lm.supports(target), path
        if cfg["field_data"]["enabled"]:
            assert cfg["field_data"]["dataset"] in FIELD_DATASETS, path
            assert 0 < cfg["field_data"]["fraction"] <= 1, path
