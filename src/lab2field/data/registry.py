"""Dataset registry backed by ``configs/datasets.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from lab2field.config import DATASETS_YAML, resolve_path

LAB_DATASETS = ("leaves_binary", "plant_leaf_diseases")
FIELD_DATASETS = ("plantdoc", "plant_pathology_2021", "cassava")
BENCHMARK_DATASETS = LAB_DATASETS + FIELD_DATASETS


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    display_name: str
    domain: str              # "lab" | "field"
    raw_dir: Path
    processed_dir: Path
    label_type: str          # "single" | "multi"
    indexer: str
    split: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)

    @property
    def is_multilabel(self) -> bool:
        return self.label_type == "multi"

    @property
    def index_csv(self) -> Path:
        return self.processed_dir / "index.csv"

    def get(self, key: str, default: Any = None) -> Any:
        return self.extra.get(key, default)


@lru_cache(maxsize=4)
def load_registry(path: str | Path = DATASETS_YAML) -> dict[str, DatasetSpec]:
    with open(path, encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    specs = {}
    for name, entry in raw.items():
        specs[name] = DatasetSpec(
            name=name,
            display_name=entry.get("display_name", name),
            domain=entry["domain"],
            raw_dir=resolve_path(entry["raw_dir"]),
            processed_dir=resolve_path(entry["processed_dir"]),
            label_type=entry.get("label_type", "single"),
            indexer=entry["indexer"],
            split=entry.get("split", {}),
            extra=entry,
        )
    return specs


def get_spec(name: str, data_dir: str | Path | None = None) -> DatasetSpec:
    registry = load_registry()
    if name not in registry:
        raise KeyError(f"Unknown dataset {name!r}. Known: {sorted(registry)}")
    spec = registry[name]
    if data_dir is not None:
        root = resolve_path(data_dir)
        spec = replace(spec, raw_dir=root / "raw" / name, processed_dir=root / "processed" / name)
    return spec


def load_index(spec: DatasetSpec):
    """Read the processed index produced by dataset_loader.py."""
    import pandas as pd

    if not spec.index_csv.exists():
        raise FileNotFoundError(f"{spec.index_csv} missing; run python dataset_loader.py --datasets {spec.name}")
    return pd.read_csv(spec.index_csv, keep_default_na=False)


def expand_datasets(names: list[str]) -> list[str]:
    """Expand 'all' alongside explicit names, validate, and preserve first-seen order."""
    registry = load_registry()
    expanded = []
    for name in names:
        for candidate in BENCHMARK_DATASETS if name == "all" else (name,):
            if candidate not in registry:
                raise ValueError(f"Unknown dataset {candidate!r}. Choose from: all, {', '.join(registry)}")
            if candidate not in expanded:
                expanded.append(candidate)
    return expanded
