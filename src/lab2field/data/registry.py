"""Dataset registry backed by ``configs/datasets.yaml``."""

from __future__ import annotations

from dataclasses import dataclass, field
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


def get_spec(name: str) -> DatasetSpec:
    registry = load_registry()
    if name not in registry:
        raise KeyError(f"Unknown dataset {name!r}. Known: {sorted(registry)}")
    return registry[name]
