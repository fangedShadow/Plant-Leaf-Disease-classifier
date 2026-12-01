"""Map each dataset's raw labels into a task's label space.

A task (binary or multi-class) has a fixed list of output classes. Each dataset declares, in
``configs/label_maps/<task>.yaml``, which of its raw labels belong to which task class. Raw
labels without an entry are dropped and reported as "excluded" so the numbers stay honest
about how much of a field dataset was actually scored.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import yaml

from lab2field.config import resolve_path


def normalize(label: str) -> str:
    return " ".join(str(label).strip().lower().split())


class LabelMap:
    def __init__(self, classes: list[str], datasets: dict[str, dict], name: str = ""):
        self.name = name
        self.classes = list(classes)
        self._lookup: dict[str, dict[str, int]] = {}
        for dataset, entry in datasets.items():
            table: dict[str, int] = {}
            if entry.get("identity"):
                table = {normalize(c): i for i, c in enumerate(self.classes)}
            else:
                for cls, raw_labels in entry.items():
                    if cls not in self.classes:
                        raise ValueError(f"{name}: {dataset} maps to unknown class {cls!r}")
                    for raw in raw_labels:
                        key = normalize(raw)
                        if key in table and table[key] != self.classes.index(cls):
                            raise ValueError(f"{name}: {dataset} label {raw!r} mapped to two classes")
                        table[key] = self.classes.index(cls)
            self._lookup[dataset] = table

    @classmethod
    def from_yaml(cls, path: str | Path) -> LabelMap:
        path = resolve_path(path)
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        return cls(raw["classes"], raw["datasets"], name=path.stem)

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def datasets(self) -> list[str]:
        return list(self._lookup)

    def supports(self, dataset: str) -> bool:
        return dataset in self._lookup

    def raw_labels(self, dataset: str) -> set[str]:
        return set(self._lookup[dataset])

    def map_label(self, dataset: str, raw: str, multilabel: bool = False) -> int | None:
        """Task class index for one raw label, or None if it is not covered.

        Multi-label strings (space-separated) map only when every label lands in the same
        task class; mixed or unmapped combinations return None.
        """
        if not self.supports(dataset):
            raise KeyError(f"Label map {self.name!r} has no entry for dataset {dataset!r}")
        table = self._lookup[dataset]
        if not multilabel:
            return table.get(normalize(raw))
        targets = {table.get(normalize(tok)) for tok in str(raw).split()}
        if len(targets) != 1 or None in targets:
            return None
        return targets.pop()

    def map_series(self, dataset: str, labels: pd.Series, multilabel: bool = False) -> pd.Series:
        return labels.map(lambda s: self.map_label(dataset, s, multilabel)).astype("Int64")

    def unmapped(self, dataset: str, labels: pd.Series, multilabel: bool = False) -> pd.Series:
        """Counts of raw labels that do not map (useful to catch typos after download)."""
        mapped = self.map_series(dataset, labels, multilabel)
        return labels[mapped.isna()].value_counts()
