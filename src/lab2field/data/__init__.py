"""Data: registry -> raw index -> fixed splits -> task label space -> PyTorch dataset.

Preparation: ``python dataset_loader.py`` downloads, processes, and creates splits.
This package contains the training-time readers, label maps, and transforms.
``scripts/check_overlap.py`` performs the separate overlap/leakage analysis.
"""

from lab2field.data.label_maps import LabelMap
from lab2field.data.registry import (
    BENCHMARK_DATASETS,
    FIELD_DATASETS,
    LAB_DATASETS,
    DatasetSpec,
    get_spec,
    load_registry,
)

__all__ = [
    "BENCHMARK_DATASETS",
    "FIELD_DATASETS",
    "LAB_DATASETS",
    "DatasetSpec",
    "LabelMap",
    "get_spec",
    "load_registry",
]
