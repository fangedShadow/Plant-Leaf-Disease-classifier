"""Data: registry -> raw index -> fixed splits -> task label space -> PyTorch dataset.

Pipeline (scripts in ``scripts/``):

    download_data.py   raw downloads into data/raw/<name>
    prepare_data.py    data/processed/<name>/{images/, index.csv}
    check_overlap.py   lab sets vs. PlantVillage, plus train/test leakage
    make_splits.py     data/splits/<name>.csv (committed, never regenerated)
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
