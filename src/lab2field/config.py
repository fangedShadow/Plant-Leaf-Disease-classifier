"""Config loading.

Experiment configs are plain YAML. A config can inherit from one or more parents with
``_base_: <relative path>`` (later keys win, dicts merge recursively). Command-line
overrides use dotted keys, e.g. ``--set train.lr=1e-4 field_data.fraction=0.05``.
"""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DATASETS_YAML = REPO_ROOT / "configs" / "datasets.yaml"
_SCI_FLOAT = re.compile(r"^[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+$")


def deep_merge(base: dict, override: dict) -> dict:
    """Return a new dict with ``override`` merged into ``base`` recursively."""
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def _load_with_bases(path: Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    bases = cfg.pop("_base_", [])
    if isinstance(bases, str):
        bases = [bases]
    merged: dict = {}
    for base in bases:
        merged = deep_merge(merged, _load_with_bases((path.parent / base).resolve()))
    return deep_merge(merged, cfg)


def apply_override(cfg: dict, expr: str) -> None:
    """Apply one ``dotted.key=value`` override in place. Values are parsed as YAML."""
    key, sep, raw = expr.partition("=")
    if not sep or not key:
        raise ValueError(f"Override must look like key.subkey=value, got {expr!r}")
    node = cfg
    *parents, leaf = key.strip().split(".")
    for part in parents:
        if not isinstance(node.get(part), dict):
            node[part] = {}
        node = node[part]
    value = yaml.safe_load(raw)
    # PyYAML (YAML 1.1) reads "1e-4" as a string; treat scientific notation as a float.
    if isinstance(value, str) and _SCI_FLOAT.match(value.strip()):
        value = float(value)
    node[leaf] = value


def load_config(path: str | Path, overrides: Iterable[str] | None = None) -> dict:
    """Load an experiment config, resolve ``_base_`` chains and apply overrides."""
    path = resolve_path(path)
    cfg = _load_with_bases(path)
    for expr in overrides or []:
        apply_override(cfg, expr)
    cfg.setdefault("_meta", {})["config_path"] = str(path)
    return cfg


def save_config(cfg: dict, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def resolve_path(p: str | Path) -> Path:
    """Absolute paths pass through; relative paths are taken from the repo root."""
    p = Path(p)
    return p if p.is_absolute() else (REPO_ROOT / p)


def get(cfg: dict, dotted: str, default: Any = None) -> Any:
    """``get(cfg, "train.lr")`` with a default for missing keys."""
    node: Any = cfg
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            return default
        node = node[part]
    return node
