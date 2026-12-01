#!/usr/bin/env python
"""Download the raw datasets into data/raw/<name>.

    python scripts/download_data.py --datasets all
    python scripts/download_data.py --datasets plantdoc plant_leaf_diseases

Prerequisites
  - Kaggle (leaves_binary, cassava): ~/.kaggle/kaggle.json API token, and for Cassava you must
    first accept the competition rules at https://www.kaggle.com/c/cassava-leaf-disease-classification/rules
  - Hugging Face (plant_pathology_2021): public, no token needed. About 16 GB of parquet.
  - git (plantdoc, plantvillage).

Download sizes reported by the sources: leaves_binary 7.3 GB (Kaggle), plant_leaf_diseases
297 MiB (figshare), plant_pathology_2021 16.1 GB (Hugging Face). Plan disk space accordingly;
the raw folders can be deleted after prepare_data.py has written data/processed/.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lab2field.data.registry import BENCHMARK_DATASETS, DatasetSpec, load_registry  # noqa: E402
from lab2field.utils import get_logger  # noqa: E402

log = get_logger()


def _run(cmd: list[str], cwd: Path | None = None) -> None:
    log.info("$ %s", " ".join(cmd))
    subprocess.run(cmd, check=True, cwd=cwd)


def _md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _unzip(zip_path: Path, dest: Path) -> None:
    log.info("Extracting %s", zip_path.name)
    with zipfile.ZipFile(zip_path) as z:
        z.extractall(dest)


def download_kaggle_dataset(spec: DatasetSpec) -> None:
    _run(["kaggle", "datasets", "download", "-d", spec.get("kaggle_ref"), "-p", str(spec.raw_dir), "--unzip"])


def download_kaggle_competition(spec: DatasetSpec) -> None:
    comp = spec.get("kaggle_competition")
    _run(["kaggle", "competitions", "download", "-c", comp, "-p", str(spec.raw_dir)])
    _unzip(spec.raw_dir / f"{comp}.zip", spec.raw_dir)
    (spec.raw_dir / f"{comp}.zip").unlink()


def download_figshare(spec: DatasetSpec) -> None:
    zip_path = spec.raw_dir / "Dataset.zip"
    if not zip_path.exists():
        log.info("Downloading %s", spec.get("download_url"))
        urllib.request.urlretrieve(spec.get("download_url"), zip_path)
    if spec.get("md5") and _md5(zip_path) != spec.get("md5"):
        raise RuntimeError(f"MD5 mismatch for {zip_path}; delete it and retry")
    _unzip(zip_path, spec.raw_dir)


def download_git(spec: DatasetSpec) -> None:
    if (spec.raw_dir / ".git").exists():
        log.info("%s already cloned", spec.name)
        return
    _run(["git", "clone", "--depth", "1", spec.get("git_url"), str(spec.raw_dir)])


def download_git_sparse(spec: DatasetSpec) -> None:
    if not (spec.raw_dir / ".git").exists():
        _run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", spec.get("git_url"), str(spec.raw_dir)])
    _run(["git", "sparse-checkout", "set", spec.get("sparse_path")], cwd=spec.raw_dir)


def download_huggingface(spec: DatasetSpec) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=spec.get("hf_repo"), repo_type="dataset", local_dir=str(spec.raw_dir),
                      allow_patterns=["data/*.parquet", "README.md"])


DOWNLOADERS = {
    "kaggle_dataset": download_kaggle_dataset,
    "kaggle_competition": download_kaggle_competition,
    "figshare": download_figshare,
    "git": download_git,
    "git_sparse": download_git_sparse,
    "huggingface": download_huggingface,
}


def main() -> None:
    registry = load_registry()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--datasets", nargs="+", default=["all"],
                    help=f"'all' (the five benchmark sets) or any of {sorted(registry)}")
    args = ap.parse_args()
    names = list(BENCHMARK_DATASETS) if args.datasets == ["all"] else args.datasets

    for name in names:
        spec = registry[name]
        spec.raw_dir.mkdir(parents=True, exist_ok=True)
        log.info("== %s (%s) -> %s", spec.display_name, spec.get("source"), spec.raw_dir)
        if spec.get("source", "").startswith("kaggle") and not shutil.which("kaggle"):
            raise SystemExit("kaggle CLI not found: pip install kaggle and add ~/.kaggle/kaggle.json")
        DOWNLOADERS[spec.get("source")](spec)
    log.info("Done. Next: python scripts/prepare_data.py --datasets %s", " ".join(names))


if __name__ == "__main__":
    main()
