#!/usr/bin/env python
"""Download, process, and split the plant-leaf datasets with one command.

    python dataset_loader.py
    python dataset_loader.py --datasets all plantvillage
    python dataset_loader.py --data-dir /scratch/your-project/data

Like the MP loaders, existing downloads and processed images are reused. Images stay
on disk; the training Dataset reads them lazily using the generated split CSVs.
Kaggle sources require `kaggle auth login`, plus Cassava competition rules acceptance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from sklearn.model_selection import train_test_split
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from lab2field.config import REPO_ROOT, resolve_path  # noqa: E402
from lab2field.data.label_maps import LabelMap  # noqa: E402
from lab2field.data.registry import DatasetSpec, expand_datasets, get_spec, load_index  # noqa: E402
from lab2field.data.splits import load_splits, split_path  # noqa: E402
from lab2field.utils import get_logger, is_image  # noqa: E402

log = get_logger()
SKIP_PARTS = {"__MACOSX", ".ipynb_checkpoints"}
SPLIT_COLUMNS = ["image_id", "path", "label", "split", "fewshot_q"]


def image_path(path: Path) -> str:
    """Portable repo-relative paths, or absolute paths for an external data directory."""
    path = path.resolve()
    return path.relative_to(REPO_ROOT).as_posix() if path.is_relative_to(REPO_ROOT) else path.as_posix()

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

def _kaggle_cli() -> str:
    local = Path(sys.executable).parent / "kaggle"
    command = str(local) if local.is_file() else shutil.which("kaggle")
    if not command:
        raise SystemExit("Kaggle CLI not found. Install requirements.txt in this Python environment.")
    return command

def download_kaggle_dataset(spec: DatasetSpec) -> None:
    _run([_kaggle_cli(), "datasets", "download", "-d", spec.get("kaggle_ref"), "-p", str(spec.raw_dir), "--unzip"])

def download_kaggle_competition(spec: DatasetSpec) -> None:
    comp = spec.get("kaggle_competition")
    _run([_kaggle_cli(), "competitions", "download", "-c", comp, "-p", str(spec.raw_dir)])
    _unzip(spec.raw_dir / f"{comp}.zip", spec.raw_dir)
    (spec.raw_dir / f"{comp}.zip").unlink()

def download_figshare(spec: DatasetSpec) -> None:
    zip_path = spec.raw_dir / "Dataset.zip"
    if not zip_path.exists() or (spec.get("md5") and _md5(zip_path) != spec.get("md5")):
        log.info("Downloading %s", spec.get("download_url"))
        temporary = zip_path.with_suffix(".zip.partial")
        urllib.request.urlretrieve(spec.get("download_url"), temporary)
        if spec.get("md5") and _md5(temporary) != spec.get("md5"):
            raise RuntimeError(f"MD5 mismatch for {temporary}; retry the download")
        temporary.replace(zip_path)
    _unzip(zip_path, spec.raw_dir)

_UNSAFE_CHARS = re.compile(r'[<>:"|?*\\]')
MAX_NAME_LEN = 100  # per path part; PlantDoc has names up to 237 characters


def portable_relpath(rel: str | Path) -> str:
    """Path that is valid on Windows, macOS and Linux alike.

    PlantDoc has 87 web-scraped file names containing '?', '&', '=' etc. (e.g.
    ``IMG_1629.JPG?1507122477.jpg``); '?' is illegal on Windows, so a plain ``git clone`` fails
    there. Reserved characters become '_' and trailing dots/spaces are dropped, per path part.
    Parts longer than ``MAX_NAME_LEN`` are shortened to a prefix plus a hash of the full part (49
    PlantDoc names), so paths stay under Windows' 260-character limit with a short ``--data-dir``.
    The same mapping is used for processed image IDs on every OS, so splits made on Windows and
    on the cluster refer to the same image IDs.
    """
    return "/".join(_portable_part(part) for part in _as_text(rel).split("/"))


def _portable_part(part: str) -> str:
    part = _UNSAFE_CHARS.sub("_", part).rstrip(" .") or "_"
    if len(part) <= MAX_NAME_LEN:
        return part
    path = PurePosixPath(part)
    suffix = path.suffix if len(path.suffix) <= 10 else ""
    digest = hashlib.sha1(part.encode("utf-8")).hexdigest()[:8]
    return f"{part[:MAX_NAME_LEN - len(suffix) - 9]}_{digest}{suffix}"


def _as_text(rel: str | Path) -> str:
    # A str is a git path ('/' separated) on every OS; Path("a\\b") would split on '\\' only on Windows.
    return rel.as_posix() if isinstance(rel, Path) else str(rel)


def portable_relpaths(paths: list[str | Path]) -> list[str]:
    """``portable_relpath`` for a whole file list, also safe on case-insensitive file systems.

    PlantDoc has six pairs that differ only in case (``CAR1.jpg`` / ``car1.jpg``), which are
    different images but one file on Windows and macOS. Within each group of names that are equal
    ignoring case, the first in sorted order keeps its name and the others get ``__2``, ``__3``, ...
    before the extension. The result depends only on the list, so every OS gets the same image IDs,
    and it is idempotent: applying it to its own output changes nothing.
    """
    portable = [portable_relpath(p) for p in paths]
    groups: dict[str, list[int]] = {}
    for i, name in enumerate(portable):
        groups.setdefault(name.lower(), []).append(i)
    taken = set(groups)
    out = list(portable)
    for members in groups.values():
        if len(members) < 2:
            continue
        # a name that is already portable keeps it; then sorted order
        members.sort(key=lambda i: (portable[i], portable[i] != _as_text(paths[i]), _as_text(paths[i])))
        for i in members[1:]:
            path = PurePosixPath(portable[i])
            n = 2
            while (candidate := str(path.with_name(f"{path.stem}__{n}{path.suffix}"))).lower() in taken:
                n += 1
            out[i] = candidate
            taken.add(candidate.lower())
    return out


def _export_git_tree(repo: Path) -> None:
    """Write every file of HEAD into the working tree under a portable name (no git checkout)."""
    listing = subprocess.run(["git", "ls-tree", "-r", "-z", "HEAD"], cwd=repo, check=True,
                             capture_output=True).stdout.decode("utf-8").split("\0")
    entries = []
    for entry in filter(None, listing):
        meta, path = entry.split("\t", 1)
        _, kind, sha = meta.split()
        if kind == "blob":
            entries.append((sha, path))
    names = portable_relpaths([path for _, path in entries])
    blobs = [(sha, path, repo / name) for (sha, path), name in zip(entries, names, strict=True)]
    todo = [(sha, dst) for sha, _, dst in blobs if not dst.exists()]
    renamed = sum(name != path for (_, path), name in zip(entries, names, strict=True))
    log.info("%s: writing %d of %d files from git (%d renamed to portable names)", repo.name, len(todo), len(blobs),
             renamed)
    if not todo:
        return
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=repo, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        for sha, dst in tqdm(todo, desc=f"export {repo.name}"):
            proc.stdin.write(f"{sha}\n".encode())
            proc.stdin.flush()
            header = proc.stdout.readline().split()
            size = int(header[2])
            data = proc.stdout.read(size)
            proc.stdout.read(1)  # trailing newline after each object
            dst.parent.mkdir(parents=True, exist_ok=True)
            temporary = dst.with_name(dst.name + ".partial")
            temporary.write_bytes(data)
            temporary.replace(dst)
        proc.stdin.close()


def download_git(spec: DatasetSpec) -> None:
    # --no-checkout + export instead of a normal clone: a checkout fails on Windows for file names
    # with '?', and a half-finished checkout used to leave a .git folder that looked "already cloned".
    if not (spec.raw_dir / ".git").exists():
        _run(["git", "clone", "--depth", "1", "--no-checkout", spec.get("git_url"), str(spec.raw_dir)])
    checked_out = subprocess.run(["git", "ls-files"], cwd=spec.raw_dir, check=True, capture_output=True).stdout
    if checked_out:  # an older normal clone (Linux): original names; prepare_dataset maps them
        missing = subprocess.run(["git", "ls-files", "--deleted"], cwd=spec.raw_dir, check=True,
                                 capture_output=True).stdout
        if missing:  # e.g. the old clone failed half-way on Windows
            raise RuntimeError(f"{spec.raw_dir} is an incomplete git checkout; delete it and rerun")
        log.info("%s: existing git checkout, not exporting", spec.name)
        return
    _export_git_tree(spec.raw_dir)

def download_git_sparse(spec: DatasetSpec) -> None:
    if not (spec.raw_dir / ".git").exists():
        _run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", spec.get("git_url"), str(spec.raw_dir)])
    _run(["git", "sparse-checkout", "set", spec.get("sparse_path")], cwd=spec.raw_dir)

def download_huggingface(spec: DatasetSpec) -> None:
    from huggingface_hub import snapshot_download

    snapshot_download(repo_id=spec.get("hf_repo"), repo_type="dataset", local_dir=str(spec.raw_dir),
                      allow_patterns=["data/*.parquet", "README.md"])

def _iter_images(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and is_image(p) and not p.name.startswith("._") and not (SKIP_PARTS & set(p.parts)):
            yield p

def index_image_folder(spec: DatasetSpec) -> pd.DataFrame:
    """``<anything>/<label>/<image>``: the label is the name of the folder holding the image."""
    rows = [{"src_path": p, "label": p.parent.name, "source_split": ""} for p in _iter_images(spec.raw_dir)]
    return pd.DataFrame(rows)

def index_plantdoc(spec: DatasetSpec) -> pd.DataFrame:
    """PlantDoc-Dataset repo: ``{train,test}/<class>/<image>`` (official split)."""
    rows = []
    for split in ("train", "test"):
        split_dir = spec.raw_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Expected {split_dir} (clone of PlantDoc-Dataset)")
        for p in _iter_images(split_dir):
            rows.append({"src_path": p, "label": p.parent.name, "source_split": split})
    df = pd.DataFrame(rows)
    drop = set(spec.get("drop_classes", []) or [])
    if drop:
        n_before = len(df)
        df = df[~df["label"].isin(drop)].reset_index(drop=True)
        log.info("plantdoc: dropped %d images from classes %s", n_before - len(df), sorted(drop))
    return df

def index_hf_parquet(spec: DatasetSpec) -> pd.DataFrame:
    """Hugging Face parquet shards (``timm/plant-pathology-2021``).

    Images are stored as bytes inside the parquet files, so this step also writes them out
    to ``<raw_dir>/images/<image_id>``. Labels become a space-separated string of class names,
    matching the original FGVC8 ``train.csv`` format.
    """
    import pyarrow.parquet as pq

    shards = sorted((spec.raw_dir / "data").glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No parquet shards in {spec.raw_dir / 'data'}; run dataset_loader.py")
    out_dir = spec.raw_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for shard in shards:
        source_split = shard.name.split("-")[0]  # "train" | "validation"
        pf = pq.ParquetFile(shard)
        # Read small metadata columns first. A resumed run need not decode gigabytes of
        # image bytes again for shards whose images have already been extracted.
        metadata = pf.read(columns=["label_names", "image_id"]).to_pylist()
        destinations = []
        for rec in metadata:
            image_id = str(rec["image_id"])
            if not Path(image_id).suffix:
                image_id = f"{image_id}.jpg"
            dst = out_dir / image_id
            destinations.append(dst)
            rows.append({"src_path": dst, "label": " ".join(rec["label_names"]), "source_split": source_split})
        if all(dst.exists() for dst in destinations):
            continue
        offset = 0
        for batch in tqdm(pf.iter_batches(batch_size=16, columns=["image"]), desc=shard.name, leave=False):
            for i in range(batch.num_rows):
                dst = destinations[offset + i]
                if dst.exists():
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                temporary = dst.with_suffix(dst.suffix + ".partial")
                temporary.write_bytes(batch.column("image")[i].as_py()["bytes"])
                temporary.replace(dst)
            offset += batch.num_rows
    return pd.DataFrame(rows)

def index_cassava_csv(spec: DatasetSpec) -> pd.DataFrame:
    """Kaggle Cassava competition: ``train.csv`` (image_id,label) + ``train_images/``."""
    csv_path = spec.raw_dir / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Expected {csv_path}; run dataset_loader.py --datasets cassava")
    map_path = spec.raw_dir / "label_num_to_disease_map.json"
    if map_path.exists():
        names = {int(k): v for k, v in json.loads(map_path.read_text()).items()}
    else:
        names = {int(k): v for k, v in spec.get("label_names").items()}
    df = pd.read_csv(csv_path)
    return pd.DataFrame({
        "src_path": [spec.raw_dir / "train_images" / i for i in df["image_id"]],
        "label": [names[int(lbl)] for lbl in df["label"]],
        "source_split": "",
    })

DOWNLOADERS = {
    "kaggle_dataset": download_kaggle_dataset,
    "kaggle_competition": download_kaggle_competition,
    "figshare": download_figshare,
    "git": download_git,
    "git_sparse": download_git_sparse,
    "huggingface": download_huggingface,
}

INDEXERS = {
    "image_folder": index_image_folder,
    "plantdoc": index_plantdoc,
    "hf_parquet": index_hf_parquet,
    "cassava_csv": index_cassava_csv,
}

def _process_one(src: Path, dst: Path, short_side: int | None, overwrite: bool) -> str | None:
    if dst.exists() and not overwrite:
        try:
            with Image.open(dst) as cached:
                cached.verify()
            return None
        except (OSError, ValueError):
            log.warning("Rebuilding unreadable processed image %s", dst)
    temporary = dst.with_name(f".{dst.stem}.partial{dst.suffix}")
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)  # phone photos (Cassava) often carry EXIF rotation
            im = im.convert("RGB")
            if short_side and min(im.size) > short_side:  # downscale only, never upscale
                scale = short_side / min(im.size)
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BICUBIC)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.suffix.lower() in {".jpg", ".jpeg"}:
                im.save(temporary, quality=95)
            else:
                im.save(temporary)
            temporary.replace(dst)
    except Exception as exc:  # corrupt files are reported, not fatal
        temporary.unlink(missing_ok=True)
        return f"{src}: {exc}"
    return None

def prepare_dataset(spec: DatasetSpec, short_side: int | None = 320, overwrite: bool = False,
                    workers: int = 8) -> pd.DataFrame:
    """Index the raw download, write processed images and ``index.csv``. Returns the index."""
    if spec.indexer not in INDEXERS:
        raise ValueError(f"No indexer {spec.indexer!r} for {spec.name}")
    if not spec.raw_dir.exists():
        raise FileNotFoundError(f"{spec.raw_dir} does not exist; run dataset_loader.py first")

    raw = INDEXERS[spec.indexer](spec)
    if raw.empty:
        raise RuntimeError(f"No images found for {spec.name} under {spec.raw_dir}")

    img_root = spec.processed_dir / "images"
    names = portable_relpaths([Path(p).relative_to(spec.raw_dir) for p in raw["src_path"]])
    raw["dst"] = [img_root / name for name in names]
    if len({name.lower() for name in names}) != len(names):
        raise RuntimeError(f"{spec.name}: two images map to the same portable processed name")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        raw["processing_error"] = list(tqdm(
            pool.map(lambda r: _process_one(r[0], r[1], short_side, overwrite),
                     zip(raw["src_path"], raw["dst"], strict=True)),
            total=len(raw), desc=f"prepare {spec.name}"))
    errors = raw[raw["processing_error"].notna()]
    spec.processed_dir.mkdir(parents=True, exist_ok=True)
    errors[["src_path", "label", "processing_error"]].to_csv(
        spec.processed_dir / "processing_errors.csv", index=False)
    if not errors.empty:
        log.warning("%s: %d images failed and were left out; see processing_errors.csv", spec.name, len(errors))

    ok = raw["processing_error"].isna() & raw["dst"].map(lambda p: Path(p).exists())
    raw = raw[ok]
    if raw.empty:
        raise RuntimeError(f"No readable images for {spec.name}; see {spec.processed_dir / 'processing_errors.csv'}")
    index = pd.DataFrame({
        "image_id": [Path(p).relative_to(img_root).as_posix() for p in raw["dst"]],
        "path": [image_path(Path(p)) for p in raw["dst"]],
        "label": raw["label"].astype(str).values,
        "source_split": raw["source_split"].values,
    }).sort_values("image_id").reset_index(drop=True)

    spec.processed_dir.mkdir(parents=True, exist_ok=True)
    index.to_csv(spec.index_csv, index=False)

    expected = spec.get("expected_images")
    msg = f"{spec.name}: indexed {len(index)} images, {index['label'].nunique()} raw labels"
    if expected and len(index) != expected:
        msg += f" (proposal/source says {expected}; check before training)"
    log.info(msg)
    return index

def stratify_key(labels: pd.Series, min_count: int = 6) -> pd.Series:
    """Stratify by label (or label combination); rare labels are pooled so sklearn can split them."""
    counts = labels.value_counts()
    rare = counts[counts < min_count].index
    return labels.where(~labels.isin(rare), "__rare__")

def _split_off(df: pd.DataFrame, frac: float, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (rest, held_out) with ``frac`` of ``df`` held out, stratified when possible."""
    if frac <= 0:
        return df, df.iloc[0:0]
    key = stratify_key(df["label"])
    try:
        rest, held = train_test_split(df, test_size=frac, random_state=seed, stratify=key)
    except ValueError as exc:  # e.g. a pooled "__rare__" group with a single image
        log.warning("Stratified split failed (%s); falling back to a random split", exc)
        rest, held = train_test_split(df, test_size=frac, random_state=seed)
    return rest, held

def add_fewshot_quantiles(df: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Per (split, class) random quantile in [0, 1) for nested few-shot subsets."""
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["fewshot_q"] = np.nan
    for split in ("train", "val"):
        part = df[df["split"] == split]
        for _, idx in part.groupby(stratify_key(part["label"], min_count=1)).groups.items():
            idx = np.asarray(idx)
            order = rng.permutation(len(idx))
            df.loc[idx[order], "fewshot_q"] = np.arange(len(idx)) / len(idx)
    return df

def make_splits(index: pd.DataFrame, spec: DatasetSpec, seed: int = 42) -> pd.DataFrame:
    """Assign every indexed image to train / val / test."""
    index = index.reset_index(drop=True)
    val_frac = float(spec.split.get("val", 0.15))
    test_frac = float(spec.split.get("test", 0.15))

    if spec.get("official_test_split"):
        # PlantDoc: keep the authors' test set so our numbers line up with Singh et al. (2020).
        test = index[index["source_split"] == "test"]
        pool = index[index["source_split"] != "test"]
        train, val = _split_off(pool, val_frac, seed)
    else:
        pool, test = _split_off(index, test_frac, seed)
        # val_frac is a share of the whole dataset, so rescale it to the remaining pool
        train, val = _split_off(pool, val_frac / (1.0 - test_frac), seed)

    out = pd.concat([train.assign(split="train"), val.assign(split="val"), test.assign(split="test")])
    out = add_fewshot_quantiles(out.sort_values("image_id").reset_index(drop=True), seed)
    return out[SPLIT_COLUMNS]

def validate_data(spec: DatasetSpec, index: pd.DataFrame, splits: pd.DataFrame | None = None) -> None:
    """Check image paths, label coverage, and split membership before handing data to training."""
    if index.empty or index["image_id"].duplicated().any() or index["path"].duplicated().any():
        raise ValueError(f"{spec.name}: empty index or duplicate image IDs/paths")
    missing = [path for path in index["path"] if not (REPO_ROOT / path).is_file()]
    if missing:
        raise FileNotFoundError(f"{spec.name}: {len(missing)} processed images missing; use --reprocess")
    for task in ("binary", "multiclass"):
        lm = LabelMap.from_yaml(f"configs/label_maps/{task}.yaml")
        if not lm.supports(spec.name):
            continue
        unmapped = lm.unmapped(spec.name, index["label"], spec.is_multilabel)
        if not unmapped.empty:
            if spec.domain == "lab" or task == "binary":
                raise ValueError(f"{spec.name}: {task} has unmapped labels: {unmapped.to_dict()}")
            if splits is None:
                log.info("%s: %d other-crop images excluded from multiclass evaluation", spec.name, unmapped.sum())
        if spec.domain == "lab":
            present = set(lm.map_series(spec.name, index["label"], spec.is_multilabel).dropna())
            if present != set(range(lm.num_classes)):
                raise ValueError(f"{spec.name}: {task} is missing one or more training classes")
    if splits is None:
        return
    if (splits["image_id"].duplicated().any() or splits["path"].duplicated().any()
            or set(splits["image_id"]) != set(index["image_id"])
            or set(splits["split"]) != {"train", "val", "test"}):
        raise ValueError(f"{spec.name}: split membership does not match the processed index")
    merged = splits.merge(index, on="image_id", suffixes=("_split", "_index"))
    for column in ("path", "label"):
        if (merged[f"{column}_split"] != merged[f"{column}_index"]).any():
            raise ValueError(f"{spec.name}: saved split {column} differs from the index")
    if spec.get("official_test_split"):
        if ((merged["source_split"] == "test") != (merged["split"] == "test")).any():
            raise ValueError(f"{spec.name}: saved split changes the official test set")


def prepare_datasets(names: list[str], data_dir: str | Path = "data", seed: int = 42,
                     short_side: int = 320, workers: int = 8, skip_download: bool = False,
                     reprocess: bool = False, force_splits: bool = False,
                     splits_dir: str | Path | None = None) -> dict[str, pd.DataFrame]:
    """Download all selected sources, process RGB images, then create fixed splits.

    Existing processed data and splits are reused. `force_splits` is for setup only;
    never regenerate a split after the team has begun experiments with it.
    """
    names = expand_datasets(names)
    data_dir = resolve_path(data_dir)
    splits_dir = resolve_path(splits_dir) if splits_dir is not None else data_dir / "splits"
    specs = [get_spec(name, data_dir=data_dir) for name in names]

    for spec in specs:
        if spec.index_csv.exists() and not reprocess:
            continue
        marker = spec.raw_dir / ".download_complete"
        if skip_download or marker.exists():
            continue
        spec.raw_dir.mkdir(parents=True, exist_ok=True)
        log.info("Downloading %s", spec.display_name)
        DOWNLOADERS[spec.get("source")](spec)
        marker.write_text("Download completed.\n")

    result = {}
    for spec in specs:
        if spec.index_csv.exists() and not reprocess:
            index = load_index(spec)
            log.info("%s: reusing processed images", spec.name)
        else:
            index = prepare_dataset(spec, short_side or None, reprocess, workers)
        validate_data(spec, index)
        if spec.name == "plantvillage":  # overlap reference, never used for training
            log.info("plantvillage: %d reference images; no train/val/test split", len(index))
            continue
        path = split_path(spec.name, splits_dir)
        if path.exists() and not force_splits:
            splits = load_splits(spec.name, splits_dir)
            log.info("%s: keeping existing split", spec.name)
        else:
            splits = make_splits(index, spec, seed)
        validate_data(spec, index, splits)
        if not path.exists() or force_splits:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary = path.with_suffix(".csv.partial")
            splits.to_csv(temporary, index=False, float_format="%.6f")
            temporary.replace(path)
        result[spec.name] = splits
        counts = splits["split"].value_counts()
        print(f"{spec.name}: {len(index)} images | train={counts['train']} "
              f"val={counts['val']} test={counts['test']} | {path}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--datasets", nargs="+", default=["all"],
                        help="all five benchmark datasets (default); add plantvillage for overlap checks")
    parser.add_argument("--data-dir", default="data", help="data location; supports a cluster scratch directory")
    parser.add_argument("--splits-dir", help="optional split output directory; defaults to <data-dir>/splits")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--short-side", type=int, default=320, help="downscale short side; 0 keeps original size")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--skip-download", action="store_true", help="process already-downloaded raw files offline")
    parser.add_argument("--reprocess", action="store_true", help="rebuild processed images from raw files")
    parser.add_argument("--force-splits", action="store_true", help="replace splits; only before experiments start")
    args = parser.parse_args()
    if args.workers < 1 or args.short_side < 0:
        parser.error("--workers must be positive and --short-side nonnegative")
    try:
        prepare_datasets(args.datasets, args.data_dir, args.seed, args.short_side, args.workers,
                         args.skip_download, args.reprocess, args.force_splits, args.splits_dir)
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"Dataset preparation failed: {exc}\n")


if __name__ == "__main__":
    main()
