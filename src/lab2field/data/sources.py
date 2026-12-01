"""Turn each raw download into one uniform index.

Every dataset ends up as ``data/processed/<name>/images/...`` plus an ``index.csv`` with:

    image_id      unique id within the dataset (relative path of the processed image)
    path          processed image path, relative to the repo root, forward slashes
    label         raw label string (multi-label: space-separated, as in the FGVC8 CSV)
    source_split  split given by the source ("train"/"test"/"validation") or ""

Raw labels are kept as-is here; mapping to a task's label space happens later in
``lab2field.data.label_maps`` so the same index serves the binary and multi-class tasks.
"""

from __future__ import annotations

import io
import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

from lab2field.config import REPO_ROOT
from lab2field.data.registry import DatasetSpec
from lab2field.utils import get_logger, is_image, to_posix_rel

log = get_logger()

SKIP_PARTS = {"__MACOSX", ".ipynb_checkpoints"}


def _iter_images(root: Path):
    for p in sorted(root.rglob("*")):
        if p.is_file() and is_image(p) and not p.name.startswith("._") and not (SKIP_PARTS & set(p.parts)):
            yield p


# --------------------------------------------------------------------------------------
# Indexers: raw download -> DataFrame[src_path, label, source_split]
# --------------------------------------------------------------------------------------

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
        raise FileNotFoundError(f"No parquet shards in {spec.raw_dir / 'data'}; run scripts/download_data.py")
    out_dir = spec.raw_dir / "images"
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for shard in shards:
        source_split = shard.name.split("-")[0]  # "train" | "validation"
        pf = pq.ParquetFile(shard)
        for batch in tqdm(pf.iter_batches(batch_size=64, columns=["image", "label_names", "image_id"]),
                          desc=shard.name, leave=False):
            for rec in batch.to_pylist():
                image_id = rec["image_id"]
                if not Path(image_id).suffix:
                    image_id = f"{image_id}.jpg"
                dst = out_dir / image_id
                if not dst.exists():
                    dst.write_bytes(rec["image"]["bytes"])
                rows.append({"src_path": dst, "label": " ".join(rec["label_names"]), "source_split": source_split})
    return pd.DataFrame(rows)


def index_cassava_csv(spec: DatasetSpec) -> pd.DataFrame:
    """Kaggle Cassava competition: ``train.csv`` (image_id,label) + ``train_images/``."""
    csv_path = spec.raw_dir / "train.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Expected {csv_path}; run scripts/download_data.py --datasets cassava")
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


INDEXERS: dict[str, Callable[[DatasetSpec], pd.DataFrame]] = {
    "image_folder": index_image_folder,
    "plantdoc": index_plantdoc,
    "hf_parquet": index_hf_parquet,
    "cassava_csv": index_cassava_csv,
}


# --------------------------------------------------------------------------------------
# Processing: copy (and downscale) images into data/processed/<name>/images
# --------------------------------------------------------------------------------------

def _process_one(src: Path, dst: Path, short_side: int | None, overwrite: bool) -> str | None:
    if dst.exists() and not overwrite:
        return None
    try:
        with Image.open(src) as im:
            im = ImageOps.exif_transpose(im)  # phone photos (Cassava) often carry EXIF rotation
            im = im.convert("RGB")
            if short_side and min(im.size) > short_side:  # downscale only, never upscale
                scale = short_side / min(im.size)
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BICUBIC)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.suffix.lower() in {".jpg", ".jpeg"}:
                im.save(dst, quality=95)
            else:
                im.save(dst)
    except Exception as exc:  # corrupt files are reported, not fatal
        return f"{src}: {exc}"
    return None


def prepare_dataset(spec: DatasetSpec, short_side: int | None = 320, overwrite: bool = False,
                    workers: int = 8) -> pd.DataFrame:
    """Index the raw download, write processed images and ``index.csv``. Returns the index."""
    if spec.indexer not in INDEXERS:
        raise ValueError(f"No indexer {spec.indexer!r} for {spec.name}")
    if not spec.raw_dir.exists():
        raise FileNotFoundError(f"{spec.raw_dir} does not exist; run scripts/download_data.py first")

    raw = INDEXERS[spec.indexer](spec)
    if raw.empty:
        raise RuntimeError(f"No images found for {spec.name} under {spec.raw_dir}")

    img_root = spec.processed_dir / "images"
    raw["dst"] = [img_root / Path(p).relative_to(spec.raw_dir) for p in raw["src_path"]]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        errors = [e for e in tqdm(pool.map(lambda r: _process_one(r[0], r[1], short_side, overwrite),
                                           zip(raw["src_path"], raw["dst"], strict=True)),
                                  total=len(raw), desc=f"prepare {spec.name}") if e]
    if errors:
        log.warning("%s: %d images failed and were left out, e.g. %s", spec.name, len(errors), errors[:3])

    ok = raw["dst"].map(lambda p: Path(p).exists())
    raw = raw[ok]
    index = pd.DataFrame({
        "image_id": [to_posix_rel(p, img_root) for p in raw["dst"]],
        "path": [to_posix_rel(p, REPO_ROOT) for p in raw["dst"]],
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


def load_index(spec: DatasetSpec) -> pd.DataFrame:
    if not spec.index_csv.exists():
        raise FileNotFoundError(f"{spec.index_csv} missing; run scripts/prepare_data.py --datasets {spec.name}")
    return pd.read_csv(spec.index_csv, keep_default_na=False)


def read_image_bytes(path: str | Path) -> Image.Image:
    """Open an image from disk or bytes as RGB (helper for scripts/demo)."""
    if isinstance(path, (bytes, bytearray)):
        return Image.open(io.BytesIO(path)).convert("RGB")
    return Image.open(path).convert("RGB")
