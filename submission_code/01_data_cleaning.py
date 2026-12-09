"""Code review excerpts; source locations below. Project imports/constants are omitted."""
from __future__ import annotations


# Source: dataset_loader.py:98
def portable_relpath(rel: str | Path) -> str:
    """Path that is valid on Windows, macOS and Linux alike."""
    return "/".join(_portable_part(part) for part in _as_text(rel).split("/"))


# Source: dataset_loader.py:112
def _portable_part(part: str) -> str:
    part = _UNSAFE_CHARS.sub("_", part).rstrip(" .") or "_"
    if len(part) <= MAX_NAME_LEN:
        return part
    path = PurePosixPath(part)
    suffix = path.suffix if len(path.suffix) <= 10 else ""
    digest = hashlib.sha1(part.encode("utf-8")).hexdigest()[:8]
    return f"{part[:MAX_NAME_LEN - len(suffix) - 9]}_{digest}{suffix}"


# Source: dataset_loader.py:122
def _as_text(rel: str | Path) -> str:
    # A str is a git path ('/' separated) on every OS; Path("a\\b") would split on '\\' only on Windows.
    return rel.as_posix() if isinstance(rel, Path) else str(rel)


# Source: dataset_loader.py:127
def portable_relpaths(paths: list[str | Path]) -> list[str]:
    """``portable_relpath`` for a whole file list, also safe on case-insensitive file systems."""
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


# Source: dataset_loader.py:319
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
            if short_side and min(im.size) > short_side:
                scale = short_side / min(im.size)
                im = im.resize((round(im.width * scale), round(im.height * scale)), Image.BICUBIC)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.suffix.lower() in {".jpg", ".jpeg"}:
                im.save(temporary, quality=95)
            else:
                im.save(temporary)
            temporary.replace(dst)
    except Exception as exc:
        temporary.unlink(missing_ok=True)
        return f"{src}: {exc}"
    return None


# Source: dataset_loader.py:447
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
