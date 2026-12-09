"""Code review excerpts; source locations below. Project imports/constants are omitted."""
from __future__ import annotations


# Source: src/lab2field/data/dedup.py:110
def leakage_candidates(frame: pd.DataFrame, threshold: int = 6, workers: int = 8) -> pd.DataFrame:
    """All cross-split pHash candidates, with RGB verification and a review decision."""
    import imagehash

    def signature(path):
        with Image.open(REPO_ROOT / path) as source:
            rgb = ImageOps.exif_transpose(source).convert("RGB")
            digest = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
            phash = int(str(imagehash.phash(rgb, hash_size=8)), 16)
        return phash, digest

    with ThreadPoolExecutor(workers) as pool:
        signatures = list(tqdm(pool.map(signature, frame["path"]), total=len(frame), desc="RGB + phash"))
    hashes = np.array([s[0] for s in signatures], dtype=np.uint64)
    candidates = []
    for reference, lower in (("test", ["train", "val"]), ("val", ["train"])):
        ia = np.flatnonzero(frame["split"].eq(reference))
        ib = np.flatnonzero(frame["split"].isin(lower))
        # Check every match; a nearest-only lookup can miss copies.
        for start in range(0, len(ia), 256):
            d = hamming_matrix(hashes[ia[start:start + 256]], hashes[ib])
            a, b = np.nonzero(d <= threshold)
            candidates.extend((int(ib[j]), int(ia[start + i]), int(d[i, j])) for i, j in zip(a, b, strict=True))

    @lru_cache(maxsize=256)
    def features(i):
        with Image.open(REPO_ROOT / frame.iloc[i].path) as source:
            x = np.asarray(ImageOps.exif_transpose(source).convert("RGB").resize((96, 96)), dtype=np.float32) / 255
        mean = gaussian_filter(x, (1.5, 1.5, 0))
        var = np.maximum(gaussian_filter(x * x, (1.5, 1.5, 0)) - mean * mean, 0)
        mask = (x.max(-1) - x.min(-1) > .08) & (x.max(-1) > .12)
        return x, mean, var, mask

    def score(candidate):
        i, j, distance = candidate
        a, b = frame.iloc[i], frame.iloc[j]
        _, sha = signatures[i]
        _, ref_sha = signatures[j]
        x, ux, vx, mx = features(i)
        y, uy, vy, my = features(j)
        cov = gaussian_filter(x * y, (1.5, 1.5, 0)) - ux * uy
        ssim = ((2 * ux * uy + .01**2) * (2 * cov + .03**2)
                / ((ux * ux + uy * uy + .01**2) * (vx + vy + .03**2)))
        # Avoid letting a shared plain grey background dominate the review ranking.
        mask = mx | my
        similarity = float(ssim[mask].mean() if mask.sum() > 100 else ssim.mean())
        return [a.image_id, a.split, a.label, a.path, b.image_id, b.split, b.label, b.path,
                distance, sha, ref_sha, similarity, "duplicate" if sha == ref_sha else "unconfirmed",
                "identical_pixels" if sha == ref_sha else "unconfirmed"]

    columns = ["image_id", "split", "label", "path", "reference_image_id", "reference_split",
               "reference_label", "reference_path", "hamming", "pixel_sha256", "reference_pixel_sha256",
               "foreground_ssim", "decision", "verification"]
    with ThreadPoolExecutor(workers) as pool:
        rows = list(tqdm(pool.map(score, candidates), total=len(candidates), desc="verify pairs"))
    return pd.DataFrame(rows, columns=columns).sort_values(
        ["foreground_ssim", "image_id", "reference_image_id"], ascending=[False, True, True]).reset_index(drop=True)


# Source: src/lab2field/data/dedup.py:175
def apply_pair_review(pairs: pd.DataFrame, reviewed: pd.DataFrame) -> pd.DataFrame:
    """Apply explicit visual decisions, rejecting stale or unrelated review rows."""
    keys = ["image_id", "reference_image_id", "pixel_sha256", "reference_pixel_sha256"]
    if not set(keys + ["decision"]).issubset(reviewed.columns):
        raise ValueError("Review CSV must retain pair IDs, pixel SHA256 columns and decision")
    if reviewed.duplicated(keys[:2]).any():
        raise ValueError("Repeated pair in review CSV")
    lookup = {tuple(row[k] for k in keys): i for i, row in pairs.iterrows()}
    out = pairs.copy()
    for _, row in reviewed.iterrows():
        key = tuple(row[k] for k in keys)
        if key not in lookup:
            raise ValueError("Review pair is stale, changed, or absent from current candidates")
        decision = str(row["decision"])
        if decision not in {"duplicate", "different", "unconfirmed"}:
            raise ValueError("Review decision must be duplicate, different, or unconfirmed")
        i = lookup[key]
        if out.at[i, "verification"] == "identical_pixels":
            if decision == "different":
                raise ValueError("Cannot mark identical decoded pixels as different")
            continue
        verification = "visual_review" if decision != "unconfirmed" else "unconfirmed"
        out.loc[i, ["decision", "verification"]] = [decision, verification]
    return out


# Source: src/lab2field/data/dedup.py:201
def leakage_exclusions(pairs: pd.DataFrame) -> pd.DataFrame:
    """Exclude only pixel-identical or explicitly reviewed duplicate pairs."""
    confirmed = pairs[pairs["decision"].eq("duplicate")].copy()
    if not confirmed.empty:
        valid = ((confirmed["reference_split"].eq("test") & confirmed["split"].isin(["train", "val"]))
                 | (confirmed["reference_split"].eq("val") & confirmed["split"].eq("train")))
        if not valid.all() or not confirmed["verification"].isin(["identical_pixels", "visual_review"]).all():
            raise ValueError("Exclusions need verified pairs with priority test > val > train")
    confirmed["priority"] = confirmed["reference_split"].map({"test": 0, "val": 1})
    confirmed = confirmed.sort_values(["priority", "hamming"]).drop_duplicates("image_id")
    return confirmed[["image_id", "split", "label", "hamming", "reference_image_id",
                      "reference_split", "reference_label", "verification", "pixel_sha256",
                      "reference_pixel_sha256"]].reset_index(drop=True)


# Source: src/lab2field/data/dataset.py:59
def load_task_frame(dataset: str, split: str, label_map: LabelMap, splits_dir: str = "data/splits",
                    fraction: float | None = None, max_images: int | None = None,
                    seed: int = 0) -> tuple[pd.DataFrame, FrameStats]:
    """Rows of ``dataset``/``split`` with an integer ``target`` column in ``label_map``'s space."""
    spec = get_spec(dataset)
    df = select(load_splits(dataset, splits_dir), split, fraction)
    leaked = 0
    if split != "test":  # reviewed cross-split copies (priority test > val > train)
        drop = df["image_id"].astype(str).isin(load_exclusions(dataset, splits_dir))
        leaked = int(drop.sum())
        df = df[~drop]
        if leaked:
            log.info("%s/%s: %d images skipped by the cross-split exclusion list", dataset, split, leaked)
    df = df.assign(target=label_map.map_series(dataset, df["label"], spec.is_multilabel))
    mapped = df.dropna(subset=["target"]).astype({"target": int}).reset_index(drop=True)
    used = limit_images(mapped, max_images, seed)
    stats = FrameStats(dataset, split, len(df), len(mapped), len(df) - len(mapped), len(used), leaked)
    if stats.excluded:
        log.info("%s/%s: %d of %d images have no %s class and are excluded",
                 dataset, split, stats.excluded, stats.total, label_map.name)
    if len(used) < len(mapped):
        log.warning("%s/%s: debug limit, using %d of %d images", dataset, split, len(used), len(mapped))
    return used, stats
