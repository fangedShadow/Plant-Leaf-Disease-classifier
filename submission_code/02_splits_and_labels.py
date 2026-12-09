"""Code review excerpts; source locations below. Project imports/constants are omitted."""
from __future__ import annotations


# Source: dataset_loader.py:396
def stratify_key(labels: pd.Series, min_count: int = 6) -> pd.Series:
    """Stratify by label (or label combination); rare labels are pooled so sklearn can split them."""
    counts = labels.value_counts()
    rare = counts[counts < min_count].index
    return labels.where(~labels.isin(rare), "__rare__")


# Source: dataset_loader.py:402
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


# Source: dataset_loader.py:414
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


# Source: dataset_loader.py:427
def make_splits(index: pd.DataFrame, spec: DatasetSpec, seed: int = 42) -> pd.DataFrame:
    """Assign every indexed image to train / val / test."""
    index = index.reset_index(drop=True)
    val_frac = float(spec.split.get("val", 0.15))
    test_frac = float(spec.split.get("test", 0.15))

    if spec.get("official_test_split"):
        # Preserve PlantDoc's official test set.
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


# Source: src/lab2field/data/label_maps.py:19
def normalize(label: str) -> str:
    return " ".join(str(label).strip().lower().split())


# Source: src/lab2field/data/label_maps.py:23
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

    def supports(self, dataset: str) -> bool:
        return dataset in self._lookup

    def map_label(self, dataset: str, raw: str, multilabel: bool = False) -> int | None:
        """Task class index for one raw label, or None if it is not covered."""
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
