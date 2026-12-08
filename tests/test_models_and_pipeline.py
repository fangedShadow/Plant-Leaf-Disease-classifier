"""One offline training smoke test and the train/val leakage-filter check."""

import pandas as pd
import pytest

from lab2field.config import load_config


def test_end_to_end_tiny_run(tmp_path, make_leaf):
    """Train, enforce min_steps, reload the best checkpoint, and evaluate without downloads."""
    pytest.importorskip("torch")
    pytest.importorskip("timm")
    from lab2field.engine import evaluate_run, train

    rows = []
    for split, n in (("train", 12), ("val", 6), ("test", 6)):
        for i in range(n):
            healthy = i % 2 == 0
            label = "Tomato leaf" if healthy else "Tomato leaf late blight"
            p = tmp_path / "imgs" / f"{split}_{i}.png"
            p.parent.mkdir(exist_ok=True)
            make_leaf(size=64, lesion=not healthy).save(p)
            rows.append({"image_id": p.name, "path": str(p), "label": label, "split": split,
                         "fewshot_q": i / n if split != "test" else float("nan")})
    splits = tmp_path / "splits"
    splits.mkdir()
    pd.DataFrame(rows).to_csv(splits / "plantdoc.csv", index=False)

    cfg = load_config("configs/experiments/baseline/resnet50_binary.yaml", [
        "task.train_dataset=plantdoc", "eval.targets=[]", f"splits_dir={splits.as_posix()}",
        f"output_dir={(tmp_path / 'runs').as_posix()}", "model.name=resnet18", "model.pretrained=false",
        "train.epochs=1", "train.batch_size=4", "train.warmup_epochs=0", "num_workers=0",
        "train.min_steps=7", "train.early_stopping_patience=100", "image_size=64", "eval.bootstrap=10",
    ])
    run_dir = train(cfg, device="cpu")
    assert (run_dir / "best.pt").exists()
    assert len(pd.read_csv(run_dir / "history.csv")) == 3  # 3 steps/epoch: at least 7 steps needs 3 epochs
    res = evaluate_run(run_dir, device="cpu", num_workers=0)
    ev = res["eval"]["plantdoc/test"]
    assert ev["n"] == 6 and ev["domain"] == "in_domain"
    assert 0.0 <= ev["macro_f1"] <= 1.0


def test_exclusion_list_drops_train_val_rows_but_never_test(tmp_path):
    pytest.importorskip("torch")
    from lab2field.data.dataset import load_task_frame
    from lab2field.data.label_maps import LabelMap

    rows = [{"image_id": f"{s}/{i}.jpg", "path": f"{s}/{i}.jpg", "label": "Tomato leaf", "split": s,
             "fewshot_q": 0.0 if s != "test" else float("nan")}
            for s in ("train", "val", "test") for i in range(4)]
    pd.DataFrame(rows).to_csv(tmp_path / "plantdoc.csv", index=False)
    pd.DataFrame({"image_id": ["train/1.jpg", "val/1.jpg", "test/2.jpg"]}).to_csv(
        tmp_path / "plantdoc_exclude.csv", index=False)
    lm = LabelMap.from_yaml("configs/label_maps/binary.yaml")
    for split in ("train", "val"):
        frame, stats = load_task_frame("plantdoc", split, lm, tmp_path)
        assert f"{split}/1.jpg" not in set(frame["image_id"]) and len(frame) == 3 and stats.leakage_excluded == 1
    test, stats = load_task_frame("plantdoc", "test", lm, tmp_path)
    assert len(test) == 4 and stats.leakage_excluded == 0  # the test split is never changed
