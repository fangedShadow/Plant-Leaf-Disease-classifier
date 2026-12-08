"""Torch-dependent tests: model zoo, Grad-CAM hooks, and a tiny end-to-end train + eval run.

No pretrained weights are downloaded (pretrained=False everywhere).
"""

import json

import pandas as pd
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("timm")

from lab2field.config import load_config  # noqa: E402
from lab2field.models import MODEL_ZOO, build_model, gradcam_target_layers, normalization, reshape_transform_for  # noqa: E402


@pytest.mark.parametrize("name", list(MODEL_ZOO))
def test_zoo_models_build_and_have_cam_layers(name):
    model = build_model(name, num_classes=3, pretrained=False).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        assert model(x).shape == (2, 3)
    assert gradcam_target_layers(model, name)
    mean, std = normalization(model)
    assert len(mean) == 3 and len(std) == 3
    reshape = reshape_transform_for(model, name)
    if reshape is not None:  # ViT: tokens -> (B, C, H, W)
        tokens = model.forward_features(x)
        fmap = reshape(tokens)
        assert fmap.shape[-2:] == tuple(model.patch_embed.grid_size)


def test_gradcam_runs_on_resnet():
    pytest.importorskip("pytorch_grad_cam")
    from lab2field.explain import GradCamExplainer

    model = build_model("resnet50", 2, pretrained=False)
    cams = GradCamExplainer(model, "resnet50")(torch.randn(1, 3, 224, 224))
    assert cams.shape == (1, 224, 224)


def test_end_to_end_tiny_run(tmp_path, make_leaf, monkeypatch):
    """Two-class toy PlantDoc split -> train 1 epoch on CPU -> evaluate -> metrics.json."""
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
        "image_size=64", "eval.bootstrap=10",
    ])
    run_dir = train(cfg, device="cpu")
    assert (run_dir / "best.pt").exists() and (run_dir / "history.csv").exists()
    res = evaluate_run(run_dir, device="cpu", num_workers=0)
    ev = res["eval"]["plantdoc/test"]
    assert ev["n"] == 6 and ev["domain"] == "in_domain"
    assert 0.0 <= ev["macro_f1"] <= 1.0

    # Smoke-test limit: capped splits, distinct run name, excluded from the benchmark by default.
    from lab2field.reporting import collect_runs

    cfg["debug"] = {"max_images_per_split": 4}
    smoke_dir = train(cfg, device="cpu")
    assert smoke_dir.name.endswith("_debug4_seed42") and smoke_dir != run_dir
    assert json.loads((smoke_dir / "data.json").read_text())["lab_train"]["used"] == 4
    smoke = evaluate_run(smoke_dir, device="cpu", num_workers=0)
    assert smoke["eval"]["plantdoc/test"]["n"] == 4
    runs = set(collect_runs(tmp_path / "runs")["run"])
    assert run_dir.name in runs and smoke_dir.name not in runs
    assert smoke_dir.name in set(collect_runs(tmp_path / "runs", include_debug=True)["run"])

    # min_steps: 12 train images / batch 4 = 3 steps per epoch, so 7 steps need 3 epochs.
    cfg["debug"] = {"max_images_per_split": None}
    cfg["train"].update(min_steps=7, early_stopping_patience=100)
    cfg["output_dir"] = (tmp_path / "runs_min_steps").as_posix()
    steps_dir = train(cfg, device="cpu")
    assert len(pd.read_csv(steps_dir / "history.csv")) == 3


def test_limit_images_is_deterministic_and_round_robin():
    from lab2field.data.dataset import limit_images

    frame = pd.DataFrame({"path": [f"{i}.jpg" for i in range(30)], "target": [0] * 20 + [1] * 8 + [2] * 2})
    a, b = limit_images(frame, 9, seed=1), limit_images(frame, 9, seed=1)
    pd.testing.assert_frame_equal(a, b)
    assert len(a) == 9 and set(a["target"]) == {0, 1, 2}
    counts = a["target"].value_counts().to_dict()
    assert counts[2] == 2 and min(counts[0], counts[1]) == 3  # round-robin; class 2 has only 2 images
    assert limit_images(frame, None) is frame and len(limit_images(frame, 100)) == 30


def test_exclusion_list_drops_train_val_rows_but_never_test(tmp_path):
    from lab2field.data.dataset import load_task_frame
    from lab2field.data.label_maps import LabelMap

    rows = [{"image_id": f"{s}/{i}.jpg", "path": f"{s}/{i}.jpg", "label": "Tomato leaf", "split": s,
             "fewshot_q": 0.0 if s != "test" else float("nan")} for s in ("train", "test") for i in range(4)]
    pd.DataFrame(rows).to_csv(tmp_path / "plantdoc.csv", index=False)
    pd.DataFrame({"image_id": ["train/1.jpg", "test/2.jpg"]}).to_csv(tmp_path / "plantdoc_exclude.csv", index=False)
    lm = LabelMap.from_yaml("configs/label_maps/binary.yaml")
    train, stats = load_task_frame("plantdoc", "train", lm, tmp_path)
    assert "train/1.jpg" not in set(train["image_id"]) and len(train) == 3 and stats.leakage_excluded == 1
    test, stats = load_task_frame("plantdoc", "test", lm, tmp_path)
    assert len(test) == 4 and stats.leakage_excluded == 0  # the test split is never changed
