"""One offline training smoke test and the train/val leakage-filter check."""

import pandas as pd
import pytest

from lab2field.config import load_config


@pytest.mark.parametrize("amp", [True, False])
def test_scheduler_follows_successful_optimizer_updates(amp):
    import warnings

    torch = pytest.importorskip("torch")
    from lab2field.engine.trainer import _optimizer_step

    weight = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([weight], lr=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 0.9**step)
    scaler = torch.amp.GradScaler("cpu", enabled=amp, init_scale=8, growth_interval=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        if amp:
            scaler.scale(weight * float("inf")).backward()
            assert not _optimizer_step(optimizer, scaler, scheduler)
            assert weight.item() == 1.0 and scheduler.last_epoch == 0
            assert scaler.get_scale() == 4
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(weight).backward()
        assert _optimizer_step(optimizer, scaler, scheduler)
        assert weight.item() == pytest.approx(0.9)
        assert scheduler.last_epoch == 1
        assert optimizer.param_groups[0]["lr"] == pytest.approx(0.09)
        if amp:
            assert scaler.get_scale() == 8  # scale growth must still advance the LR


def test_end_to_end_tiny_run(tmp_path, make_leaf, monkeypatch):
    """Train, enforce min_steps, reload the best checkpoint, and evaluate without downloads."""
    pytest.importorskip("torch")
    from lab2field.engine import evaluate_run, train, trainer

    step = trainer._optimizer_step
    attempts = 0

    def skip_first_epoch(optimizer, scaler, scheduler):
        nonlocal attempts
        attempts += 1
        return False if attempts <= 3 else step(optimizer, scaler, scheduler)

    monkeypatch.setattr(trainer, "_optimizer_step", skip_first_epoch)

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
        f"output_dir={(tmp_path / 'runs').as_posix()}", "model.name=efficientnet_b0_custom", "model.pretrained=false",
        "train.epochs=1", "train.batch_size=4", "train.warmup_epochs=0", "num_workers=0",
        "train.min_steps=7", "train.early_stopping_patience=100", "image_size=64", "eval.bootstrap=10",
    ])
    run_dir = train(cfg, device="cpu")
    assert (run_dir / "best.pt").exists()
    history = pd.read_csv(run_dir / "history.csv")
    assert len(history) == 4  # first epoch skipped; three more provide at least seven successful updates
    assert history.optimizer_steps.sum() == 9 and history.amp_skipped_steps.sum() == 3
    assert history.optimizer_steps_total.iloc[-1] == 9
    res = evaluate_run(run_dir, device="cpu", num_workers=0)
    ev = res["eval"]["plantdoc/test"]
    assert ev["n"] == 6 and ev["domain"] == "in_domain"
    assert 0.0 <= ev["macro_f1"] <= 1.0


def test_custom_efficientnet_matches_reference():
    """Offline state-dict/forward compatibility and gradients; no ImageNet download."""
    torch = pytest.importorskip("torch")
    timm = pytest.importorskip("timm")
    from lab2field.models import build_model, gradcam_target_layers

    reference = timm.create_model("efficientnet_b0.ra_in1k", pretrained=False, num_classes=3).eval()
    model = build_model("efficientnet_b0_custom", 3, pretrained=False).eval()
    model.load_state_dict(reference.state_dict(), strict=True)
    x = torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        torch.testing.assert_close(model(x), reference(x), rtol=1e-4, atol=1e-5)
    assert gradcam_target_layers(model, "efficientnet_b0_custom") == [model.conv_head]
    model.train()
    model(x).sum().backward()
    assert model.conv_stem.weight.grad is not None and model.conv_stem.weight.grad.isfinite().all()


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
