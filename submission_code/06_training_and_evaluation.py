"""Code review excerpts; source locations below. Project imports/constants are omitted."""
from __future__ import annotations


# Source: src/lab2field/engine/trainer.py:49
def _frames(cfg: dict, label_map: LabelMap) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Train/val frames for this run, following the field_data settings."""
    splits_dir = cfg.get("splits_dir", "data/splits")
    max_images = get(cfg, "debug.max_images_per_split")
    lab = get(cfg, "task.train_dataset")
    fd = cfg.get("field_data", {}) or {}
    use_field = bool(fd.get("enabled"))
    mode = fd.get("mode", "finetune")
    if use_field and mode not in {"finetune", "mix"}:
        raise ValueError(f"field_data.mode must be finetune or mix, got {mode!r}")

    def tagged(ds, split, fraction=None):
        frame, stats = load_task_frame(ds, split, label_map, splits_dir, fraction, max_images, cfg["seed"])
        return frame.assign(dataset=ds, domain=get_spec(ds).domain), stats.as_dict()

    train_parts, val_parts, info = [], [], {}
    if not (use_field and mode == "finetune"):
        f, info["lab_train"] = tagged(lab, "train")
        train_parts.append(f)
    if use_field:
        frac = float(fd["fraction"])
        f, info["field_train"] = tagged(fd["dataset"], "train", frac)
        train_parts.append(f)
    if use_field and fd.get("val_source", "field") == "field":
        f, info["field_val"] = tagged(fd["dataset"], "val", float(fd["fraction"]))
    else:
        f, info["lab_val"] = tagged(lab, "val")
    val_parts.append(f)
    return pd.concat(train_parts, ignore_index=True), pd.concat(val_parts, ignore_index=True), info


# Source: src/lab2field/engine/trainer.py:86
def _lr_lambda(total_steps: int, warmup_steps: int):
    def fn(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return fn


# Source: src/lab2field/engine/trainer.py:95
def _optimizer_step(optimizer, scaler, scheduler) -> bool:
    """Advance the LR only when GradScaler actually applies the optimizer update."""
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    # A falling scale means a skipped update; scale growth still advances the LR.
    updated = scaler.get_scale() >= scale_before
    if updated:
        scheduler.step()
    return updated


# Source: src/lab2field/engine/trainer.py:107
def validate_training_data(cfg: dict) -> dict:
    """Check paths and required exclusions before allocating a model or downloading weights."""
    splits_dir = cfg.get("splits_dir", "data/splits")
    datasets = {get(cfg, "task.train_dataset"), *get(cfg, "eval.targets", [])}
    if get(cfg, "field_data.enabled"):
        datasets.add(get(cfg, "field_data.dataset"))
    required_exclusions = set(cfg.get("required_exclusions", []))
    if get(cfg, "field_data.enabled") and get(cfg, "field_data.require_exclusions"):
        required_exclusions.add(get(cfg, "field_data.dataset"))
    provenance = {}
    for name in sorted(datasets):
        frame = load_splits(name, splits_dir)
        if not frame["image_id"].is_unique:
            raise ValueError(f"{name}: duplicate image IDs in the split file")
        missing = [p for p in frame["path"] if not resolve_path(p).is_file()]
        if missing:
            raise FileNotFoundError(
                f"{name}: {len(missing)} split paths do not exist (first: {missing[0]}). "
                "Check the data prefix. For older PlantDoc filenames, use dataset_loader.py "
                "--datasets plantdoc --reprocess --skip-download; preserve the committed split CSVs.")
        exclusion_file = exclude_path(name, splits_dir)
        if name in required_exclusions and not exclusion_file.exists():
            raise FileNotFoundError(f"Required exclusions missing: {exclusion_file}; obtain the reviewed team file")
        if exclusion_file.exists():
            excluded = load_exclusions(name, splits_dir)
            known = set(frame["image_id"].astype(str))
            test_ids = set(frame.loc[frame["split"] == "test", "image_id"].astype(str))
            if excluded - known or excluded & test_ids:
                raise ValueError(f"{exclusion_file}: exclusions must reference existing train/val IDs only")
        files = [split_path(name, splits_dir)] + ([exclusion_file] if exclusion_file.exists() else [])
        provenance[name] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    return provenance


# Source: src/lab2field/engine/trainer.py:141
def train(cfg: dict, device: str | None = None) -> Path:
    provenance = validate_training_data(cfg)
    seed_everything(int(cfg["seed"]))
    device = get_device(device)
    run_dir = resolve_path(cfg.get("output_dir", "results/runs")) / run_name(cfg)
    if not get(cfg, "train.overwrite", True) and (run_dir / "config.yaml").exists():
        raise FileExistsError(
            f"{run_dir} already exists; use a new experiment.name or explicitly set train.overwrite=true")
    run_dir.mkdir(parents=True, exist_ok=True)
    save_config(cfg, run_dir / "config.yaml")
    log = get_logger(log_file=run_dir / "train.log")
    log.info("Run %s on %s", run_dir.name, device)

    label_map = LabelMap.from_yaml(get(cfg, "task.label_map"))
    train_df, val_df, data_info = _frames(cfg, label_map)
    if train_df.empty or val_df.empty:
        raise ValueError("Training and validation must both contain mapped, non-excluded images")
    data_info["split_sha256"] = provenance
    save_json(data_info, run_dir / "data.json")
    log.info("Train images: %d | val images: %d", len(train_df), len(val_df))
    mcfg = cfg["model"]
    weights_path = mcfg.get("pretrained_path")
    model = build_model(mcfg["name"], label_map.num_classes, mcfg.get("pretrained", True),
                        mcfg.get("drop_rate", 0.0), mcfg.get("freeze_backbone", False),
                        str(resolve_path(weights_path)) if weights_path else None)
    if mcfg.get("grad_checkpointing"):
        model.set_grad_checkpointing(True)
        log.info("Gradient checkpointing on")

    fd = cfg.get("field_data", {}) or {}
    if fd.get("enabled") and fd.get("mode", "finetune") == "finetune":
        init = fd.get("init_checkpoint")
        if not init:
            raise ValueError("field_data.mode=finetune needs field_data.init_checkpoint (a baseline best.pt)")
        init = str(init).format(seed=cfg["seed"], task=get(cfg, "task.name"))
        ckpt = torch.load(resolve_path(init), map_location="cpu", weights_only=False)
        if ckpt["class_names"] != label_map.classes:
            raise ValueError("init_checkpoint was trained on a different label space")
        if ckpt["model_name"] != mcfg["name"]:
            raise ValueError(f"init_checkpoint is a {ckpt['model_name']}, config says {mcfg['name']}")
        model.load_state_dict(ckpt["state_dict"])
        log.info("Initialised from %s (epoch %s)", init, ckpt.get("epoch"))
    model.to(device)

    mean, std = normalization(model)
    rb = None
    if get(cfg, "augment.policy") == "heavy" and get(cfg, "augment.heavy.random_background.p", 0) > 0:
        rbc = get(cfg, "augment.heavy.random_background")
        rb = RandomBackground(rbc["backgrounds_dir"], p=rbc["p"])
    seg = cfg.get("segmentation")
    train_ds = LeafDataset(train_df, build_transforms(cfg, True, mean, std), seg, rb,
                           get(cfg, "augment.heavy.random_background.mask_method", "color_threshold"))
    val_ds = LeafDataset(val_df, build_transforms(cfg, False, mean, std), seg)

    tcfg = cfg["train"]
    g = torch.Generator().manual_seed(int(cfg["seed"]))
    loader_kw = dict(num_workers=cfg.get("num_workers", 4), pin_memory=device.type == "cuda",
                     worker_init_fn=seed_worker, persistent_workers=cfg.get("num_workers", 4) > 0)
    train_loader = DataLoader(train_ds, batch_size=tcfg["batch_size"], shuffle=True,
                              drop_last=len(train_ds) > tcfg["batch_size"], generator=g, **loader_kw)
    val_loader = DataLoader(val_ds, batch_size=get(cfg, "eval.batch_size", 128), shuffle=False, **loader_kw)

    weight = None
    if tcfg.get("class_weights") == "inverse_freq":
        weight = _class_weights(train_ds.targets, label_map.num_classes)
    criterion = nn.CrossEntropyLoss(weight=weight.to(device) if weight is not None else None,
                                    label_smoothing=tcfg.get("label_smoothing", 0.0))
    optimizer = torch.optim.AdamW(param_groups(model, tcfg["lr"], tcfg["weight_decay"], tcfg.get("head_lr_mult", 1.0)))
    epochs = int(tcfg["epochs"])
    if tcfg.get("min_steps"):
        epochs = max(epochs, math.ceil(int(tcfg["min_steps"]) / len(train_loader)))
        log.info("min_steps=%s with %d steps/epoch -> %d epochs", tcfg["min_steps"], len(train_loader), epochs)
    total_steps = epochs * len(train_loader)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, _lr_lambda(total_steps, int(tcfg.get("warmup_epochs", 0)) * len(train_loader)))
    use_amp = bool(tcfg.get("amp", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    select_metric = tcfg.get("select_metric", "macro_f1")
    best, bad_epochs, history = -float("inf"), 0, []
    min_steps = int(tcfg.get("min_steps") or 0)
    epoch, total_optimizer_steps, consecutive_skips = 0, 0, 0
    while epoch < epochs or total_optimizer_steps < min_steps:
        epoch += 1
        t0 = time.time()
        model.train()
        if tcfg.get("freeze_batchnorm"):
            for layer in model.modules():
                if isinstance(layer, nn.modules.batchnorm._BatchNorm):
                    layer.eval()  # keep pretrained running statistics stable on tiny field subsets
        loss_sum, correct, seen = 0.0, 0, 0
        optimizer_steps, skipped_steps = 0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            if tcfg.get("grad_clip"):
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), tcfg["grad_clip"])
            if _optimizer_step(optimizer, scaler, scheduler):
                optimizer_steps += 1
                total_optimizer_steps += 1
                consecutive_skips = 0
            else:
                skipped_steps += 1
                consecutive_skips += 1
                if consecutive_skips >= 100:
                    raise RuntimeError("AMP skipped 100 consecutive updates; check loss/gradients before retrying")
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)

        val = predict(model, val_loader, device, use_amp, criterion=criterion)
        vm = classification_metrics(val["y_true"], val["y_pred"], label_map.classes, n_boot=0)
        row = {"epoch": epoch, "train_loss": loss_sum / max(seen, 1), "train_acc": correct / max(seen, 1),
               "val_loss": val["loss"], "val_acc": vm["accuracy"], "val_macro_f1": vm["macro_f1"],
               "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - t0,
               "optimizer_steps": optimizer_steps, "amp_skipped_steps": skipped_steps,
               "optimizer_steps_total": total_optimizer_steps}
        history.append(row)
        pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
        log.info("epoch %d | train loss %.4f acc %.4f | val acc %.4f macro-F1 %.4f",
                 epoch, row["train_loss"], row["train_acc"], row["val_acc"], row["val_macro_f1"])
        if skipped_steps:
            log.info("AMP skipped %d updates; optimizer and scheduler advanced %d times this epoch",
                     skipped_steps, optimizer_steps)

        score = vm[select_metric]
        if score > best:
            best, bad_epochs = score, 0
            save_checkpoint(run_dir / "best.pt", model, mcfg["name"], label_map.classes, cfg, epoch,
                            {"accuracy": vm["accuracy"], "macro_f1": vm["macro_f1"]})
        else:
            bad_epochs += 1
            if (bad_epochs >= int(tcfg.get("early_stopping_patience", epochs))
                    and total_optimizer_steps >= min_steps):
                log.info("Early stopping after %d epochs without improvement", bad_epochs)
                break
        if epoch >= epochs and total_optimizer_steps < min_steps:
            log.info("Extending training: %d/%d successful optimizer updates", total_optimizer_steps, min_steps)

    log.info("Best val %s = %.4f; checkpoint at %s", select_metric, best, run_dir / "best.pt")
    return run_dir


# Source: src/lab2field/engine/evaluator.py:60
def evaluate_run(run_dir: str | Path, targets: list[str] | None = None, splits: list[str] | None = None,
                 n_boot: int | None = None, device: str | None = None, num_workers: int | None = None) -> dict:
    from lab2field.engine.checkpoint import load_checkpoint

    run_dir = resolve_path(run_dir)
    with open(run_dir / "config.yaml", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    device = get_device(device)
    model, ckpt = load_checkpoint(run_dir / "best.pt", device)
    label_map = LabelMap.from_yaml(get(cfg, "task.label_map"))
    mean, std = normalization(model)
    tf = build_transforms(cfg, train=False, mean=mean, std=std)
    seg = cfg.get("segmentation")
    splits = splits or get(cfg, "eval.splits", ["test"])
    targets = targets if targets is not None else get(cfg, "eval.targets", [])
    n_boot = get(cfg, "eval.bootstrap", 1000) if n_boot is None else n_boot
    workers = cfg.get("num_workers", 4) if num_workers is None else num_workers
    lab = get(cfg, "task.train_dataset")
    field_seen = get(cfg, "field_data.dataset") if get(cfg, "field_data.enabled") else None
    max_images = get(cfg, "debug.max_images_per_split")

    eval_sets = ([(lab, "in_domain")] if get(cfg, "eval.in_domain", True) else []) + \
                [(t, "cross_domain") for t in targets if t != lab]
    results = {
        "run": run_dir.name,
        "experiment": cfg.get("experiment", {}),
        "task": get(cfg, "task.name"),
        "model": ckpt["model_name"],
        "implementation": ckpt.get("implementation"),
        "num_parameters": ckpt.get("num_parameters"),
        "best_validation": ckpt.get("val_metrics"),
        "best_epoch": ckpt.get("epoch"),
        "field_data": cfg.get("field_data") if field_seen else None,
        "debug_max_images_per_split": max_images,  # set only for smoke tests; never report these runs
        "evaluation_splits": splits,
        "val_fraction": get(cfg, "eval.val_fraction"),
        "eval": {},
    }
    pred_dir = run_dir / "predictions"
    pred_dir.mkdir(exist_ok=True)

    for dataset, domain in eval_sets:
        if not label_map.supports(dataset):
            log.warning("Label map %s has no mapping for %s; skipping", label_map.name, dataset)
            continue
        for split in splits:
            fraction = get(cfg, "eval.val_fraction") if split == "val" and domain == "cross_domain" else None
            frame, stats = load_task_frame(dataset, split, label_map, cfg.get("splits_dir", "data/splits"),
                                           fraction=fraction, max_images=max_images, seed=cfg.get("seed", 0))
            if frame.empty:
                raise ValueError(f"{dataset}/{split}: no mapped images remain for evaluation")
            loader = DataLoader(LeafDataset(frame, tf, seg, return_path=True),
                                batch_size=get(cfg, "eval.batch_size", 128), shuffle=False, num_workers=workers)
            out = predict(model, loader, device)
            m = classification_metrics(out["y_true"], out["y_pred"], label_map.classes, n_boot=n_boot)
            m.update({"domain": domain, "excluded": stats.excluded, "total_in_split": stats.total,
                      "used_in_split": stats.used,
                      "field_data_seen_in_training": dataset == field_seen})
            results["eval"][f"{dataset}/{split}"] = m
            pd.DataFrame({
                "image_id": frame["image_id"].tolist(),
                "path": out["paths"],
                "label": [label_map.classes[i] for i in out["y_true"]],
                "pred": [label_map.classes[i] for i in out["y_pred"]],
                "confidence": out["probs"].max(1) if len(out["probs"]) else [],
            }).to_csv(pred_dir / f"{dataset}_{split}.csv", index=False)
            log.info("%-24s %-6s %-12s n=%-5d acc=%.4f macro-F1=%.4f", dataset, split, domain,
                     m["n"], m["accuracy"], m["macro_f1"])

    in_key = next((k for k, v in results["eval"].items() if v["domain"] == "in_domain"), None)
    if in_key:
        for v in results["eval"].values():
            if v["domain"] == "cross_domain":
                v["gap_accuracy"] = domain_gap(results["eval"][in_key], v, "accuracy")
                v["gap_macro_f1"] = domain_gap(results["eval"][in_key], v, "macro_f1")

    # Keep validation decisions separate from the final test artifacts and benchmark.
    filename = "metrics.json" if "test" in splits else "metrics_" + "_".join(splits) + ".json"
    save_json(results, run_dir / filename)
    return results
