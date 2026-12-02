"""Ejecutar la prueba GPU o las celdas del notebook en una GPU CUDA."""

import argparse
from datetime import datetime, timezone
import getpass
import json
import os
from pathlib import Path
import shutil
import sys
import time
import tempfile


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/01_encoders.ipynb"
PREPARATION = ["config", "data", "groups", "text", "split", "metrics"]


def read_pipeline_cells():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    result = {}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for tag in cell.get("metadata", {}).get("tags", []):
            if tag.startswith("pipeline:"):
                name = tag.removeprefix("pipeline:")
                if name in result:
                    raise ValueError(f"Celda repetida: {tag}")
                result[name] = "".join(cell["source"])
    missing = set(PREPARATION + ["tokenizer", "train", "validation"]) - set(result)
    if missing:
        raise ValueError(f"Faltan etiquetas de celdas del notebook: {sorted(missing)}")
    return result


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def configure_storage():
    local_root = Path(os.environ.get("ARXIV_LOCAL_ROOT", str(Path(tempfile.gettempdir()) / f"arxiv-{getpass.getuser()}")))
    os.environ["ARXIV_LOCAL_ROOT"] = str(local_root)
    os.environ.setdefault("ARXIV_ARTIFACTS_DIR", str(local_root / "runs"))
    os.environ["HF_HOME"] = str(local_root / "cache/huggingface")
    os.environ["HF_HUB_CACHE"] = str(local_root / "cache/huggingface/hub")
    os.environ["HF_DATASETS_CACHE"] = str(local_root / "cache/datasets")
    os.environ["MPLCONFIGDIR"] = str(local_root / "cache/matplotlib")
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    return local_root


def display_in_log(value):
    if hasattr(value, "to_string"):
        print(value.to_string())
    else:
        print(value)


def gpu_smoke_test(namespace, config, steps):
    """Probar forward/backward y AdamW en ejemplos largos; no estimar rendimiento predictivo."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, set_seed

    set_seed(namespace["SEED"])
    frame = namespace["df"]
    train_ids = namespace["split_manifest"]["training_row_ids"]
    texts = namespace["make_texts"](frame.iloc[train_ids], config["text_mode"])
    batch_size = config["train_batch_size"]
    accumulation = config["gradient_accumulation_steps"]
    count = min(len(texts), batch_size * accumulation * steps)
    # Los ejemplos largos ejercitan el padding/truncamiento del caso más costoso.
    selected = texts.str.len().sort_values(ascending=False, kind="stable").head(count).index
    text_rows = namespace["make_texts"](frame.loc[selected], config["text_mode"]).tolist()
    labels = torch.tensor(namespace["y"][selected.to_numpy()], dtype=torch.float32)
    tokenizer = AutoTokenizer.from_pretrained(config.get("tokenizer_name", config["model_name"]))
    from src.encoder_models import make_classifier, variant_trainer_class
    model = make_classifier(config, namespace["LABELS"]).to("cuda")
    positive_weights = None
    criterion = None
    if config.get("loss_type", "bce") == "weighted_bce":
        support = namespace["y"][train_ids].sum(axis=0)
        positive_weights = torch.as_tensor(
            ((len(train_ids) - support) / support) ** 0.5,
            dtype=torch.float32, device="cuda",
        ).clamp(min=1.0, max=config.get("pos_weight_cap", 10.0))
    elif config.get("loss_type") in {"asl", "distribution_balanced"}:
        from src.losses import make_loss
        criterion = make_loss(config, namespace["y"][train_ids].sum(axis=0), len(train_ids)).to("cuda")
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"], weight_decay=config["weight_decay"])
    if config.get("layer_lr_decay", 1.0) != 1.0:
        from transformers import Trainer, TrainingArguments
        test_trainer = variant_trainer_class(Trainer, config)(
            model=model, args=TrainingArguments(output_dir=str(namespace["RUN_DIR"] / "smoke"),
                                               learning_rate=config["learning_rate"],
                                               weight_decay=config["weight_decay"], report_to="none"))
        optimizer = test_trainer.create_optimizer()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start = time.perf_counter()
    losses = []
    padded_lengths = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        step_losses = []
        for microstep in range(accumulation):
            position = ((step * accumulation + microstep) * batch_size) % len(text_rows)
            end = min(position + batch_size, len(text_rows))
            batch = tokenizer(text_rows[position:end], padding=True, truncation=True,
                              max_length=config["max_length"], return_tensors="pt")
            padded_lengths.append(int(batch["input_ids"].shape[1]))
            batch = {name: tensor.to("cuda") for name, tensor in batch.items()}
            targets = labels[position:end].to("cuda")
            with torch.autocast(device_type="cuda", dtype=dtype):
                logits = model(**batch).logits
                if logits.shape != targets.shape:
                    raise RuntimeError("Forma de logits incompatible con las etiquetas multietiqueta.")
                loss = (criterion(logits, targets) if criterion is not None else
                        torch.nn.functional.binary_cross_entropy_with_logits(
                            logits.float(), targets, pos_weight=positive_weights))
            if not torch.isfinite(loss).item():
                raise RuntimeError("La prueba produjo una pérdida no finita.")
            scaler.scale(loss / accumulation).backward()
            step_losses.append(float(loss.detach().cpu()))
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        losses.append(sum(step_losses) / len(step_losses))
        print(f"Prueba: paso {step + 1}/{steps}, loss={losses[-1]:.4f}", flush=True)
    torch.cuda.synchronize()
    report = {
        "status": "passed", "purpose": "GPU/memory/forward/backward/optimizer check; not accuracy evaluation",
        "gpu": torch.cuda.get_device_name(0), "precision": str(dtype),
        "optimizer_steps": steps, "losses": losses, "elapsed_seconds": time.perf_counter() - start,
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 1024**3,
        "max_padded_tokens": max(padded_lengths), "experiment": config,
        "loss_type": config.get("loss_type", "bce"),
        "training_rows": len(train_ids),
    }
    write_json(namespace["RUN_DIR"] / "smoke_report.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["smoke", "train"], default="smoke")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--train-scope", choices=["train","train_validation","all"], default="train")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--smoke-steps", type=int, default=3)
    parser.add_argument("--threshold-mode", choices=["global", "per_label"], default="global")
    parser.add_argument("--dry-run", action="store_true", help="Validar configuración sin cargar datos/modelos ni requerir GPU.")
    args = parser.parse_args()
    os.chdir(ROOT)
    default_config = "roberta_title_abstract_512.json" if args.mode == "smoke" else "roberta_abstract_128.json"
    config_path = args.config
    if config_path is None:
        from src.catalog import resolve
        _, _, config = resolve(default_config.removesuffix('.json'))
    else:
        config = json.loads(config_path.read_text(encoding="utf-8"))
    args.seed = args.seed if args.seed is not None else config.get("seed", 42)
    config['train_scope'] = args.train_scope
    if args.epochs is not None: config['epochs'] = args.epochs
    if args.train_scope != 'train':
        if args.epochs is None: raise ValueError('Indicar --epochs fijado antes del refit.')
        config['name'] += '_' + args.train_scope
    if config.get("loss_type", "bce") not in {"bce", "weighted_bce", "asl", "distribution_balanced"}:
        raise ValueError("Pérdida no admitida.")
    if config.get("selection_metric", "f1") not in {"f1", "average_precision_macro"}:
        raise ValueError("Métrica de selección no admitida.")
    required = {"name", "model_name", "text_mode", "max_length", "train_batch_size", "eval_batch_size",
                "gradient_accumulation_steps", "learning_rate", "epochs", "weight_decay",
                "warmup_ratio", "early_stopping_patience"}
    if not required.issubset(config):
        raise ValueError(f"Faltan campos de configuración: {sorted(required - set(config))}")
    if config["text_mode"] not in {"abstract", "title_abstract"} or not 1 <= config["max_length"] <= 512:
        raise ValueError("Entrada o longitud inválidas para estos experimentos.")
    if config.get("pooling", "cls") not in {"cls", "mean", "mean_last4", "cls_last4"}:
        raise ValueError("Pooling no admitido")
    if not 0 < config.get("layer_lr_decay", 1.0) <= 1:
        raise ValueError("Factor de LR por capa inválido")
    if not re_safe_name(config["name"]):
        raise ValueError("El nombre debe contener solo letras, números, guiones y guiones bajos.")
    for key in ["train_batch_size", "eval_batch_size", "gradient_accumulation_steps", "epochs", "early_stopping_patience"]:
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(f"{key} debe ser un entero positivo.")
    if args.smoke_steps < 1:
        raise ValueError("smoke-steps debe ser positivo.")
    cells = read_pipeline_cells()
    local_root = configure_storage()
    job_id = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    prefix = "smoke_" if args.mode == "smoke" else ""
    run_name = f"{prefix}{config['name']}_job{job_id}"
    run_dir = Path(os.environ["ARXIV_ARTIFACTS_DIR"]) / run_name
    report_dir = ROOT / "results/transformers" / run_name
    print("Python:", sys.executable, flush=True)
    print("Modo:", args.mode, "Configuración:", config_path, flush=True)
    print("Archivos grandes:", run_dir, flush=True)
    print("Informes:", report_dir, flush=True)
    if args.dry_run:
        print("Configuración y etiquetas de celdas válidas. Sin GPU, descargas ni entrenamiento.")
        return
    local_root.mkdir(parents=True, exist_ok=True)
    free_gib = shutil.disk_usage(local_root).free / 1024**3
    if free_gib < 10:
        raise RuntimeError(f"Se requieren al menos 10 GiB libres en {local_root}; disponibles: {free_gib:.1f}.")
    if run_dir.exists():
        raise FileExistsError(f"Ya existe el directorio del experimento: {run_dir}")

    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Se espera una GPU CUDA visible. Revisar CUDA_VISIBLE_DEVICES.")
    state = {"status": "running", "mode": args.mode, "job_id": job_id, "config": config,
             "local_run_dir": str(run_dir), "seed": args.seed,
             "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
             "started_at_utc": datetime.now(timezone.utc).isoformat()}
    write_json(report_dir / "execution.json", state)
    write_json(report_dir / "experiment.json", config)
    namespace = {"__name__": "arxiv_notebook_pipeline", "display": display_in_log}
    config = dict(config, name=run_name)
    try:
        for name in PREPARATION:
            exec(compile(cells[name], f"{NOTEBOOK}:{name}", "exec"), namespace)
            if name == "config":
                namespace.update(EXPERIMENT=config, SEED=args.seed, RUN_DIR=run_dir,
                                 SPLIT_MODE="shared", SAVE_SPLIT=False, DEDUPLICATE_TRAIN=True,
                                 RUN_TOKENIZATION=False, RUN_TRAINING=args.mode == "train",
                                 RUN_HOLDOUT=False, RUN_TEST_EXPORT=False, THRESHOLD_MODE=args.threshold_mode)
        if args.mode == "smoke":
            gpu_smoke_test(namespace, config, args.smoke_steps)
        else:
            for name in ["tokenizer", "train", "validation"]:
                exec(compile(cells[name], f"{NOTEBOOK}:{name}", "exec"), namespace)
        state["status"] = "completed"
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        state["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(run_dir / "execution.json", state)
        write_json(run_dir / "experiment.json", config)
        if "persist_small_artifacts" in namespace:
            namespace["persist_small_artifacts"](run_dir)
        write_json(report_dir / "execution.json", state)
        print("Estado:", state["status"], "Informes:", report_dir, flush=True)
        print("Modelo/checkpoints temporales:", run_dir, flush=True)


def re_safe_name(value):
    import re
    return isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_-]+", value) is not None


if __name__ == "__main__":
    main()
