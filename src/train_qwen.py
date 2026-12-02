"""Entrenamiento Qwen+LoRA; train/validación compartidos.

Selecciona checkpoint por F1 macro @0.5, igual que SciBERT. Cada época guarda
solo adaptador+cabeza (sin pesos base ni estado de optimizador). Al terminar,
calibra exclusivamente las predicciones del mejor checkpoint en validación.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import getpass
import json
import math
import os
from pathlib import Path
import shutil
import time
import tempfile

import numpy as np

from src.common import ROOT, load_data, set_training_scope, write_json
from src.metrics import metrics
from src.model_resources import RESOURCE_FILES, load_resource


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_config(path):
    config = json.loads(Path(path).read_text())
    assert config['epochs'] >= 1 and config['rank'] >= 1
    assert config['micro_batch_size'] * config['gradient_accumulation_steps'] == 32
    assert config['pooling'] in ['last_valid_attention_mask','masked_mean_last_hidden','label_wise_attention']
    assert config['padding_side'] == 'right' and config['scheduler'] == 'linear'
    assert config['loss_type'] == 'weighted_bce'
    return config


def training_schedule(config, micro_batches):
    steps_per_epoch = math.ceil(micro_batches / config["gradient_accumulation_steps"])
    scheduler_epochs = config.get("scheduler_epochs", config["epochs"])
    scheduler_steps = steps_per_epoch * scheduler_epochs
    return {"steps_per_epoch": steps_per_epoch,
            "total_steps": steps_per_epoch * config["epochs"],
            "scheduler_total_steps": scheduler_steps,
            "warmup_steps": math.ceil(scheduler_steps * config["warmup_ratio"]),
            "epochs": config["epochs"], "scheduler_epochs": scheduler_epochs,
            "early_stopping": False}


def accumulation_windows(loader, count):
    window = []
    for batch in loader:
        window.append(batch)
        if len(window) == count:
            yield window
            window = []
    if window:
        yield window


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--train-scope", choices=["train", "train_validation", "all"], default="train")
    parser.add_argument("--epochs", type=int, help="Para refits: número fijado previamente con validación")
    parser.add_argument("--scheduler-epochs", type=int, help="Horizonte de LR; conservar el del experimento de selección")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.epochs is not None: config['epochs'] = args.epochs
    if args.scheduler_epochs is not None: config['scheduler_epochs'] = args.scheduler_epochs
    selecting = args.train_scope == 'train'
    if not selecting and args.epochs is None:
        raise ValueError('Un refit exige --epochs fijado antes de utilizar validación/holdout para entrenamiento.')
    if not selecting: config['name'] += '_' + args.train_scope
    local = Path(os.environ.get("ARXIV_LOCAL_ROOT", str(Path(tempfile.gettempdir()) / f"arxiv-{getpass.getuser()}")))
    resource = load_resource(config, local, dry_run=args.dry_run)
    data = set_training_scope(load_data(), args.train_scope)
    support = data["train"]["labels"].sum(0)
    assert np.all((support > 0) & (support < len(data["train"]["labels"])))
    pos_weights = np.sqrt((len(data["train"]["labels"]) - support) / support).clip(1, config["pos_weight_cap"])
    if args.dry_run:
        print(json.dumps({"config": config, "training_rows": len(data["train"]["row_ids"]),
                          "validation_rows": len(data["validation"]["row_ids"]),
                          "training_groups": len(set(data["train"]["groups"])),
                          "resource": resource, "training_scope": args.train_scope, "holdout_used_for_training": args.train_scope == "all", "holdout_evaluated": False, "test_used": False}, indent=2))
        return
    import torch
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Dataset
    import peft
    import transformers
    from transformers import AutoConfig, AutoTokenizer, get_linear_schedule_with_warmup, set_seed
    from src.qwen_classifier import ArxivQwenForSequenceClassification, prepare_lora, optimizer_groups
    from src.thresholds import calibrate_run

    classifier_class = ArxivQwenForSequenceClassification
    if config["pooling"] == "masked_mean_last_hidden":
        from src.qwen_mean_pooling import ArxivQwenMeanForSequenceClassification
        classifier_class = ArxivQwenMeanForSequenceClassification
    if config["pooling"] == "label_wise_attention":
        from src.qwen_label_attention import ArxivQwenLabelAttentionForSequenceClassification
        classifier_class = ArxivQwenLabelAttentionForSequenceClassification

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    assert torch.cuda.is_bf16_supported()
    assert shutil.disk_usage(local).free > config.get("min_free_local_gib", 10) * 1024**3
    torch.set_num_threads(int(os.environ.get("ARXIV_NUM_THREADS", "4")))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    set_seed(config["seed"])
    job = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    task = "0"
    name = f"{config['name']}_job{job}_task{task}"
    report = ROOT / "results/transformers" / name
    artifacts = local / "runs" / name
    report_link = None
    if config.get("reports_on_local_disk", False):
        report_link = report
        report = local / "reports" / config["study_id"] / name
    report.mkdir(parents=True, exist_ok=False)
    artifacts.mkdir(parents=True, exist_ok=False)
    if report_link is not None:
        report_link.symlink_to(report, target_is_directory=True)
    (report / "local_artifacts.txt").write_text(str(artifacts) + "\n")
    started = time.perf_counter()
    state = {"status": "running", "mode": "train", "job_id": job, "array_task_id": task,
             "seed": config["seed"], "config": config, "resource": resource,
             "started_at_utc": datetime.now(timezone.utc).isoformat(),
             "local_run_dir": str(artifacts), "gpu": torch.cuda.get_device_name(),
             "torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__,
             "validation_used": selecting, "holdout_used": args.train_scope == "all", "test_used": False,
             "training_scope": args.train_scope,
             "source_sha256": sha(__file__), "classifier_sha256": sha(ROOT / "src/qwen_classifier.py"),
             "config_sha256": sha(args.config)}
    if config.get("study_id") == "lora_next_v1":
        state.update(classifier_class=classifier_class.__name__,
                     mean_classifier_sha256=sha(ROOT / "src/qwen_mean_pooling.py"),
                     report_storage="local disk, linked from results/transformers")
    if config.get("study_id") == "lora_priority_v1":
        state.update(classifier_class=classifier_class.__name__,
                     priority_classifier_sha256=sha(ROOT / "src/qwen_label_attention.py"),
                     protocol_sha256=sha(ROOT / "src/qwen_inputs.py"),
                     report_storage="local disk, linked from results/transformers")
    write_json(report / "execution.json", state)
    history = []
    try:
        tokenizer = AutoTokenizer.from_pretrained(resource["path"], local_files_only=True)
        tokenizer.padding_side = config["padding_side"]
        if tokenizer.pad_token_id is None:
            assert tokenizer.eos_token_id is not None
            tokenizer.pad_token = tokenizer.eos_token

        class Papers(Dataset):
            def __init__(self, partition):
                frame = partition["frame"]
                texts = (frame.titles + "\n\n" + frame.summaries).tolist()
                if config.get("study_id") == "lora_priority_v1":
                    from src.qwen_inputs import encode_texts
                    self.encoding = encode_texts(tokenizer, texts, config)
                else:
                    self.encoding = tokenizer(texts, truncation=True, max_length=config["max_length"],
                                              padding=False, return_attention_mask=True)
                self.labels = partition["labels"].astype(np.float32)

            def __len__(self):
                return len(self.labels)

            def __getitem__(self, index):
                return {"input_ids": self.encoding["input_ids"][index],
                        "attention_mask": self.encoding["attention_mask"][index],
                        "labels": self.labels[index]}

        def collate(rows):
            inputs = [{key: row[key] for key in ("input_ids", "attention_mask")} for row in rows]
            encoded = tokenizer.pad(inputs, padding=True, pad_to_multiple_of=8, return_tensors="pt")
            encoded["labels"] = torch.from_numpy(np.stack([row["labels"] for row in rows]))
            return encoded

        train_dataset, val_dataset = Papers(data["train"]), Papers(data["validation"])
        if config.get("study_id") == "lora_priority_v1":
            state["token_lengths"] = {key: {"median": float(np.median(list(map(len, dataset.encoding["input_ids"])))),
                        "p95": float(np.percentile(list(map(len, dataset.encoding["input_ids"])), 95)),
                        "max": max(map(len, dataset.encoding["input_ids"]))}
                        for key, dataset in (("train", train_dataset), ("validation", val_dataset))}
        train_generator = torch.Generator().manual_seed(config["seed"])
        val_generator = torch.Generator().manual_seed(config["seed"] + 1)
        train_loader = DataLoader(train_dataset, batch_size=config["micro_batch_size"], shuffle=True,
                                  generator=train_generator, collate_fn=collate, pin_memory=True, num_workers=0)
        val_loader = DataLoader(val_dataset, batch_size=config["eval_batch_size"], shuffle=False,
                                generator=val_generator, collate_fn=collate, pin_memory=True, num_workers=0)
        state["schedule"] = training_schedule(config, len(train_loader))
        total_steps = state["schedule"]["total_steps"]
        warmup_steps = state["schedule"]["warmup_steps"]
        model_config = AutoConfig.from_pretrained(resource["path"], local_files_only=True)
        model_config.num_labels = len(data["label_order"])
        model_config.id2label = dict(enumerate(data["label_order"]))
        model_config.label2id = {label: i for i, label in enumerate(data["label_order"])}
        model_config.problem_type = "multi_label_classification"
        model_config.pad_token_id = tokenizer.pad_token_id
        model_config.use_cache = False
        if config.get("study_id") in ("lora_next_v1", "lora_priority_v1"):
            model_config.arxiv_pooling = config["pooling"]
        if config.get("study_id") == "lora_priority_v1":
            model_config.arxiv_input_format = config["input_format"]
        base = classifier_class.from_pretrained(
            resource["path"], config=model_config, dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True, low_cpu_mem_usage=True).to("cuda")
        model = prepare_lora(base, config)
        state["parameters"] = {"total": sum(p.numel() for p in model.parameters()),
                               "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad)}
        optimizer = torch.optim.AdamW(optimizer_groups(model, config))
        scheduler = get_linear_schedule_with_warmup(
            optimizer, warmup_steps, state["schedule"]["scheduler_total_steps"])
        weights = torch.tensor(pos_weights, device="cuda", dtype=torch.float32)
        write_json(report / "execution.json", state)
        print("Schedule", state["schedule"], "Parameters", state["parameters"], flush=True)

        def forward(batch):
            inputs = {key: value.to("cuda", non_blocking=True) for key, value in batch.items() if key != "labels"}
            targets = batch["labels"].to("cuda", non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(**inputs).logits
            assert logits.dtype == torch.float32 and logits.shape == targets.shape
            loss = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=weights)
            if not torch.isfinite(loss):
                raise RuntimeError("Pérdida no finita")
            return logits, loss

        def validation():
            model.eval()
            outputs, loss_sum = [], 0.0
            with torch.no_grad():
                for batch in val_loader:
                    logits, loss = forward(batch)
                    outputs.append(logits.cpu())
                    loss_sum += float(loss) * len(logits)
            logits = torch.cat(outputs)
            assert torch.isfinite(logits).all()
            probabilities = logits.sigmoid().numpy()
            measured = metrics(data["validation"]["labels"], probabilities >= .5)
            return logits.numpy(), probabilities, {"loss": loss_sum / len(val_dataset), **measured}

        torch.cuda.reset_peak_memory_stats()
        global_step, best_epoch, best_score = 0, None, -math.inf
        training_start = time.perf_counter()
        for epoch in range(1, config["epochs"] + 1):
            model.train()
            epoch_start = time.perf_counter()
            epoch_loss, seen = 0.0, 0
            for window in accumulation_windows(train_loader, config["gradient_accumulation_steps"]):
                optimizer.zero_grad(set_to_none=True)
                window_rows = sum(len(batch["labels"]) for batch in window)
                for batch in window:
                    logits, loss = forward(batch)
                    count = len(batch["labels"])
                    # Incluye correctamente el último batch incompleto.
                    (loss * (count / window_rows)).backward()
                    epoch_loss += float(loss.detach()) * count
                    seen += count
                torch.nn.utils.clip_grad_norm_(model.parameters(), config["max_grad_norm"], error_if_nonfinite=True)
                optimizer.step()
                scheduler.step()
                global_step += 1
                if global_step == 1 or global_step % config["logging_steps"] == 0:
                    elapsed = time.perf_counter() - training_start
                    progress = {"epoch": epoch, "step": global_step, "total_steps": total_steps,
                                "mean_train_loss_epoch": epoch_loss / seen,
                                "elapsed_seconds": elapsed,
                                "estimated_remaining_train_seconds": elapsed / global_step * (total_steps - global_step),
                                "learning_rates": {g["group_name"]: g["lr"] for g in optimizer.param_groups}}
                    write_json(report / "progress.json", progress)
                    print(json.dumps(progress), flush=True)
            assert seen == len(train_dataset)
            logits, probabilities, measured = validation() if selecting else (None, None, None)
            checkpoint = artifacts / f"checkpoint-epoch-{epoch}"
            model.save_pretrained(checkpoint, safe_serialization=True)
            tokenizer.save_pretrained(checkpoint)
            if config.get("study_id") in ("lora_next_v1", "lora_priority_v1"):
                write_json(checkpoint / "arxiv_experiment.json", config)
            epoch_report = report / f"epoch-{epoch}"
            epoch_report.mkdir()
            if selecting:
                np.savez_compressed(epoch_report / "validation_predictions.npz", logits=logits,
                                    probabilities=probabilities, labels=data["validation"]["labels"],
                                    row_ids=data["validation"]["row_ids"])
            result = {"epoch": epoch, "global_step": global_step,
                      "train_loss": epoch_loss / seen, "validation_at_0_5": measured,
                      "elapsed_seconds": time.perf_counter() - epoch_start,
                      "checkpoint": str(checkpoint)}
            history.append(result)
            write_json(report / "epoch_history.json", history)
            print("EPOCH", json.dumps(result), flush=True)
            if not selecting:
                best_epoch, best_score = epoch, None
            elif measured["f1"] > best_score:
                best_epoch, best_score = epoch, measured["f1"]
            state.update(completed_epochs=epoch, global_step=global_step,
                         best_epoch=best_epoch, best_metric=best_score)
            write_json(report / "execution.json", state)
        assert global_step == total_steps and len(history) == config["epochs"]
        best_checkpoint = artifacts / f"checkpoint-epoch-{best_epoch}"
        (artifacts / "model").symlink_to(best_checkpoint.name, target_is_directory=True)
        if selecting:
            shutil.copy2(report / f"epoch-{best_epoch}/validation_predictions.npz", report / "validation_predictions.npz")
        metadata = {"experiment": config, "model_resource": resource, "seed": config["seed"],
                    "trained_row_ids": data["manifest"]["training_row_ids"],
                    "dataset_fingerprint": data["manifest"]["dataset_fingerprint"],
                    "label_order": data["label_order"], "best_epoch": best_epoch,
                    "training_scope": args.train_scope, "checkpoint_selection_metric": "validation_macro_f1_at_0_5" if selecting else "fixed_epoch_refit", "best_metric": best_score,
                    "best_checkpoint": str(best_checkpoint), "effective_training_rows": len(train_dataset),
                    "pos_weight": pos_weights.tolist(), "training_support": support.tolist(),
                    "schedule": state["schedule"], "fresh_adapter_from_pinned_base": True,
                    "smoke_adapter_reused": False, "holdout_used": args.train_scope == "all", "test_used": False,
                    "checkpoint_contents": "LoRA adapter and FP32 classification head; use ArxivQwenForSequenceClassification with pinned base. No optimizer state."}
        if config.get("study_id") == "lora_next_v1":
            metadata.update(classifier_class=classifier_class.__name__, pooling=config["pooling"],
                            classifier_sha256=state["classifier_sha256"],
                            mean_classifier_sha256=state["mean_classifier_sha256"],
                            checkpoint_contents=f"LoRA adapter and FP32 classification head; use {classifier_class.__name__} with pinned base. No optimizer state.")
        if config.get("study_id") == "lora_priority_v1":
            metadata.update(classifier_class=classifier_class.__name__, pooling=config["pooling"],
                            input_format=config["input_format"], token_lengths=state["token_lengths"],
                            classifier_sha256=state["classifier_sha256"],
                            priority_classifier_sha256=state["priority_classifier_sha256"],
                            protocol_sha256=state["protocol_sha256"],
                            checkpoint_contents=f"LoRA and FP32 head; instantiate {classifier_class.__name__}, encode with qwen_inputs.encode_texts. No optimizer state.")
        write_json(report / "run_metadata.json", metadata)
        state.update(status="completed", peak_allocated_gib=torch.cuda.max_memory_allocated() / 1024**3,
                     peak_reserved_gib=torch.cuda.max_memory_reserved() / 1024**3)
        write_json(report / "execution.json", state)
        if selecting:
            calibrated = calibrate_run(report)
            print("FINAL", json.dumps({"best_epoch": best_epoch, "f1_at_0_5": best_score,
                                        "fixed_threshold_validation": calibrated["validation"],
                                        "crossfit": calibrated["crossfit"]}), flush=True)
    except BaseException as error:
        state.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        state["elapsed_seconds"] = time.perf_counter() - started
        state["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        write_json(report / "execution.json", state)
        print(json.dumps(state, indent=2), flush=True)


if __name__ == "__main__":
    main()
