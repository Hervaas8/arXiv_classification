"""MLM sobre train efectivo; guarda snapshots a una y tres épocas."""
import argparse
import json
import os
from pathlib import Path

import pandas as pd
import torch
from datasets import Dataset
from transformers import (AutoModelForMaskedLM, AutoTokenizer, DataCollatorForLanguageModeling,
                          Trainer, TrainingArguments, set_seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Ejecutar con una GPU CUDA disponible")
    manifest = json.loads(Path("configs/particion/shared.json").read_text())
    selected = set(manifest["training_row_ids"])
    assert selected.isdisjoint(manifest["partitions"]["validation"] + manifest["partitions"]["holdout"])
    frame = pd.read_csv("data/raw/dataset_train.csv", usecols=["titles", "summaries"],
                        skiprows=lambda row: row > 0 and row - 1 not in selected).fillna("")
    assert len(frame) == len(selected)
    name = "allenai/scibert_scivocab_uncased"
    set_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(name, local_files_only=False)
    texts = (frame.titles.str.replace(r"\s+", " ", regex=True).str.strip() + "\n\n" +
             frame.summaries.str.replace(r"\s+", " ", regex=True).str.strip()).tolist()
    dataset = Dataset.from_dict({"text": texts}).map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=512),
        batched=True, remove_columns=["text"])
    model = AutoModelForMaskedLM.from_pretrained(name, local_files_only=False)
    args.output.mkdir(parents=True, exist_ok=False)
    training_args = TrainingArguments(
        output_dir=str(args.output / "checkpoints"), num_train_epochs=3,
        max_steps=2 if args.smoke else -1,
        per_device_train_batch_size=8, gradient_accumulation_steps=4,
        learning_rate=5e-5, warmup_ratio=.1, weight_decay=.01,
        save_strategy="no" if args.smoke else "epoch", save_only_model=True, save_total_limit=3,
        logging_steps=100, report_to="none", bf16=torch.cuda.is_bf16_supported(),
        fp16=not torch.cuda.is_bf16_supported(), dataloader_num_workers=0, seed=42, data_seed=42)
    trainer = Trainer(model=model, args=training_args, train_dataset=dataset,
                      processing_class=tokenizer,
                      data_collator=DataCollatorForLanguageModeling(tokenizer, mlm_probability=.15))
    result = trainer.train()
    if args.smoke:
        if not torch.isfinite(torch.tensor(result.training_loss)):
            raise ValueError("Pérdida MLM no finita")
        (args.output / "smoke.json").write_text(json.dumps(result.metrics, indent=2) + "\n")
        print("MLM smoke: passed", flush=True)
        return
    epochs = {}
    for checkpoint in (args.output / "checkpoints").glob("checkpoint-*"):
        state = json.loads((checkpoint / "trainer_state.json").read_text())
        epoch = round(state["epoch"])
        tokenizer.save_pretrained(checkpoint)
        epochs[str(epoch)] = str(checkpoint.resolve())
    if not {"1", "3"}.issubset(epochs):
        raise ValueError("Faltan snapshots de MLM")
    protocol = {"training_row_ids": manifest["training_row_ids"], "training_rows": len(frame),
                "dataset_fingerprint": manifest["dataset_fingerprint"], "epoch_models": epochs,
                "seed": 42, "epochs": 3, "learning_rate": 5e-5, "mlm_probability": .15,
                "schedule_note": "Snapshots at epochs 1 and 3 share the fixed three-epoch LR horizon",
                "validation_text_used": False, "holdout_used": False, "test_used": False}
    (args.output / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    print(json.dumps({"status": "completed", "epoch_models": epochs}, indent=2))


if __name__ == "__main__":
    main()
