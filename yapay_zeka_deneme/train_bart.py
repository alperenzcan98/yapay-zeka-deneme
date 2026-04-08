"""BART ile seq2seq: kirli e-posta -> temiz özet metin."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from datasets import Dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
)

from .config import BART_MODEL, MODEL_DIR, TRAIN_JSONL, VAL_JSONL


def load_jsonl(path: Path) -> List[dict]:
    rows: List[dict] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def main_train(
    epochs: float = 1.0,
    batch_size: int = 4,
    lr: float = 3e-5,
    max_input_len: int = 512,
    max_target_len: int = 256,
    model_name: str = BART_MODEL,
) -> None:
    class Args:
        pass

    args = Args()
    args.epochs = epochs
    args.batch_size = batch_size
    args.lr = lr
    args.max_input_len = max_input_len
    args.max_target_len = max_target_len
    args.model = model_name

    if not TRAIN_JSONL.is_file():
        raise SystemExit(
            f"Önce veri üretin: python -m yapay_zeka_deneme generate\n(Eksik: {TRAIN_JSONL})"
        )

    train_rows = load_jsonl(TRAIN_JSONL)
    val_rows = load_jsonl(VAL_JSONL) if VAL_JSONL.is_file() else train_rows[:50]

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSeq2SeqLM.from_pretrained(args.model)

    def to_ds(rows: List[dict]) -> Dataset:
        return Dataset.from_dict(
            {
                "input_text": [r["messy"] for r in rows],
                "target_text": [r["clean"] for r in rows],
            }
        )

    train_ds = to_ds(train_rows)
    val_ds = to_ds(val_rows)

    def preprocess(batch: Dict[str, List]) -> Dict[str, List]:
        model_inputs = tokenizer(
            batch["input_text"],
            max_length=args.max_input_len,
            truncation=True,
        )
        with tokenizer.as_target_tokenizer():
            labels = tokenizer(
                batch["target_text"],
                max_length=args.max_target_len,
                truncation=True,
            )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    train_ds = train_ds.map(preprocess, batched=True, remove_columns=train_ds.column_names)
    val_ds = val_ds.map(preprocess, batched=True, remove_columns=val_ds.column_names)

    data_collator = DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model)

    out_dir = MODEL_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(out_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=0.01,
        save_total_limit=2,
        predict_with_generate=True,
        eval_strategy="epoch" if len(val_ds) > 0 else "no",
        save_strategy="epoch",
        load_best_model_at_end=True if len(val_ds) > 0 else False,
        logging_steps=50,
        fp16=False,
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds if len(val_ds) > 0 else None,
        tokenizer=tokenizer,
        data_collator=data_collator,
    )

    trainer.train()
    trainer.save_model(str(out_dir))
    tokenizer.save_pretrained(str(out_dir))
    print(f"Model kaydedildi: {out_dir}")


def _cli() -> None:
    p = argparse.ArgumentParser(description="BART fine-tune (messy -> clean)")
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--max-input-len", type=int, default=512)
    p.add_argument("--max-target-len", type=int, default=256)
    p.add_argument("--model", type=str, default=BART_MODEL)
    a = p.parse_args()
    main_train(
        epochs=a.epochs,
        batch_size=a.batch_size,
        lr=a.lr,
        max_input_len=a.max_input_len,
        max_target_len=a.max_target_len,
        model_name=a.model,
    )


if __name__ == "__main__":
    _cli()
