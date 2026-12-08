#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Retrain the seq2seq baselines (ByT5 / mT5) on HomoBench-Clean.

This is not optional. Re-splitting the corpus moved sentences across the old
boundary, so 76.6% of the clean test split sits inside the *published* training
set — the eight released checkpoints have memorised it and cannot be scored
there. Every v2-vs-baseline table therefore needs baselines retrained on the
clean splits, and this script produces them.

It also fixes the engineering defects catalogued in FINDINGS.md §4, all of which
made the published baseline look slower and weaker than the same weights
actually are. Beating a deliberately unoptimised baseline is the most common way
an efficiency paper gets rejected, so the comparison point has to be the tuned
one:

  * dynamic padding instead of `padding="max_length"` on every example
    (mean length 70 vs a fixed 128 — ~45% of compute was spent on pad tokens);
  * bf16 autocast instead of `fp16=False` on an fp16-capable GPU;
  * early stopping and `load_best_model_at_end` instead of a fixed 100 epochs;
  * the target marker placed *before* the sentence by default, so truncation can
    never remove the indication of which word to disambiguate (§3.4);
  * the input format as a CLI flag rather than a commented-out line.

    python src/train_seq2seq.py --backbone ByT5 --format SeparatorFront
    python src/train_seq2seq.py --backbone mT5  --config holdout
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from transformers import (
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    EarlyStoppingCallback,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    T5ForConditionalGeneration,
)

import common as C

HUB = {"ByT5": "google/byt5-small", "mT5": "google/mt5-small"}


def build_dataset(rows, tokenizer, fmt, max_input, max_target):
    """Tokenise without padding — the collator pads each batch to its own maximum."""
    from datasets import Dataset

    ds = Dataset.from_list(
        [
            {
                "input_text": C.render(fmt, r["sentence"], r["homograph"]),
                "target_text": r["phoneme"],
            }
            for r in rows
        ]
    )

    def encode(batch):
        model_inputs = tokenizer(
            batch["input_text"], truncation=True, max_length=max_input
        )
        model_inputs["labels"] = tokenizer(
            batch["target_text"], truncation=True, max_length=max_target
        )["input_ids"]
        return model_inputs

    return ds.map(encode, batched=True, remove_columns=["input_text", "target_text"])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--backbone", choices=list(HUB), default="ByT5")
    ap.add_argument("--format", dest="fmt", choices=list(C.FORMAT_TEMPLATES),
                    default="SeparatorFront")
    ap.add_argument("--config", choices=["standard", "holdout"], default="standard")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--max-input", type=int, default=160)
    ap.add_argument("--max-target", type=int, default=16)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--init", default=None, help="checkpoint to resume from (default: HF hub)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    base = C.CLEAN_DATA / ("holdout" if args.config == "holdout" else "")
    train_rows = C.load_jsonl(base / "train.jsonl")
    val_rows = C.load_jsonl(base / "val.jsonl")

    out = Path(
        args.out
        or C.V2 / "models" / f"{args.backbone}-{args.fmt}-{args.config}-s{args.seed}"
    )
    out.mkdir(parents=True, exist_ok=True)

    source = args.init or HUB[args.backbone]
    tokenizer = AutoTokenizer.from_pretrained(source)
    model = T5ForConditionalGeneration.from_pretrained(source)
    n_params = sum(p.numel() for p in model.parameters())

    train_ds = build_dataset(train_rows, tokenizer, args.fmt, args.max_input, args.max_target)
    val_ds = build_dataset(val_rows, tokenizer, args.fmt, args.max_input, args.max_target)

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        dp = [p.strip() for p in tokenizer.batch_decode(preds, skip_special_tokens=True)]
        dl = [l.strip() for l in tokenizer.batch_decode(labels, skip_special_tokens=True)]
        return {"accuracy": 100 * C.accuracy(dp, dl), "cer": 100 * C.cer(dp, dl)}

    targs = Seq2SeqTrainingArguments(
        output_dir=str(out / "checkpoints"),
        seed=args.seed,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        greater_is_better=True,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        bf16=torch.cuda.is_available(),
        logging_steps=100,
        predict_with_generate=True,
        generation_max_length=args.max_target,
        report_to=[],
        dataloader_num_workers=4,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=targs,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer, model=model, padding="longest"),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=args.patience)],
    )

    print(
        f"{args.backbone}-{args.fmt} [{args.config}] seed {args.seed}\n"
        f"  parameters  {n_params / 1e6:.1f} M\n"
        f"  train / val {len(train_rows)} / {len(val_rows)}"
    )
    t0 = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - t0

    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    (out / "train_summary.json").write_text(
        json.dumps(
            {
                "backbone": args.backbone, "format": args.fmt, "config": args.config,
                "seed": args.seed, "params": n_params, "train_seconds": elapsed,
                "log_history": trainer.state.log_history,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"saved to {out} | {elapsed / 60:.1f} min")


if __name__ == "__main__":
    main()
