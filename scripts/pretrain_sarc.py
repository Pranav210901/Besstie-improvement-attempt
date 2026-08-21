#!/usr/bin/env python
# Intermediate-task pretraining on SARC Reddit sarcasm, before fine-tuning on BESSTIE.
from __future__ import annotations

import argparse, sys
from pathlib import Path

import re

import numpy as np
from datasets import load_dataset
from sklearn.metrics import f1_score
from transformers import (
    AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
    Trainer, TrainingArguments, set_seed,
)
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

def compute_metrics(pred):
    predictions = np.argmax(pred.predictions, axis=1)
    return {"macro_f1": f1_score(pred.label_ids, predictions, average="macro", zero_division=0)}

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default="microsoft/deberta-v3-base")
    parser.add_argument("--out", default="artifacts/sarc_pretrained")
    parser.add_argument("--max-train", type=int, default=200_000)
    parser.add_argument("--max-eval", type=int, default=5_000)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--with-parent", action="store_true",
                        help="prepend parent_comment; BESSTIE has no conversational context, "
                             "so leaving this off keeps the intermediate task better matched")
    args = parser.parse_args()

    set_seed(args.seed)
    raw = load_dataset("marcbishara/sarcasm-on-reddit")

    # DECONTAMINATION. SARC is 2009-2016 Reddit and BESSTIE scraped Reddit too, so they
    # overlap: 7 of 608 BESSTIE reddit validation comments (1.2%) and 39 train comments
    # appear verbatim in SARC. Pretraining on those would leak labels for examples the
    # benchmark is then scored on. Remove any SARC row matching BESSTIE text.
    from besstie.official import load_official, reddit_only

    def normalise(text):
        return re.sub(r"\s+", " ", str(text).lower().strip())

    besstie = load_official()
    forbidden = {normalise(t) for t in reddit_only(besstie["validation"])["text"]}
    forbidden |= {normalise(t) for t in reddit_only(besstie["train"])["text"]}
    print(f"decontaminating against {len(forbidden)} BESSTIE reddit comments")
    # SARC contains occasional null comments (roughly 1 in 60k). The tokenizer rejects
    # them with an opaque "TextEncodeInput must be Union[...]" error partway through the
    # map, so drop them up front.
    def usable(row):
        if not isinstance(row["comment"], str) or row["comment"].strip() == "":
            return False
        return normalise(row["comment"]) not in forbidden

    before = len(raw["sft_train"]) + len(raw["sft_validation"])
    clean = raw.filter(usable)
    dropped = before - (len(clean["sft_train"]) + len(clean["sft_validation"]))
    if dropped:
        print(f"dropped {dropped} rows (null/empty comment, or overlapping BESSTIE)")

    train = clean["sft_train"].shuffle(seed=args.seed).select(
        range(min(args.max_train, len(clean["sft_train"]))))
    evaluation = clean["sft_validation"].shuffle(seed=args.seed).select(
        range(min(args.max_eval, len(clean["sft_validation"]))))
    print(f"SARC: {len(train)} train / {len(evaluation)} eval")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, use_fast=True)

    def prepare(batch):
        if args.with_parent:
            texts = [f"{p if isinstance(p, str) else ''} </s> {c}"
                     for p, c in zip(batch["parent_comment"], batch["comment"])]
        else:
            texts = [str(c) for c in batch["comment"]]
        encoded = tokenizer(texts, truncation=True, max_length=args.max_length)
        encoded["labels"] = [int(v) for v in batch["label"]]
        return encoded

    keep = ["comment", "parent_comment", "label"]
    train = train.map(prepare, batched=True, remove_columns=[c for c in train.column_names])
    evaluation = evaluation.map(prepare, batched=True, remove_columns=[c for c in evaluation.column_names])

    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=2)
    arguments = TrainingArguments(
        output_dir=str(ROOT / "artifacts" / "sarc_runs"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size * 2,
        learning_rate=args.learning_rate,
        warmup_ratio=0.06,
        weight_decay=0.01,
        eval_strategy="steps",
        eval_steps=1000,
        save_strategy="steps",
        save_steps=1000,
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=200,
        report_to="none",
        seed=args.seed,
        bf16=torch.cuda.is_available() and torch.cuda.is_bf16_supported(),
    )
    # Tokenisation above is unpadded, so batches contain variable-length sequences. The
    # default collator calls torch.tensor() on them directly and fails with
    # "expected sequence of length N at dim 1"; pad per batch instead.
    trainer = Trainer(model=model, args=arguments, train_dataset=train,
                      eval_dataset=evaluation, compute_metrics=compute_metrics,
                      data_collator=DataCollatorWithPadding(tokenizer))
    trainer.train()
    metrics = trainer.evaluate()
    print(f"\nSARC eval macro-F1: {metrics['eval_macro_f1']:.4f}")

    destination = ROOT / args.out
    destination.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(destination))
    tokenizer.save_pretrained(str(destination))
    print(f"saved -> {destination}")
    print("\nNext: fine-tune on BESSTIE from this checkpoint:")
    print(f"  python scripts/run_experiment.py deberta --task Sarcasm --dataset official "
          f"--subset reddit --base-model {args.out}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
