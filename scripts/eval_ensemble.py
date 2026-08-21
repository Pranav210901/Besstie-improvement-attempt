#!/usr/bin/env python
# Seed-ensemble evaluation on the official BESSTIE protocol — no retraining.
from __future__ import annotations

import argparse, json, statistics as st, sys
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from besstie.data import filter_variety  # noqa: E402
from besstie.ensemble import ensemble_probabilities, probabilities_for  # noqa: E402
from besstie.metrics import evaluate  # noqa: E402
from besstie.official import load_official, reddit_only  # noqa: E402
from besstie.thresholds import apply_threshold, tune_threshold  # noqa: E402

VARIETIES = ["en-AU", "en-UK", "en-IN"]
TUNE_FRACTION = 0.15

def latest_checkpoint(seed_dir: Path) -> Path:
    checkpoints = sorted(seed_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint under {seed_dir}")
    return checkpoints[-1]

def tuning_slice(dataset, task: str):
    # Same stratified 15% slice the benchmark runner holds out of train.
    labels = np.asarray(dataset[task], dtype=int)
    generator = np.random.default_rng(0)
    indices: list[int] = []
    for value in (0, 1):
        of_class = np.where(labels == value)[0]
        generator.shuffle(of_class)
        indices.extend(int(i) for i in of_class[: max(1, int(round(len(of_class) * TUNE_FRACTION)))])
    return dataset.select(sorted(indices))

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="Sarcasm")
    parser.add_argument("--artifacts", default="artifacts/encoder")
    parser.add_argument("--out", default="official/results/deberta_sarcasm_reddit_ensemble.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = load_official()
    evaluation = reddit_only(splits["validation"])
    tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base", use_fast=True)

    output = {"experiment": "deberta_sarcasm_reddit_ensemble", "task": args.task,
              "subset": "reddit", "dataset": "unswnlporg/BESSTIE",
              "evaluated_on": "official validation split (their test split is withheld)",
              "method": "mean of per-seed softmax probabilities", "cells": {}}

    for train_variety in VARIETIES:
        seed_dirs = sorted((ROOT / args.artifacts / args.task.lower() / train_variety).glob("seed-*"))
        if not seed_dirs:
            print(f"  no checkpoints for {train_variety}, skipping", file=sys.stderr)
            continue
        tune = tuning_slice(filter_variety(splits["train"], train_variety), args.task)
        print(f"\n=== {train_variety}: {len(seed_dirs)} seeds ===")

        tune_sets, eval_sets = [], {v: [] for v in VARIETIES}
        for seed_dir in seed_dirs:
            model = AutoModelForSequenceClassification.from_pretrained(
                latest_checkpoint(seed_dir)).to(device).eval()
            tune_sets.append(probabilities_for(model, tokenizer, list(tune["text"])))
            for v in VARIETIES:
                subset = filter_variety(evaluation, v)
                eval_sets[v].append(probabilities_for(model, tokenizer, list(subset["text"])))
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

        threshold, tuning_score = tune_threshold(tune[args.task], ensemble_probabilities(tune_sets))
        print(f"  ensemble threshold {threshold:.3f} (tuning macro-F1 {tuning_score:.3f})")
        for v in VARIETIES:
            subset = filter_variety(evaluation, v)
            predictions = apply_threshold(ensemble_probabilities(eval_sets[v]), threshold)
            result = evaluate(subset[args.task], predictions, seed=0,
                              train_variety=train_variety, test_variety=v,
                              threshold=threshold, method="ensemble")
            output["cells"].setdefault(train_variety, {})[v] = [result.to_dict()]
            print(f"    {v}: {result}")

    destination = ROOT / args.out
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2) + "\n")

    print("\n=== ensemble vs single-seed mean (in-dialect) ===")
    single = json.load(open(ROOT / "official/results/deberta_sarcasm_reddit.json"))
    deltas = []
    for v in VARIETIES:
        if v not in output["cells"]:
            continue
        e = output["cells"][v][v][0]["macro_f1"]
        s = st.mean(c["macro_f1"] for c in single["cells"][v][v])
        deltas.append(e - s)
        print(f"  {v}: single {s:.3f} -> ensemble {e:.3f}  ({e-s:+.3f})")
    if deltas:
        print(f"  mean delta: {st.mean(deltas):+.3f}")
    print(f"\nwrote {destination}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
