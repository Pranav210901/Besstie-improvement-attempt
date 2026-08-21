#!/usr/bin/env python
# Source-only sarcasm baseline: how much of the signal is domain artifact?
from __future__ import annotations

import json, sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from besstie.data import load_splits, VARIETIES, filter_variety  # noqa: E402
from besstie.metrics import evaluate  # noqa: E402

TASK = "Sarcasm"

def main() -> int:
    splits = load_splits()
    train, test = splits["train"], splits["test"]

    # rule learnt from train only: predict sarcastic iff the source's rate exceeds 0.5...
    # which never happens, so instead predict per-source majority, then also report the
    # more informative "always predict sarcastic for the high-rate source" rule.
    sources = sorted(set(train["source"]))
    rates = {}
    y_train = np.asarray(train[TASK], dtype=int)
    src_train = np.asarray(train["source"])
    for s in sources:
        rates[s] = float(y_train[src_train == s].mean())
    print("sarcasm rate by source (train only):")
    for s, r in rates.items():
        print(f"  {s:8s} {r:.3f}")
    high = max(rates, key=rates.get)

    output = {"experiment": "source_only", "task": TASK, "train_rates": rates,
              "rule": f"predict sarcastic iff source == {high!r}", "cells": {}}
    for test_variety in VARIETIES:
        subset = filter_variety(test, test_variety)
        y = np.asarray(subset[TASK], dtype=int)
        predictions = (np.asarray(subset["source"]) == high).astype(int)
        result = evaluate(y, predictions, seed=0, test_variety=test_variety)
        output["cells"].setdefault("source_only", {})[test_variety] = [result.to_dict()]
        print(f"  {test_variety}: {result}")

    destination = ROOT / "results" / "source_only_sarcasm.json"
    destination.write_text(json.dumps(output, indent=2) + "\n")
    print(f"\nwrote {destination}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
