#!/usr/bin/env python
# Evaluate saved LoRA adapters on every test variety - no retraining.
from __future__ import annotations

import argparse, json, os, sys, re
from pathlib import Path

import numpy as np
import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from besstie.metrics import evaluate  # noqa: E402

VARIETIES = ["en-UK", "en-AU", "en-IN"]

def predict(model, tok, texts, device, max_length=128, batch_size=32):
    preds = []
    model.eval()
    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        enc = tok(batch, truncation=True, padding="max_length",
                  max_length=max_length, return_tensors="pt").to(device)
        with torch.no_grad():
            logits = model(**enc).logits
        preds.append(logits.argmax(-1).cpu().numpy())
    return np.concatenate(preds)

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="baseline | tuned")
    ap.add_argument("--base-model", default="microsoft/phi-2")
    ap.add_argument("--saved-models", default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    root = Path(args.saved_models or os.environ.get("BESSTIE_SAVED_MODELS")
                or ROOT / "artifacts" / "lora") / args.config
    adapters = sorted(p for p in root.glob("adapter_*") if (p / "adapter_config.json").is_file())
    if not adapters:
        print(f"No adapters under {root}", file=sys.stderr)
        return 1
    print(f"found {len(adapters)} adapters under {root}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)

    ds = load_dataset("surrey-nlp/BESSTIE-CW-26")["test"].to_pandas()
    ds["Sarcasm"] = ds["Sarcasm"].astype(int)

    tok = AutoTokenizer.from_pretrained(args.base_model)
    tok.pad_token = tok.eos_token
    tok.pad_token_id = tok.eos_token_id

    cfg = AutoConfig.from_pretrained(args.base_model)
    cfg.num_labels = 2
    cfg.problem_type = "single_label_classification"
    cfg.pad_token_id = tok.eos_token_id

    out: dict = {"config": args.config, "base_model": args.base_model, "cells": {}}
    for ad in adapters:
        m = re.match(r"adapter_(?P<var>en-\w+)_seed_(?P<seed>\d+)", ad.name)
        train_var, seed = m.group("var"), int(m.group("seed"))
        print(f"\n=== {ad.name} ===")
        base = AutoModelForSequenceClassification.from_pretrained(
            args.base_model, config=cfg,
            torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32)
        model = PeftModel.from_pretrained(base, str(ad)).to(device)
        for test_var in VARIETIES:
            sub = ds[ds["variety"] == test_var]
            y = sub["Sarcasm"].to_numpy()
            p = predict(model, tok, sub["text"].tolist(), device)
            res = evaluate(y, p, seed=0, train_variety=train_var, test_variety=test_var, seed_used=seed)
            out["cells"].setdefault(train_var, {}).setdefault(test_var, []).append(res.to_dict())
            print(f"  -> {test_var}: {res}")
        del model, base
        torch.cuda.empty_cache() if device.type == "cuda" else None

    # average macro-F1 over seeds
    out["macro_f1"] = {
        tr: {te: float(np.mean([c["macro_f1"] for c in cells]))
             for te, cells in row.items()}
        for tr, row in out["cells"].items()
    }
    out["sarcasm_f1"] = {
        tr: {te: float(np.mean([c["per_class"]["1"]["f1"] for c in cells]))
             for te, cells in row.items()}
        for tr, row in out["cells"].items()
    }
    dest = Path(args.out or f"results/phi2_{args.config}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dest, "w"), indent=2)
    print(f"\nwrote {dest}")
    print(json.dumps(out["macro_f1"], indent=2))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
