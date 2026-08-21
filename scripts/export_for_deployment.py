#!/usr/bin/env python
# Select, calibrate and export the encoder checkpoints the Streamlit app serves.
from __future__ import annotations

import json, shutil, statistics as st, sys
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from besstie.calibration import fit_temperature  # noqa: E402
from besstie.thresholds import tune_threshold  # noqa: E402
from besstie.data import load_splits  # noqa: E402

BASE_TOKENIZER = "microsoft/deberta-v3-base"
# Prefer the pooled-training results when they exist: the per-variety matrix answers the
# research question, but it starves the served model (92 sarcastic examples for en-UK vs
# 524 pooled). Falls back to per-variety automatically.
# First existing file wins. Sarcasm serves the SARC-pretrained arm (best score, and also
# the smallest and fastest); sentiment has only the one arm.
TASKS = {
    "Sarcasm": (
        # pooled first: the deployed model serves all three varieties from one checkpoint,
        # which is the case pooling is for. Per-variety models win the in-dialect matrix
        # but lose badly off-diagonal (en-UK single: 0.629 mean vs pooled 0.680).
        "official/results/deberta_sarcasm_reddit_sarc_pooled.json",
        "official/results/deberta_sarcasm_reddit_sarc.json",
        "official/results/deberta_sarcasm_reddit.json",
        "coursework-split/results/deberta_sarcasm_pooled.json",
        "coursework-split/results/deberta_sarcasm.json",
    ),
    "Sentiment": (
        "coursework-split/results/deberta_sentiment.json",
    ),
}

def pick_results(root, candidates):
    for rel in candidates:
        if (root / rel).is_file():
            return root / rel
    raise SystemExit(f"none of {candidates} exist - run the experiment first")

def select(results_path: Path):
    d = json.loads(results_path.read_text())
    cells = d["cells"]
    train_var = max(cells, key=lambda tr: st.mean(
        st.mean(c["macro_f1"] for c in cells[tr][te]) for te in cells[tr]))
    seeds: dict[int, list[float]] = {}
    for te, lst in cells[train_var].items():
        for c in lst:
            # run_cross_variety records validation_macro_f1; run_benchmark tunes on a
            # slice held out of train and records tuning_macro_f1. Either is the
            # held-out score used for selection.
            meta = c["meta"]
            score = meta.get("validation_macro_f1", meta.get("tuning_macro_f1"))
            if score is None:
                raise KeyError(f"no held-out selection score in {meta!r}")
            seeds.setdefault(meta["seed_used"], []).append(score)
    ranked = sorted(((s, st.mean(v)) for s, v in seeds.items()), key=lambda x: x[1])
    seed = ranked[len(ranked) // 2][0]
    thresholds = {te: cells[train_var][te][0]["meta"]["threshold"] for te in cells[train_var]}
    return train_var, seed, thresholds, d["task"]

def logits_for(model, tok, texts, max_length=128, batch=32):
    out = []
    model.eval()
    for i in range(0, len(texts), batch):
        enc = tok(texts[i:i + batch], truncation=True, padding="max_length",
                  max_length=max_length, return_tensors="pt")
        with torch.no_grad():
            out.append(model(**enc).logits)
    return torch.cat(out)

def main() -> int:
    splits = load_splits()
    val = splits["validation"]
    export_root = ROOT / "artifacts" / "export"

    for task, candidates in TASKS.items():
        results_path = pick_results(ROOT, candidates)
        train_var, seed, thresholds, label_col = select(results_path)
        print(f"\n[{task}] using {results_path.name} (train mode: "
              f"{'pooled' if 'pooled' in results_path.name else 'per-variety'})")
        # Checkpoints are keyed by model since the path fix; anything trained before it
        # still sits in the flat legacy layout, so try both.
        slug = os.environ.get("BESSTIE_MODEL_SLUG", "microsoft__deberta-v3-base")
        candidates = [
            ROOT / "artifacts" / "encoder" / slug / task.lower() / train_var / f"seed-{seed}",
            ROOT / "artifacts" / "encoder" / task.lower() / train_var / f"seed-{seed}",
        ]
        ckpt_parent = next((c for c in candidates if c.is_dir()), candidates[0])
        ckpts = sorted(ckpt_parent.glob("checkpoint-*"),
                       key=lambda p: int(p.name.split("-")[1]))
        if not ckpts:
            print(f"no checkpoint under {ckpt_parent}", file=sys.stderr)
            return 1
        ckpt = ckpts[-1]
        print(f"=== {task}: train={train_var} seed={seed} ckpt={ckpt.name} ===")

        tok = AutoTokenizer.from_pretrained(BASE_TOKENIZER)
        model = AutoModelForSequenceClassification.from_pretrained(ckpt)

        # temperature on validation only
        col = "Sarcasm" if task == "Sarcasm" else "Sentiment"
        y = np.asarray(val[col], dtype=int)
        lg = logits_for(model, tok, list(val["text"]))
        temperature = float(fit_temperature(lg, torch.tensor(y)))
        print(f"  fitted temperature: {temperature:.4f}")

        # The threshold from the experiment was tuned on RAW probabilities, but the app
        # compares against TEMPERATURE-SCALED ones. Composing them is wrong: scaling by
        # T=2.5 lifts the minimum probability from 0.003 to 0.092, so a 0.07 threshold
        # fires on every input. Re-tune in the same space the app compares in.
        calibrated = torch.softmax(lg / temperature, dim=-1)[:, 1].numpy()
        serving_threshold, val_score = tune_threshold(y, calibrated)
        flagged = float((calibrated >= serving_threshold).mean())
        print(f"  experiment threshold (raw-prob space): {thresholds}")
        print(f"  re-tuned threshold (calibrated space): {serving_threshold:.3f} "
              f"(val macro-F1 {val_score:.3f}, flags {flagged:.1%} of validation)")
        if flagged > 0.60:
            raise SystemExit(
                f"refusing to export: threshold {serving_threshold:.3f} flags {flagged:.1%} "
                "of validation - that is a degenerate classifier")
        thresholds = {variety: serving_threshold for variety in thresholds}

        dest = export_root / task.lower()
        if dest.exists():
            shutil.rmtree(dest)
        dest.mkdir(parents=True)
        model.save_pretrained(dest)
        tok.save_pretrained(dest)
        (dest / "calibration.json").write_text(json.dumps({
            "task": task,
            "base_model": BASE_TOKENIZER,
            "train_variety": train_var,
            "results_file": results_path.name,
            "seed": seed,
            "checkpoint": ckpt.name,
            "selection_rule": "best mean macro-F1 across test varieties; median-validation seed",
            "thresholds": {task: thresholds},
            "threshold_space": "temperature-scaled probabilities (matches the app)",
            "threshold_tuned_on": "validation split",
            "temperatures": {task: temperature},
        }, indent=2))
        print(f"  exported -> {dest}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
