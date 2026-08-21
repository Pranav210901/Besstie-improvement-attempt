#!/usr/bin/env python
# Publish the exported encoders to the Hugging Face Hub with model cards.
from __future__ import annotations

import argparse, json, statistics as st, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

USER = "ppokhrel2109"
TASKS = {
    "sarcasm": {
        "repo": f"{USER}/besstie-sarcasm-deberta-v3",
        "export": ROOT / "artifacts" / "export" / "sarcasm",
        "results": ROOT / "official" / "results" / "deberta_sarcasm_reddit.json",
        "label_names": {0: "not sarcastic", 1: "sarcastic"},
    },
    "sentiment": {
        "repo": f"{USER}/besstie-sentiment-deberta-v3",
        "export": ROOT / "artifacts" / "export" / "sentiment",
        "results": ROOT / "results" / "deberta_sentiment.json",
        "label_names": {0: "negative", 1: "positive"},
    },
}
VARIETIES = ["en-AU", "en-UK", "en-IN"]

def results_table(results_path: Path) -> str:
    if not results_path.is_file():
        return "_Results file not found; see the repository._"
    data = json.loads(results_path.read_text())
    cells = data.get("cells", {})
    lines = ["| variety | macro-F1 | sarcasm/positive F1 | majority baseline |",
             "|---|---|---|---|"]
    for v in VARIETIES:
        if v not in cells or v not in cells[v]:
            continue
        runs = cells[v][v]
        macro = st.mean(c["macro_f1"] for c in runs)
        positive = st.mean(c["per_class"]["1"]["f1"] for c in runs)
        floor = runs[0]["majority_macro_f1"]
        lines.append(f"| {v} | {macro:.3f} | {positive:.3f} | {floor:.3f} |")
    return "\n".join(lines)

def card(task: str, spec: dict) -> str:
    calibration = json.loads((spec["export"] / "calibration.json").read_text())
    key = task.capitalize()
    threshold = list(calibration["thresholds"][key].values())[0]
    temperature = calibration["temperatures"][key]
    return f"""---
license: mit
language: en
library_name: transformers
pipeline_tag: text-classification
base_model: microsoft/deberta-v3-base
datasets:
  - unswnlporg/BESSTIE
tags:
  - {task}
  - dialect
  - english-varieties
---

# BESSTIE {task} classifier (DeBERTa-v3-base)

{task.capitalize()} classification for Australian, British and Indian English, trained on
the [BESSTIE benchmark](https://aclanthology.org/2025.findings-acl.1049/).

184M parameters, ~25 ms per prediction on CPU.

## Results

Macro-F1 on the official validation split, in-dialect, mean over 5 seeds.

{results_table(spec['results'])}

The majority-class baseline is shown because it is the number that makes the others
interpretable: a model that never predicts the minority class scores about 0.46 on this
task, so scores near 0.50 indicate no learning.

## Important: this model needs a decision threshold

`argmax` is the wrong operating point. The positive class is a minority, so the threshold
was tuned on validation to maximise macro-F1:

- **temperature**: {temperature:.4f} (applied to logits before softmax)
- **decision threshold**: {threshold:.3f}

Both must be applied together and in that order. A threshold fitted on raw probabilities
but applied to temperature-scaled ones labels **every** input positive.

```python
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

name = "{spec['repo']}"
tok = AutoTokenizer.from_pretrained(name)
model = AutoModelForSequenceClassification.from_pretrained(name).eval()

text = "oh brilliant, another delayed train"
with torch.no_grad():
    logits = model(**tok(text, return_tensors="pt", truncation=True, max_length=128)).logits
probability = torch.softmax(logits / {temperature:.4f}, dim=-1)[0, 1].item()
label = "{spec['label_names'][1]}" if probability >= {threshold:.3f} else "{spec['label_names'][0]}"
```

## Training

Class-weighted cross-entropy, threshold tuned on a held-out slice of train, five seeds.
Sarcasm is evaluated on the Reddit subset only, matching the benchmark's protocol.

## Limitations

- Evaluated on the official validation split; the benchmark's test split is withheld.
- en-IN is the weakest variety and has the fewest sarcastic training examples.
- Trained on Reddit comments and Google reviews; other domains are out of distribution.

Code, full results and reproduction steps:
https://github.com/Pranav210901/Besstie-improvement-attempt
"""

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--private", action="store_true", help="create as private first")
    parser.add_argument("--only", choices=list(TASKS))
    args = parser.parse_args()

    from huggingface_hub import HfApi

    # HF_HOME may point at a project-local cache that holds no token, so fall back to the
    # standard locations rather than failing with "no token found" when one exists.
    import os
    token = os.environ.get("HF_TOKEN")
    if not token:
        for candidate in (Path.home() / ".cache/huggingface/token",
                          Path(os.environ.get("HF_HOME", "")) / "token"):
            if candidate.is_file():
                token = candidate.read_text().strip()
                break
    api = HfApi(token=token)
    try:
        who = api.whoami(token=token)
    except Exception as exc:
        print(f"not authenticated: {exc}\nrun `huggingface-cli login` with a WRITE token",
              file=sys.stderr)
        return 1
    print(f"authenticated as {who.get('name')}")

    selected = {args.only: TASKS[args.only]} if args.only else TASKS
    for task, spec in selected.items():
        if not (spec["export"] / "config.json").is_file():
            print(f"  {task}: no export at {spec['export']} - run export_for_deployment.py first",
                  file=sys.stderr)
            return 1
        text = card(task, spec)
        if args.dry_run:
            print(f"\n{'='*70}\n{spec['repo']}\n{'='*70}\n{text[:1400]}\n...")
            continue

        (spec["export"] / "README.md").write_text(text)
        api.create_repo(spec["repo"], repo_type="model", exist_ok=True, private=args.private)
        api.upload_folder(folder_path=str(spec["export"]), repo_id=spec["repo"],
                          repo_type="model", commit_message="BESSTIE classifier + model card")
        print(f"  published https://huggingface.co/{spec['repo']}")
    if args.dry_run:
        print("\ndry run - nothing uploaded")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
