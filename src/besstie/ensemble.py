# Seed ensembling and weight averaging ("model soup").

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification

def ensemble_probabilities(probability_sets) -> np.ndarray:
    # Mean of per-model positive-class probabilities.
    stacked = np.stack([np.asarray(p).reshape(-1) for p in probability_sets])
    return stacked.mean(axis=0)

def make_soup(checkpoints, output_dir: str | Path):
    # Uniformly average the weights of checkpoints that share an initialisation.
    checkpoints = [Path(c) for c in checkpoints]
    if not checkpoints:
        raise ValueError("no checkpoints given")

    base = AutoModelForSequenceClassification.from_pretrained(checkpoints[0])
    averaged = {k: v.clone().float() for k, v in base.state_dict().items()}

    for extra in checkpoints[1:]:
        model = AutoModelForSequenceClassification.from_pretrained(extra)
        state = model.state_dict()
        if state.keys() != averaged.keys():
            raise ValueError(f"{extra} is not parameter-compatible with {checkpoints[0]}")
        for key in averaged:
            averaged[key] += state[key].float()
        del model

    for key in averaged:
        averaged[key] /= len(checkpoints)

    base.load_state_dict({k: v.to(base.state_dict()[k].dtype) for k, v in averaged.items()})
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    base.save_pretrained(output_dir)
    return base

@torch.no_grad()
def probabilities_for(model, tokenizer, texts, *, max_length=128, batch_size=64) -> np.ndarray:
    # Positive-class probabilities (no temperature applied).
    model.eval()
    # Follow the model rather than assuming CPU: the tokenizer always returns CPU tensors,
    # so a GPU-resident model otherwise fails with "index is on cpu, different from other
    # tensors on cuda:0".
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(texts), batch_size):
        encoded = tokenizer(
            [str(t) for t in texts[start : start + batch_size]], truncation=True,
            padding=True, max_length=max_length, return_tensors="pt",
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        out.append(torch.softmax(model(**encoded).logits, dim=-1)[:, 1].cpu().numpy())
    return np.concatenate(out)
