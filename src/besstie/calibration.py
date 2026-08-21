# Temperature scaling and reliability diagnostics for binary classifiers.

from __future__ import annotations

import numpy as np
import torch

def fit_temperature(logits, labels, *, max_iter: int = 100) -> float:
    # Fit one positive temperature on validation logits only.
    values = torch.as_tensor(logits, dtype=torch.float32)
    targets = torch.as_tensor(labels, dtype=torch.long)
    log_temperature = torch.nn.Parameter(torch.zeros(()))
    optimizer = torch.optim.LBFGS([log_temperature], lr=0.1, max_iter=max_iter)

    def closure():
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(values / log_temperature.exp(), targets)
        loss.backward()
        return loss

    optimizer.step(closure)
    return float(log_temperature.detach().exp().clamp(min=0.05, max=20.0))

def calibrated_probabilities(logits, temperature: float) -> np.ndarray:
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    values = torch.as_tensor(logits, dtype=torch.float32) / temperature
    return torch.softmax(values, dim=-1).numpy()

def reliability_bins(labels, probabilities, *, n_bins: int = 10) -> list[dict]:
    # Return non-empty equal-width confidence bins for plotting and ECE.
    labels = np.asarray(labels, dtype=int)
    probabilities = np.asarray(probabilities, dtype=float)
    confidence = np.maximum(probabilities, 1 - probabilities)
    predictions = (probabilities >= 0.5).astype(int)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    for index in range(n_bins):
        mask = (confidence >= edges[index]) & (
            confidence <= edges[index + 1] if index == n_bins - 1 else confidence < edges[index + 1]
        )
        if mask.any():
            bins.append(
                {
                    "lower": float(edges[index]),
                    "upper": float(edges[index + 1]),
                    "count": int(mask.sum()),
                    "confidence": float(confidence[mask].mean()),
                    "accuracy": float((predictions[mask] == labels[mask]).mean()),
                }
            )
    return bins

def expected_calibration_error(labels, probabilities, *, n_bins: int = 10) -> float:
    bins = reliability_bins(labels, probabilities, n_bins=n_bins)
    total = sum(item["count"] for item in bins)
    return float(
        sum(item["count"] * abs(item["accuracy"] - item["confidence"]) for item in bins)
        / total
    )

def save_reliability_plot(labels, probabilities, destination, *, title="Reliability diagram"):
    import matplotlib.pyplot as plt

    bins = reliability_bins(labels, probabilities)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "--", color="0.5", label="perfect calibration")
    ax.plot([b["confidence"] for b in bins], [b["accuracy"] for b in bins], "o-")
    ax.set(xlabel="Mean confidence", ylabel="Observed accuracy", title=title, xlim=(0, 1), ylim=(0, 1))
    ax.legend()
    fig.tight_layout()
    fig.savefig(destination, dpi=160)
    plt.close(fig)
