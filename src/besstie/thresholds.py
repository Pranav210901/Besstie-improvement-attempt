# Decision-threshold tuning

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score

def tune_threshold(
    y_val: np.ndarray,
    prob_val: np.ndarray,
    metric=lambda t, p: f1_score(t, p, average="macro", zero_division=0),
    grid: np.ndarray | None = None,
) -> tuple[float, float]:
    # Pick the probability threshold maximising `metric` on validation.
    y_val = np.asarray(y_val).reshape(-1).astype(int)
    prob_val = np.asarray(prob_val).reshape(-1)
    if grid is None:
        grid = np.linspace(0.05, 0.95, 91)
    scores = [metric(y_val, (prob_val >= t).astype(int)) for t in grid]
    best = int(np.argmax(scores))
    return float(grid[best]), float(scores[best])

def apply_threshold(prob: np.ndarray, threshold: float) -> np.ndarray:
    return (np.asarray(prob).reshape(-1) >= threshold).astype(int)
