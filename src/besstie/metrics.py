# Evaluation with the discipline the original study lacked.

from __future__ import annotations

from dataclasses import dataclass, field, asdict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_recall_fscore_support,
)

@dataclass
class Result:
    # One model evaluated on one test set

    macro_f1: float
    accuracy: float
    per_class: dict[str, dict[str, float]]
    majority_macro_f1: float
    lift_over_majority: float
    macro_f1_ci: tuple[float, float] | None = None
    n: int = 0
    positive_rate: float = 0.0
    meta: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def __str__(self) -> str:
        ci = ""
        if self.macro_f1_ci is not None:
            ci = f" [{self.macro_f1_ci[0]:.3f}, {self.macro_f1_ci[1]:.3f}]"
        return (
            f"macro-F1 {self.macro_f1:.3f}{ci} | majority {self.majority_macro_f1:.3f} "
            f"| lift {self.lift_over_majority:+.3f} | sarcasm-F1 "
            f"{self.per_class['1']['f1']:.3f} | n={self.n}"
        )

def majority_baseline_macro_f1(y_true: np.ndarray) -> float:
    # Macro-F1 of always predicting the majority class.
    y_true = np.asarray(y_true).reshape(-1)
    majority = int(np.bincount(y_true.astype(int)).argmax())
    return float(f1_score(y_true, np.full_like(y_true, majority), average="macro", zero_division=0))

def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric=None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float]:
    # Percentile bootstrap CI over test instances.
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    rng = np.random.default_rng(seed)
    n = len(y_true)
    stats = np.empty(n_boot)
    if metric is not None:
        for i in range(n_boot):
            idx = rng.integers(0, n, n)
            stats[i] = metric(y_true[idx], y_pred[idx])
    else:
        # Compute confusion counts in batches. This is the same percentile bootstrap as
        # calling sklearn 2,000 times, without its per-call Python overhead.
        batch_size = 128
        for start in range(0, n_boot, batch_size):
            stop = min(start + batch_size, n_boot)
            idx = rng.integers(0, n, size=(stop - start, n))
            truth, pred = y_true[idx], y_pred[idx]
            class_f1 = []
            for label in (0, 1):
                tp = np.sum((truth == label) & (pred == label), axis=1)
                fp = np.sum((truth != label) & (pred == label), axis=1)
                fn = np.sum((truth == label) & (pred != label), axis=1)
                denominator = 2 * tp + fp + fn
                class_f1.append(np.divide(2 * tp, denominator, out=np.zeros_like(tp, dtype=float), where=denominator != 0))
            stats[start:stop] = (class_f1[0] + class_f1[1]) / 2
    lo, hi = np.percentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)

def mcnemar(y_true: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray) -> dict:
    # Exact McNemar test for two models on the same test set.
    from scipy.stats import binomtest

    y_true = np.asarray(y_true).reshape(-1)
    a_ok = np.asarray(pred_a).reshape(-1) == y_true
    b_ok = np.asarray(pred_b).reshape(-1) == y_true
    b01 = int(np.sum(a_ok & ~b_ok))   # A right, B wrong
    b10 = int(np.sum(~a_ok & b_ok))   # A wrong, B right
    n = b01 + b10
    p = 1.0 if n == 0 else float(binomtest(b01, n, 0.5).pvalue)
    return {"a_only_correct": b01, "b_only_correct": b10, "n_discordant": n, "p_value": p}

def evaluate(y_true, y_pred, *, with_ci: bool = True, seed: int = 0, **meta) -> Result:
    # Full evaluation of one prediction set
    y_true = np.asarray(y_true).reshape(-1).astype(int)
    y_pred = np.asarray(y_pred).reshape(-1).astype(int)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1], zero_division=0
    )
    per_class = {
        str(c): {
            "precision": float(precision[c]),
            "recall": float(recall[c]),
            "f1": float(f1[c]),
            "support": int(support[c]),
        }
        for c in (0, 1)
    }
    macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    majority = majority_baseline_macro_f1(y_true)
    return Result(
        macro_f1=macro,
        accuracy=float(accuracy_score(y_true, y_pred)),
        per_class=per_class,
        majority_macro_f1=majority,
        lift_over_majority=macro - majority,
        macro_f1_ci=bootstrap_ci(y_true, y_pred, seed=seed) if with_ci else None,
        n=int(len(y_true)),
        positive_rate=float(y_true.mean()),
        meta=meta,
    )
