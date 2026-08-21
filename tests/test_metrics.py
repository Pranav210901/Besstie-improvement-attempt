import numpy as np
import pytest
from besstie.metrics import evaluate, majority_baseline_macro_f1, mcnemar, bootstrap_ci
from besstie.thresholds import tune_threshold, apply_threshold

def test_majority_baseline_matches_hand_calculation():
    # 86/14 split, the BESSTIE sarcasm ratio
    y = np.array([0] * 86 + [1] * 14)
    got = majority_baseline_macro_f1(y)
    # all-zero predictions: F1_0 = 2*86/(2*86+14) = 0.9247, F1_1 = 0 -> macro 0.4624
    assert got == pytest.approx(0.4624, abs=1e-3)

def test_constant_predictor_gets_zero_lift():
    y = np.array([0] * 86 + [1] * 14)
    r = evaluate(y, np.zeros_like(y), with_ci=False)
    assert r.lift_over_majority == pytest.approx(0.0, abs=1e-9)
    assert r.per_class["1"]["recall"] == 0.0

def test_perfect_predictor():
    y = np.array([0, 1] * 50)
    r = evaluate(y, y, with_ci=False)
    assert r.macro_f1 == pytest.approx(1.0)
    assert r.lift_over_majority > 0.4

def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    p = np.where(rng.random(400) < 0.8, y, 1 - y)
    r = evaluate(y, p, seed=0)
    lo, hi = r.macro_f1_ci
    assert lo < r.macro_f1 < hi
    assert hi - lo < 0.25

def test_mcnemar_detects_clear_difference():
    y = np.zeros(200, dtype=int); y[:100] = 1
    good = y.copy()
    bad = np.zeros(200, dtype=int)
    out = mcnemar(y, good, bad)
    assert out["a_only_correct"] == 100
    assert out["p_value"] < 1e-10

def test_mcnemar_identical_models():
    y = np.array([0, 1] * 50)
    out = mcnemar(y, y, y)
    assert out["n_discordant"] == 0 and out["p_value"] == 1.0

def test_threshold_tuning_beats_argmax_on_imbalanced_data():
    rng = np.random.default_rng(1)
    y = np.array([0] * 860 + [1] * 140)
    # scores that separate the classes but sit mostly below 0.5
    prob = np.concatenate([rng.beta(2, 12, 860), rng.beta(5, 9, 140)])
    at_half = (prob >= 0.5).astype(int)
    thr, tuned_score = tune_threshold(y, prob)
    from sklearn.metrics import f1_score
    assert tuned_score > f1_score(y, at_half, average="macro", zero_division=0)
    assert 0.05 <= thr <= 0.95
    assert apply_threshold(prob, thr).sum() > at_half.sum()
