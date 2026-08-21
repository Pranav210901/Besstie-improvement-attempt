import numpy as np
import pytest

from besstie.encoders import balanced_class_weights, prediction_logits
from besstie.experiment import summarize_cells

def test_balanced_weights_upweight_minority():
    weights = balanced_class_weights([0] * 8 + [1] * 2).numpy()
    assert weights[1] == pytest.approx(4 * weights[0])

def test_cell_summary_keeps_majority_baseline_and_seed_variation():
    run = lambda score: {
        "macro_f1": score,
        "majority_macro_f1": 0.46,
        "per_class": {"1": {"f1": score - 0.1}},
    }
    cells = {"en-UK": {"en-AU": [run(x) for x in [0.6, 0.7, 0.65, 0.62, 0.68]]}}
    summary = summarize_cells(cells)["en-UK"]["en-AU"]
    assert summary["majority_macro_f1"] == 0.46
    assert summary["macro_f1_std"] > 0

def test_prediction_logits_extracts_trainer_auxiliary_tuple():
    logits = np.array([[1.0, 2.0], [3.0, 4.0]])
    auxiliary = np.zeros((2, 7, 3))
    assert np.array_equal(prediction_logits((logits, auxiliary)), logits)
    assert np.array_equal(prediction_logits((np.zeros(2), logits)), logits)
