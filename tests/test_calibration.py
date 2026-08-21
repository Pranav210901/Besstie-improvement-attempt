import numpy as np

from besstie.calibration import (
    calibrated_probabilities,
    expected_calibration_error,
    fit_temperature,
    reliability_bins,
)

def test_temperature_is_positive_and_probabilities_normalize():
    logits = np.array([[4.0, -1.0], [-2.0, 3.0], [2.0, 1.0], [0.0, 1.0]])
    labels = np.array([0, 1, 1, 1])
    temperature = fit_temperature(logits, labels, max_iter=20)
    probabilities = calibrated_probabilities(logits, temperature)
    assert temperature > 0
    assert np.allclose(probabilities.sum(axis=1), 1.0)

def test_reliability_bins_account_for_every_example():
    labels = np.array([0, 0, 1, 1])
    probabilities = np.array([0.1, 0.4, 0.7, 0.95])
    bins = reliability_bins(labels, probabilities, n_bins=5)
    assert sum(item["count"] for item in bins) == 4
    assert 0 <= expected_calibration_error(labels, probabilities) <= 1
