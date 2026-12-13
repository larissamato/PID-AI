import numpy as np
import pytest

from src.pid.metrics import calculate_metrics
from src.pid.optimization import ScoreProtocol, optimize_pid, select_candidates
from src.pid.simulation import GAIN_MAX, GAIN_MIN
from src.preprocessing.supervised import DEFAULT_WEIGHTS, Scaling
from src.rna.feedforward import FeedforwardNetwork


def test_candidate_selection_is_fair_reproducible_and_independent_of_random_scores():
    scores = np.array([0.5, 0.9, 0.7, 0.9, 0.1])
    selected = select_candidates(scores, 2, seed=2027)
    repeated = select_candidates(-scores, 2, seed=2027)
    np.testing.assert_array_equal(selected["rna"], [1, 3])
    np.testing.assert_array_equal(selected["aleatorio"], repeated["aleatorio"])
    assert len(set(selected["aleatorio"])) == 2


def test_simulated_score_uses_training_transform_and_censorship():
    protocol = ScoreProtocol(
        Scaling(np.zeros(3), np.ones(3)), Scaling(np.zeros(4), [7, 7, 100, 6]),
        list(DEFAULT_WEIGHTS), 7.0, 42,
    )
    metrics = calculate_metrics([0, 6], [0, 0.5], steady_state=1, stable=True)
    assert metrics.rise_time is None and metrics.settling_time is None
    expected = 1 / (1 + 0.25 + 0.35 + 0.15 * 4.5 / 6)
    assert protocol.quality(metrics) == pytest.approx(expected)


def test_equal_budget_and_actual_simulation():
    protocol = ScoreProtocol(
        Scaling(np.zeros(3), np.ones(3)), Scaling(np.zeros(4), [7, 7, 100, 6]),
        list(DEFAULT_WEIGHTS), 7.0, 42,
    )
    model = FeedforwardNetwork(3, 2, 1)
    with pytest.raises(ValueError, match="semente diferente"):
        optimize_pid(model, protocol, seed=42, candidate_count=6, budget=2)
    result = optimize_pid(model, protocol, seed=2027, candidate_count=6, budget=2)
    assert result.measured.groupby("strategy").size().to_dict() == {"aleatorio": 2, "rna": 2}
    gains = result.candidates[["kp", "ki", "kd"]].to_numpy()
    assert np.all(gains >= GAIN_MIN) and np.all(gains <= GAIN_MAX)
    assert result.measured["simulated_score"].between(0.5, 1).all()
    assert result.measured["stable"].all()
    assert set(result.curves) == set(result.measured["candidate_id"])
    time, response = next(iter(result.curves.values()))
    assert time.shape == response.shape == (60_001,)
