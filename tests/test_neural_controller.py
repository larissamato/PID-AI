import numpy as np
import pytest

from src.pid.neural_controller import (
    REFERENCE_GAINS, Scenario, discretize_plant, generate_scenarios,
    response_summary, simulate_controller,
)


def test_zoh_preserves_continuous_plant_equilibrium():
    a, b = discretize_plant()
    np.testing.assert_allclose(a @ [0.7, 0] + b * 2.1, [0.7, 0], atol=1e-14)


def test_derivative_is_initialized_without_reference_kick():
    scenario = Scenario("s", "test", 2.0, 0.4, 0.3)
    path = simulate_controller(scenario, lambda features: 0.0, horizon=0.06)
    assert path.inputs[0, 0] == pytest.approx(1.6)
    assert path.inputs[0, 1] == path.inputs[0, 2] == 0
    assert path.inputs[1, 1] == pytest.approx(0.02 * 1.6)
    alpha = np.exp(-0.02 / 0.1)
    expected = -(1 - alpha) * (path.output[1] - path.output[0]) / 0.02
    assert path.inputs[1, 2] == pytest.approx(expected)


@pytest.mark.parametrize("invalid_action", [np.inf, np.nan, 2e3])
def test_numerical_guard_stops_before_applying_invalid_action(invalid_action):
    scenario = Scenario("x", "test", 1.0, 0.0, 0.0)
    path = simulate_controller(scenario, lambda features: invalid_action)
    assert path.stopped_step == 0 and path.stop_reason == "acao_excede_limite"
    assert not path.time.size
    assert response_summary(scenario, path)["observed_status"] == "interrompida"


def test_splits_are_disjoint_and_test_has_unseen_references():
    scenarios = generate_scenarios(2028)
    assert generate_scenarios(2028) == scenarios
    assert len({case.identifier for case in scenarios}) == 23
    train_refs = {case.reference for case in scenarios if case.split == "train"}
    test_refs = {case.reference for case in scenarios if case.split == "test"}
    assert train_refs.isdisjoint(test_refs)
    assert {case.reference for case in scenarios if case.regime == "outside_range"} == {0.35, 1.7, -0.65}


def test_linear_reference_recovers_pid_action_and_trajectory():
    teacher = lambda features: features @ np.asarray(REFERENCE_GAINS)
    scenarios = generate_scenarios(2028)
    records = [simulate_controller(case, teacher) for case in scenarios[:3]]
    weights = np.linalg.lstsq(
        np.concatenate([x.inputs for x in records]), np.concatenate([x.action for x in records]), rcond=None,
    )[0]
    np.testing.assert_allclose(weights, REFERENCE_GAINS, atol=1e-12)
    actual = simulate_controller(scenarios[-1], teacher)
    fitted = simulate_controller(scenarios[-1], lambda x: x @ weights)
    np.testing.assert_allclose(fitted.output, actual.output, atol=1e-12)
    assert response_summary(scenarios[-1], fitted)["settling_status"] == "settled"
