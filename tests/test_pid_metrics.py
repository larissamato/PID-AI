import control
import numpy as np
import pytest

from src.pid.metrics import analyze_step, calculate_metrics
from src.pid.simulation import simulate_step


def test_first_order_response_against_closed_form():
    tau = 0.5
    time = np.linspace(0, 6, 60_001)
    response = 1 - np.exp(-time / tau)
    metrics = calculate_metrics(time, response, steady_state=1, stable=True)
    end = time[-1]
    decay = np.exp(-end / tau)

    assert metrics.time_to_one_percent == pytest.approx(-tau * np.log(0.99), abs=1e-8)
    assert metrics.rise_time == pytest.approx(tau * np.log(9), abs=1e-8)
    assert metrics.settling_time == pytest.approx(-tau * np.log(0.02), abs=0.0001)
    assert metrics.settling_status == "settled"
    assert metrics.peak_time == end
    assert metrics.maximum_amplitude == pytest.approx(1 - decay)
    assert metrics.overshoot_percent == 0
    assert metrics.steady_state_value == 1
    assert metrics.steady_state_error == 0
    assert metrics.iae == pytest.approx(tau * (1 - decay), abs=1e-8)
    assert metrics.ise == pytest.approx(tau / 2 * (1 - decay**2), abs=1e-8)
    assert metrics.itae == pytest.approx(tau**2 * (1 - (1 + end / tau) * decay), abs=1e-8)
    assert metrics.stable is True


def test_underdamped_response_against_control_step_info():
    damping = 0.3
    natural_frequency = 4.0
    system = control.tf(
        [natural_frequency**2],
        [1, 2 * damping * natural_frequency, natural_frequency**2],
    )
    time, response = simulate_step(system)
    metrics = calculate_metrics(time, response, steady_state=1, stable=True)
    reference = control.step_info(response, time, yfinal=1)

    assert metrics.rise_time == pytest.approx(reference["RiseTime"], abs=0.0001)
    assert metrics.settling_time == pytest.approx(reference["SettlingTime"])
    assert metrics.peak_time == pytest.approx(reference["PeakTime"])
    assert metrics.maximum_amplitude == pytest.approx(reference["Peak"])
    assert metrics.overshoot_percent == pytest.approx(reference["Overshoot"])
    assert metrics.overshoot_percent == pytest.approx(
        100 * np.exp(-damping * np.pi / np.sqrt(1 - damping**2)), abs=1e-5
    )
    assert metrics.steady_state_value == reference["SteadyStateValue"]


def test_settling_uses_last_exit_and_includes_band_boundaries():
    metrics = calculate_metrics(
        [0, 1, 2, 3, 4, 5], [0, 1, 1.021, 0.98, 1.02, 1], steady_state=1
    )
    assert metrics.settling_time == 3
    assert metrics.time_to_ten_percent == pytest.approx(0.1)
    assert metrics.time_to_ninety_percent == pytest.approx(0.9)
    assert metrics.peak_time == 2


def test_unreached_threshold_and_peak_tie():
    metrics = calculate_metrics([0, 1, 2], [0, 0.4, 0.4], steady_state=0.8)
    assert metrics.settling_status == "not_settled"
    assert metrics.settling_time is None
    assert metrics.time_to_ninety_percent is None
    assert metrics.rise_time is None
    assert metrics.peak_time == 1
    assert metrics.steady_state_error == pytest.approx(0.2)


def test_direct_step_and_negative_regime():
    direct = calculate_metrics([0, 1], [1, 1], steady_state=1)
    assert direct.time_to_one_percent == direct.rise_time == direct.settling_time == 0
    assert direct.iae == direct.ise == direct.itae == 0

    negative = calculate_metrics([0, 1, 2], [0, -1.1, -1], steady_state=-1)
    assert negative.time_to_one_percent == pytest.approx(0.01 / 1.1)
    assert negative.overshoot_percent == pytest.approx(10)
    assert negative.maximum_amplitude == 0
    assert negative.settling_time == 2


@pytest.mark.parametrize(
    ("steady_state", "stable", "expected"), [(None, None, None), (0, True, 0), (1, False, None)]
)
def test_unavailable_relative_metrics(steady_state, stable, expected):
    metrics = calculate_metrics([0, 1], [0, 0], steady_state=steady_state, stable=stable)
    assert metrics.settling_status == "unavailable"
    assert metrics.steady_state_value == expected
    assert metrics.time_to_one_percent is None
    assert metrics.rise_time is None
    assert metrics.overshoot_percent is None
    assert metrics.iae == metrics.ise == 1
    assert metrics.itae == 0.5
    assert metrics.stable is stable


@pytest.mark.parametrize(
    ("time", "response"),
    [([0], [0]), ([0, 1], [0]), ([0, 0], [0, 1]), ([-1, 0], [0, 1]),
     ([0, 1], [0, np.nan]), ([0, np.inf], [0, 1])],
)
def test_invalid_curves(time, response):
    with pytest.raises(ValueError):
        calculate_metrics(time, response)


def test_extended_window_preserves_original_and_can_confirm_settling():
    system = control.tf([1], [2, 1])
    baseline = analyze_step(system)
    short = analyze_step(system, extended_horizon=7.0)
    long = analyze_step(system, extended_horizon=9.0)
    assert baseline.extended is None
    for analysis in (short, long):
        assert analysis.original.metrics == baseline.original.metrics
        np.testing.assert_array_equal(analysis.original.time, baseline.original.time)
        np.testing.assert_array_equal(analysis.original.response, baseline.original.response)
        assert analysis.original.time[-1] == 6
        assert analysis.original.metrics.settling_status == "not_settled"
        assert analysis.original.metrics.iae < analysis.extended.metrics.iae
    assert short.extended.metrics.settling_status == "not_settled"
    assert long.extended.time[-1] == 9
    assert long.extended.metrics.settling_status == "settled"
    assert long.extended.metrics.settling_time == pytest.approx(-2 * np.log(0.02), abs=0.0001)


def test_dc_gain_used_and_extension_skipped_if_already_settled():
    analysis = analyze_step(control.tf([2], [0.5, 1]), extended_horizon=8)
    assert analysis.original.metrics.steady_state_value == 2
    assert analysis.original.metrics.steady_state_error == -1
    assert analysis.original.metrics.settling_status == "settled"
    assert analysis.extended is None


def test_unstable_system_has_no_steady_state_even_with_finite_dc_gain():
    analysis = analyze_step(control.tf([1], [1, -1]), extended_horizon=8)
    assert analysis.original.metrics.stable is False
    assert analysis.original.metrics.steady_state_value is None
    assert analysis.original.metrics.settling_status == "unavailable"
    assert analysis.extended is None


@pytest.mark.parametrize("horizon", [6, 5, np.inf, np.nan])
def test_invalid_extended_horizon(horizon):
    with pytest.raises(ValueError, match="horizonte estendido"):
        analyze_step(control.tf([1], [1, 1]), extended_horizon=horizon)
