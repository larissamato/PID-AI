from itertools import product

import control
import numpy as np
import pytest
from scipy import signal

from src.pid.simulation import (
    GAIN_MAX,
    GAIN_MIN,
    build_closed_loop,
    build_controller,
    build_plant,
    is_asymptotically_stable,
    sample_gains,
    simulate_step,
    steady_state_gain,
    system_poles,
    time_grid,
)


FIXED_GAINS = (25.0, 5.0, 3.0)
BOUNDARY_GAINS = list(product(*zip(GAIN_MIN, GAIN_MAX)))


def test_plant_and_controller():
    plant = build_plant()
    controller = build_controller(*FIXED_GAINS)
    np.testing.assert_array_equal(plant.num[0][0], [1])
    np.testing.assert_array_equal(plant.den[0][0], [1, 5, 3])
    np.testing.assert_array_equal(controller.num[0][0], [3, 25, 5])
    np.testing.assert_array_equal(controller.den[0][0], [1, 0])


@pytest.mark.parametrize(("kp", "ki", "kd"), [FIXED_GAINS, *BOUNDARY_GAINS])
def test_closed_loop_coefficients_poles_and_dc_gain(kp, ki, kd):
    system = build_closed_loop(build_plant(), build_controller(kp, ki, kd))
    numerator = [kd, kp, ki]
    denominator = [1, 5 + kd, 3 + kp, ki]

    np.testing.assert_allclose(system.num[0][0], numerator)
    np.testing.assert_allclose(system.den[0][0], denominator)
    _, expected_poles, _ = signal.tf2zpk(numerator, denominator)
    np.testing.assert_allclose(
        np.sort_complex(system_poles(system)), np.sort_complex(expected_poles)
    )
    assert is_asymptotically_stable(system)
    assert steady_state_gain(system) == pytest.approx(1.0)


@pytest.mark.parametrize(("kp", "ki", "kd"), [FIXED_GAINS, GAIN_MIN, GAIN_MAX])
def test_step_response_against_partial_fraction_expansion(kp, ki, kd):
    system = build_closed_loop(build_plant(), build_controller(kp, ki, kd))
    time, response = simulate_step(system)

    # T(s)/s é a transformada de Laplace da saída ao degrau unitário.
    residues, poles, direct = signal.residue(
        [kd, kp, ki], [1, 5 + kd, 3 + kp, ki, 0], tol=1e-8
    )
    assert direct.size == 0
    expected = (residues @ np.exp(np.outer(poles, time))).real
    np.testing.assert_allclose(response, expected, atol=2e-9, rtol=2e-9)
    np.testing.assert_array_equal(time, time_grid())
    assert time.shape == response.shape == (60_001,)
    assert time[0] == 0 and time[-1] == 6
    np.testing.assert_allclose(np.diff(time), 0.0001, atol=2e-15)
    assert response[0] == pytest.approx(0.0)
    if (kp, ki, kd) == GAIN_MIN:
        assert abs(response[-1] - steady_state_gain(system)) > 0.1


@pytest.mark.parametrize("denominator", [[1, -1], [1, 0], [1, 0, 1]])
def test_reject_unstable_or_marginal_poles(denominator):
    assert not is_asymptotically_stable(control.tf([1], denominator))


def test_gain_sampling_preserves_count_bounds_and_seed():
    sample = sample_gains(seed=123)
    assert sample.shape == (1000, 3)
    assert np.all(sample >= GAIN_MIN)
    assert np.all(sample <= GAIN_MAX)
    np.testing.assert_array_equal(sample, sample_gains(seed=123))
    assert not np.array_equal(sample, sample_gains(seed=321))
