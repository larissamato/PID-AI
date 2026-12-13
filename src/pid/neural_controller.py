"""Imitação de um PID de referência e execução em malha fechada discreta."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from scipy.signal import cont2discrete

from src.pid.metrics import calculate_metrics


REFERENCE_GAINS = (22.472411127462284, 9.738448047982839, 4.612743369096533)
STEP_SECONDS = 0.02
HORIZON_SECONDS = 6.0
FILTER_SECONDS = 0.1
NUMERICAL_LIMIT = 1000.0
FEATURE_NAMES = ("error", "integral_error", "filtered_derivative")


@dataclass(frozen=True)
class Scenario:
    identifier: str
    split: str
    reference: float
    initial_output: float
    initial_velocity: float
    regime: str = "within_range"


@dataclass(frozen=True)
class Trajectory:
    time: NDArray[np.float64]
    output: NDArray[np.float64]
    inputs: NDArray[np.float64]
    action: NDArray[np.float64]
    stopped_step: int | None
    stop_reason: str | None


def generate_scenarios(seed: int) -> list[Scenario]:
    """Defina as partições antes de simular, mantendo trajetórias completas."""
    rng = np.random.default_rng(seed)
    scenarios = []
    for split, count in (("train", 12), ("validation", 4), ("test", 4)):
        draws = rng.uniform([0.6, -0.15, -0.35], [1.4, 0.25, 0.35], size=(count, 3))
        for i, (reference, y0, velocity) in enumerate(draws, start=1):
            scenarios.append(Scenario(f"{split}-{i:02}", split, reference, y0, velocity))
    for i, reference in enumerate((0.35, 1.70, -0.65), start=5):
        y0, velocity = rng.uniform([-0.15, -0.35], [0.25, 0.35])
        scenarios.append(Scenario(f"test-{i:02}", "test", reference, y0, velocity, "outside_range"))
    return scenarios


def discretize_plant(step: float = STEP_SECONDS) -> tuple[NDArray, NDArray]:
    """Discretize a dinâmica em estados (y, dy/dt) por retenção de ordem zero."""
    a, b, _, _, _ = cont2discrete(
        (np.array([[0., 1.], [-3., -5.]]), np.array([[0.], [1.]]),
         np.array([[1., 0.]]), np.zeros((1, 1))),
        step, method="zoh",
    )
    return a, b[:, 0]


def simulate_controller(
    scenario: Scenario,
    policy: Callable[[NDArray[np.float64]], float],
    *, step: float = STEP_SECONDS, horizon: float = HORIZON_SECONDS,
    filter_time: float = FILTER_SECONDS, limit: float = NUMERICAL_LIMIT,
) -> Trajectory:
    """Simule um degrau com derivada compensada pela mudança de referência."""
    if not np.isfinite([step, horizon, filter_time, limit]).all() or min(
        step, horizon, filter_time, limit
    ) <= 0:
        raise ValueError("Parâmetros da simulação devem ser finitos e positivos")
    steps = round(horizon / step)
    if steps < 1 or not np.isclose(steps * step, horizon):
        raise ValueError("O horizonte deve ser múltiplo inteiro do passo")

    ad, bd = discretize_plant(step)
    alpha = np.exp(-step / filter_time)
    state = np.array([scenario.initial_output, scenario.initial_velocity], dtype=float)
    previous_output = scenario.initial_output
    integral = derivative = 0.0
    time = np.arange(steps + 1) * step
    output = np.empty_like(time)
    inputs = np.empty((len(time), len(FEATURE_NAMES)))
    action = np.empty_like(time)
    stopped_step = stop_reason = None
    for k in range(len(time)):
        if not np.isfinite(state).all() or np.max(np.abs(state)) > limit:
            stopped_step, stop_reason = k, "estado_excede_limite"
            break

        y = state[0]
        error = scenario.reference - y
        derivative = alpha * derivative - (1 - alpha) * (y - previous_output) / step
        feature = np.asarray([error, integral, derivative])
        if not np.isfinite(feature).all() or np.max(np.abs(feature)) > limit:
            stopped_step, stop_reason = k, "entrada_excede_limite"
            break
        u = float(policy(feature))
        if not np.isfinite(u) or abs(u) > limit:
            stopped_step, stop_reason = k, "acao_excede_limite"
            break

        output[k], inputs[k], action[k] = y, feature, u
        if k < steps:
            state = ad @ state + bd * u
            integral += step * error
            previous_output = y

    end = len(time) if stopped_step is None else stopped_step
    return Trajectory(time[:end], output[:end], inputs[:end], action[:end], stopped_step, stop_reason)


def response_summary(scenario: Scenario, trajectory: Trajectory) -> dict:
    """Caracterize a janela completa com referência explícita e estado inicial."""
    if trajectory.stop_reason is not None:
        return {
            "observed_status": "interrompida", "stop_reason": trajectory.stop_reason,
            "stopped_step": trajectory.stopped_step, "settling_status": "unavailable",
        }

    offset = scenario.initial_output
    target = scenario.reference - offset
    metrics = calculate_metrics(
        trajectory.time, trajectory.output - offset, steady_state=target, reference=target,
    )
    return {
        "observed_status": "janela_concluida", "stop_reason": None, "stopped_step": None,
        "rise_time": metrics.rise_time, "settling_time": metrics.settling_time,
        "settling_status": metrics.settling_status, "overshoot_percent": metrics.overshoot_percent,
        "integrated_error": float(trajectory.inputs[-1, 1]), "iae": metrics.iae,
        "final_error": float(trajectory.inputs[-1, 0]),
        "peak_action": float(np.abs(trajectory.action).max()),
        "action_rms": float(np.sqrt(np.mean(trajectory.action**2))),
    }
