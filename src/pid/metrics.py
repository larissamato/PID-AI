"""Métricas de respostas temporais em uma janela de observação."""

from dataclasses import dataclass
from math import ceil
from typing import Literal

import control
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.integrate import trapezoid

from src.pid.simulation import (
    HORIZON_SECONDS,
    STEP_SECONDS,
    is_asymptotically_stable,
    simulate_step,
    steady_state_gain,
)


SETTLING_TOLERANCE = 0.02


@dataclass(frozen=True)
class ResponseMetrics:
    time_to_one_percent: float | None
    time_to_ten_percent: float | None
    time_to_ninety_percent: float | None
    rise_time: float | None
    settling_time: float | None
    peak_time: float
    maximum_amplitude: float
    overshoot_percent: float | None
    steady_state_value: float | None
    steady_state_error: float | None
    iae: float
    ise: float
    itae: float
    stable: bool | None

    @property
    def settling_status(self) -> Literal["settled", "not_settled", "unavailable"]:
        if self.steady_state_value is None or self.steady_state_value == 0:
            return "unavailable"
        return "not_settled" if self.settling_time is None else "settled"


@dataclass(frozen=True)
class ResponseWindow:
    time: NDArray[np.float64]
    response: NDArray[np.float64]
    metrics: ResponseMetrics


@dataclass(frozen=True)
class StepAnalysis:
    original: ResponseWindow
    extended: ResponseWindow | None = None


def _first_crossing(
    time: NDArray[np.float64],
    directed_response: NDArray[np.float64],
    level: float,
) -> float | None:
    hits = np.flatnonzero(directed_response >= level)
    if hits.size == 0:
        return None
    index = hits[0]
    if index == 0:
        return float(time[0])
    fraction = (level - directed_response[index - 1]) / (
        directed_response[index] - directed_response[index - 1]
    )
    return float(time[index - 1] + fraction * (time[index] - time[index - 1]))


def calculate_metrics(
    time: ArrayLike,
    response: ArrayLike,
    *,
    steady_state: float | None = None,
    reference: float = 1.0,
    stable: bool | None = None,
) -> ResponseMetrics:
    """Meça uma curva amostrada, com regime e estabilidade fornecidos externamente.

    Quando o regime é desconhecido ou o sistema é instável, as métricas que
    dependem do regime ficam indisponíveis. Os tempos referem-se ao eixo dado.
    """
    time = np.asarray(time, dtype=float)
    response = np.asarray(response, dtype=float)
    if time.ndim != 1 or time.shape != response.shape or time.size < 2:
        raise ValueError("Tempo e resposta devem ser vetores de mesmo tamanho com duas ou mais amostras")
    if not np.isfinite(time).all() or not np.isfinite(response).all():
        raise ValueError("Tempo e resposta devem ter apenas valores finitos")
    if time[0] < 0 or np.any(np.diff(time) <= 0):
        raise ValueError("O tempo deve ser não negativo e estritamente crescente")
    if not np.isfinite(reference):
        raise ValueError("A referência deve ser finita")
    if steady_state is not None and not np.isfinite(steady_state):
        raise ValueError("O valor de regime, quando informado, deve ser finito")
    if stable is not None and not stable:
        steady_state = None

    one = ten = ninety = rise = settling = overshoot = None
    if steady_state is not None and steady_state != 0:
        magnitude = abs(steady_state)
        directed = np.sign(steady_state) * response
        one, ten, ninety = (
            _first_crossing(time, directed, fraction * magnitude)
            for fraction in (0.01, 0.10, 0.90)
        )
        if ten is not None and ninety is not None:
            rise = ninety - ten
        half_width = SETTLING_TOLERANCE * magnitude
        outside = np.flatnonzero(
            (response < steady_state - half_width) | (response > steady_state + half_width)
        )
        first_inside = outside[-1] + 1 if outside.size else 0
        if first_inside < time.size:
            settling = float(time[first_inside])
        overshoot = float(100 * max(0.0, (directed.max() - magnitude) / magnitude))

    peak = int(np.argmax(response))
    error = reference - response
    absolute_error = np.abs(error)
    return ResponseMetrics(
        time_to_one_percent=one,
        time_to_ten_percent=ten,
        time_to_ninety_percent=ninety,
        rise_time=rise,
        settling_time=settling,
        peak_time=float(time[peak]),
        maximum_amplitude=float(response[peak]),
        overshoot_percent=overshoot,
        steady_state_value=steady_state,
        steady_state_error=None if steady_state is None else reference - steady_state,
        iae=float(trapezoid(absolute_error, x=time)),
        ise=float(trapezoid(error**2, x=time)),
        itae=float(trapezoid(time * absolute_error, x=time)),
        stable=stable,
    )


def analyze_step(
    system: control.TransferFunction, *, extended_horizon: float | None = None
) -> StepAnalysis:
    """Analise o degrau unitário na grade original e estenda se não acomodar.

    O horizonte estendido é o instante final total em segundos. A análise
    adicional nunca substitui as métricas nem as amostras da janela original.
    """
    if extended_horizon is not None and (
        not np.isfinite(extended_horizon) or extended_horizon <= HORIZON_SECONDS
    ):
        raise ValueError("O horizonte estendido deve ser finito e maior que 6 s")

    stable = is_asymptotically_stable(system)
    dc_gain = steady_state_gain(system) if stable else None
    steady_state = dc_gain if dc_gain is not None and np.isfinite(dc_gain) else None

    time, response = simulate_step(system)
    metrics = calculate_metrics(time, response, steady_state=steady_state, stable=stable)
    original = ResponseWindow(time, response, metrics)
    if extended_horizon is None or metrics.settling_status != "not_settled":
        return StepAnalysis(original)

    # Uma grade uniforme terminando no instante pedido, com passo de no máximo 0,1 ms.
    steps = ceil(extended_horizon / STEP_SECONDS)
    extended_time, extended_response = simulate_step(
        system, np.linspace(0.0, extended_horizon, steps + 1)
    )
    extended_metrics = calculate_metrics(
        extended_time, extended_response, steady_state=steady_state, stable=stable
    )
    return StepAnalysis(original, ResponseWindow(extended_time, extended_response, extended_metrics))
