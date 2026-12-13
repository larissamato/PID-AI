"""Malha fechada contínua com o controlador PID ideal de PID.m."""

import control
import numpy as np
from numpy.typing import NDArray


GAIN_MIN = (0.5, 0.2, 0.1)
GAIN_MAX = (50.0, 10.0, 5.0)
HORIZON_SECONDS = 6.0
STEP_SECONDS = 0.0001


def build_plant() -> control.TransferFunction:
    """Construa G(s) = 1 / (s² + 5s + 3)."""
    return control.tf([1], [1, 5, 3])


def build_controller(kp: float, ki: float, kd: float) -> control.TransferFunction:
    """Construa C(s) = (Kd s² + Kp s + Ki) / s."""
    if not np.isfinite([kp, ki, kd]).all():
        raise ValueError("Kp, Ki e Kd devem ser finitos")
    return control.tf([kd, kp, ki], [1, 0])


def build_closed_loop(
    plant: control.TransferFunction, controller: control.TransferFunction
) -> control.TransferFunction:
    """Conecte controlador e planta com realimentação negativa unitária."""
    return control.feedback(controller * plant, 1, sign=-1)


def time_grid() -> NDArray[np.float64]:
    """Retorne os 60.001 pontos de 0 a 6 s, incluindo os extremos."""
    steps = round(HORIZON_SECONDS / STEP_SECONDS)
    return np.linspace(0.0, HORIZON_SECONDS, steps + 1)


def simulate_step(
    system: control.TransferFunction, time: NDArray[np.float64] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simule um degrau unitário em um sistema SISO contínuo a partir do repouso."""
    response = control.step_response(
        system, time_grid() if time is None else time, squeeze=True
    )
    return np.asarray(response.time), np.asarray(response.outputs)


def system_poles(system: control.TransferFunction) -> NDArray[np.complex128]:
    """Retorne os polos do sistema."""
    return np.asarray(control.poles(system))


def is_asymptotically_stable(system: control.TransferFunction) -> bool:
    """Verifique se todos os polos contínuos estão no semiplano esquerdo aberto."""
    return bool(np.all(system_poles(system).real < 0))


def steady_state_gain(system: control.TransferFunction) -> float:
    """Calcule o ganho DC, que dá o limite do degrau quando a malha é estável."""
    return float(control.dcgain(system))


def sample_gains(seed: int, count: int = 1000) -> NDArray[np.float64]:
    """Gere linhas (Kp, Ki, Kd) uniformes independentes nas faixas do professor."""
    if count < 1:
        raise ValueError("A quantidade de amostras deve ser positiva")
    rng = np.random.default_rng(seed)
    return rng.uniform(GAIN_MIN, GAIN_MAX, size=(count, 3))
