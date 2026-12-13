"""Visualização das respostas ao degrau do laboratório."""

from collections.abc import Iterable
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from numpy.typing import NDArray

from src.pid.metrics import SETTLING_TOLERANCE, StepAnalysis


def plot_step_responses(
    curves: Iterable[tuple[str, NDArray[np.float64], NDArray[np.float64]]],
    output: Path,
    *,
    steady_state: float,
) -> None:
    """Salve as trajetórias sobrepostas com uma linha de referência de regime."""
    figure, axis = plt.subplots(figsize=(10, 5), layout="constrained")
    try:
        for label, time, response in curves:
            axis.plot(time, response, label=label)
        axis.axhline(steady_state, color="black", linestyle="--", label="Regime permanente")
        axis.set(xlabel="Tempo (s)", ylabel="Saída", title="Resposta ao degrau unitário")
        axis.grid(alpha=0.3)
        axis.legend()
        figure.savefig(output, dpi=150)
    finally:
        plt.close(figure)


def _format_metric(value: float | None) -> str:
    return "—" if value is None else f"{value:.4g}"


def plot_response_metrics(analysis: StepAnalysis, label: str, output: Path) -> None:
    """Marque as métricas observadas em cada janela sem sobrepor os resultados."""
    windows = [("Janela original", analysis.original)]
    if analysis.extended is not None:
        windows.append(("Janela estendida", analysis.extended))

    figure, axes = plt.subplots(
        len(windows), 1, squeeze=False, figsize=(12, 3.8 * len(windows)),
        layout="constrained",
    )
    figure.suptitle(label)
    try:
        for axis, (name, window) in zip(axes[:, 0], windows):
            metrics = window.metrics
            axis.plot(window.time, window.response, label="Resposta", color="tab:blue")
            axis.scatter(
                metrics.peak_time, metrics.maximum_amplitude, marker="D",
                color="tab:red", zorder=3, label="Máximo observado",
            )
            regime = metrics.steady_state_value
            if regime is not None:
                axis.axhline(regime, linestyle="--", color="0.35", label="Regime")
                if regime != 0:
                    band = SETTLING_TOLERANCE * abs(regime)
                    axis.axhspan(regime - band, regime + band, color="tab:green", alpha=0.15)
                for fraction, time in (
                    (0.01, metrics.time_to_one_percent),
                    (0.10, metrics.time_to_ten_percent),
                    (0.90, metrics.time_to_ninety_percent),
                ):
                    if time is not None:
                        axis.scatter(time, fraction * regime, color="tab:orange", zorder=3)
                        axis.annotate(f"{fraction:.0%}", (time, fraction * regime),
                                      xytext=(6, 5), textcoords="offset points")
            if metrics.settling_time is not None:
                axis.axvline(metrics.settling_time, color="tab:green", linestyle=":",
                             label="Acomodação (2%)")

            status = {
                "settled": f"{_format_metric(metrics.settling_time)} s",
                "not_settled": "fora da banda no fim da janela",
                "unavailable": "indisponível",
            }[metrics.settling_status]
            summary = "\n".join([
                f"Subida: {_format_metric(metrics.rise_time)} s",
                f"Acomodação: {status}",
                f"Máximo: {metrics.maximum_amplitude:.4g} em {metrics.peak_time:.4g} s",
                f"Overshoot: {_format_metric(metrics.overshoot_percent)} %",
                f"Regime: {_format_metric(regime)}",
                f"Erro em regime: {_format_metric(metrics.steady_state_error)}",
                f"Tempo até 1%: {_format_metric(metrics.time_to_one_percent)} s",
                f"IAE: {metrics.iae:.4g}   ISE: {metrics.ise:.4g}   ITAE: {metrics.itae:.4g}",
                {True: "Polos estáveis", False: "Polos instáveis ou marginais",
                 None: "Estabilidade não avaliada"}[metrics.stable],
            ])
            axis.text(1.02, 0.95, summary, transform=axis.transAxes, va="top", fontsize=9)
            axis.set(
                xlabel="Tempo (s)", ylabel="Saída",
                title=f"{name} · 0 a {window.time[-1]:g} s",
            )
            axis.grid(alpha=0.25)
            axis.legend(loc="lower right", fontsize=8)
        figure.savefig(output, dpi=150)
    finally:
        plt.close(figure)
