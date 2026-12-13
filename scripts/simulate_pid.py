"""Simule e visualize casos representativos do PID em malha fechada."""

import argparse
from pathlib import Path

from src.pid.metrics import analyze_step
from src.pid.simulation import (
    GAIN_MAX,
    GAIN_MIN,
    build_closed_loop,
    build_controller,
    build_plant,
    sample_gains,
)
from src.visualization.pid import plot_response_metrics, plot_step_responses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42, help="semente da curva sorteada")
    parser.add_argument(
        "--extended-horizon", type=float, default=80.0,
        help="instante final em segundos para curvas fora da banda aos 6 s",
    )
    args = parser.parse_args()

    output = Path(__file__).resolve().parents[1] / "results" / "pid"
    output.mkdir(parents=True, exist_ok=True)

    plant = build_plant()
    cases = [
        ("lower-limits", "Limites inferiores", GAIN_MIN),
        ("fixed-gains", "Ganho fixo", (25.0, 5.0, 3.0)),
        ("upper-limits", "Limites superiores", GAIN_MAX),
        ("sampled-gains", f"Sorteio (semente {args.seed})", sample_gains(args.seed, count=1)[0]),
    ]
    curves = []
    for slug, name, gains in cases:
        system = build_closed_loop(plant, build_controller(*gains))
        analysis = analyze_step(system, extended_horizon=args.extended_horizon)
        original = analysis.original
        metrics = original.metrics
        curves.append((name, original.time, original.response))
        plot_response_metrics(analysis, name, output / f"{slug}.png")
        kp, ki, kd = gains
        print(
            f"{name} | Kp={kp:.6g}, Ki={ki:.6g}, Kd={kd:.6g} | "
            f"estável={metrics.stable} | y(6 s)={original.response[-1]:.6f} | "
            f"ganho DC={metrics.steady_state_value}"
        )
        for window in (original, analysis.extended):
            if window is None:
                continue
            status = {
                "settled": f"acomodou em {window.metrics.settling_time} s",
                "not_settled": "não acomodou nesta janela",
                "unavailable": "acomodação indisponível",
            }[window.metrics.settling_status]
            print(f"  Janela até {window.time[-1]:g} s: {status}.")

    destination = output / "step-responses.png"
    plot_step_responses(curves, destination, steady_state=1.0)
    print(f"Gráfico comparativo e curvas individuais em {output}")


if __name__ == "__main__":
    main()
