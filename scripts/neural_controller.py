"""Treine e avalie um controlador neural que imita a ação do PID."""

from dataclasses import asdict
import json
from pathlib import Path
import argparse

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.pid.neural_controller import (
    FEATURE_NAMES, FILTER_SECONDS, HORIZON_SECONDS, NUMERICAL_LIMIT, REFERENCE_GAINS,
    STEP_SECONDS, generate_scenarios, response_summary, simulate_controller,
)
from src.preprocessing.supervised import fit_scaling
from src.rna.feedforward import FeedforwardNetwork
from src.rna.training import TrainingConfig, train
from src.visualization.evaluation import plot_history, save_figure


def compare_trajectories(scenario, trajectories, output: Path) -> None:
    figure, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 5), layout="constrained")
    for name, trajectory in trajectories.items():
        axes[0].plot(trajectory.time, trajectory.output, label=name)
        axes[1].plot(trajectory.time, trajectory.action, label=name)
    axes[0].axhline(scenario.reference, linestyle=":", color="0.4", label="Referência")
    axes[0].set(ylabel="Saída", title=f"{scenario.identifier} · referência {scenario.reference:.3g}")
    axes[0].legend()
    axes[1].set(xlabel="Tempo (s)", ylabel="Ação de controle")
    save_figure(figure, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2028)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    data = root / "data" / "processed" / "neural-controller"
    output = root / "results" / "neural-controller"
    data.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)

    scenarios = generate_scenarios(args.seed)
    gains = np.asarray(REFERENCE_GAINS)

    def pid_policy(features):
        return features @ gains

    teacher = [simulate_controller(scenario, pid_policy) for scenario in scenarios]
    if any(path.stop_reason is not None for path in teacher):
        raise RuntimeError("O PID de referência não completou todas as trajetórias")
    features = np.stack([path.inputs for path in teacher])
    actions = np.stack([path.action for path in teacher])
    assignments = np.asarray([scenario.split for scenario in scenarios])
    pd.DataFrame([asdict(scenario) for scenario in scenarios]).to_csv(data / "trajectories.csv", index=False)
    np.savez_compressed(
        data / "trajectories.npz", time=teacher[0].time,
        ids=[scenario.identifier for scenario in scenarios], features=features, actions=actions,
        outputs=np.stack([path.output for path in teacher]), feature_names=FEATURE_NAMES,
    )

    def partition(name):
        mask = assignments == name
        return features[mask].reshape((-1, len(FEATURE_NAMES))), actions[mask].reshape((-1, 1))

    x_train, y_train = partition("train")
    x_valid, y_valid = partition("validation")
    input_scale = fit_scaling(x_train, "zscore")
    output_scale = fit_scaling(y_train, "zscore")
    model = FeedforwardNetwork(3, 10, 1, hidden_activation="tanh", seed=args.seed)
    config = TrainingConfig(
        learning_rate=0.005, momentum=0.5, max_epochs=60, tolerance=1e-6,
        patience=12, seed=args.seed + 1,
    )
    print("Treinando a RNA nas trajetórias do PID...", flush=True)
    history = train(
        model, input_scale.transform(x_train), output_scale.transform(y_train), config=config,
        validation=(input_scale.transform(x_valid), output_scale.transform(y_valid)),
    )
    model.save(output / "model.npz")
    trace = pd.DataFrame([asdict(epoch) for epoch in history.epochs])
    trace.to_csv(output / "history.csv", index=False)
    plot_history(trace, history.best_epoch, output / "convergence")

    linear_weights = np.linalg.lstsq(x_train, y_train[:, 0], rcond=None)[0]

    def neural_policy(x):
        value = model.predict(input_scale.transform(x))[0]
        return value * output_scale.scale[0] + output_scale.offset[0]

    def linear_policy(x):
        return x @ linear_weights

    records = []
    for scenario, reference in zip(scenarios, teacher):
        if scenario.split != "test":
            continue
        predictions = (
            model.predict(input_scale.transform(reference.inputs))[:, 0] * output_scale.scale[0]
            + output_scale.offset[0]
        )
        linear_predictions = reference.inputs @ linear_weights
        trajectories = {
            "PID": reference,
            "RNA": simulate_controller(scenario, neural_policy),
            "Linear": simulate_controller(scenario, linear_policy),
        }
        for name, path in trajectories.items():
            prediction = {"PID": reference.action, "RNA": predictions, "Linear": linear_predictions}[name]
            rec = {"trajectory": scenario.identifier, "regime": scenario.regime,
                   "reference": scenario.reference, "controller": name,
                   "imitation_mse": float(np.mean((prediction - reference.action)**2)),
                   **response_summary(scenario, path)}
            records.append(rec)
        frame = pd.concat([
            pd.DataFrame({"controller": name, "time": path.time, "output": path.output,
                          "action": path.action})
            for name, path in trajectories.items()
        ], ignore_index=True)
        frame.to_csv(output / f"{scenario.identifier}.csv", index=False)
        compare_trajectories(scenario, trajectories, output / scenario.identifier)

    pd.DataFrame(records).to_csv(output / "test-metrics.csv", index=False)
    metadata = {
        "seed": args.seed, "network_seed": model.seed, "training": asdict(config),
        "best_epoch": history.best_epoch, "stop_reason": history.stop_reason,
        "reference_gains": REFERENCE_GAINS, "linear_weights": linear_weights.tolist(),
        "step_seconds": STEP_SECONDS, "horizon_seconds": HORIZON_SECONDS,
        "filter_seconds": FILTER_SECONDS, "numerical_limit": NUMERICAL_LIMIT,
        "inputs": FEATURE_NAMES, "numpy_version": np.__version__,
        "scaling": {name: {"offset": scale.offset.tolist(), "scale": scale.scale.tolist()}
                    for name, scale in (("inputs", input_scale), ("action", output_scale))},
    }
    (output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(f"Melhor época: {history.best_epoch} | dados: {data.relative_to(root)} "
          f"| avaliação: {output.relative_to(root)}")


if __name__ == "__main__":
    main()
