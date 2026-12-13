"""Compare a escolha de ganhos pela RNA com uma busca aleatória de mesmo orçamento."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

from src.pid.optimization import ScoreProtocol, optimize_pid
from src.rna.feedforward import FeedforwardNetwork
from src.visualization.pid import plot_step_responses


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--candidates", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=10)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    trained = root / "results" / "pid-training" / "regression"
    archive, sidecar = trained / "model.npz", trained / "metadata.json"
    if not archive.is_file() or not sidecar.is_file():
        parser.error("Modelo de regressão ausente. Execute make train-regression.")
    metadata = json.loads(sidecar.read_text())
    model = FeedforwardNetwork.load(archive)
    protocol = ScoreProtocol.from_training(metadata)
    if list(metadata["topology"]) != [model.input_size, model.hidden_size, model.output_size] or (
        metadata["network_seed"], metadata["hidden_activation"], metadata["output_activation"]
    ) != (model.seed, model.hidden_activation, model.output_activation):
        parser.error("O modelo de regressão diverge dos metadados de treinamento.")
    result = optimize_pid(model, protocol, seed=args.seed, candidate_count=args.candidates,
                          budget=args.budget)
    output = root / "results" / "pid-optimization"
    output.mkdir(parents=True, exist_ok=True)
    result.candidates.to_csv(output / "candidates.csv", index=False)
    result.measured.to_csv(output / "measurements.csv", index=False)

    valid = result.measured.dropna(subset=["simulated_score"])
    ranked = valid.sort_values(["strategy", "simulated_score", "candidate_id"],
                               ascending=[True, False, True])
    ranked.to_csv(output / "ranked.csv", index=False)
    best = ranked.groupby("strategy", sort=False).head(1)
    best.to_csv(output / "best.csv", index=False)
    combined = []
    for strategy, rows in ranked.groupby("strategy"):
        curves = []
        for row in rows.head(3).itertuples():
            time, response = result.curves[row.candidate_id]
            curves.append((f"{strategy} · {row.candidate_id} · escore {row.simulated_score:.3f}",
                           time, response))
        plot_step_responses(curves, output / f"responses-{strategy}.png", steady_state=1.0)
        combined.append(curves[0])
    if combined:
        plot_step_responses(combined, output / "responses-best.png", steady_state=1.0)

    summary = result.measured.groupby("strategy").agg(
        simulated=("candidate_id", "size"), valid=("simulated_score", "count"),
        mean_score=("simulated_score", "mean"), best_score=("simulated_score", "max"),
    )
    summary.to_csv(output / "summary.csv")
    report = {
        "model": str(archive.relative_to(root)), "model_sha256": sha256(archive.read_bytes()).hexdigest(),
        "training_metadata_sha256": sha256(sidecar.read_bytes()).hexdigest(),
        "candidate_seed": args.seed, "dataset_seed": protocol.dataset_seed,
        "candidates": args.candidates, "budget_per_strategy": args.budget,
        "shared_candidate_pool": True, **result.timings,
    }
    (output / "metadata.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string())
    print(json.dumps(result.timings, indent=2))
    print(f"Resultados em {output.relative_to(root)}")


if __name__ == "__main__":
    main()
