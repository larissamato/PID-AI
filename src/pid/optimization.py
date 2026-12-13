"""Experimento de triagem de ganhos com a RNA de regressão e um controle aleatório."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pandas as pd
from numpy.typing import NDArray

from src.pid.dataset import GAIN_COLUMNS
from src.pid.metrics import ResponseMetrics, analyze_step
from src.pid.simulation import build_closed_loop, build_controller, build_plant, sample_gains
from src.preprocessing.supervised import METRICS, Scaling, effective_target_metrics, weighted_cost
from src.rna.feedforward import FeedforwardNetwork


REPORTED_METRICS = (*METRICS, "itae")


@dataclass(frozen=True)
class ScoreProtocol:
    inputs: Scaling
    metrics: Scaling
    weights: list[float]
    censored_time: float
    dataset_seed: int

    @classmethod
    def from_training(cls, metadata: dict) -> "ScoreProtocol":
        data = metadata["data"]
        preprocessing = data["preprocessing"]
        if (metadata["task"] != "regression" or tuple(data["input_columns"]) != GAIN_COLUMNS
                or tuple(data["target_columns"]) != ("quality_score",)
                or tuple(preprocessing["metric_columns"]) != METRICS
                or data["normalization"]["method"] != "zscore"):
            raise ValueError("Os metadados são incompatíveis com a regressão de qualidade PID")

        def scaling(values: dict, width: int) -> Scaling:
            offset = np.asarray(values["offset"], dtype=float)
            scale = np.asarray(values["scale"], dtype=float)
            if (offset.shape != (width,) or scale.shape != (width,)
                    or not np.isfinite([offset, scale]).all() or np.any(scale <= 0)):
                raise ValueError("Parâmetros de escala inválidos")
            return Scaling(offset, scale)

        return cls(
            scaling(data["normalization"], len(GAIN_COLUMNS)),
            scaling(preprocessing["scalers"]["metric_minmax"], len(METRICS)),
            preprocessing["weights"], preprocessing["censored_time_seconds"], data["dataset_seed"],
        )

    def quality(self, metrics: ResponseMetrics) -> float:
        """Calcule o alvo com pesos, escalas e censura congelados durante o treino."""
        effective, valid = effective_target_metrics(
            [[getattr(metrics, name) for name in METRICS]],
            np.asarray([metrics.settling_status == "settled"]),
            np.asarray([metrics.settling_status == "not_settled"]),
            censored_time=self.censored_time,
        )
        if not valid[0]:
            raise ValueError("Métricas de qualidade indisponíveis")
        return float(1 / (1 + weighted_cost(effective, self.metrics, self.weights)[0]))


@dataclass(frozen=True)
class OptimizationResult:
    candidates: pd.DataFrame
    measured: pd.DataFrame
    curves: dict[str, tuple[NDArray[np.float64], NDArray[np.float64]]]
    timings: dict[str, float]


def select_candidates(predictions: NDArray[np.float64], budget: int, *, seed: int):
    """Selecione os melhores escores e uma amostra uniforme sem reposição."""
    if predictions.ndim != 1 or not np.isfinite(predictions).all():
        raise ValueError("É necessário um vetor de predições finitas")
    if not 1 <= budget <= len(predictions):
        raise ValueError("O orçamento deve estar entre 1 e a quantidade de candidatos")
    ranked = np.argsort(-predictions, kind="stable")[:budget]
    random = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    return {"rna": ranked, "aleatorio": random.choice(len(predictions), budget, replace=False)}


def optimize_pid(
    model: FeedforwardNetwork, protocol: ScoreProtocol, *,
    seed: int = 2027, candidate_count: int = 1000, budget: int = 10,
) -> OptimizationResult:
    """Avalie o mesmo número de controladores por estratégia na janela original."""
    if seed == protocol.dataset_seed:
        raise ValueError("Use uma semente diferente da geração do dataset PID")
    if not 1 <= budget <= candidate_count:
        raise ValueError("O orçamento deve estar entre 1 e a quantidade de candidatos")
    if (model.input_size, model.output_size) != (3, 1):
        raise ValueError("O experimento requer uma rede com três entradas e uma saída")

    gains = sample_gains(seed, candidate_count)
    start = perf_counter()
    predictions = model.predict(protocol.inputs.transform(gains))[:, 0]
    timings = {"inference_batch_seconds": perf_counter() - start}
    selections = select_candidates(predictions, budget, seed=seed)
    candidates = pd.DataFrame(gains, columns=GAIN_COLUMNS)
    candidates.insert(0, "candidate_id", [f"pid-{i:05d}" for i in range(1, len(gains) + 1)])
    candidates["predicted_score"] = predictions
    plant = build_plant()
    records = []
    curves = {}
    for strategy, indices in selections.items():
        candidates[f"selected_{strategy}"] = candidates.index.isin(indices)
        times = []
        for order, index in enumerate(indices, start=1):
            entry = candidates.iloc[index]
            record = {
                "strategy": strategy, "selection_order": order,
                "candidate_id": entry["candidate_id"],
                **{name: entry[name] for name in GAIN_COLUMNS},
                "predicted_score": predictions[index], "simulated_score": None,
                **dict.fromkeys(REPORTED_METRICS),
                "settling_status": "unavailable", "stable": None, "error": None,
            }
            start = perf_counter()
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    system = build_closed_loop(plant, build_controller(*gains[index]))
                    window = analyze_step(system).original
                record.update({name: getattr(window.metrics, name) for name in REPORTED_METRICS})
                record.update(settling_status=window.metrics.settling_status, stable=window.metrics.stable)
                curves[record["candidate_id"]] = (window.time, window.response)
                record["simulated_score"] = protocol.quality(window.metrics)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                record["error"] = f"{type(error).__name__}: {error}"
            record["simulation_seconds"] = perf_counter() - start
            times.append(record["simulation_seconds"])
            records.append(record)
        timings[f"simulation_{strategy}_seconds"] = sum(times)
    return OptimizationResult(candidates, pd.DataFrame(records), curves, timings)
