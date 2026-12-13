"""Preparação supervisionada com parâmetros ajustados somente no treino."""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from src.pid.dataset import GAIN_COLUMNS
from src.pid.simulation import HORIZON_SECONDS


METRICS = ("rise_time", "settling_time", "overshoot_percent", "iae")
DEFAULT_WEIGHTS = (0.25, 0.35, 0.25, 0.15)
SPLITS = ("train", "validation", "test")
CLASSES = ("adequado", "inadequado")
CENSORED_TIME = HORIZON_SECONDS + 1.0


@dataclass(frozen=True)
class Scaling:
    offset: NDArray[np.float64]
    scale: NDArray[np.float64]

    def transform(self, values: ArrayLike) -> NDArray[np.float64]:
        return (np.asarray(values, dtype=float) - self.offset) / self.scale


def fit_scaling(
    training: ArrayLike, method: Literal["minmax", "zscore"]
) -> Scaling:
    """Ajuste a escala por coluna em uma matriz finita de treino."""
    values = np.asarray(training, dtype=float)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("O ajuste requer uma matriz de treino finita e não vazia")

    minimum = values.min(axis=0)
    spread = values.max(axis=0) - minimum
    if method == "minmax":
        offset = minimum
        scale = spread
    elif method == "zscore":
        offset = np.where(spread == 0, minimum, values.mean(axis=0))
        scale = values.std(axis=0, ddof=0)
    else:
        raise ValueError(f"Método de escala desconhecido: {method}")

    return Scaling(offset, np.where((spread == 0) | (scale == 0), 1.0, scale))


def split_assignments(sample_ids: ArrayLike, *, seed: int) -> NDArray[np.str_]:
    """Divida identificadores únicos em 70/15/15, independentemente da ordem do CSV."""
    ids = np.asarray(sample_ids, dtype=str)
    if ids.ndim != 1 or not ids.size or len(set(ids)) != ids.size:
        raise ValueError("A divisão requer identificadores únicos")
    permutation = np.random.default_rng(seed).permutation(np.argsort(ids))
    train_end = len(ids) * 70 // 100
    validation_end = train_end + len(ids) * 15 // 100
    assignments = np.empty(len(ids), dtype="U10")
    for rows, name in zip(np.split(permutation, [train_end, validation_end]), SPLITS):
        assignments[rows] = name
    return assignments


@dataclass(frozen=True)
class PreparedDataset:
    splits: pd.DataFrame
    supervised: pd.DataFrame
    minmax: Scaling
    zscore: Scaling
    metric_scaling: Scaling
    adequate_cost_limit: float


def _nonnegative_weights(weights: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(weights, dtype=float)
    if values.shape != (len(METRICS),) or not np.isfinite(values).all():
        raise ValueError("Informe um peso finito para cada métrica")
    if np.any(values < 0) or not np.isclose(values.sum(), 1, rtol=0, atol=1e-12):
        raise ValueError("Os pesos devem ser não negativos e somar 1")
    return values


def weighted_cost(
    metrics: ArrayLike, scaling: Scaling, weights: ArrayLike = DEFAULT_WEIGHTS
) -> NDArray[np.float64]:
    """Combine métricas Min-Max truncadas ao intervalo [0, 1]."""
    normalized = np.clip(scaling.transform(metrics), 0, 1)
    return normalized @ _nonnegative_weights(weights)


def effective_target_metrics(
    metrics: ArrayLike, settled: NDArray[np.bool_], not_settled: NDArray[np.bool_],
    *, censored_time: float = CENSORED_TIME,
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    """Aplique a convenção de censura e identifique métricas aptas para o escore."""
    values = np.array(metrics, dtype=float, copy=True)
    missing_settling = np.isnan(values[:, 1])
    consistent = (settled & (values[:, 1] <= HORIZON_SECONDS)) | (not_settled & missing_settling)
    values[not_settled & np.isnan(values[:, 0]), 0] = censored_time
    values[not_settled & missing_settling, 1] = censored_time
    return values, consistent & np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)


def prepare_supervised(
    table: pd.DataFrame,
    *,
    seed: int = 42,
    weights: ArrayLike = DEFAULT_WEIGHTS,
    adequate_percentile: float = 50.0,
) -> PreparedDataset:
    """Atribua partições e ajuste escalas e critério de classe sem observar o teste."""
    if not 0 <= adequate_percentile <= 100:
        raise ValueError("O percentil deve estar entre 0 e 100")
    required = {"sample_id", "settling_status", "numerical_failure", *GAIN_COLUMNS, *METRICS}
    missing = required.difference(table.columns)
    if missing:
        raise ValueError(f"Colunas ausentes no dataset PID: {', '.join(sorted(missing))}")
    ids = table["sample_id"].astype("string").str.strip()
    if ids.isna().any() or ids.eq("").any():
        raise ValueError("Todos os exemplares devem ter um identificador")
    assignments = split_assignments(ids.to_numpy(), seed=seed)

    gains = table.loc[:, list(GAIN_COLUMNS)].to_numpy(dtype=float)
    metrics = table.loc[:, list(METRICS)].to_numpy(dtype=float)
    settled = table["settling_status"].eq("settled").fillna(False).to_numpy(dtype=bool)
    not_settled = table["settling_status"].eq("not_settled").fillna(False).to_numpy(dtype=bool)
    failed = table["numerical_failure"].astype("string").fillna("").str.strip().ne("").to_numpy()
    metrics, metrics_usable = effective_target_metrics(metrics, settled, not_settled)
    usable = ~failed & metrics_usable & np.isfinite(gains).all(axis=1)
    training = (assignments == "train") & usable
    if not training.any():
        raise ValueError("Nenhum exemplar de treino está apto à preparação supervisionada")

    minmax = fit_scaling(gains[training], "minmax")
    zscore = fit_scaling(gains[training], "zscore")
    metric_scaling = fit_scaling(metrics[training], "minmax")
    training_cost = weighted_cost(metrics[training], metric_scaling, weights)
    cost_limit = float(np.percentile(training_cost, adequate_percentile))

    cost = weighted_cost(metrics[usable], metric_scaling, weights)
    adequate = settled[usable] & (cost <= cost_limit)
    split_table = pd.DataFrame(
        {"sample_id": ids.to_numpy(), "split": assignments, "usable": usable}
    )
    supervised = split_table.loc[usable, ["sample_id", "split"]].reset_index(drop=True)
    for name, transform in (("minmax", minmax), ("zscore", zscore)):
        supervised[[f"{gain}_{name}" for gain in GAIN_COLUMNS]] = transform.transform(gains[usable])
    supervised["quality_cost"] = cost
    supervised["quality_score"] = 1 / (1 + cost)
    supervised[f"class_{CLASSES[0]}"] = adequate.astype(int)
    supervised[f"class_{CLASSES[1]}"] = (~adequate).astype(int)
    return PreparedDataset(split_table, supervised, minmax, zscore, metric_scaling, cost_limit)
