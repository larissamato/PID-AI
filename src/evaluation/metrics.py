"""Métricas de regressão e classificação a partir de alvos e predições."""

import numpy as np
from numpy.typing import NDArray

from src.rna.backpropagation import mean_squared_error


def classification_metrics(
    targets: NDArray[np.float64], predictions: NDArray[np.float64]
) -> tuple[dict[str, float], NDArray[np.int64]]:
    true_class = targets.argmax(axis=1)
    predicted_class = predictions.argmax(axis=1)
    confusion = np.zeros((targets.shape[1], targets.shape[1]), dtype=np.int64)
    np.add.at(confusion, (true_class, predicted_class), 1)
    return {
        "mse": mean_squared_error(predictions, targets),
        "accuracy": float(np.mean(true_class == predicted_class)),
    }, confusion


def regression_metrics(
    targets: NDArray[np.float64], predictions: NDArray[np.float64]
) -> dict[str, float | None]:
    desired, predicted = targets.ravel(), predictions.ravel()
    mse = mean_squared_error(predicted, desired)
    correlation = None
    if np.ptp(desired) > 0 and np.ptp(predicted) > 0:
        correlation = float(np.corrcoef(desired, predicted)[0, 1])
    total = float(np.sum((desired - desired.mean()) ** 2))
    determination = 1 - float(np.sum((desired - predicted) ** 2)) / total if total > 0 else None
    return {
        "mse": mse, "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(predicted - desired))), "r": correlation, "r2": determination,
    }


def per_class_metrics(confusion: NDArray[np.int64]) -> dict[str, NDArray]:
    """Calcule medidas por classe, usando NaN quando o denominador for zero."""
    true_positive = np.diag(confusion)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)

    def ratio(numerator, denominator):
        return np.divide(
            numerator, denominator, out=np.full(support.shape, np.nan),
            where=denominator != 0,
        )

    return {
        "support": support,
        "predicted_count": predicted,
        "precision": ratio(true_positive, predicted),
        "recall": ratio(true_positive, support),
        "f1": ratio(2 * true_positive, predicted + support),
    }
