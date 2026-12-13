"""Geração reproduzível do banco de respostas ao degrau do PID."""

from dataclasses import asdict, dataclass, fields
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import control
import numpy as np
import pandas as pd
import scipy
from numpy.typing import NDArray

from src.pid.metrics import ResponseMetrics, calculate_metrics
from src.pid.simulation import (
    build_closed_loop,
    build_controller,
    build_plant,
    sample_gains,
    simulate_step,
    steady_state_gain,
    system_poles,
    time_grid,
)


DatasetMode = Literal["quick", "full"]
SAMPLE_COUNTS = {"quick": 20, "full": 1000}
GAIN_COLUMNS = ("kp", "ki", "kd")
CSV_NAME = "pid_dataset.csv"
CURVES_NAME = "pid_curves.npz"
EXAMPLE_COUNT = 4

METRIC_COLUMNS = tuple(field.name for field in fields(ResponseMetrics) if field.name != "stable")
POLE_COLUMNS = tuple(f"pole_{i}_{part}" for i in range(1, 4) for part in ("real", "imag"))


@dataclass(frozen=True)
class DatasetSummary:
    table: pd.DataFrame
    examples: list[tuple[str, NDArray[np.float64], NDArray[np.float64]]]


def generate_dataset(
    processed_root: Path, *, mode: DatasetMode, seed: int,
    on_sample: Callable[[int, int], None] | None = None,
) -> DatasetSummary:
    """Grave CSV e NPZ. O modo quick escreve somente no subdiretório quick."""
    count = SAMPLE_COUNTS[mode]
    gains = sample_gains(seed, count)
    destination = processed_root / "quick" if mode == "quick" else processed_root
    destination.mkdir(parents=True, exist_ok=True)
    time = time_grid()
    plant = build_plant()
    ids = [f"{mode}-{i:04d}" for i in range(1, count + 1)]
    examples = []
    records = []

    with TemporaryDirectory(prefix=".pid-", dir=destination) as temporary:
        staging = Path(temporary)
        responses = np.lib.format.open_memmap(
            staging / "responses.npy", mode="w+", dtype=np.float64, shape=(count, time.size)
        )
        for index, (sample_id, (kp, ki, kd)) in enumerate(zip(ids, gains)):
            record = {
                "sample_id": sample_id, "seed": seed,
                "kp": kp, "ki": ki, "kd": kd,
                **dict.fromkeys(METRIC_COLUMNS + POLE_COLUMNS),
                "stable": None, "settling_status": "unavailable",
                "settled_within_6s": None, "numerical_failure": None,
            }
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    system = build_closed_loop(plant, build_controller(kp, ki, kd))
                    poles = np.sort_complex(system_poles(system))
                    if poles.shape != (3,) or not np.isfinite(poles).all():
                        raise FloatingPointError("Polos inválidos para a malha cúbica")
                    for i, pole in enumerate(poles, start=1):
                        record[f"pole_{i}_real"] = pole.real
                        record[f"pole_{i}_imag"] = pole.imag
                    stable = bool(np.all(poles.real < 0))
                    record["stable"] = stable
                    regime = steady_state_gain(system) if stable else None
                    _, response = simulate_step(system, time)
                    metrics = calculate_metrics(time, response, steady_state=regime, stable=stable)
                    values = asdict(metrics)
                    if not all(np.isfinite(value) for value in values.values() if value is not None):
                        raise FloatingPointError("Métrica não finita")
            except (FloatingPointError, ValueError, OverflowError, np.linalg.LinAlgError) as error:
                record["numerical_failure"] = f"{type(error).__name__}: {error}"
                responses[index] = np.nan
            else:
                record.update(values)
                status = metrics.settling_status
                record["settling_status"] = status
                if status != "unavailable":
                    record["settled_within_6s"] = status == "settled"
                responses[index] = response
                if len(examples) < EXAMPLE_COUNT:
                    label = f"{sample_id} (Kp={kp:.3g}, Ki={ki:.3g}, Kd={kd:.3g})"
                    examples.append((label, time, response.copy()))
            records.append(record)
            if on_sample is not None:
                on_sample(index + 1, count)

        table = pd.DataFrame.from_records(records)
        table.to_csv(staging / CSV_NAME, index=False)
        responses.flush()
        np.savez_compressed(
            staging / CURVES_NAME,
            time=time, responses=responses, sample_ids=np.asarray(ids),
            mode=mode, seed=str(seed),
            numpy_version=np.__version__, scipy_version=scipy.__version__,
            control_version=control.__version__,
        )
        del responses
        (staging / CURVES_NAME).replace(destination / CURVES_NAME)
        (staging / CSV_NAME).replace(destination / CSV_NAME)

    return DatasetSummary(table, examples)
