"""Verificações dos artefatos reais quando o banco foi gerado no workspace."""

from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
import pytest

from src.pid.metrics import calculate_metrics
from src.pid.simulation import GAIN_MAX, GAIN_MIN, sample_gains, time_grid
from src.preprocessing.supervised import prepare_supervised


ROOT = Path(__file__).resolve().parents[1]


def test_original_statement_hash():
    assert sha256((ROOT / "docs/enunciado.pdf").read_bytes()).hexdigest() == (
        "9a77132347eb27742f9a57f51f1295852fa1f316649e37be1f6b3f7049f7e5e3"
    )


@pytest.mark.parametrize(("mode", "count"), [("full", 1000), ("quick", 20)])
def test_dataset_archives_and_preprocessing(mode, count):
    directory = ROOT / "data" / "processed"
    if mode == "quick":
        directory /= "quick"
    source = directory / "pid_dataset.csv"
    path = directory / "pid_curves.npz"
    supervised = directory / "supervised"
    if not all(file.exists() for file in (source, path, supervised / "preprocessing.json")):
        pytest.skip(f"Artefatos {mode} ainda não foram gerados")

    table = pd.read_csv(source)
    assert len(table) == count and table["sample_id"].is_unique
    assert table["seed"].nunique() == 1 and table["numerical_failure"].isna().all()
    assert table["stable"].all()
    gain = table[["kp", "ki", "kd"]].to_numpy()
    np.testing.assert_array_equal(gain, sample_gains(int(table["seed"].iloc[0]), count))
    assert np.all(gain >= GAIN_MIN) and np.all(gain <= GAIN_MAX)
    real_poles = table[["pole_1_real", "pole_2_real", "pole_3_real"]].to_numpy()
    imag_poles = table[["pole_1_imag", "pole_2_imag", "pole_3_imag"]].to_numpy()
    assert (real_poles < 0).all()
    for (kp, ki, kd), poles in zip(gain, real_poles + 1j * imag_poles):
        np.testing.assert_allclose(np.poly(poles), [1, 5 + kd, 3 + kp, ki], atol=1e-11)

    with np.load(path, allow_pickle=False) as archive:
        assert archive["mode"].item() == mode
        assert int(archive["seed"].item()) == table["seed"].iloc[0]
        time = archive["time"]
        np.testing.assert_array_equal(time, time_grid())
        np.testing.assert_array_equal(archive["sample_ids"], table["sample_id"].to_numpy())
    # Leia o membro comprimido integralmente, uma curva de cada vez.
    with ZipFile(path) as archive, archive.open("responses.npy") as stream:
        version = np.lib.format.read_magic(stream)
        assert version == (1, 0)
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        assert shape == (count, len(time)) and not fortran and dtype.kind == "f" and dtype.itemsize == 8
        for row in table.itertuples():
            response = np.frombuffer(stream.read(len(time) * dtype.itemsize), dtype=dtype)
            assert response.shape == time.shape
            metrics = calculate_metrics(time, response, steady_state=row.steady_state_value, stable=True)
            assert metrics.settling_status == row.settling_status
            for name in ("rise_time", "settling_time", "peak_time", "maximum_amplitude",
                         "overshoot_percent", "iae", "ise", "itae", "time_to_one_percent",
                         "steady_state_error"):
                expected = getattr(metrics, name)
                actual = getattr(row, name)
                assert pd.isna(actual) if expected is None else actual == pytest.approx(expected)
        assert not stream.read(1)

    metadata = json.loads((supervised / "preprocessing.json").read_text())
    assert metadata["source_sha256"] == sha256(source.read_bytes()).hexdigest()
    result = prepare_supervised(table, seed=metadata["split_seed"], weights=metadata["weights"],
                                adequate_percentile=metadata["adequate_percentile"])
    saved_splits = pd.read_csv(supervised / "splits.csv")
    pd.testing.assert_frame_equal(result.splits, saved_splits, check_dtype=False)
    assert saved_splits["split"].value_counts().to_dict() == {
        "train": count * 70 // 100, "validation": count * 15 // 100, "test": count * 15 // 100,
    }
    saved_targets = pd.read_csv(supervised / "pid_supervised.csv")
    pd.testing.assert_frame_equal(result.supervised, saved_targets, check_dtype=False)
