import numpy as np
import pandas as pd
import pytest

from src.pid import dataset
from src.pid.simulation import GAIN_MAX, GAIN_MIN, sample_gains, time_grid


@pytest.fixture
def short_simulation(monkeypatch):
    """Use uma grade reduzida para testar a persistência nos dois modos."""
    time = np.linspace(0, 6, 61)
    monkeypatch.setattr(dataset, "time_grid", lambda: time)

    def simulate(system, time):
        slowest_pole = np.max(dataset.system_poles(system).real)
        return time, 1 - np.exp(slowest_pole * time)

    monkeypatch.setattr(dataset, "simulate_step", simulate)
    return time


@pytest.mark.parametrize(("mode", "count"), [("quick", 20), ("full", 1000)])
def test_archive_and_table_integrity(tmp_path, short_simulation, mode, count):
    summary = dataset.generate_dataset(tmp_path, mode=mode, seed=17)
    directory = tmp_path / "quick" if mode == "quick" else tmp_path
    table = pd.read_csv(directory / dataset.CSV_NAME)
    gains = table.loc[:, list(dataset.GAIN_COLUMNS)].to_numpy()
    assert len(table) == count and table["sample_id"].is_unique
    assert table["seed"].eq(17).all()
    assert np.all(gains >= GAIN_MIN) and np.all(gains <= GAIN_MAX)
    np.testing.assert_allclose(gains, sample_gains(17, count), rtol=1e-14)
    assert table["numerical_failure"].isna().all()
    assert table["stable"].all()
    assert (table[["pole_1_real", "pole_2_real", "pole_3_real"]] < 0).all().all()
    assert set(table["settling_status"]) <= {"settled", "not_settled"}
    assert table["settled_within_6s"].equals(table["settling_time"].notna())
    np.testing.assert_allclose(table["steady_state_value"], 1, rtol=0, atol=1e-14)
    np.testing.assert_allclose(table["steady_state_error"], 0, rtol=0, atol=1e-14)
    assert len(summary.examples) == 4

    with np.load(directory / dataset.CURVES_NAME, allow_pickle=False) as archive:
        assert archive["mode"].item() == mode
        assert archive["seed"].item() == "17"
        np.testing.assert_array_equal(archive["time"], short_simulation)
        np.testing.assert_array_equal(archive["sample_ids"], table["sample_id"].to_numpy())
        responses = archive["responses"]
        assert responses.shape == (count, len(short_simulation))
        assert responses.dtype == np.float64
        np.testing.assert_array_equal(responses[:, 0], 0)
        np.testing.assert_allclose(responses.max(axis=1), table["maximum_amplitude"])
        np.testing.assert_array_equal(responses[0], summary.examples[0][2])


def test_reproducibility_and_quick_isolation(tmp_path, short_simulation):
    # Dois artefatos oficiais existentes devem permanecer intocados.
    for filename in (dataset.CSV_NAME, dataset.CURVES_NAME):
        (tmp_path / filename).write_bytes(b"official")

    for root in (tmp_path, tmp_path / "repeat"):
        dataset.generate_dataset(root, mode="quick", seed=42)

    first = tmp_path / "quick"
    repeat = tmp_path / "repeat" / "quick"
    assert (first / dataset.CSV_NAME).read_bytes() == (repeat / dataset.CSV_NAME).read_bytes()
    with (
        np.load(first / dataset.CURVES_NAME, allow_pickle=False) as a,
        np.load(repeat / dataset.CURVES_NAME, allow_pickle=False) as b,
    ):
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
    for filename in (dataset.CSV_NAME, dataset.CURVES_NAME):
        assert (tmp_path / filename).read_bytes() == b"official"


def test_failure_keeps_id_and_row_alignment(tmp_path, short_simulation, monkeypatch):
    simulate = dataset.simulate_step
    calls = 0

    def simulate_with_failure(system, time):
        nonlocal calls
        calls += 1
        if calls == 2:
            return time, np.full_like(time, np.nan)
        return simulate(system, time)

    monkeypatch.setattr(dataset, "simulate_step", simulate_with_failure)
    dataset.generate_dataset(tmp_path, mode="quick", seed=42)
    directory = tmp_path / "quick"
    table = pd.read_csv(directory / dataset.CSV_NAME)
    failed = table.iloc[1]
    assert failed["sample_id"] == "quick-0002"
    assert failed["stable"]
    assert failed["settling_status"] == "unavailable"
    assert pd.isna(failed["settled_within_6s"])
    assert pd.isna(failed["iae"])
    assert "valores finitos" in failed["numerical_failure"]
    assert table["numerical_failure"].notna().sum() == 1

    with np.load(directory / dataset.CURVES_NAME, allow_pickle=False) as archive:
        responses = archive["responses"]
        assert archive["sample_ids"][1] == failed["sample_id"]
        assert np.isnan(responses[1]).all()
        assert np.isfinite(responses[[0, 2]]).all()
    assert len(table) == 20


def test_original_time_grid_size():
    grid = time_grid()
    assert grid.shape == (60_001,)
    assert grid[0] == 0 and grid[-1] == 6


def test_plot_distribution_for_regime_with_roundoff(tmp_path):
    from src.visualization.datasets import has_variation, plot_distributions

    frame = pd.DataFrame({"steady_state_value": [np.nextafter(1.0, 0.0), 1.0, 1.0]})
    assert not has_variation(frame["steady_state_value"])
    output = tmp_path / "distribution.png"
    plot_distributions(frame, output)
    assert output.read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
