import numpy as np
import pandas as pd
import pytest

from src.preprocessing.supervised import (
    CENSORED_TIME,
    DEFAULT_WEIGHTS,
    METRICS,
    fit_scaling,
    prepare_supervised,
    split_assignments,
    weighted_cost,
)


@pytest.fixture
def table():
    size = 1000
    sequence = np.arange(size, dtype=float)
    return pd.DataFrame({
        "sample_id": [f"full-{i:04d}" for i in range(size)],
        "kp": 0.5 + 49.5 * sequence / size,
        "ki": 0.2 + 9.8 * sequence / size,
        "kd": 0.1 + 4.9 * sequence / size,
        "rise_time": 0.25 + sequence / size,
        "settling_time": 2 + sequence / size,
        "overshoot_percent": 4 + sequence / size,
        "iae": 1 + sequence / size,
        "settling_status": "settled",
        "numerical_failure": None,
        "stable": True,
    })


def test_exact_disjoint_partitions_and_seed(table):
    ids = table["sample_id"]
    first = split_assignments(ids, seed=42)
    assert dict(pd.Series(first).value_counts()) == {
        "train": 700, "validation": 150, "test": 150,
    }
    np.testing.assert_array_equal(first, split_assignments(ids, seed=42))
    np.testing.assert_array_equal(first, split_assignments(ids.iloc[::-1], seed=42)[::-1])
    assert not np.array_equal(first, split_assignments(ids, seed=14))


@pytest.mark.parametrize(("method", "expected"), [
    ("minmax", [[0, 0], [1, 0]]), ("zscore", [[-1, 0], [1, 0]]),
])
def test_input_scaling_and_constant_column(method, expected):
    train = [[2, 5], [4, 5]]
    scaling = fit_scaling(train, method)
    np.testing.assert_allclose(scaling.transform(train), expected)
    assert scaling.transform([[8, 5]])[0, 0] > 1
    constant = np.full((17, 1), 0.1)
    np.testing.assert_array_equal(fit_scaling(constant, method).transform(constant), 0)


def test_held_out_features_targets_and_class_do_not_affect_training_fits(table):
    prepared = prepare_supervised(table, seed=51, adequate_percentile=63)
    held_out = prepared.splits["split"].ne("train").to_numpy()
    changed = table.copy()
    changed.loc[held_out, ["kp", "ki", "kd"]] = 1000.0
    changed.loc[held_out, ["rise_time", "overshoot_percent", "iae"]] = 1e10
    changed.loc[held_out, "settling_time"] = np.nan
    changed.loc[held_out, "settling_status"] = "not_settled"
    updated = prepare_supervised(changed, seed=51, adequate_percentile=63)

    for name in ("minmax", "zscore", "metric_scaling"):
        np.testing.assert_array_equal(getattr(prepared, name).offset, getattr(updated, name).offset)
        np.testing.assert_array_equal(getattr(prepared, name).scale, getattr(updated, name).scale)
    assert updated.adequate_cost_limit == prepared.adequate_cost_limit
    pd.testing.assert_frame_equal(prepared.splits, updated.splits)
    original_train = prepared.supervised.query("split == 'train'")
    pd.testing.assert_frame_equal(original_train, updated.supervised.query("split == 'train'"))
    assert prepared.adequate_cost_limit == pytest.approx(
        np.percentile(original_train["quality_cost"], 63)
    )
    assert updated.supervised.loc[held_out, "quality_score"].between(0, 1).all()
    assert updated.supervised.loc[held_out, "class_inadequado"].eq(1).all()
    assert set(METRICS).isdisjoint(updated.supervised.columns)


def test_weighted_cost_and_clipping():
    train = np.array([[1, 3, 1, 1], [2, 6, 5, 2]])
    scale = fit_scaling(train, "minmax")
    values = [[-100, 100, 3, 1], [1e100] * 4, [-1e100] * 4, [1, 3, 5, 2]]
    costs = weighted_cost(values, scale)
    np.testing.assert_allclose(costs, [0.35 + 0.25 / 2, 1, 0, 0.25 + 0.15])
    scores = 1 / (1 + costs)
    assert np.all((scores >= 0) & (scores <= 1))
    assert sum(DEFAULT_WEIGHTS) == 1


def test_censored_times_and_ineligible_rows_keep_ids(table):
    train_indices = np.flatnonzero(split_assignments(table["sample_id"], seed=42) == "train")
    censored, failed, missing_iae = train_indices[:3]
    table.loc[censored, ["rise_time", "settling_time"]] = np.nan
    table.loc[censored, "settling_status"] = "not_settled"
    table.loc[failed, "numerical_failure"] = "FloatingPointError"
    table.loc[missing_iae, "iae"] = np.nan
    prepared = prepare_supervised(table, adequate_percentile=100)

    assert len(prepared.splits) == 1000
    assert not prepared.splits.loc[[failed, missing_iae], "usable"].any()
    assert prepared.splits.loc[censored, "usable"]
    np.testing.assert_allclose(
        (prepared.metric_scaling.offset + prepared.metric_scaling.scale)[:2],
        [CENSORED_TIME, CENSORED_TIME],
    )
    supervised = prepared.supervised.set_index("sample_id")
    assert table.loc[failed, "sample_id"] not in supervised.index
    assert table.loc[missing_iae, "sample_id"] not in supervised.index
    assert supervised.loc[table.loc[censored, "sample_id"], "class_inadequado"] == 1
    assert (supervised[["class_adequado", "class_inadequado"]].sum(axis=1) == 1).all()


def test_class_percentile_is_configurable_and_includes_cutoff(table):
    strict = prepare_supervised(table, adequate_percentile=0)
    broad = prepare_supervised(table, adequate_percentile=100)
    assert strict.adequate_cost_limit < broad.adequate_cost_limit
    ties = strict.supervised["quality_cost"].eq(strict.adequate_cost_limit)
    assert ties.any() and strict.supervised.loc[ties, "class_adequado"].eq(1).all()
    assert broad.supervised["class_adequado"].sum() > strict.supervised["class_adequado"].sum()


def test_invalid_duplicate_id_and_missing_training(table):
    table.loc[1, "sample_id"] = table.loc[0, "sample_id"]
    with pytest.raises(ValueError, match="identificadores únicos"):
        prepare_supervised(table)
    table.loc[1, "sample_id"] = "new-id"
    table["iae"] = np.nan
    with pytest.raises(ValueError, match="Nenhum exemplar de treino"):
        prepare_supervised(table)
