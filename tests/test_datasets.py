from hashlib import sha256
from pathlib import Path

import pandas as pd
import pytest

from src.preprocessing.datasets import (
    DATASETS,
    DatasetSpec,
    correlation_matrix,
    descriptive_statistics,
    duplicate_groups,
    load_dataset,
    parse_numeric,
    read_txt,
    validate_dimensions,
)


RAW = Path(__file__).resolve().parents[1] / "data" / "raw"


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("PID.m", "478e4dbfff3ac27638cb459757ca987dd746cf5c4d3311ecade86b118a3a5ad0"),
        ("dados_00.txt", "923d90c794a7aa07114c77dcac7abddf293c18cd8a2cccd74eace7901a363db1"),
        ("nao_supervisionado.txt", "ee3adbf99a4decfe34fb897341e9642445063d188ecc90f3ebc0878a5c1757b2"),
        ("supervisionado_1.txt", "6a135432ddfb5dc423fa10de1f1ca94375f36f5afa713eb26ce9bd0f015d2828"),
        ("supervisionado_2.txt", "5b001cd7a7d1b2199719eb495c6a8f74b33b614de22aa94825b6ceee6199721a"),
    ],
)
def test_raw_file_integrity(filename, expected):
    assert sha256((RAW / filename).read_bytes()).hexdigest() == expected


@pytest.mark.parametrize(
    ("filename", "input_shape", "target_shape", "first_input"),
    [
        ("dados_00.txt", (10, 3), None, -0.3665),
        ("supervisionado_1.txt", (18, 4), (18, 3), 0.8622),
        ("supervisionado_2.txt", (20, 3), (20, 1), 0.0611),
        ("nao_supervisionado.txt", (15, 4), None, 0.9694),
    ],
)
def test_original_dataset(filename, input_shape, target_shape, first_input):
    dataset = load_dataset(RAW / filename, DATASETS[filename])
    assert dataset.inputs.shape == input_shape
    assert dataset.inputs.iloc[0, 0] == pytest.approx(first_input)
    assert not dataset.inputs.isna().any().any()
    if target_shape is None:
        assert dataset.targets is None
    else:
        assert dataset.targets.shape == target_shape
        assert not dataset.targets.isna().any().any()


def test_target_values_and_encoding():
    classification = load_dataset(RAW / "supervisionado_1.txt", DATASETS["supervisionado_1.txt"])
    assert classification.targets.isin([0, 1]).all().all()
    assert classification.targets.sum(axis=1).eq(1).all()
    assert classification.targets.iloc[0].tolist() == [0.0, 0.0, 1.0]
    regression = load_dataset(RAW / "supervisionado_2.txt", DATASETS["supervisionado_2.txt"])
    assert regression.targets.iloc[0, 0] == pytest.approx(0.4831)


def test_duplicate_samples_keep_both_rows():
    name = "nao_supervisionado.txt"
    inputs = load_dataset(RAW / name, DATASETS[name]).inputs
    assert duplicate_groups(inputs) == [(10, 14)]
    assert len(inputs) == 15
    pd.testing.assert_series_equal(inputs.iloc[9], inputs.iloc[13], check_names=False)


def test_read_headerless_whitespace(tmp_path):
    path = tmp_path / "example.txt"
    path.write_text("1\t 2.5\n\n3  4.5\n", encoding="utf-8")
    frame, issues = parse_numeric(read_txt(path, header=False))
    assert not issues
    assert list(frame) == ["v1", "v2"]
    assert frame.to_numpy().tolist() == [[1, 2.5], [3, 4.5]]


def test_identify_missing_and_invalid_values(tmp_path):
    path = tmp_path / "example.txt"
    path.write_text("x1\tx2\n1,25\t\ninf\tNA\ntexto\t2,50\n1.2\t3\n", encoding="utf-8")
    frame, issues = parse_numeric(read_txt(path, separator="tab"), decimal=",")
    assert frame.loc[0, "x1"] == pytest.approx(1.25)
    assert frame.loc[2, "x2"] == pytest.approx(2.50)
    assert {(issue.sample, issue.column, issue.kind) for issue in issues} == {
        (1, "x2", "ausente"), (2, "x2", "ausente"),
        (2, "x1", "inválido"), (3, "x1", "inválido"), (4, "x1", "inválido"),
    }
    with pytest.raises(ValueError, match="amostra 1, coluna x2: ausente"):
        load_dataset(path, DatasetSpec(4, ("x1", "x2"), separator="tab", decimal=","))


@pytest.mark.parametrize(
    ("contents", "error"),
    [("x1 x1\n1 2\n", "cabeçalho"), ("x1 x2\n1\n", "linha 2 tem 1 campos")],
)
def test_reject_malformed_text(tmp_path, contents, error):
    path = tmp_path / "example.txt"
    path.write_text(contents, encoding="utf-8")
    with pytest.raises(ValueError, match=error):
        read_txt(path)


def test_validate_dimensions_and_column_order():
    frame = pd.DataFrame({"x1": [1], "x2": [2]})
    with pytest.raises(ValueError, match="Dimensões"):
        validate_dimensions(frame, DatasetSpec(2, ("x1", "x2")))
    with pytest.raises(ValueError, match="Colunas"):
        validate_dimensions(frame, DatasetSpec(1, ("x2", "x1")))


def test_reject_invalid_one_hot(tmp_path):
    path = tmp_path / "example.txt"
    path.write_text("x d1 d2\n2 1 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match=r"one-hot inválido nas amostras \[1\]"):
        load_dataset(path, DatasetSpec(1, ("x",), ("d1", "d2"), one_hot=True))


def test_descriptive_statistics_and_pearson_correlation():
    frame = pd.DataFrame({"a": [1, 2, 3], "b": [6, 4, 2], "constant": [1, 1, 1]})
    statistics = descriptive_statistics(frame)
    correlation = correlation_matrix(frame)
    assert statistics.loc["a", "count"] == 3
    assert statistics.loc["a", "mean"] == pytest.approx(2)
    assert correlation.loc["a", "b"] == pytest.approx(-1)
    assert pd.isna(correlation.loc["a", "constant"])
