"""Leitura e análise tabular dos exemplos didáticos fornecidos pelo IFG."""

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class DatasetSpec:
    samples: int
    inputs: tuple[str, ...]
    targets: tuple[str, ...] = ()
    separator: Literal["whitespace", "tab"] = "whitespace"
    decimal: Literal[".", ","] = "."
    one_hot: bool = False


DATASETS = {
    "dados_00.txt": DatasetSpec(
        10, ("x1", "x2", "x3"), separator="tab", decimal=","
    ),
    "supervisionado_1.txt": DatasetSpec(
        18, ("x1", "x2", "x3", "x4"), ("d1", "d2", "d3"), one_hot=True
    ),
    "supervisionado_2.txt": DatasetSpec(20, ("x1", "x2", "x3"), ("d",)),
    "nao_supervisionado.txt": DatasetSpec(15, ("x1", "x2", "x3", "x4")),
}


@dataclass(frozen=True)
class Dataset:
    inputs: pd.DataFrame
    targets: pd.DataFrame | None


@dataclass(frozen=True)
class ValueIssue:
    sample: int
    column: str
    value: str
    kind: Literal["ausente", "inválido"]


def read_txt(
    path: Path,
    *,
    header: bool = True,
    separator: Literal["whitespace", "tab"] = "whitespace",
) -> pd.DataFrame:
    """Leia tokens sem inferir tipos. No modo tab, campos vazios são preservados."""
    if separator not in ("whitespace", "tab"):
        raise ValueError(f"Separador desconhecido: {separator}")
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, start=1):
            line = line.rstrip("\r\n")
            if not line.strip() and not (separator == "tab" and "\t" in line):
                continue
            fields = line.split() if separator == "whitespace" else line.split("\t")
            rows.append((line_number, [field.strip() for field in fields]))

    if not rows:
        raise ValueError(f"{path.name}: arquivo sem registros")

    width = len(rows[0][1])
    columns = rows[0][1] if header else [f"v{i}" for i in range(1, width + 1)]
    if "" in columns or len(set(columns)) != width:
        raise ValueError(f"{path.name}: cabeçalho com nomes vazios ou repetidos")

    records = []
    for line_number, fields in rows[int(header):]:
        if len(fields) != width:
            raise ValueError(
                f"{path.name}: linha {line_number} tem {len(fields)} campos, "
                f"esperados {width}"
            )
        records.append(fields)
    return pd.DataFrame(records, columns=columns, dtype="string")


def parse_numeric(
    frame: pd.DataFrame, *, decimal: Literal[".", ","] = "."
) -> tuple[pd.DataFrame, list[ValueIssue]]:
    """Converta valores finitos e relate problemas por posição de amostra, a partir de 1."""
    if decimal not in (".", ","):
        raise ValueError(f"Separador decimal desconhecido: {decimal}")

    numeric = pd.DataFrame(index=frame.index)
    issues = []
    for column in frame:
        tokens = frame[column].astype("string").str.strip()
        missing = tokens.isna() | tokens.str.casefold().isin(["", "na", "n/a", "nan", "null"])
        normalized = tokens
        if decimal == ",":
            normalized = tokens.mask(tokens.str.contains(".", regex=False)).str.replace(",", ".", regex=False)
        converted = pd.to_numeric(normalized.mask(missing), errors="coerce").astype("float64")
        invalid = ~missing & ~np.isfinite(converted)
        numeric[column] = converted.mask(invalid)

        for position in np.flatnonzero((missing | invalid).to_numpy()):
            issues.append(ValueIssue(
                sample=int(position) + 1,
                column=column,
                value=str(tokens.iloc[position]),
                kind="ausente" if missing.iloc[position] else "inválido",
            ))
    return numeric, issues


def validate_dimensions(frame: pd.DataFrame, spec: DatasetSpec) -> None:
    """Confirme as dimensões e a ordem das colunas declaradas no esquema."""
    columns = spec.inputs + spec.targets
    expected = (spec.samples, len(columns))
    if frame.shape != expected:
        raise ValueError(f"Dimensões {frame.shape}, esperadas {expected}")
    if tuple(frame.columns) != columns:
        raise ValueError(f"Colunas {tuple(frame.columns)}, esperadas {columns}")


def split_inputs_targets(
    frame: pd.DataFrame, spec: DatasetSpec
) -> Dataset:
    """Separe as colunas declaradas no esquema. Sem alvos, retorne None."""
    inputs = frame.loc[:, list(spec.inputs)].copy()
    targets = frame.loc[:, list(spec.targets)].copy() if spec.targets else None
    return Dataset(inputs, targets)


def load_dataset(path: Path, spec: DatasetSpec) -> Dataset:
    """Leia e valide um dataset antes de disponibilizá-lo para análise."""
    tokens = read_txt(path, separator=spec.separator)
    validate_dimensions(tokens, spec)
    numeric, issues = parse_numeric(tokens, decimal=spec.decimal)
    if issues:
        details = "\n".join(
            f"amostra {issue.sample}, coluna {issue.column}: {issue.kind} ({issue.value!r})"
            for issue in issues
        )
        raise ValueError(f"{path.name}: problemas nos valores\n{details}")

    dataset = split_inputs_targets(numeric, spec)
    targets = dataset.targets
    if spec.one_hot and targets is not None:
        valid = targets.isin([0, 1]).all(axis=1) & targets.sum(axis=1).eq(1)
        if not valid.all():
            positions = (np.flatnonzero(~valid.to_numpy()) + 1).tolist()
            raise ValueError(f"{path.name}: alvo one-hot inválido nas amostras {positions}")
    return dataset


def duplicate_groups(frame: pd.DataFrame) -> list[tuple[int, ...]]:
    """Agrupe linhas iguais em ordem de ocorrência com posições a partir de 1."""
    groups = frame.groupby(list(frame.columns), sort=False, dropna=False).indices
    return [
        tuple(int(position) + 1 for position in group)
        for group in groups.values()
        if len(group) > 1
    ]


def descriptive_statistics(frame: pd.DataFrame) -> pd.DataFrame:
    """Calcule as estatísticas descritivas por coluna numérica."""
    return frame.describe().T


def correlation_matrix(frame: pd.DataFrame) -> pd.DataFrame:
    """Calcule a correlação de Pearson por pares de colunas."""
    return frame.corr(method="pearson")
