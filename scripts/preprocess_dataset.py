"""Prepare as partições e os alvos do dataset principal do PID."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.pid.dataset import CSV_NAME, GAIN_COLUMNS, SAMPLE_COUNTS
from src.preprocessing.supervised import (
    CENSORED_TIME,
    CLASSES,
    DEFAULT_WEIGHTS,
    METRICS,
    SPLITS,
    prepare_supervised,
)
from src.visualization.datasets import plot_supervised_targets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=SAMPLE_COUNTS, default="full")
    parser.add_argument("--seed", type=int, default=42, help="semente da divisão")
    parser.add_argument("--adequate-percentile", type=float, default=50.0)
    args = parser.parse_args()

    root = Path(__file__).resolve().parents[1]
    processed = root / "data" / "processed"
    if args.mode == "quick":
        processed /= "quick"
    source = processed / CSV_NAME
    if not source.exists():
        target = "dataset-quick" if args.mode == "quick" else "dataset"
        parser.error(f"{source.relative_to(root)} ausente. Gere o CSV com make {target}.")
    source_bytes = source.read_bytes()
    table = pd.read_csv(BytesIO(source_bytes))
    if len(table) != SAMPLE_COUNTS[args.mode]:
        parser.error(f"O modo {args.mode} requer exatamente {SAMPLE_COUNTS[args.mode]} exemplares.")
    prepared = prepare_supervised(
        table, seed=args.seed, adequate_percentile=args.adequate_percentile
    )

    output = processed / "supervised"
    output.mkdir(parents=True, exist_ok=True)
    prepared.splits.to_csv(output / "splits.csv", index=False)
    prepared.supervised.to_csv(output / "pid_supervised.csv", index=False)
    scalers = {
        name: {"offset": scaling.offset.tolist(), "scale": scaling.scale.tolist()}
        for name, scaling in (
            ("input_minmax", prepared.minmax),
            ("input_zscore", prepared.zscore),
            ("metric_minmax", prepared.metric_scaling),
        )
    }
    metadata = {
        "mode": args.mode,
        "split_seed": args.seed,
        "source_sha256": sha256(source_bytes).hexdigest(),
        "numpy_version": np.__version__,
        "pandas_version": pd.__version__,
        "input_columns": GAIN_COLUMNS,
        "metric_columns": METRICS,
        "class_order": CLASSES,
        "weights": DEFAULT_WEIGHTS,
        "censored_time_seconds": CENSORED_TIME,
        "adequate_percentile": args.adequate_percentile,
        "adequate_cost_limit": prepared.adequate_cost_limit,
        "scalers": scalers,
    }
    (output / "preprocessing.json").write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    plots = root / "results" / "pid-preprocess" / args.mode
    plot_supervised_targets(prepared.supervised, plots, splits=SPLITS, classes=CLASSES)

    for split in SPLITS:
        manifest = prepared.splits.loc[prepared.splits["split"].eq(split)]
        print(f"{split}: {len(manifest)} IDs, {manifest['usable'].sum()} aptos")
    print(f"Arquivos em {output.relative_to(root)}")
    print(f"Gráficos em {plots.relative_to(root)}")


if __name__ == "__main__":
    main()
