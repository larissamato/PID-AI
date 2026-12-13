"""Prepare tabelas e figuras a partir dos artefatos experimentais."""
from pathlib import Path
from shutil import copyfile
from zipfile import ZipFile
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.rna.neuron import linear, linear_derivative, sigmoid, sigmoid_derivative, tanh, tanh_derivative
from src.pid.simulation import build_closed_loop, build_controller, build_plant, simulate_step

ROOT = Path(__file__).resolve().parents[1]
PAPER, RESULTS, DATA = ROOT / "docs/overleaf", ROOT / "results", ROOT / "data/processed"
TASKS = {"regression": "Regressão", "classification": "Classificação"}
KEYS = ["hidden_size", "learning_rate", "momentum", "hidden_activation"]


def num(value, digits=5):
    return "--" if pd.isna(value) else f"{value:.{digits}f}".replace(".", ",")


def tab(name, headers, rows):
    lines = [r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def finish(figure, name):
    figure.savefig(PAPER / "images" / f"{name}.pdf")
    plt.close(figure)


def tables(raw, supervised, runs, rank):
    columns = [("kp", "$K_p$"), ("ki", "$K_i$"), ("kd", "$K_d$"), ("rise_time", "Subida (s)"),
               ("settling_time", "Acomodação (s)"), ("overshoot_percent", r"Overshoot (\%)"),
               ("iae", "IAE (s)"), ("itae", r"ITAE (s$^2$)")]
    tab("descriptive", ["Variável", "$n$", "Média", "DP", "Mín.", "Mediana", "Máx."], [
        [label, col.count(), *(num(v, 4) for v in (col.mean(), col.std(), col.min(), col.median(), col.max()))]
        for key, label in columns for col in [raw[key]]])
    tab("class-balance", ["Partição", "Amostras", "Adequado", "Inadequado"], [
        [label, len(group), group.class_adequado.sum(), group.class_inadequado.sum()]
        for part, label in [("train", "Treino"), ("validation", "Validação"), ("test", "Teste")]
        for group in [supervised.loc[supervised["split"].eq(part)]]])
    configs = list(dict.fromkeys(runs["regression"][KEYS].itertuples(index=False, name=None)))
    rows = []
    for i, (h, eta, mu, act) in enumerate(configs, 1):
        values = []
        for task in TASKS:
            row = rank[task].reindex([(h, eta, mu, act)]).iloc[0]
            values.append(f"{num(row.validation_mse_mean, 6)} $\\pm$ {num(row.validation_mse_std, 6)}"
                          if pd.notna(row.validation_mse_mean) else "3 falhas")
        rows.append([i, h, num(eta, 3), num(mu, 1), "sigmoide" if act == "sigmoid" else act, *values])
    tab("benchmark", ["ID", "$h$", r"$\eta$", r"$\mu$", "Ativação", "Regressão", "Classificação"], rows)
    tab("initial-training", ["Tarefa", "Melhor época", "Épocas", "MSE treino", "MSE validação"], [
        [label, value["best_epoch"], value["epochs_completed"], num(value["best_errors"]["train_mse"], 6),
         num(value["best_errors"]["validation_mse"], 6)] for task, label in TASKS.items()
        for value in [json.loads((RESULTS / "pid-training" / task / "metadata.json").read_text())]])
    tab("best-models", ["Tarefa", "$h$", r"$\eta$", r"$\mu$", "Ativação", "MSE médio"], [
        [label, row.hidden_size, num(row.learning_rate, 3), num(row.momentum, 1),
         row.hidden_activation, num(row.validation_mse_mean, 6)]
        for task, label in TASKS.items() for row in rank[task].reset_index().iloc[:1].itertuples()])
    for task in TASKS:
        frame = pd.read_csv(RESULTS / "pid-evaluation-smoke" / task / "metrics.csv")
        cols, labels = (
            (["mse", "rmse", "mae", "r", "r2"], ["MSE", "RMSE", "MAE", "$R$", "$R^2$"])
            if task == "regression" else
            (["mse", "accuracy", "macro_precision", "macro_recall", "macro_f1"],
             ["MSE", "Acur.", "Precisão macro", "Recall macro", "F1 macro"]))
        tab(f"smoke-{task}", ["Modelo", *labels], [
            [row.model.replace("seed-", "Semente ").replace("baseline", "Referência"),
             *(num(getattr(row, col), 4) for col in cols)] for row in frame.itertuples()])
    per_class = pd.read_csv(RESULTS / "pid-evaluation-smoke/classification/per-class.csv")
    tab("smoke-classes", ["Classe", "Suporte", "Precisão", "Recall", "F1"], [
        [row[0], row[1], *(num(v, 3) for v in row[2:])]
        for row in per_class.loc[per_class.model.eq("seed-42"),
                                 ["class", "support", "precision", "recall", "f1"]].itertuples(index=False, name=None)])
    best = pd.read_csv(RESULTS / "pid-optimization/best.csv")
    tab("tuning", ["Seleção", "$K_p$", "$K_i$", "$K_d$", "Escore prev.", "Escore sim."], [
        ["RNA" if row.strategy == "rna" else "Aleatória", num(row.kp), num(row.ki), num(row.kd),
         num(row.predicted_score), num(row.simulated_score)] for row in best.itertuples()])
    tab("tuning-response", ["Seleção", "Subida (s)", "Acom. (s)", r"Overshoot (\%)", "IAE (s)", r"ITAE (s$^2$)"], [
        ["RNA" if row.strategy == "rna" else "Aleatória", num(row.rise_time), num(row.settling_time),
         num(row.overshoot_percent), num(row.iae), num(row.itae)] for row in best.itertuples()])
    frame = pd.read_csv(RESULTS / "neural-controller/test-metrics.csv")
    tab("controllers", ["Regime", "Controle", "Acomodação", "IAE médio (s)", "MSE imitação"], [
        [label, name, f"{group['settling_status'].eq('settled').sum()}/{len(group)}",
         num(group.iae.mean()), num(group.imitation_mse.mean()) if name != "Linear" else r"$<10^{-28}$"]
        for regime, label in [("within_range", "Dentro da faixa"), ("outside_range", "Fora da faixa")]
        for name in ("PID", "Linear", "RNA")
        for group in [frame.loc[frame["regime"].eq(regime) & frame["controller"].eq(name)]]])


def figures(raw, prepared, runs):
    z = np.linspace(-6, 6, 601)
    fig, axes = plt.subplots(2, 3, figsize=(7, 4.2), layout="constrained")
    for i, (name, f, df) in enumerate((("Sigmoide", sigmoid, sigmoid_derivative),
                                       ("Tangente hiperbólica", tanh, tanh_derivative),
                                       ("Identidade", linear, linear_derivative))):
        for row, operation in enumerate((f, df)):
            axes[row, i].plot(z, operation(z))
            axes[row, i].set(xlabel="Potencial z", ylabel="Ativação" if row == 0 else "Derivada")
            if row == 0:
                axes[row, i].set_title(name)
    finish(fig, "activations")
    for filename, specs, ncols in [
        ("gains", [("kp", "$K_p$"), ("ki", "$K_i$"), ("kd", "$K_d$")], 3),
        ("temporal", [("rise_time", "Subida (s)"), ("settling_time", "Acomodação (s)"),
                      ("overshoot_percent", "Overshoot (%)"), ("iae", "IAE (s)")], 2),
    ]:
        fig, axes = plt.subplots(len(specs)//ncols, ncols, figsize=(7, 2.2*len(specs)/ncols),
                                 layout="constrained", squeeze=False)
        for axis, (key, label) in zip(axes.flat, specs):
            axis.hist(raw[key].dropna(), bins=18, color="#356385")
            axis.set(xlabel=label, ylabel="Frequência")
        finish(fig, filename)
    fig, axes = plt.subplots(1, 2, figsize=(7, 2.7), layout="constrained")
    axes[0].hist(prepared["quality_score"], bins=18, color="#356385")
    axes[0].set(xlabel="Escore de qualidade", ylabel="Frequência")
    classes = prepared.groupby("split")[["class_adequado", "class_inadequado"]].sum().reindex(
        ["train", "validation", "test"])
    classes.index = ["Treino", "Validação", "Teste"]
    classes.columns = ["Adequado", "Inadequado"]
    classes.plot.bar(ax=axes[1], rot=0)
    axes[1].set(xlabel="Partição", ylabel="Exemplares")
    finish(fig, "targets")

    fields = ["kp", "ki", "kd", "rise_time", "settling_time", "overshoot_percent", "iae", "itae"]
    labels = ["Kp", "Ki", "Kd", "Subida", "Acomod.", "Overshoot", "IAE", "ITAE"]
    values = raw[fields].corr().to_numpy()
    fig, ax = plt.subplots(figsize=(5, 4.2), layout="constrained")
    image = ax.imshow(values, vmin=-1, vmax=1, cmap="RdBu_r")
    ax.grid(False)
    for (i, j), value in np.ndenumerate(values):
        ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7,
                color="white" if abs(value) > 0.65 else "black")
    ax.set(xticks=range(len(labels)), yticks=range(len(labels)), xticklabels=labels, yticklabels=labels)
    ax.tick_params(axis="x", labelrotation=30)
    fig.colorbar(image, ax=ax, label="Pearson R")
    finish(fig, "correlation")

    archive = DATA / "pid_curves.npz"
    with np.load(archive, allow_pickle=False) as data:
        time = data["time"]
    with ZipFile(archive) as data, data.open("responses.npy") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Cabeçalho de curvas incompatível")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if fortran or shape[1] != len(time):
            raise ValueError("Grade temporal incompatível")
        fig, ax = plt.subplots(figsize=(6.5, 2.9), layout="constrained")
        for i in range(4):
            response = np.frombuffer(stream.read(len(time) * dtype.itemsize), dtype=dtype)
            ax.plot(time[::20], response[::20], label=raw["sample_id"].iloc[i])
        ax.axhline(1, color="0.45", linestyle=":")
        ax.set(xlabel="Tempo (s)", ylabel="Saída")
        ax.legend(ncol=2)
    finish(fig, "pid-examples")

    fig, axes = plt.subplots(1, 2, figsize=(7, 3), layout="constrained")
    for ax, (task, title) in zip(axes, TASKS.items()):
        for i, (_, block) in enumerate(runs[task].groupby(KEYS, sort=False), 1):
            scores = block["validation_mse"].dropna()
            ax.scatter(i + np.linspace(-.08, .08, len(scores)), scores, color="#356385", s=14)
            if scores.empty:
                ax.text(i, .06, "3 falhas", rotation=90, transform=ax.get_xaxis_transform(), ha="center")
        ax.set(title=title, xlabel="Configuração (ID da tabela)", ylabel="MSE de validação",
               xticks=[1, 2, 3, 4], yscale="log", xlim=(.65, 4.35))
    finish(fig, "benchmark")

    for target, relative in {
        "convergence-regression": "pid-comparison/initial-training/regression.pdf",
        "convergence-classification": "pid-comparison/initial-training/classification.pdf",
        "smoke-predictions": "pid-evaluation-smoke/regression/actual-vs-predicted.pdf",
        "smoke-residuals": "pid-evaluation-smoke/regression/residuals.pdf",
        "smoke-confusion": "pid-evaluation-smoke/classification/confusion-seed-42.pdf",
        "neural-in-range": "neural-controller/test-01.pdf",
        "neural-out-range": "neural-controller/test-07.pdf",
    }.items():
        copyfile(RESULTS / relative, PAPER / "images" / f"{target}.pdf")

    # Somente os dois ganhos já medidos, para exportação vetorial dos traços.
    fig, ax = plt.subplots(figsize=(6.5, 2.9), layout="constrained")
    for row in pd.read_csv(RESULTS / "pid-optimization/best.csv").itertuples():
        system = build_closed_loop(build_plant(), build_controller(row.kp, row.ki, row.kd))
        time, response = simulate_step(system)
        ax.plot(time[::20], response[::20],
                label="Triagem pela RNA" if row.strategy == "rna" else "Seleção aleatória")
    ax.axhline(1, linestyle=":", color="0.45", label="Regime")
    ax.set(xlabel="Tempo (s)", ylabel="Saída")
    ax.legend()
    finish(fig, "tuning")


def main():
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.22})
    raw = pd.read_csv(DATA / "pid_dataset.csv")
    prepared = pd.read_csv(DATA / "supervised/pid_supervised.csv")
    runs = {t: pd.read_csv(RESULTS / "pid-benchmark/quick" / t / "runs.csv") for t in TASKS}
    rank = {t: pd.read_csv(RESULTS / "pid-benchmark/quick" / t / "ranking.csv").set_index(KEYS) for t in TASKS}
    tables(raw, prepared, runs, rank)
    figures(raw, prepared, runs)


if __name__ == "__main__":
    main()
