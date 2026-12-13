"""Treinamento solicitado pelo usuário e inspeção de treinamentos anteriores."""

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import streamlit as st

from src.evaluation.examples import held_out_folds
from src.preprocessing.datasets import DATASETS, load_dataset
from src.preprocessing.supervised import fit_scaling
from src.rna.feedforward import FeedforwardNetwork
from src.rna.pid_training import load_training_data
from src.rna.training import TrainingConfig, train
from src.ui.common import DATA, RESULTS, file_preview, history, provenance, read_csv


CHOICES = {
    "PID · regressão": ("regression", None),
    "PID · classificação": ("classification", None),
    "Professor · classificação": ("classification", "supervisionado_1.txt"),
    "Professor · regressão": ("regression", "supervisionado_2.txt"),
}


def prepare(choice: str, seed: int):
    task, filename = CHOICES[choice]
    if filename is None:
        data = load_training_data(DATA / "processed", task)
        return data.inputs, data.targets, data.validation_inputs, data.validation_targets
    dataset = load_dataset(DATA / "raw" / filename, DATASETS[filename])
    x, y = dataset.inputs.to_numpy(), dataset.targets.to_numpy()
    held = held_out_folds(y, classification=task == "classification", seed=seed)[0]
    training = np.setdiff1d(np.arange(len(x)), held)
    scaling = fit_scaling(x[training], "zscore")
    return scaling.transform(x[training]), y[training], scaling.transform(x[held]), y[held]


def render() -> None:
    st.title("Treinamento")
    live, previous = st.tabs(["Nova execução", "Histórico salvo"])
    with live:
        with st.form("train-ui"):
            choice = st.selectbox("Dataset", list(CHOICES))
            a, b, c = st.columns(3)
            hidden = a.number_input("Neurônios intermediários", 1, 40, 10, step=1)
            lr = b.number_input("Taxa de aprendizagem", 0.0001, 0.2, 0.01, format="%.4f")
            momentum = c.number_input("Momento", 0.0, 0.99, 0.5, step=0.05)
            activation = a.selectbox("Ativação", ["sigmoid", "tanh"])
            epochs = b.number_input("Máximo de épocas", 1, 1000, 50, step=1)
            seed = c.number_input("Semente", min_value=0, value=42, step=1)
            submit = st.form_submit_button("Treinar", type="primary")
        if submit:
            st.session_state.pop("ui-training", None)
            progress = st.progress(0.0, "Preparando dados")
            try:
                x, y, vx, vy = prepare(choice, seed)
                task, _ = CHOICES[choice]
                model = FeedforwardNetwork(x.shape[1], hidden, y.shape[1], hidden_activation=activation,
                                           output_activation="linear" if task == "regression" else "softmax",
                                           seed=seed)
                config = TrainingConfig(learning_rate=lr, momentum=momentum, max_epochs=epochs,
                                        patience=20, seed=seed)

                def on_epoch(values):
                    progress.progress(values.epoch / epochs, f"Época {values.epoch}/{epochs} · MSE de validação {values.validation_mse:.5g}")

                trace = train(model, x, y, config=config, validation=(vx, vy), on_epoch=on_epoch)
                progress.progress(1.0, "Treinamento concluído")
                with TemporaryDirectory() as temp:
                    path = Path(temp) / "model.npz"
                    model.save(path)
                    st.session_state["ui-training"] = (
                        f"{choice} · {hidden} neurônios · {activation} · η={lr:g} · μ={momentum:g} · semente {seed}",
                        trace, path.read_bytes(),
                    )
            except (ValueError, OSError, ArithmeticError) as error:
                progress.empty()
                st.error(f"Treinamento interrompido: {error}")
        if saved := st.session_state.get("ui-training"):
            description, trace, archive = saved
            st.caption(f"Última execução desta sessão — {description}")
            st.write(f"Melhor época: {trace.best_epoch}")
            frame = pd.DataFrame([asdict(epoch) for epoch in trace.epochs])
            history(frame)
            st.download_button("Baixar modelo da sessão", archive, "model.npz")
            st.download_button("Baixar histórico da sessão", frame.to_csv(index=False), "history.csv")
    with previous:
        task = st.selectbox("Treinamento oficial salvo", ["regression", "classification"],
                            format_func=lambda value: {"regression": "Regressão", "classification": "Classificação"}[value])
        folder = RESULTS / "pid-training" / task
        path = folder / "history.csv"
        if path.is_file():
            provenance(path)
            history(read_csv(path))
            with st.expander("Arquivos do treinamento"):
                file_preview(folder / "model.npz")
                file_preview(folder / "metadata.json")
                file_preview(folder / "convergence.png")
        else:
            st.info("Nenhum histórico oficial encontrado.")
