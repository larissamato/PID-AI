"""Consulta e execução explícita do benchmark."""

import json

import plotly.express as px
import streamlit as st

from src.evaluation.benchmark import configurations
from src.ui.common import RESULTS, job_status, provenance, read_csv, start_job


PARAMETERS = {
    "hidden_size": "Neurônios intermediários",
    "learning_rate": "Taxa de aprendizagem",
    "momentum": "Momento",
    "hidden_activation": "Ativação",
}


def render() -> None:
    st.title("Benchmark")
    a, b = st.columns(2)
    mode = a.selectbox("Modo", ["quick", "full"], format_func=str.capitalize)
    task = b.selectbox("Tarefa", ["regression", "classification"],
                       format_func=lambda v: {"regression": "Regressão", "classification": "Classificação"}[v])
    grid = configurations(mode)
    with st.form("benchmark-run"):
        columns = st.columns(4)
        filters = {}
        for col, (key, label) in zip(columns, PARAMETERS.items()):
            options = sorted({getattr(config, key) for config in grid})
            filters[key] = col.multiselect(label, options, default=options, key=f"selection-{mode}-{key}")
        official = st.checkbox("Executar grade oficial completa deste modo", value=False)
        run = st.form_submit_button("Iniciar ou retomar benchmark", type="primary")
    if run:
        args = ["--mode", mode, "--task", task]
        if not official:
            args.extend(["--filters", json.dumps(filters, sort_keys=True)])
        start_job("benchmark-job", "scripts.benchmark", *args)
    job_status("benchmark-job")

    options = {"Grade oficial": RESULTS / "pid-benchmark" / mode / task}
    custom = RESULTS / "pid-benchmark-ui" / mode / task
    for folder in sorted(custom.glob("*/runs.csv")):
        options[f"Grade filtrada · {folder.parent.name}"] = folder.parent
    name = st.selectbox("Histórico de execuções", list(options))
    folder = options[name]
    if not (folder / "runs.csv").is_file():
        st.info("Ainda não há uma tabela consolidada para a grade selecionada.")
        return
    provenance(folder / "runs.csv")
    table = read_csv(folder / "runs.csv")
    st.dataframe(table, hide_index=True)
    valid = table.loc[table["status"].eq("completed")]
    if not valid.empty:
        factor = st.selectbox("Comparar por", list(PARAMETERS), format_func=PARAMETERS.get)
        st.plotly_chart(px.scatter(valid, x=factor, y="validation_mse", color="hidden_activation",
                                    hover_data=["id", "seed", "training_seconds"],
                                    labels={"validation_mse": "MSE de validação", **PARAMETERS}))
    st.subheader("Ranking por MSE médio de validação")
    try:
        ranking = read_csv(folder / "ranking.csv")
    except ValueError:
        ranking = None
    if ranking is None or ranking.empty:
        st.info("O ranking exige três repetições concluídas por configuração.")
    else:
        st.dataframe(ranking, hide_index=True)
