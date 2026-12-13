"""Visão geral e disponibilidade dos experimentos."""

import streamlit as st

from src.ui.common import DATA, RESULTS


def render() -> None:
    st.title("Visão geral")
    st.markdown("O RNA-PID Lab investiga redes feedforward implementadas manualmente para avaliar a sintonia de um PID e, em um experimento separado, imitar sua ação de controle.")
    st.subheader("Fluxo de processamento")
    st.markdown("**Materiais do professor → Simulação e métricas PID → Preparação dos dados → RNA e backpropagation → Validação e avaliação**")
    left, right = st.columns(2)
    with left:
        st.subheader("Arquitetura")
        st.markdown("- PID e planta nominal em `src/pid`\n- Preparação e divisão dos dados em `src/preprocessing`\n- RNA manual em `src/rna`\n- Avaliação e visualizações em `src/evaluation` e `src/visualization`")
    with right:
        st.subheader("Tecnologias")
        st.markdown("NumPy, SciPy, Python Control, Pandas, Streamlit, Plotly, Matplotlib e pytest.")
    st.subheader("Status dos experimentos")
    items = {
        "Banco PID oficial": DATA / "processed/pid_dataset.csv",
        "Preparação supervisionada": DATA / "processed/supervised/splits.csv",
        "Regressão inicial": RESULTS / "pid-training/regression/metadata.json",
        "Classificação inicial": RESULTS / "pid-training/classification/metadata.json",
        "Benchmark Quick": RESULTS / "pid-benchmark/quick/regression/runs.csv",
        "Benchmark Full": RESULTS / "pid-benchmark/full/regression/runs.csv",
        "Avaliação final": RESULTS / "pid-evaluation/regression/selection.json",
        "Sintonia assistida": RESULTS / "pid-optimization/summary.csv",
        "Controlador neural": RESULTS / "neural-controller/test-metrics.csv",
    }
    st.dataframe([{"Experimento": name, "Artefato": "Disponível" if path.is_file() else "Pendente"}
                  for name, path in items.items()], hide_index=True)
