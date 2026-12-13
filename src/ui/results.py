"""Resultados publicados, matrizes de confusão e predições."""

import pandas as pd
import plotly.express as px
import streamlit as st

from src.ui.common import RESULTS, file_preview, history, provenance, read_csv, read_json


def render() -> None:
    st.title("Resultados")
    source = st.radio("Origem", ["Avaliação PID", "Experimentos auxiliares", "Importar CSV"], horizontal=True)
    if source == "Importar CSV":
        file = st.file_uploader("Tabela CSV de uma execução anterior", type="csv")
        if file:
            try:
                st.dataframe(pd.read_csv(file), hide_index=True)
            except (ValueError, UnicodeError) as error:
                st.error(f"Não foi possível carregar o CSV: {error}")
        return
    task = st.selectbox("Experimento", ["regression", "classification"],
                        format_func=lambda v: {"regression": "Regressão", "classification": "Classificação"}[v])
    if source == "Avaliação PID":
        folder = RESULTS / "pid-evaluation" / task
        if not (folder / "metrics.csv").is_file():
            st.info("A avaliação final aguarda o benchmark Full e a execução de make evaluate.")
        else:
            provenance(folder / "metrics.csv")
            st.dataframe(read_csv(folder / "metrics.csv"), hide_index=True)
            predictions(folder, task)
            for trace in sorted(folder.glob("history-seed-*.csv")):
                with st.expander(trace.stem):
                    history(read_csv(trace))
    else:
        folder = RESULTS / "examples" / ("supervised-1" if task == "classification" else "supervised-2")
        if not (folder / "report.json").is_file():
            st.info("Execute make examples para gerar os resultados auxiliares.")
        else:
            provenance(folder / "report.json")
            st.dataframe([read_json(folder / "report.json")["metrics"]], hide_index=True)
            predictions(folder, task)

    st.subheader("Figuras da comparação de hiperparâmetros")
    mode = st.radio("Modo da comparação", ["quick", "full"], horizontal=True)
    figures = sorted((RESULTS / "pid-comparison" / mode / task).glob("*.pdf"))
    if figures:
        selected = st.selectbox("Figura", figures, format_func=lambda path: path.stem)
        file_preview(selected.with_suffix(".png"))
        file_preview(selected)
    else:
        st.info("As figuras deste modo ficam disponíveis após make compare.")


def predictions(folder, task: str) -> None:
    path = folder / "predictions.csv"
    if path.is_file():
        frame = read_csv(path)
        if task == "regression":
            axes = ("actual", "predicted") if "actual" in frame else ("desired_d", "predicted_d")
            if set(axes) <= set(frame):
                st.plotly_chart(px.scatter(frame, x=axes[0], y=axes[1],
                                           color="model" if "model" in frame else None,
                                           labels={axes[0]: "Valor desejado", axes[1]: "Valor previsto"}))
        st.dataframe(frame, hide_index=True)
    if task == "classification":
        matrices = sorted(folder.glob("confusion*.csv"))
        if matrices:
            selected = st.selectbox("Matriz de confusão", matrices, format_func=lambda p: p.stem)
            matrix = read_csv(selected)
            matrix = matrix.set_index(matrix.columns[0])
            st.plotly_chart(px.imshow(matrix, text_auto=True,
                                      labels={"x": "Prevista", "y": "Desejada", "color": "Contagem"}))
        if (folder / "per-class.csv").is_file():
            st.dataframe(read_csv(folder / "per-class.csv"), hide_index=True)
