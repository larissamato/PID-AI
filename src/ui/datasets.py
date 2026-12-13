"""Exploração dos materiais e dos bancos gerados."""

import plotly.express as px
import streamlit as st

from src.preprocessing.datasets import DATASETS, correlation_matrix, duplicate_groups, load_dataset
from src.ui.common import DATA, file_preview, job_status, provenance, read_csv, read_json, start_job


def render() -> None:
    st.title("Datasets")
    originals, generated = st.tabs(["Materiais do professor", "Banco PID"])
    with originals:
        name = st.selectbox("Arquivo original", [*DATASETS, "PID.m", "enunciado.pdf"])
        if name in DATASETS:
            dataset = load_dataset(DATA / "raw" / name, DATASETS[name])
            st.dataframe(dataset.inputs)
            if dataset.targets is not None:
                st.dataframe(dataset.targets)
            st.write("Duplicatas:", duplicate_groups(dataset.inputs) or "nenhuma")
            explore(dataset.inputs, "original")
        elif name == "PID.m":
            st.code((DATA / "raw" / name).read_text(), language="matlab")
        else:
            st.download_button("Baixar enunciado original", (DATA.parent / "docs" / name).read_bytes(), name)
    with generated:
        left, right = st.columns(2)
        mode = left.selectbox("Modo", ["full", "quick"], format_func=lambda v: {"full": "Full · 1.000", "quick": "Quick · 20"}[v])
        seed = right.number_input("Semente da geração", min_value=0, value=42, step=1)
        if left.button("Gerar banco PID", type="primary"):
            start_job("generation", "scripts.generate_dataset", "--mode", mode, "--seed", str(seed))
        if right.button("Preparar partições e normalização"):
            start_job("preprocess", "scripts.preprocess_dataset", "--mode", mode)
        job_status("generation")
        job_status("preprocess")
        directory = DATA / "processed"
        if mode == "quick":
            directory /= "quick"
        path = directory / "pid_dataset.csv"
        if path.is_file():
            provenance(path)
            table = read_csv(path)
            st.dataframe(table, hide_index=True)
            explore(table.select_dtypes("number").drop(columns=["seed"], errors="ignore"), "generated")
        else:
            st.info("O CSV deste modo ainda não foi gerado.")
        metadata = directory / "supervised/preprocessing.json"
        if metadata.is_file():
            provenance(metadata)
            with st.expander("Parâmetros das escalas ajustadas no treino"):
                st.json(read_json(metadata)["scalers"])
                normalized = read_csv(directory / "supervised/pid_supervised.csv")
                st.dataframe(normalized[["sample_id", "split", *normalized.columns[
                    normalized.columns.str.endswith(("_minmax", "_zscore"))
                ]]], hide_index=True)
            path = directory / "supervised/splits.csv"
            manifest = read_csv(path)
            st.write(manifest.groupby("split")["usable"].agg(["size", "sum"]))
            with st.expander("Identificadores por partição"):
                file_preview(path)


def explore(frame, key: str) -> None:
    columns = frame.columns.tolist()
    field = st.selectbox("Atributo da distribuição", columns, key=f"hist-{key}")
    st.plotly_chart(px.histogram(frame, x=field, labels={field: field}), width="stretch")
    with st.expander("Correlação de Pearson"):
        st.plotly_chart(px.imshow(correlation_matrix(frame), zmin=-1, zmax=1,
                                  color_continuous_scale="RdBu_r"))
