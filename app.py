"""Aplicação Streamlit do RNA-PID Lab."""

import streamlit as st

from src.ui import benchmark, controllers, datasets, network, neuron, overview, pid, results, training


st.set_page_config(page_title="RNA-PID Lab", page_icon="📈", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"] {background: #10243a;}
[data-testid="stSidebar"] :is(span, p, a) {color: #e8f2fa;}
[data-testid="stSidebar"] [data-testid="stSidebarNavLink"]:hover {background: #25425a;}
.block-container {padding-top: 2.4rem; max-width: 1260px;}
[data-testid="stMetric"] {background: #8080800a; border: 1px solid #80808030; padding: 0.8rem;}
</style>
""", unsafe_allow_html=True)
st.sidebar.title("RNA-PID Lab")
st.sidebar.caption("Inteligência Artificial · IFG")

pages = [
    (overview.render, "Visão geral", "overview"),
    (datasets.render, "Datasets", "datasets"),
    (pid.render, "Simulação PID", "pid"),
    (neuron.render, "Neurônio artificial", "neuron"),
    (network.render, "Rede neural", "network"),
    (training.render, "Treinamento", "training"),
    (benchmark.render, "Benchmark", "benchmark"),
    (results.render, "Resultados", "results"),
    (controllers.render, "Comparação de controladores", "controllers"),
]
st.navigation([
    st.Page(render, title=title, url_path=path) for render, title, path in pages
]).run()
