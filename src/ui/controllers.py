"""Comparação dos controladores e protocolos existentes."""

import plotly.graph_objects as go
import streamlit as st

from src.ui.common import RESULTS, file_preview, line, provenance, read_csv
from src.ui.pid import run_case


def render() -> None:
    st.title("Comparação de controladores")
    tuning, direct = st.tabs(["Sintonia assistida", "Substituição em simulação"])
    with tuning:
        folder = RESULTS / "pid-optimization"
        path = folder / "best.csv"
        st.markdown("A RNA ranqueia as combinações de ganhos. A ação na malha é calculada pelo PID convencional.")
        if path.is_file():
            provenance(path)
            table = read_csv(path)
            st.dataframe(table, hide_index=True)
            if st.button("Visualizar curvas interativas da sintonia"):
                with st.spinner("Simulando os controladores selecionados..."):
                    figure = go.Figure()
                    for row in table.itertuples():
                        window = run_case((row.kp, row.ki, row.kd))[0].original
                        figure.add_scatter(x=window.time[::10], y=window.response[::10],
                                           mode="lines", name=f"PID · {row.strategy}")
                    figure.update_layout(xaxis_title="Tempo (s)", yaxis_title="Saída")
                    st.plotly_chart(figure)
            with st.expander("Figura científica da sintonia"):
                file_preview(folder / "responses-best.png")
        else:
            st.info("Execute make optimize-pid para gerar os resultados da sintonia.")
    with direct:
        folder = RESULTS / "neural-controller"
        metrics = folder / "test-metrics.csv"
        st.markdown("O PID convencional, a referência linear e a RNA geram suas próprias ações em malha fechada. A acomodação observada tem validade na janela simulada.")
        if metrics.is_file():
            provenance(metrics)
            table = read_csv(metrics)
            case = st.selectbox("Trajetória reservada", table["trajectory"].unique())
            path = folder / f"{case}.csv"
            if path.is_file():
                frame = read_csv(path)
                line(frame, "time", "output", color="controller",
                     labels={"time": "Tempo (s)", "output": "Saída", "controller": "Controlador"})
                line(frame, "time", "action", color="controller",
                     labels={"time": "Tempo (s)", "action": "Ação de controle", "controller": "Controlador"})
            st.dataframe(table.loc[table["trajectory"].eq(case)], hide_index=True)
            with st.expander("Exportar figura da trajetória"):
                file_preview(folder / f"{case}.pdf")
        else:
            st.info("Execute make neural-controller para gerar as trajetórias.")
