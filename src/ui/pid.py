"""Simulação de curvas, polos e métricas da malha PID."""

from pathlib import Path
from tempfile import TemporaryDirectory

import plotly.graph_objects as go
import streamlit as st

from src.pid.metrics import analyze_step
from src.pid.simulation import GAIN_MAX, GAIN_MIN, build_closed_loop, build_controller, build_plant, system_poles
from src.visualization.pid import plot_response_metrics


@st.cache_data(max_entries=12, show_spinner=False)
def run_case(gains):
    system = build_closed_loop(build_plant(), build_controller(*gains))
    return analyze_step(system), system_poles(system)


def render() -> None:
    st.title("Simulação PID")
    st.latex(r"G(s)=\frac{1}{s^2+5s+3},\qquad C(s)=K_p+\frac{K_i}{s}+K_ds")
    with st.form("pid-controls"):
        columns = st.columns(3)
        gains = tuple(col.number_input(label, low, high, value, step=0.1)
                      for col, label, low, high, value in zip(
                          columns, ("Kp", "Ki", "Kd"), GAIN_MIN, GAIN_MAX, (25.0, 5.0, 3.0)
                      ))
        add = st.form_submit_button("Simular e adicionar à comparação", type="primary")
    cases = st.session_state.setdefault("pid-curves", [])
    if add:
        try:
            with st.spinner("Simulando a resposta ao degrau..."):
                answer, poles = run_case(gains)
            cases.append((gains, answer, poles))
        except (ValueError, ArithmeticError) as error:
            st.error(str(error))
    if not cases:
        st.info("Adicione uma curva para visualizar a resposta e as métricas.")
        return
    if st.button("Limpar curvas"):
        cases.clear()
        st.rerun()
    chart = go.Figure()
    for i, (triplet, answer, _) in enumerate(cases, start=1):
        window = answer.original
        chart.add_scatter(x=window.time[::10], y=window.response[::10], mode="lines",
                          name=f"{i} · Kp={triplet[0]:g}, Ki={triplet[1]:g}, Kd={triplet[2]:g}")
        metrics = window.metrics
        chart.add_scatter(x=[metrics.peak_time], y=[metrics.maximum_amplitude], mode="markers",
                          name=f"Pico {i}", showlegend=False)
        if metrics.settling_time is not None:
            chart.add_vline(x=metrics.settling_time, line_dash="dot", opacity=0.5)
    chart.add_hrect(y0=0.98, y1=1.02, fillcolor="#248d7f", opacity=0.14, line_width=0)
    chart.update_layout(xaxis_title="Tempo (s)", yaxis_title="Saída")
    st.plotly_chart(chart, width="stretch")
    number = st.selectbox("Curva para inspeção", range(len(cases)), format_func=lambda i: f"Curva {i + 1}")
    triplet, answer, poles = cases[number]
    metrics = answer.original.metrics
    left, right = st.columns(2)
    with left:
        st.write("Estabilidade pelos polos:", "estável" if metrics.stable else "instável ou marginal")
        st.dataframe([{"Parte real": value.real, "Parte imaginária": value.imag} for value in poles])
    with right:
        st.write("Acomodação em 6 s:", "observada" if metrics.settling_time is not None else "fora da banda")
        fields = {
            "Subida (10–90%) · s": metrics.rise_time,
            "Acomodação (2%) · s": metrics.settling_time,
            "Pico · s": metrics.peak_time,
            "Amplitude máxima": metrics.maximum_amplitude,
            "Overshoot · %": metrics.overshoot_percent,
            "Ganho em regime": metrics.steady_state_value,
            "Erro em regime": metrics.steady_state_error,
            "Tempo até 1% · s": metrics.time_to_one_percent,
            "IAE": metrics.iae, "ISE": metrics.ise, "ITAE": metrics.itae,
        }
        st.dataframe([{"Métrica": key, "Valor": value} for key, value in fields.items()], hide_index=True)
    if st.button("Preparar figura científica desta curva"):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "pid.png"
            plot_response_metrics(answer, f"Kp={triplet[0]}, Ki={triplet[1]}, Kd={triplet[2]}", path)
            st.session_state["pid-download"] = (triplet, path.read_bytes())
    if (saved := st.session_state.get("pid-download")) and saved[0] == triplet:
        st.download_button("Baixar PNG", saved[1], "pid.png", mime="image/png")
