"""Topologia, propagação direta e gradientes da RNA manual."""

from io import BytesIO

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.rna.backpropagation import compute_gradients, mean_squared_error
from src.rna.feedforward import FeedforwardNetwork
from src.ui.common import RESULTS


def diagram(sizes) -> None:
    layers = [np.linspace(-(n - 1) / 2, (n - 1) / 2, n) for n in sizes]
    x, y = [], []
    for layer, (source, target) in enumerate(zip(layers, layers[1:])):
        for a in source:
            for b in target:
                x.extend((layer, layer + 1, None))
                y.extend((a, b, None))
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines", line={"color": "#7896ae", "width": 1},
                               hoverinfo="skip", showlegend=False))
    for layer, nodes in enumerate(layers):
        fig.add_scatter(x=[layer] * len(nodes), y=nodes, mode="markers",
                        marker={"size": 16, "color": ["#2377a9", "#168079", "#835bad"][layer]},
                        showlegend=False)
    fig.update_xaxes(tickvals=[0, 1, 2], ticktext=["Entrada", "Intermediária", "Saída"], fixedrange=True)
    fig.update_yaxes(visible=False)
    fig.update_layout(height=280, margin={"t": 15, "b": 40, "l": 10, "r": 10})
    st.plotly_chart(fig, width="stretch")


def render() -> None:
    st.title("Rede neural")
    source = st.radio("Origem dos parâmetros", ["Inicialização", "Modelo local", "Arquivo NPZ"], horizontal=True)
    try:
        if source == "Modelo local":
            names = {"Regressão PID": "pid-training/regression", "Classificação PID": "pid-training/classification",
                     "Controlador neural": "neural-controller"}
            name = st.selectbox("Modelo", list(names))
            path = RESULTS / names[name] / "model.npz"
            if not path.is_file():
                st.info("O modelo escolhido ainda não foi gerado.")
                return
            model = FeedforwardNetwork.load(path)
        elif source == "Arquivo NPZ":
            upload = st.file_uploader("Modelo exportado pelo RNA-PID Lab", type="npz")
            if upload is None:
                return
            model = FeedforwardNetwork.load(BytesIO(upload.getvalue()))
        else:
            columns = st.columns(3)
            sizes = [col.number_input(name, min_value=1, max_value=16, value=value, step=1)
                     for col, name, value in zip(columns, ("Entradas", "Intermediária", "Saídas"), (3, 5, 1))]
            hidden = st.selectbox("Ativação intermediária", ["sigmoid", "tanh", "linear"])
            output = st.selectbox("Ativação de saída", ["linear", "softmax", "sigmoid", "tanh"])
            seed = st.number_input("Semente", min_value=0, value=42, step=1)
            model = FeedforwardNetwork(*sizes, hidden_activation=hidden, output_activation=output, seed=seed)
    except (ValueError, KeyError, OSError, TypeError) as error:
        st.error(f"Modelo inválido: {error}")
        return
    sizes = (model.input_size, model.hidden_size, model.output_size)
    st.write(f"Topologia {sizes[0]}–{sizes[1]}–{sizes[2]} · {model.hidden_activation} / {model.output_activation}")
    if max(sizes) <= 32:
        diagram(sizes)
    st.latex(r"Z_h=XW_h+b_h,quad A_h=f_h(Z_h),quad Z_o=A_hW_o+b_o")
    st.dataframe([{"Parâmetro": name, "Dimensão": str(getattr(model, name).shape)}
                  for name in ("hidden_weights", "hidden_bias", "output_weights", "output_bias")],
                 hide_index=True)
    key = f"{source}-{sizes}"
    with st.form(f"pass-{key}"):
        input_text = st.text_input("Entradas da amostra (separe por espaço)", " ".join(["0.5"] * sizes[0]))
        target_text = st.text_input("Alvos para demonstrar os gradientes", " ".join(["1"] + ["0"] * (sizes[2] - 1)))
        if not st.form_submit_button("Calcular propagação e gradientes"):
            return
    try:
        inputs, targets = [list(map(float, value.split())) for value in (input_text, target_text)]
        forward = model.forward(inputs)
        gradients = compute_gradients(model, inputs, targets)
        st.write({"Potenciais intermediários": forward.hidden_potential.tolist(),
                  "Ativações intermediárias": forward.hidden_activation.tolist(),
                  "Potenciais de saída": forward.output_potential.tolist(), "Saída": forward.output.tolist()})
        st.latex(r"\Delta_h=(\Delta_o W_o^\top)\odot f'_h(Z_h)")
        st.metric("MSE da amostra", f"{mean_squared_error(forward.output, targets):.6g}")
        for name, gradient in zip(gradients._fields, gradients):
            with st.expander(f"Gradiente · {name} {np.shape(gradient)}"):
                st.dataframe(gradient)
    except (ValueError, ArithmeticError) as error:
        st.error(str(error))
