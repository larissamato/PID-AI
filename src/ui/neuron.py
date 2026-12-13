"""Demonstração interativa de um neurônio."""

import numpy as np
import pandas as pd
import streamlit as st

from src.rna.neuron import forward, sigmoid, sigmoid_derivative, tanh, tanh_derivative
from src.ui.common import line


def render() -> None:
    st.title("Neurônio artificial")
    st.latex(r"u=x^\top w,\qquad z=u+b,\qquad \hat y=f(z)")
    controls = st.columns(3)
    inputs = [col.number_input(f"Entrada {i}", value=float(i)) for i, col in enumerate(controls, 1)]
    weights = [col.number_input(f"Peso {i}", value=value)
               for i, (col, value) in enumerate(zip(controls, (0.5, -0.75, 0.25)), 1)]
    bias = st.number_input("Bias", value=-0.2)
    response = forward(inputs, weights, bias, sigmoid)
    for column, name, value in zip(st.columns(4),
            ("Soma ponderada", "Potencial", "Sigmoide", "Tangente hiperbólica"),
            (response.weighted_sum, response.potential, response.output, tanh(response.potential))):
        column.metric(name, f"{value:.5g}")

    z = np.linspace(-8, 8, 321)
    activations = pd.DataFrame({"z": z, "Sigmoide": sigmoid(z), "Tangente hiperbólica": tanh(z)})
    derivatives = pd.DataFrame({"z": z, "Derivada da sigmoide": sigmoid_derivative(z),
                                "Derivada da tanh": tanh_derivative(z)})
    left, right = st.columns(2)
    with left:
        st.subheader("Ativações")
        line(activations, "z", activations.columns[1:].tolist())
    with right:
        st.subheader("Derivadas")
        line(derivatives, "z", derivatives.columns[1:].tolist())
