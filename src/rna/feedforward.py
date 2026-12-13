"""Rede totalmente conectada com uma camada intermediária e inferência em NumPy."""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.typing import ArrayLike, NDArray

from src.rna.neuron import linear, sigmoid, tanh, xavier_weights


def softmax(potential: ArrayLike) -> NDArray[np.float64]:
    """Normalize os escores por amostra com deslocamento pelo maior potencial."""
    values = np.asarray(potential, dtype=float)
    with np.errstate(over="ignore", under="ignore"):
        exp = np.exp(values - values.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)


HIDDEN_ACTIVATIONS = {"linear": linear, "sigmoid": sigmoid, "tanh": tanh}
OUTPUT_ACTIVATIONS = {**HIDDEN_ACTIVATIONS, "softmax": softmax}
FORMAT_VERSION = 1


@dataclass(frozen=True)
class ForwardPass:
    inputs: NDArray[np.float64]
    hidden_potential: NDArray[np.float64]
    hidden_activation: NDArray[np.float64]
    output_potential: NDArray[np.float64]
    output: NDArray[np.float64]


class FeedforwardNetwork:
    """Mapeie vetores de entrada em vetores de saída com pesos densos."""

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        output_size: int,
        *,
        hidden_activation: str = "tanh",
        output_activation: str = "linear",
        seed: int = 42,
    ) -> None:
        sizes = (input_size, hidden_size, output_size)
        if any(
            isinstance(size, (bool, np.bool_)) or not isinstance(size, (int, np.integer))
            or size < 1 for size in sizes
        ):
            raise ValueError("As dimensões das camadas devem ser inteiros positivos")
        if hidden_activation not in HIDDEN_ACTIVATIONS:
            raise ValueError(f"Ativação intermediária desconhecida: {hidden_activation}")
        if output_activation not in OUTPUT_ACTIVATIONS:
            raise ValueError(f"Ativação de saída desconhecida: {output_activation}")
        if (isinstance(seed, (bool, np.bool_))
                or not isinstance(seed, (int, np.integer)) or seed < 0):
            raise ValueError("A semente deve ser um inteiro não negativo")

        self.input_size, self.hidden_size, self.output_size = sizes
        self.hidden_activation = hidden_activation
        self.output_activation = output_activation
        self.seed = int(seed)

        rng = np.random.default_rng(seed)
        self.hidden_weights = xavier_weights(input_size, hidden_size, rng)
        self.hidden_bias = np.zeros(hidden_size)
        self.output_weights = xavier_weights(hidden_size, output_size, rng)
        self.output_bias = np.zeros(output_size)

    def set_parameters(
        self,
        hidden_weights: ArrayLike,
        hidden_bias: ArrayLike,
        output_weights: ArrayLike,
        output_bias: ArrayLike,
    ) -> None:
        """Substitua os quatro parâmetros depois de validar todas as dimensões."""
        expected = (
            (self.input_size, self.hidden_size), (self.hidden_size,),
            (self.hidden_size, self.output_size), (self.output_size,),
        )
        parameters = tuple(np.array(value, dtype=float, copy=True) for value in (
            hidden_weights, hidden_bias, output_weights, output_bias
        ))
        if tuple(value.shape for value in parameters) != expected:
            raise ValueError(f"Dimensões esperadas para os parâmetros: {expected}")
        if not all(np.isfinite(value).all() for value in parameters):
            raise ValueError("Os parâmetros da rede devem ser finitos")
        self.hidden_weights, self.hidden_bias, self.output_weights, self.output_bias = parameters

    def forward(self, inputs: ArrayLike) -> ForwardPass:
        """Retorne o cache desta passagem para um vetor ou um lote de linhas."""
        values = np.asarray(inputs, dtype=float)
        if values.ndim not in (1, 2) or values.shape[-1] != self.input_size:
            raise ValueError(f"Informe um vetor ou matriz com {self.input_size} entradas por amostra")
        if not np.isfinite(values).all():
            raise ValueError("As entradas da rede devem ser finitas")

        return self._forward(values)

    def _forward(self, values: NDArray[np.float64]) -> ForwardPass:
        """Execute a passagem direta para entradas já validadas."""
        hidden_potential = values @ self.hidden_weights + self.hidden_bias
        hidden = HIDDEN_ACTIVATIONS[self.hidden_activation](hidden_potential)
        output_potential = hidden @ self.output_weights + self.output_bias
        output = OUTPUT_ACTIVATIONS[self.output_activation](output_potential)
        return ForwardPass(values, hidden_potential, hidden, output_potential, output)

    def predict(self, inputs: ArrayLike) -> NDArray[np.float64]:
        """Retorne as saídas com forma (saídas,) ou (amostras, saídas)."""
        return self.forward(inputs).output

    def save(self, path: str | Path) -> None:
        """Exporte arquitetura, ativações, semente e parâmetros para um NPZ."""
        destination = Path(path)
        with TemporaryDirectory(dir=destination.parent) as temporary:
            staged = Path(temporary) / "network.npz"
            np.savez_compressed(
                staged,
                format_version=FORMAT_VERSION,
                sizes=(self.input_size, self.hidden_size, self.output_size),
                hidden_activation=self.hidden_activation,
                output_activation=self.output_activation,
                seed=str(self.seed),
                hidden_weights=self.hidden_weights,
                hidden_bias=self.hidden_bias,
                output_weights=self.output_weights,
                output_bias=self.output_bias,
            )
            staged.replace(destination)

    @classmethod
    def load(cls, path: str | Path) -> "FeedforwardNetwork":
        """Carregue um NPZ de parâmetros com a interpretação de pickle desativada."""
        with np.load(path, allow_pickle=False) as archive:
            if archive["format_version"].item() != FORMAT_VERSION:
                raise ValueError("Versão do arquivo de parâmetros não suportada")
            network = cls(
                *archive["sizes"].tolist(),
                hidden_activation=archive["hidden_activation"].item(),
                output_activation=archive["output_activation"].item(),
                seed=int(archive["seed"].item()),
            )
            network.set_parameters(
                archive["hidden_weights"], archive["hidden_bias"],
                archive["output_weights"], archive["output_bias"],
            )
        return network
