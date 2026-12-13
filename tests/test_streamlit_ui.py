import pytest
from streamlit.testing.v1 import AppTest

from src.ui import benchmark, datasets, training


def page(name):
    return AppTest.from_string(f"from src.ui.{name} import render\nrender()", default_timeout=15)


@pytest.mark.parametrize("name", [
    "overview", "datasets", "pid", "neuron", "network", "training",
    "benchmark", "results", "controllers",
])
def test_page_renders_without_starting_work(name, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Operação iniciada sem botão")

    monkeypatch.setattr(benchmark, "start_job", unexpected)
    monkeypatch.setattr(datasets, "start_job", unexpected)
    monkeypatch.setattr(training, "train", unexpected)
    app = page(name).run()
    assert not app.exception
    assert len(app.title) == 1


def test_pid_form_runs_and_compares_curves():
    app = page("pid").run()
    assert not app.get("plotly_chart")
    app.button[0].click().run()
    assert not app.exception
    assert len(app.session_state["pid-curves"]) == 1
    assert app.get("plotly_chart")
    app.number_input[0].set_value(10.0)
    app.button[0].click().run()
    assert not app.exception
    assert len(app.session_state["pid-curves"]) == 2


def test_network_form_displays_mse_from_manual_gradients():
    app = page("network").run()
    app.button[0].click().run()
    assert not app.exception
    assert any(metric.label == "MSE da amostra" for metric in app.metric)


def test_training_page_runs_one_epoch_only_on_request():
    app = page("training").run()
    app.selectbox[0].select("Professor · regressão")
    epochs = next(widget for widget in app.number_input if widget.label == "Máximo de épocas")
    epochs.set_value(1)
    app.button[0].click().run()
    assert not app.exception
    _, trace, archive = app.session_state["ui-training"]
    assert len(trace.epochs) == 2
    assert archive.startswith(b"PK")
