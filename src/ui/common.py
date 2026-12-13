"""Leitura versionada de artefatos e execução explícita dos comandos do laboratório."""

from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryFile

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"


@st.cache_data(max_entries=32, show_spinner=False)
def _read_csv(path: Path, modified: int, size: int) -> pd.DataFrame:
    return pd.read_csv(path)


def read_csv(path: Path) -> pd.DataFrame:
    info = path.stat()
    return _read_csv(path, info.st_mtime_ns, info.st_size)


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def provenance(path: Path) -> None:
    modified = datetime.fromtimestamp(path.stat().st_mtime).astimezone()
    st.caption(f"Arquivo: {path.relative_to(ROOT)} · gravado em {modified:%d/%m/%Y %H:%M:%S %Z}")


def line(frame: pd.DataFrame, x: str, y, *, color: str | None = None, labels=None) -> None:
    st.plotly_chart(px.line(frame, x=x, y=y, color=color, labels=labels), width="stretch")


def history(frame: pd.DataFrame) -> None:
    names = {"train_mse": "Treino", "validation_mse": "Validação"}
    columns = [name for name in names if name in frame and frame[name].notna().any()]
    if columns:
        line(frame.rename(columns=names), "epoch", [names[name] for name in columns],
             labels={"epoch": "Época", "value": "MSE", "variable": "Partição"})


def file_preview(path: Path) -> None:
    if not path.is_file():
        st.info("Artefato indisponível para esta execução.")
        return
    provenance(path)
    if path.suffix == ".csv":
        st.dataframe(read_csv(path), hide_index=True)
    elif path.suffix == ".png":
        st.image(str(path))
    st.download_button("Baixar " + path.name, path.read_bytes(), file_name=path.name, key=str(path))


def start_job(key: str, module: str, *args: str) -> None:
    previous = st.session_state.get(key)
    if previous and previous[0].poll() is None:
        st.warning("Esta operação já está em execução nesta sessão.")
        return
    if previous:
        previous[1].close()
    config = RESULTS / ".matplotlib"
    config.mkdir(parents=True, exist_ok=True)
    log = TemporaryFile()
    try:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", module, *args], cwd=ROOT, stdout=log,
            stderr=subprocess.STDOUT, env={**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(config)},
        )
    except OSError as error:
        log.close()
        st.session_state.pop(key, None)
        st.error(str(error))
        return
    st.session_state[key] = (process, log)


def job_status(key: str) -> None:
    job = st.session_state.get(key)
    if not job:
        return
    process, log = job

    @st.fragment(run_every=2 if process.poll() is None else None)
    def show() -> None:
        code = process.poll()
        if code is None:
            st.info("Operação em execução. O andamento é atualizado a cada dois segundos.")
        elif code == 0:
            st.success("Operação concluída. Recarregue a página para abrir os arquivos atualizados.")
        else:
            st.error(f"A operação terminou com código {code}. Consulte o registro abaixo.")
        end = os.fstat(log.fileno()).st_size
        recent = os.pread(log.fileno(), min(end, 4000), max(0, end - 4000))
        if recent:
            st.code(recent.decode("utf-8", errors="replace"), language="text")
        if code is None and st.button("Interromper operação", key=f"stop-{key}"):
            process.terminate()
            st.rerun()

    show()
