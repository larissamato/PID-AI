"""Valide, compile ou exporte o pacote LaTeX autocontido."""
import argparse
from collections import Counter
from pathlib import Path, PurePosixPath
import re
from shutil import copyfile, which
import subprocess
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "docs/overleaf"
OUTPUT = ROOT / "results/article"
COMMAND = re.compile(r"\\(input|includegraphics|bibliography)(?:\[[^\]]*\])?\{([^}]+)\}")
REFERENCES = r"\\(?:ref|eqref|pageref)\{([^}]+)\}"


def checked_files() -> set[Path]:
    pending = [Path("main.tex")]
    files = {Path("README.md")}
    sources = []
    bibliography = set()
    while pending:
        relative = pending.pop()
        if relative in files:
            continue
        file = PAPER / relative
        if not file.is_file():
            raise ValueError(f"Arquivo ausente: {relative}")
        files.add(relative)
        if file.suffix == ".pdf":
            if not file.read_bytes().startswith(b"%PDF-"):
                raise ValueError(f"Figura PDF inválida: {relative}")
        elif file.suffix == ".bib":
            bibliography.update(re.findall(r"@\w+\s*\{\s*([^,\s]+)", file.read_text(encoding="utf-8")))
        elif file.suffix == ".tex":
            source = "\n".join(re.split(r"(?<!\\)%", line, maxsplit=1)[0]
                               for line in file.read_text(encoding="utf-8").splitlines())
            sources.append(source)
            for command, target in COMMAND.findall(source):
                path = PurePosixPath(target)
                if path.is_absolute() or ".." in path.parts:
                    raise ValueError(f"Caminho externo em {relative}: {target}")
                if not path.suffix:
                    path = path.with_suffix({"input": ".tex", "bibliography": ".bib",
                                             "includegraphics": ".pdf"}[command])
                pending.append(Path(path))
        else:
            raise ValueError(f"Tipo de dependência não previsto: {relative}")
    source = "\n".join(sources)
    labels = Counter(re.findall(r"\\label\{([^}]+)\}", source))
    duplicate = [label for label, n in labels.items() if n > 1]
    if duplicate:
        raise ValueError(f"Rótulos duplicados: {duplicate}")
    missing_refs = set(re.findall(REFERENCES, source)) - labels.keys()
    citations = {key.strip() for group in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", source)
                 for key in group.split(",")}
    if missing_refs or citations != bibliography:
        raise ValueError(f"Referências cruzadas ausentes: {missing_refs}; citações ausentes: "
                         f"{citations - bibliography}; BibTeX não citado: {bibliography - citations}")
    for folder in ("images", "tables"):
        extras = set(path.relative_to(PAPER) for path in (PAPER / folder).iterdir() if path.is_file()) - files
        if extras:
            raise ValueError(f"Arquivos sem uso em {folder}: {extras}")
    if not (PAPER / "README.md").is_file():
        raise ValueError("README.md ausente no pacote")
    for env in ("figure", "table"):
        for block in re.findall(r"\\begin\{" + env + r"\}(.*?)\\end\{" + env + r"\}", source, re.S):
            match = re.search(r"\\label\{([^}]+)\}", block)
            if r"\caption{" not in block or match is None or match[1] not in re.findall(REFERENCES, source):
                raise ValueError(f"Ambiente {env} sem legenda, rótulo ou referência")
    main = (PAPER / "main.tex").read_text(encoding="utf-8")
    if not re.search(r"\\documentclass\[[^\]]*a4paper[^\]]*onecolumn[^\]]*\]\{article\}", main):
        raise ValueError("O documento principal precisa declarar A4 e uma coluna")
    kpsewhich = which("kpsewhich")
    if kpsewhich:
        for package_list in re.findall(r"\\usepackage(?:\[[^\]]*\])?\{([^}]+)\}", source):
            for package in package_list.split(","):
                subprocess.run([kpsewhich, package + ".sty"], check=True, stdout=subprocess.DEVNULL)
    print(f"Validação estática: {len(files)} arquivos, {len(labels)} rótulos, "
          f"{len(citations)} fontes, {sum(path.suffix == '.pdf' for path in files)} figuras.")
    if not kpsewhich:
        print("Pacotes LaTeX identificados por declaração; disponibilidade local não testada.")
    return files


def compile_paper(files: set[Path]) -> None:
    latex, bibtex = which("pdflatex"), which("bibtex")
    if latex is None or bibtex is None:
        print("Compilação não executada: pdfLaTeX e BibTeX são necessários e não estão ambos disponíveis.")
        return
    OUTPUT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as temp:
        build = Path(temp)
        for relative in files:
            target = build / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(PAPER / relative, target)
        tex = [latex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        for command in (tex, [bibtex, "main"], tex, tex):
            result = subprocess.run(command, cwd=build, capture_output=True, text=True)
            if result.returncode:
                raise ValueError(result.stdout[-4000:] + result.stderr[-4000:])
        log = (build / "main.log").read_text(encoding="utf-8", errors="replace")
        if re.search(r"undefined|Overfull \\[hv]box", log, re.IGNORECASE):
            issues = [line for line in log.splitlines() if re.search(
                r"undefined|Overfull \\[hv]box", line, re.IGNORECASE)]
            raise ValueError("Pendências de compilação: " + "\n".join(issues))
        copyfile(build / "main.pdf", OUTPUT / "RNA-PID.pdf")
    print("PDF compilado com pdfLaTeX/BibTeX e verificado pelo log.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "compile", "zip"))
    action = parser.parse_args().action
    files = checked_files()
    if action == "compile":
        compile_paper(files)
    elif action == "zip":
        OUTPUT.mkdir(parents=True, exist_ok=True)
        archive = OUTPUT / "RNA-PID-Overleaf.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as package:
            for relative in sorted(files):
                package.write(PAPER / relative, relative.as_posix())
        with ZipFile(archive) as package:
            assert set(package.namelist()) == {path.as_posix() for path in files}
            assert package.testzip() is None
        print(archive.relative_to(ROOT))


if __name__ == "__main__":
    main()
