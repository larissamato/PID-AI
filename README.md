# RNA-PID Lab

Projeto da disciplina de Inteligência Artificial do Instituto Federal de Goiás (IFG). O objetivo acadêmico é avaliar uma rede neural feedforward treinada por retropropagação do erro para a aplicação proposta com um controlador PID. O experimento usa as respostas temporais simuladas e segue os requisitos do professor.

A etapa atual inclui leitura, validação e inspeção exploratória dos datasets didáticos. A simulação do PID e a preparação supervisionada já estão disponíveis. A RNA manual já foi validada com os exemplos do professor. O treinamento inicial no banco PID usa as partições oficiais. O benchmark e a avaliação têm fluxos próprios. A interface Streamlit reúne os experimentos e seus artefatos.

## Tecnologias

NumPy para a RNA manual, SciPy para cálculos científicos, Python Control para simulação, Pandas para dados, Matplotlib, Seaborn e Plotly para gráficos, Streamlit para a interface, pytest para testes e GNU Make para automação.

## Ambiente inicial

Tenha Python 3.14 e GNU Make disponíveis. Use o ambiente virtual existente ou crie um com `python3.14 -m venv .venv`.

```sh
make install
make check
make test
```

Se as dependências já estiverem instaladas, execute diretamente `make check`. As tarefas usam `.venv/bin/python` por padrão e aceitam `PYTHON=/caminho/para/python`.

## Inspeção dos dados

Execute `make inspect-data` para gerar os CSVs e gráficos PNG em `results/data-inspection/`. A [metodologia](docs/methodology.md#inspeção-dos-datasets-didáticos) descreve os arquivos, as limitações e as convenções da inspeção.

## Simulação PID

Execute `make simulate-pid` para gerar os gráficos da resposta ao degrau em `results/pid/`. A semente padrão é 42 e pode ser alterada com `make simulate-pid PID_SEED=123`. A [documentação da simulação](docs/pid.md) registra as equivalências e as correções em relação ao original.

## Dataset principal

Execute `make dataset-quick` para gerar 20 exemplares ou `make dataset` para gerar os 1.000 exemplares oficiais. Os dois modos usam diretórios separados. Consulte o [formato dos arquivos e a configuração da semente](docs/dataset.md).

## Preparação supervisionada

Execute `make preprocess` após gerar o dataset Full. Para o conjunto reduzido, execute `make preprocess PREPROCESS_MODE=quick`. Consulte os [critérios de alvo e o formato dos arquivos](docs/preprocessing.md).

## Experimentos com os dados do professor

| Comando | Dataset | Resultado |
| --- | --- | --- |
| `make neuron` | `dados_00.txt` | Soma ponderada, potencial, comparação entre ativações e gráficos em `results/neuron/`. CSV em `data/processed/neuron/` |
| `make supervised-1` | `supervisionado_1.txt` | Alvos one-hot e probabilidades previstas, MSE, acurácia e matriz de confusão em `results/examples/supervised-1/` |
| `make supervised-2` | `supervisionado_2.txt` | Predições contínuas, MSE, RMSE, MAE, índice R e gráficos em `results/examples/supervised-2/` |
| `make unsupervised` | `nao_supervisionado.txt` | Estatísticas, duplicatas, correlação, escalas e histogramas em `results/examples/unsupervised/` |

`make examples` executa os quatro. Para os supervisionados, configure a semente com `EXAMPLES_SEED` (padrão 42). Os dados auxiliares têm origem e saídas independentes do banco principal PID. [Protocolo, equações e limitações](docs/methodology.md#validação-didática-da-rna)

## Treinamento no banco PID

Execute `make train` para treinar regressão e classificação, ou use `make train-regression` e `make train-classification` separadamente. [Protocolo e artefatos](docs/training.md).

## Benchmark

Use `make benchmark-quick` para a grade reduzida e `make benchmark` para a grade completa. [Configurações, retomada e estimativa de custo](docs/benchmark.md).

## Comparação e avaliação final

Use `make compare` para a comparação Quick, `make compare BENCHMARK_MODE=full` para comparar a grade completa e `make evaluate` após o Full. `make plots` regenera as figuras disponíveis em PNG a 300 DPI e PDF. [Protocolo de avaliação](docs/evaluation.md).

## Sintonia assistida

Execute `make optimize-pid` após treinar a regressão para comparar a triagem de ganhos pela RNA com a seleção aleatória. [Protocolo e resultados](docs/optimization.md).

## Substituição direta em simulação

Execute `make neural-controller` para gerar trajetórias independentes, treinar a RNA a imitar a ação do PID e comparar a malha fechada com o controlador convencional e uma referência linear. [Discretização, resultados e limitações](docs/neural-controller.md).

## Interface gráfica

Execute `make app` e abra `http://127.0.0.1:8501`. Use `APP_PORT` para trocar a porta. A aplicação permite explorar os dados, simular, treinar e consultar resultados. [Páginas, operações e cache](docs/interface.md).

## Auditoria e integração Quick

A [auditoria técnica e acadêmica](docs/audit.md) registra as evidências, os 139 testes executados e as pendências do enunciado. Para verificar a cadeia completa com 20 exemplares sem sobrescrever as avaliações oficiais:

~~~sh
make dataset-quick
make preprocess PREPROCESS_MODE=quick
make train TRAIN_DATA_MODE=quick TRAIN_MAX_EPOCHS=20
make benchmark-quick BENCHMARK_DATA_MODE=quick
make evaluate EVALUATE_DATA_MODE=quick
make plots BENCHMARK_DATA_MODE=quick
~~~

Essa sequência usa 14 exemplares de treino, 3 de validação e 3 de teste. Para a comparação Quick de hiperparâmetros sobre o banco oficial, execute `make benchmark-quick` com as opções padrão.

## Artigo e apresentação

O [artigo modular em LaTeX](docs/overleaf/main.tex) está em formato A4 de uma coluna. Use `make paper-assets paper-check paper-zip` para preparar e exportar o ZIP para o Overleaf. `make paper` compila localmente quando pdfLaTeX e BibTeX estão disponíveis. Consulte também o [roteiro de apresentação](docs/presentation.md) e as [perguntas de preparação](docs/questions.md).

## Materiais e planejamento

- O [enunciado](docs/enunciado.pdf) e os [arquivos originais](data/raw/) fundamentam a reprodução em Python.
- A [matriz de rastreabilidade](docs/requirements.md) relaciona cada requisito a uma entrega e a sua verificação.
- A [metodologia](docs/methodology.md) descreve os dados, o protocolo experimental e as etapas. A [matemática](docs/mathematics.md) registra as equações e convenções.
- O [registro de progresso](docs/progress.md) reúne as verificações da etapa inicial e as pendências.
