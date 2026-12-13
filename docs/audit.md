# Auditoria técnica, matemática e acadêmica

**Data:** 10 de dezembro de 2026. Escopo com o enunciado original, o PID fornecido, os módulos Python, receitas Make, testes e resultados gravados. O [enunciado](enunciado.pdf) foi relido via `pdftotext -layout` e os itens 1–8, incluindo os três subitens do item 6, foram examinados separadamente na [matriz de rastreabilidade](requirements.md).

## Parecer acadêmico

A modalidade de regressão usa um escore derivado das curvas e satisfaz a alternativa do item 5. A classificação de desempenho é adicional e tem rótulos Adequado/Inadequado. Separar estabilidade de qualidade transitória é importante porque todos os ganhos nominais geram malhas assintoticamente estáveis. A validação Quick verifica a integração. Ainda faltam a comparação Full, a avaliação oficial dos modelos selecionados e o paper de uma coluna. O estudo de controlador neural já está executado como experimento complementar e tem limitações de extrapolação.

## Verificações técnicas

Todos os testes citados abaixo foram executados com a suíte completa. O nome da função identifica o ponto de implementação auditado.

| Requisito | Arquivo responsável | Função ou componente | Teste ou verificação | Evidência | Status |
| --- | --- | --- | --- | --- | --- |
| Integridade dos originais | `docs/enunciado.pdf`, `data/raw/` | Leitura sem edição | `test_datasets.py`, `test_audit_artifacts.py` e comparação binária | PDF e cinco arquivos em `data/raw` idênticos aos respectivos arquivos em `../rna-pid`; hashes conferidos | Verificado |
| Equivalência da malha PID | `src/pid/simulation.py` | `build_plant`, `build_controller`, `build_closed_loop`, `simulate_step` | `test_pid.py` | Coeficientes, polos e respostas comparados à referência por frações parciais SciPy; grade de 60.001 pontos | Verificado por modelo e solução analítica |
| 1.000 exemplares, faixas e semente | `src/pid/dataset.py`, `src/pid/simulation.py` | `generate_dataset`, `sample_gains` | `test_pid_dataset.py`, `test_audit_artifacts.py` | As 1.000 trincas arquivadas foram reproduzidas bit a bit com semente 42 e respeitam os intervalos; IDs alinhados ao NPZ | Verificado no arquivo Full existente |
| Métricas temporais | `src/pid/metrics.py` | `calculate_metrics`, `analyze_step` | `test_pid_metrics.py`, `test_audit_artifacts.py` | Curvas analíticas, bordas e comparação com `control.step_info`. Todas as respostas Full e Quick foram lidas integralmente e suas métricas comparadas aos CSVs | Verificado |
| Estabilidade da planta em malha fechada | `src/pid/simulation.py`, `docs/mathematics.md` | `system_poles`, `is_asymptotically_stable` | `test_pid.py`, `test_audit_artifacts.py` | Margem de Routh-Hurwitz de pelo menos 7,85 para $(5+K_d)(3+K_p)-K_i$. O polinômio foi recomposto a partir dos polos em todos os registros | Verificado no domínio nominal |
| Normalização, alvos e partições | `src/preprocessing/supervised.py` | `fit_scaling`, `split_assignments`, `effective_target_metrics`, `weighted_cost`, `prepare_supervised` | `test_supervised.py`, `test_audit_artifacts.py` | O manifesto, as escalas aplicadas e os alvos foram recomputados a partir do CSV. As contagens oficiais são 700/150/150 | Verificado |
| Vazamento e seleção de modelos | `src/rna/pid_training.py`, `src/evaluation/benchmark.py`, `src/evaluation/final.py` | `load_training_data`, `summarize`, `select_models`, `test_partition` | `test_supervised.py`, `test_pid_training.py`, `test_benchmark.py`, `test_final_evaluation.py` | Alterações nos valores reservados preservaram o ajuste do treino. Ranking calcula MSE de validação sobre três repetições; a tentativa oficial parou antes de predições de teste | Verificado para implementação e Quick |
| Neurônio e ativações | `src/rna/neuron.py` | `weighted_sum`, `forward`, `sigmoid`, `tanh`, `linear` e derivadas | `test_neuron.py`, `make neuron` via `make examples` | Cálculos analíticos, extremos da exponencial, Xavier reproduzível e dez amostras originais sem alvo | Verificado |
| Propagação direta e arquivo do modelo | `src/rna/feedforward.py` | `FeedforwardNetwork.forward`, `predict`, `save`, `load` | `test_feedforward.py`, `test_pid_training.py` | Resultados manuais individuais e em lote, softmax, restauração em NPZ e MSE de validação arquivado reproduzido | Verificado |
| Retropropagação e gradientes | `src/rna/backpropagation.py` | `compute_gradients`, `check_gradients` | `test_backpropagation.py` | Gradientes manuais e diferenças centrais para quatro pares de ativações, incluindo softmax | Verificado |
| Atualização de pesos, biases e momento | `src/rna/training.py` | `momentum_update`, `sgd_step`, `train` | `test_backpropagation.py`, `test_pid_training.py` | Dois passos analíticos com momento, redução do erro, restauração da melhor época e treinamento determinístico | Verificado |
| Topologias, aprendizagem, momento e ativações | `src/evaluation/benchmark.py`, `scripts/benchmark.py` | `configurations`, `run_specs`, `run_one`, `summarize` | `test_benchmark.py`, Quick executado | 24 tentativas no banco de 20, todas concluídas; 21 de 24 concluídas na grade Quick do banco oficial, com três divergências registradas | Comparação Full pendente |
| Pearson R, R² e matriz de confusão | `src/evaluation/metrics.py` | `regression_metrics`, `classification_metrics`, `per_class_metrics` | `test_final_evaluation.py`, `test_examples.py` | Caso com R igual a 1 e R² negativo, denominadores nulos e matriz por classe; exportação Quick executada | Cálculo verificado; resultados oficiais pendentes |
| Reprodutibilidade | `src/pid/simulation.py`, `src/preprocessing/supervised.py`, `src/rna/training.py`, `src/evaluation/benchmark.py` | `sample_gains`, `split_assignments`, `train`, `run_one` | `test_audit_artifacts.py`, `test_supervised.py`, `test_backpropagation.py`, `test_benchmark.py` | Ganhos e IDs reproduzidos, histórico determinístico para a mesma semente, retomada sem repetir corridas concluídas | Verificado no ambiente registrado |
| Sintonia assistida | `src/pid/optimization.py` | `select_candidates`, `optimize_pid` | `test_pid_optimization.py`, `make optimize-pid` | 10+10 simulações no mesmo universo de candidatos. Escores médios 0,857920 e 0,708340 para RNA e sorteio | Verificado nessa semente |
| Substituição do controlador | `src/pid/neural_controller.py`, `scripts/neural_controller.py` | `discretize_plant`, `simulate_controller`, `generate_scenarios` | `test_neural_controller.py`, `make neural-controller` | Trajetórias 12/4/7, proteção numérica verificada; baseline linear equivale ao PID. RNA acomodou 4/4 dentro e 1/3 fora da faixa | Verificado empiricamente |
| Interface Streamlit | `app.py`, `src/ui/` | `render` das nove páginas | `test_streamlit_ui.py`, endpoint `/_stcore/health` | Páginas, simulação de curvas, gradientes e treinamento curto; servidor local respondeu `ok` | Verificado |
| Bibliotecas usadas | `pyproject.toml`, `requirements.txt`, `src/rna/` | Operações NumPy e auditoria dos imports via AST | Inspeção estática de 51 módulos e revisão dos passos de treino | Ausência de imports de TensorFlow, Keras, Torch, scikit-learn, JAX e Autograd; NumPy para as operações da rede | Verificado no código e dependências diretas |

O trecho original do MATLAB usa indexação linear nos laços finais de várias curvas e toma a última amostra como referência de regime. A versão Python mede cada curva em separado e usa o ganho DC. Para ganhos mínimos, a simulação auditada termina em aproximadamente 0,356579 aos 6 s, com regime analítico 1. A comparação foi algébrica e com referência SciPy. O MATLAB original foi preservado como fonte.

## Comandos Make e evidências

O ensaio de receitas com `make -n` abrangeu todos os alvos declarados. A execução foi registrada separadamente:

| Alvos | Validação efetiva |
| --- | --- |
| `install` | `PIP_NO_INDEX=1 PIP_DRY_RUN=1 make install` resolveu as versões fixadas no ambiente já instalado. Uma instalação limpa pela rede fica fora desta evidência |
| `check`, `test` | Python 3.14.10, nove bibliotecas importadas, `pip check` sem conflitos e **139 testes aprovados**, sem avisos na última execução |
| `inspect-data`, `simulate-pid` | Comandos executados e relatórios gerados |
| `neuron`, `supervised-1`, `supervised-2`, `unsupervised`, `examples` | Receitas executadas via `make examples`; duplicata 10/14 preservada |
| `dataset-quick`, `preprocess` | Geração Quick e pré-processamento Quick e Full executados; arquivos auditados |
| `dataset` | Receita Full conferida em dry-run. O artefato oficial existente foi lido integralmente e conferido; o gerador Full tem teste executado de contagem e persistência em grade reduzida |
| `train`, `train-regression`, `train-classification` | Executados via `make train TRAIN_DATA_MODE=quick TRAIN_MAX_EPOCHS=20`. Os modelos oficiais já arquivados foram recarregados e repetiram MSE de validação de 0,00345107 e 0,02341046 |
| `benchmark-quick` | Execução das 24 combinações do smoke test e retomada da grade Quick sobre o banco oficial |
| `benchmark` | Receita e grade Full conferidas em dry-run e por testes. A execução das 540 corridas permanece pendente |
| `evaluate` | Avaliação Quick executada. No modo oficial, detectou a ausência do Full e terminou com o bloqueio esperado antes de executar predições no teste oficial |
| `compare`, `plots` | Executados na base Quick e na grade Quick do banco oficial. PNGs a 300 DPI e PDFs conferidos |
| `optimize-pid`, `neural-controller` | Comandos executados com as sementes padrão. Resultados repetiram as conclusões registradas |
| `app` | Receita conferida, servidor iniciado com `make app APP_PORT=8513` e endpoint local respondeu `ok` durante a auditoria |

## Correções e limites

- O banco de 20 exemplares parava no pré-processamento porque o treinamento e a avaliação exigiam o Full. Foram adicionadas opções explícitas de integração Quick, com diretórios distintos para modelos, avaliações e figuras. O modo padrão da avaliação continua exigindo o benchmark Full.
- Uma grade totalmente divergente podia deixar o CSV sem colunas de métricas e manter um gráfico anterior no diretório. O benchmark conserva as colunas de métricas e produz um gráfico que identifica a ausência de configurações com três repetições concluídas.
- A leitura de registros de falha no Pandas preenchia texto em uma série numérica quando o CSV tinha só valores vazios. A conversão para string passa a ocorrer antes do preenchimento. A auditoria acrescentou testes do hash do enunciado e da leitura integral dos dois NPZs, e verificou a reconstrução dos alvos.
- As três divergências na regressão da grade Quick oficial continuam registradas. O contraste de ativações a 10 neurônios e os outros hiperparâmetros fixos é informativo. Variar vários fatores juntos em outros pontos do Quick não isola efeitos independentes.
- Na avaliação de integração havia apenas três casos de teste. Todos tinham a classe Inadequado, e as redes e o baseline acertaram os três. Na regressão desse smoke test, o baseline de média teve menor MSE que as três redes. Esses resultados verificam o fluxo e têm alcance estatístico insuficiente para concluir desempenho oficial.
- O benchmark Full, a avaliação oficial e o paper de uma coluna seguem pendentes. A estabilidade matemática do controlador neural também permanece sem demonstração. Opcionais como K-means não compõem os critérios de aprovação do professor.
