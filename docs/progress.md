# Progresso

## Etapa inicial

- Enunciado, programa PID e quatro datasets analisados. A matriz cobre a referência PID, os oito itens do professor e os três subitens de comparação de RNAs.
- O repositório de trabalho `ia` estava sem commits e continha o ambiente virtual e o arquivo de dependências. Os materiais estavam em `../rna-pid`, junto de uma estrutura inicial com módulos, scripts e testes vazios. A estrutura serviu como referência para os módulos planejados em `ia`.
- O PDF, o `PID.m` e os quatro datasets foram copiados para este repositório. Os seis pares de arquivos têm SHA-256 idêntico.
- A RNA, o simulador e a interface estão planejados. Ainda não há experimentos executados.

## Verificações executadas

| Comando ou verificação | Resultado |
| --- | --- |
| `git status`, `git ls-files`, `rg --files`, `find` e `ls` | Inventário do workspace e da estrutura de referência |
| `pdftotext -layout ../rna-pid/docs/enunciado.pdf -` e leitura do `PID.m` e dos TXT | Enunciado, parâmetros da simulação e formatos dos dados documentados |
| `MPLCONFIGDIR=/tmp make check` | Python 3.14.10, `pip check` sem conflitos e importação das nove bibliotecas bem-sucedida |
| `make test` | pytest 9.2.0 coletou zero testes e retornou código 5 |
| `.venv/bin/python` com Pandas, hashlib e tomllib | Formatos, dimensões, alvos one-hot, linha duplicada, integridade dos materiais e alinhamento das versões diretas conferidos |
| `make --version` | GNU Make 4.4.1 |

Foi validado o ambiente virtual existente. A instalação limpa das dependências ainda não foi executada.

## Pendências

- Implementar a simulação e validar as métricas calculadas por curva.
- Definir entradas, modalidade, critério de alvos e protocolo de comparação. O domínio nominal é estável por polos, conforme a demonstração em [Matemática](mathematics.md).
- Gerar os 1.000 exemplares e implementar e testar a RNA e a avaliação.
- Executar os experimentos, construir a interface e redigir o paper de uma coluna.

## Inspeção dos datasets originais

- Implementados o leitor TXT, a validação dos esquemas e valores, a separação entre entradas e alvos, a identificação de duplicatas, as estatísticas descritivas e a correlação de Pearson.
- As amostras 10 e 14 de `nao_supervisionado.txt` são idênticas. As duas foram mantidas, e as 15 amostras entram nas estatísticas e nos gráficos. Os arquivos sem saídas desejadas são representados com `targets=None`.
- `make inspect-data` concluiu com sucesso. Os quatro relatórios em `results/data-inspection/` somam 12 CSVs e 8 PNGs. Os CSVs foram conferidos quanto a dimensões, contagens e duplicatas. Os PNGs foram validados com Pillow.
- `make test` passou com 18 testes, incluindo SHA-256 dos cinco arquivos originais em `data/raw/`, formatos, dimensões, valores inválidos e ausentes, alvos e duplicatas.

## Simulação PID em Python

- Implementadas a planta, o PID ideal, a composição em realimentação negativa unitária e a resposta ao degrau na grade original. As funções também expõem polos, estabilidade, ganho DC e amostragem uniforme com semente.
- Documentadas a equivalência com o MATLAB, a derivação da malha fechada e a prova de estabilidade em todo o domínio. O hash SHA-256 de `data/raw/PID.m` foi conferido.
- `make test` passou com 35 testes. Os 17 novos casos cobrem ganhos fixos, os oito vértices do domínio, respostas de referência por frações parciais com SciPy, polos marginais e instáveis e o sorteio reproduzível.
- `make simulate-pid` gerou cinco PNGs, validados com Pillow. No caso dos limites inferiores, a saída em 6 s foi 0,356579 e o ganho DC foi 1.
- A extração de métricas transitórias por curva e a geração do banco com 1.000 exemplares permanecem nas etapas posteriores.

## Métricas das respostas temporais

- Implementadas as métricas individuais por curva, com valor de regime obtido do ganho DC de sistemas estáveis. O limiar de 1% foi registrado como tempo de cruzamento. Fórmulas, unidades e convenções constam em mathematics.md.
- A análise preserva as amostras e as métricas da janela original. A extensão configurável só é executada quando o caso fica fora da banda de 2% no fim dos 6 s.
- make test passou com 56 testes, incluindo 21 novos casos para respostas analíticas, comparação com control.step_info, condições de borda e preservação da janela original.
- make simulate-pid gerou quatro gráficos individuais anotados e um comparativo. No caso dos limites inferiores, a curva ficou fora da banda aos 6 s e a janela de 80 s registrou acomodação em 61,2328 s.

## Geração do dataset principal

- Implementados os modos Quick e Full com 20 e 1.000 exemplares, respectivamente. Os dois modos usam diretórios distintos e a semente padrão 42 pode ser configurada.
- A geração usa um vetor temporal compartilhado e grava as curvas em uma matriz temporária mapeada em disco, compactada no NPZ ao fim da execução. O CSV registra métricas de 0 a 6 s, polos, estabilidade, acomodação e falhas por exemplar.
- `make dataset-quick` executado com a semente 42. Foram verificadas 20 curvas de 60.001 pontos, 20 sistemas estáveis, 7 acomodações dentro dos 6 s, nenhuma falha numérica e quatro gráficos PNG. Os arquivos oficiais não foram gerados nesta execução.
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 62 testes. Os testes do gerador cobrem as duas contagens em grade reduzida, os intervalos, o alinhamento CSV/NPZ, a reprodutibilidade, o isolamento do Quick, o registro de falhas e o histograma de uma métrica com variação de arredondamento.
- A execução Full na grade original e a definição dos alvos permanecem pendentes.

## Preparação supervisionada

- `make dataset` concluiu a simulação oficial com a semente 42. O CSV contém 1.000 exemplares, 413 acomodações em até 6 s e nenhuma falha numérica.
- `make preprocess` dividiu os 1.000 IDs em 700 de treino, 150 de validação e 150 de teste. Todos foram aptos. A escala das entradas, a escala das métricas e o corte de classe foram ajustados somente no treino.
- Com percentil 50, o corte de custo foi 0,37828001. As classes Adequado e Inadequado tiveram, respectivamente, 257 e 443 exemplares no treino, 70 e 80 na validação e 62 e 88 no teste.
- Foram validados o alinhamento dos IDs, o SHA-256 do CSV fonte, os parâmetros das escalas, a fórmula do escore, as classes one-hot e os dois PNGs. O modo Quick também foi executado, com 14/3/3 IDs em pasta separada.
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 70 testes. Os oito novos casos cobrem divisão, escalas, ausência de vazamento, extremos, censura, elegibilidade e critério de classificação.

## Neurônio artificial

- Implementados em NumPy a inicialização Xavier uniforme com semente, a soma ponderada, a adição do bias e a propagação direta com sigmoide, tangente hiperbólica ou identidade. As derivadas usam fórmulas independentes, com exponenciais de argumento não positivo quando aplicáveis.
- `make neuron` processou as 10 entradas de `dados_00.txt` com pesos (0,5, −0,75, 0,25) e bias −0,2. A demonstração usa apenas propagação direta. O CSV foi conferido, e os dois PNGs de ativações e derivadas foram validados.
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 81 testes. Os 11 novos casos cobrem resultados analíticos, propagação em lote, derivadas, potenciais extremos, dimensões e reprodutibilidade.

## Arquitetura feedforward

- Implementada em NumPy uma rede totalmente conectada com uma camada intermediária e dimensões, ativações e semente configuráveis. A inicialização Xavier é compartilhada com o neurônio, e os biases começam em zero.
- A propagação retorna entradas, potenciais e ativações de cada camada. Há predição individual ou em lote, com saída linear para regressão e softmax disponível para classificação multissaída.
- A exportação em NPZ preserva dimensões, ativações, semente e parâmetros. A documentação matemática especifica as formas, as operações matriciais e a estratégia de inicialização.
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 89 testes. Oito novos casos cobrem cálculos manuais, predição em lote, softmax com valores extremos, inicialização e exportação e carregamento.
- A implementação do treinamento por backpropagation fica para a etapa seguinte.

## Error Backpropagation e treinamento

- Implementados MSE, sua derivada, deltas, gradientes de pesos e biases e verificação independente por diferenças finitas centrais. A derivação para saída softmax usa o jacobiano da ativação com MSE.
- Implementado SGD com uma atualização por amostra, momento entre passos, permutação com semente própria, histórico desde a época 0, tolerância, limite de épocas e early stopping. Com validação, são restaurados os pesos e biases da melhor época, inclusive a época 0.
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 100 testes. Os 11 novos casos cobrem gradientes, atualização com momento, queda do erro, restauração e reprodutibilidade. As equações estão em [Matemática](mathematics.md#error-backpropagation).

## Validação nos datasets originais

- `make examples` executou quatro experimentos independentes. O neurônio comparou sigmoide e tanh na propagação direta das 10 amostras. A análise não supervisionada manteve os 15 registros, confirmou a duplicata nas posições 10 e 14 e exportou Min-Max, Z-score, estatística descritiva e correlação.
- Para classificação, as 18 predições reservadas em três dobras estratificadas obtiveram MSE 0,067770 e acurácia de 88,89% (16/18). Na regressão, as 20 predições reservadas em cinco dobras obtiveram MSE 0,001197, RMSE 0,034601, MAE 0,024698 e R 0,972769.
- Foram conferidos os CSVs, os manifestos das dobras e os 10 gráficos PNG. O protocolo ajusta o Z-score no treino de cada dobra. O README registra os comandos e a metodologia detalha as limitações das amostras pequenas.
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 103 testes.

## Treinamento inicial no PID

- Implementados `make train`, `make train-regression` e `make train-classification`. Cada tarefa usa os 700 exemplares de treino e os 150 de validação definidos no manifesto oficial, com o Z-score já ajustado no treino.
- `make -j2 train` executou as duas configurações iniciais. A regressão restaurou a época 18 (MSE de validação 0,00345107) e a classificação restaurou a época 464 (MSE 0,02341046). As duas execuções encerraram por paciência, com 58 e 504 épocas, respectivamente.
- Os artefatos NPZ, JSON, CSV e PNG foram verificados. As redes recarregadas reproduziram o melhor MSE de validação. Os 150 exemplares de teste seguem reservados para avaliação final.
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 106 testes, incluindo isolamento dos valores do teste e conferência da restauração. O [protocolo de treinamento](training.md) registra a configuração inicial e os resultados observados.

## Benchmark de hiperparâmetros

- Implementados `make benchmark-quick` e `make benchmark`, com as tarefas separadas, três sementes por configuração, checkpoints por execução e ranking pelo MSE médio de validação.
- Executado o Quick com 24 tentativas. Houve 21 conclusões e três divergências numéricas na regressão, registradas nos checkpoints. Os gráficos e rankings das duas tarefas foram gerados.
- A medição por época do Quick projeta cerca de 10,1 h para o cenário Full em que as 540 execuções atingem 1.000 épocas. O Full permanece pendente. [Protocolo, resultados e estimativa](benchmark.md)
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 109 testes. A retomada do Quick preservou os modelos e registros já gravados.

## Comparação e avaliação final

- Implementados `make compare`, `make plots` e `make evaluate`. A comparação usa validação e conserva as 24 tentativas Quick, incluindo as três divergências. A avaliação seleciona as três repetições da configuração vencedora em cada tarefa somente após a consolidação do Full.
- Implementadas métricas de regressão, incluindo Pearson R e coeficiente de determinação R², métricas de classificação globais e por classe, e baselines ajustados somente com alvos do treino. As [equações](mathematics.md#métricas-da-avaliação-final) registram as condições de indefinição.
- `make plots` gerou e permitiu conferir 14 PNGs a 300 DPI e 14 PDFs relativos às comparações Quick e aos treinamentos iniciais. Foram verificados a seleção e os relatórios finais de ponta a ponta com dados sintéticos temporários.
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 113 testes. `make evaluate` identificou a ausência do benchmark Full antes de acessar o conjunto oficial de teste. Os resultados finais oficiais permanecem pendentes do Full.

## Sintonia PID assistida pela RNA

- `make optimize-pid` avaliou 1.000 novas trincas com semente 2027 e simulou 10 por estratégia, com o mesmo universo e critérios. Todas as simulações foram válidas. Os escores médios simulados foram 0,857920 para a seleção RNA e 0,708340 para a seleção aleatória.
- Foram conferidos o alinhamento dos escores previstos e dos IDs selecionados, a ausência de trincas repetidas em relação ao banco oficial e os três PNGs. Os resultados e os tempos de inferência e simulação estão documentados em [Sintonia assistida](optimization.md).
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 116 testes.

## Substituição direta do controlador em simulação

- make neural-controller gerou 23 trajetórias independentes do banco PID, em partições de 12 para treino, 4 para validação e 7 para teste. A RNA foi restaurada na época 58.
- No teste fechado, o PID e a referência linear acomodaram em todos os sete casos. A RNA acomodou nos quatro casos dentro do intervalo de treino e em um dos três casos de extrapolação. Todas as malhas completaram a janela de 6 s. As simulações com ações não finitas ou excessivas foram verificadas em testes de borda.
- Foram conferidos a integridade do NPZ e do manifesto, a reprodução do PID pela referência linear, os CSVs e oito pares de PNG e PDF. O [protocolo](neural-controller.md) registra as equações, os resultados e as limitações.
- `MPLCONFIGDIR=results/.matplotlib make test` passou com 123 testes. Os sete casos novos cobrem a planta discretizada, a derivada sem pico de referência, as proteções, as partições e a equivalência da referência linear.

## Interface Streamlit

- Implementadas nove páginas independentes para visão geral, datasets, simulação PID, neurônio, rede neural, treinamento, benchmark, resultados e comparação de controladores. Os componentes reutilizam os módulos do projeto e mostram gráficos interativos Plotly e figuras exportáveis Matplotlib.
- Geração de dados, preparação e benchmark são iniciados sob demanda, com registro de andamento e erros. O treinamento interativo atualiza o progresso por época. O cache de CSV é invalidado pelo horário de modificação e pelo tamanho do arquivo.
- `make app APP_PORT=8513` iniciou o Streamlit em `127.0.0.1:8513`. `MPLCONFIGDIR=results/.matplotlib make test` passou com 135 testes. Os 12 novos casos verificam as nove páginas, abertura sem disparar operações demoradas, simulação de duas curvas, gradientes e treinamento interativo de uma época.
- A interface identifica a avaliação final como pendente enquanto os artefatos do benchmark Full estiverem ausentes. [Manual da interface](interface.md)

## Auditoria técnica, matemática e acadêmica

- Enunciado relido e rastreado item por item. Os seis originais coincidiram byte a byte com os arquivos de referência. Os 1.000 exemplares oficiais e os 20 Quick tiveram ganhos, polos, respostas, métricas, partições e alvos auditados.
- O fluxo Quick passou de geração e pré-processamento a treinamento, benchmark, avaliação e gráficos, com saídas isoladas. Na base reduzida foram 24 corridas concluídas e três IDs de teste por tarefa.
- Corrigidos a dependência exclusiva do Full no fluxo de integração, o caso de comparação com uma grade totalmente falha e um preenchimento de dados ausentes incompatível com versões futuras do Pandas.
- A suíte final passou com 139 testes. Todos os alvos Make tiveram suas receitas conferidas, e o relatório distingue os comandos executados, o dry-run dos alvos Full e o bloqueio esperado da avaliação oficial. O endpoint de saúde do Streamlit respondeu `ok`.
- A comparação fatorial Full, a avaliação oficial dos selecionados e o paper de uma coluna permanecem pendentes. [Auditoria e evidências](audit.md)

## Artigo, apresentação e exportação

- Elaborados o artigo em português brasileiro com resumo e abstract, o [roteiro de 16 tópicos](presentation.md) e as [26 perguntas de preparação](questions.md). O artigo separa benchmark Quick no banco oficial, avaliação de integração e aplicações de controle.
- `make paper-assets paper-check paper paper-zip` preparou as tabelas e figuras, validou estaticamente 36 arquivos, 56 rótulos e sete fontes bibliográficas, e exportou `results/article/RNA-PID-Overleaf.zip`. A integridade do ZIP foi conferida com `unzip -tq`.
- As 15 figuras PDF foram abertas com ferramentas Poppler e conferidas em uma folha de revisão. O ambiente não dispõe de pdfLaTeX e BibTeX. O PDF do artigo e as verificações de margens pelo log de compilação permanecem pendentes. Nenhuma distribuição LaTeX foi instalada.
- `make test` passou com 139 testes. Os hashes dos originais coincidiram com os registrados na auditoria. O benchmark Full, o teste oficial e o preenchimento da autoria e docente permanecem pendentes.

## Guia técnico de estudo — 13/12/2026

- Criado o [guia técnico para a defesa](technical_study_guide.md). Conferidos os 28 alvos do Makefile, 127 excertos Python contra as linhas de origem, os caminhos de 17 figuras e o exemplo numérico 2–2–1 com propagação direta e gradientes analíticos.
- Verificados os 171 identificadores locais do Full de regressão contra a grade prevista. Há 165 conclusões, cinco falhas e uma interrupção. A consolidação Full e a avaliação oficial permanecem pendentes. Documentadas a coincidência das 20 trincas Quick com o início do banco oficial e a pequena divergência de IAE em test-07.
- Passaram 25 testes selecionados de neurônio, propagação e derivação. O comando `make paper-check` confirmou 36 arquivos, 56 rótulos, sete fontes e 15 figuras. O ZIP existente passou na verificação de integridade e seu conteúdo coincidiu com os fontes. Não foram reiniciados treinamentos, benchmarks ou simulações. O artigo e a implementação foram preservados.
