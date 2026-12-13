# Metodologia

## Materiais examinados

O `PID.m` gera 1.000 trincas uniformes de ganhos e simula respostas a um degrau unitário em malha fechada. As faixas são Kp entre 0,5 e 50, Ki entre 0,2 e 10, e Kd entre 0,1 e 5. A grade vai de 0 a 6 s com passo de 0,0001 s. O código usa a última amostra como referência final e calcula o sobresinal absoluto para cada curva. Nos laços finais, `Y(i)` e `t(i)` usam indexação linear, e as comparações usam vetores de limiares. Isso impede interpretar os resultados desses laços como métricas calculadas individualmente para as 1.000 curvas.

| Arquivo | Registros | Estrutura |
| --- | ---: | --- |
| `dados_00.txt` | 10 | Três colunas `x`, separadas por tabulação, com vírgula decimal e sem coluna de alvo |
| `nao_supervisionado.txt` | 15 | Quatro colunas `x`, separadas por espaços, com ponto decimal, sem alvo e com uma linha duplicada |
| `supervisionado_1.txt` | 18 | Quatro colunas `x` e três colunas `d1` a `d3` com alvos one-hot, separadas por espaços |
| `supervisionado_2.txt` | 20 | Três colunas `x` e um alvo numérico `d`, separados por espaços |

Os cabeçalhos e conteúdos fornecidos não identificam ganhos PID, séries temporais nem o significado físico das variáveis. Os arquivos supervisionados podem servir a verificações auxiliares dos formatos. O banco principal virá da simulação de 1.000 trincas conforme o enunciado.

## Etapas e critérios de saída

1. **Base e configuração.** Inventariar os originais, rastrear requisitos e validar o ambiente.
2. **Simulação e métricas.** Implementar a dinâmica em `src/pid/` e validá-la com casos analíticos. Calcular métricas por curva e sinalizar quando o horizonte for insuficiente.
3. **Dataset e protocolo de alvos.** Gerar 1.000 exemplos com identificadores e sementes. Documentar entradas, modalidade e critérios antes de avaliar o teste. Esta etapa depende das curvas para gerar o banco e pode definir seu esquema em paralelo.
4. **RNA manual.** Implementar em `src/rna/` e verificar previsão, gradientes e atualização com momento em dados pequenos. Pode ser executada sem o banco PID.
5. **Avaliação e comparação.** Implementar métricas verificáveis com exemplos independentes. Com o banco e a RNA disponíveis, comparar topologias, taxas e duas ativações.
6. **Apresentação.** Preparar visualizações, interface Streamlit e paper de uma coluna com dados e métricas das execuções registradas.

## Protocolo experimental proposto

Usar Kp, Ki e Kd como entradas para prever a qualidade sem receber a resposta simulada. As métricas temporais determinam os alvos. Registrar a finalidade do modelo, a escala dos alvos e o vínculo com a proposta de controle. Para demonstrar substituição em malha fechada, seria necessário definir e validar uma saída de atuação, além da tarefa de escore ou classificação prescrita pelo enunciado.

A [preparação supervisionada](preprocessing.md) disponibiliza o escore contínuo e as classes de desempenho para avaliação posterior. As classes consideram custo e acomodação. A estabilidade é avaliada separadamente pelos polos.

Separar treino, validação e teste com sementes configuráveis. Ajustar normalização no treino e selecionar a melhor configuração na validação. Registrar identificadores das divisões, métricas, hiperparâmetros e versões. Usar o mesmo conjunto de teste reservado na avaliação final e relatar a estratégia de comparação adotada.

## Inspeção dos datasets didáticos

| Arquivo | Finalidade na inspeção | Limitação |
| --- | --- | --- |
| `dados_00.txt` | Exercitar leitura com tabulação e vírgula decimal e descrever os três atributos | Dez registros e nenhuma saída desejada |
| `supervisionado_1.txt` | Validar leitura de três saídas one-hot em um exemplo de classificação | Dezoito registros, sem significado das classes ou das entradas especificado |
| `supervisionado_2.txt` | Validar leitura de uma saída contínua em um exemplo de regressão | Vinte registros, sem unidades ou significado físico do alvo especificados |
| `nao_supervisionado.txt` | Descrever quatro atributos e identificar linhas repetidas | Quinze registros sem alvo. As amostras **10 e 14** são idênticas, contando a partir de 1 e excluindo o cabeçalho. Ambas permanecem na análise |
| `PID.m` | Referência da simulação a ser reproduzida em Python | Código-fonte sem registros tabulares para inspeção exploratória |

Execute `make inspect-data` para gerar relatórios em `results/data-inspection/`, com uma pasta por TXT. Cada pasta contém estatísticas descritivas, correlações de Pearson e posições duplicadas em CSV, além de histogramas dos atributos e um mapa de correlação em PNG. Estatísticas e correlações incluem as saídas desejadas quando fornecidas. Correlações indefinidas aparecem vazias no CSV e no mapa. Duplicatas são comparadas pela linha inteira, incluindo as saídas quando fornecidas.

O leitor aceita cabeçalho explícito ou colunas numeradas em arquivos sem cabeçalho. O modo de espaços em branco aceita espaços, tabulações e sua combinação. Use o modo tabulado quando tabulações consecutivas indicarem campos vazios. Em arquivos separados por espaços, represente campos ausentes com marcadores como `NA`. O carregamento valida dimensões, nomes e ordem de colunas, valores finitos e, quando declarada, a codificação one-hot. Problemas de valor são relatados por posição e coluna. As tabelas sem saídas desejadas são carregadas com `targets=None`.

As correlações são descritivas e sensíveis ao tamanho reduzido das amostras. Os materiais tabulares servem para verificar a leitura e explorar formatos, enquanto o banco do experimento PID será gerado conforme o enunciado.

## Validação didática da RNA

1. **Neurônio.** Para cada uma das dez amostras de `dados_00.txt`, a soma é $u=0{,}5x_1-0{,}75x_2+0{,}25x_3$. A sigmoide e a tangente hiperbólica recebem o mesmo potencial $z=u-0{,}2$. O CSV e o gráfico registram a propagação direta. O arquivo é desprovido de alvos.
2. **Classificação.** A validação cruzada divide os 18 exemplares em três dobras estratificadas pelas classes `d1`, `d2` e `d3`. A rede usa quatro entradas, quatro neurônios tanh e três saídas softmax comparadas aos alvos one-hot. A classe prevista é a de maior saída. O MSE usa todas as componentes, e a acurácia é a fração de classes corretas. A matriz de confusão apresenta classes desejadas nas linhas e previstas nas colunas.
3. **Regressão.** A validação cruzada divide os 20 exemplares aleatoriamente em cinco dobras de quatro. A rede usa três entradas, quatro neurônios tanh e uma saída linear. O RMSE é a raiz do MSE, o MAE é a média dos erros absolutos e o índice R é a correlação de Pearson entre valores desejados e previstos. R fica indisponível caso uma das séries seja constante. O gráfico de evolução mostra o MSE de treino por dobra. A comparação desejado versus previsto usa somente as predições das amostras excluídas de cada treinamento.
4. **Análise não supervisionada.** Os 15 exemplares e quatro atributos foram usados na estatística descritiva, correlação de Pearson, Min-Max e Z-score. Os ajustes das escalas usam todos os registros porque a finalidade é descritiva. As posições 10 e 14, contadas a partir de 1 após o cabeçalho, são idênticas e foram preservadas nas tabelas e nos gráficos. O arquivo contém somente atributos.

Nos experimentos 2 e 3, a configuração é fixa em 100 épocas máximas, taxa de aprendizagem 0,03, momento 0,6, tolerância zero e semente padrão 42 para partição e embaralhamento. Cada dobra inicializa uma nova rede com a semente base somada ao número da dobra. O Z-score é ajustado apenas nas amostras de treino. As amostras reservadas da dobra são usadas somente para predição. Os indicadores finais agregam uma predição fora da amostra por exemplo. Os relatórios JSON guardam as sementes, os parâmetros e os IDs de treino e avaliação de cada dobra.

A configuração fixa evita selecionar hiperparâmetros usando as predições reservadas. Com 18 e 20 amostras, uma única observação pode alterar os índices de forma relevante. Os conjuntos de treino das dobras se sobrepõem, e as dobras não são réplicas estatísticas independentes. Os resultados servem à validação didática do código. Uma estimativa de generalização para o problema PID requer o banco e o protocolo próprios.
