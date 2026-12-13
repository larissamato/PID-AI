# Comparação e avaliação final

## Comparação por validação

`make compare` gera tabelas e relatórios do Quick em `results/pid-comparison/quick/`. Após o Full, use `make compare BENCHMARK_MODE=full`. A comparação inclui todas as execuções registradas, inclusive falhas e configurações com desempenho baixo. `runs.csv` contém os resultados individuais e `configurations.csv` apresenta as médias e desvios-padrão amostrais das repetições concluídas e o número de falhas. Configurações com todas as repetições falhas têm células de erro vazias. Os gráficos mostram a topologia, a ativação, a taxa de aprendizagem, o momento, o tempo e a distribuição por configuração. Comparações marginais agrupam níveis de outros fatores e têm interpretação descritiva.

## Avaliação no teste reservado

`make evaluate` exige o benchmark Full consolidado para as duas tarefas. Cada grade precisa conter todas as 270 combinações de configuração e semente, com estado concluído ou falho. A seleção pelo menor MSE médio de validação exige as três repetições bem-sucedidas, com critério de desempate determinístico pelos hiperparâmetros. Avaliam-se as três redes da configuração selecionada. O teste não participa da escolha da arquitetura, dos hiperparâmetros, da semente ou da época. Os hashes dos artefatos de dados são conferidos contra os checkpoints antes de aplicar os modelos.

Na regressão, o baseline prevê a média do escore dos exemplares aptos do treino. Na classificação, prevê a classe majoritária do treino com um vetor one-hot. Um empate usa a primeira classe na ordem Adequado, Inadequado. Os baselines e as redes são avaliados com os mesmos exemplares de teste. As [fórmulas](mathematics.md#métricas-da-avaliação-final) distinguem Pearson R de R² e definem como tratar denominadores zero e séries constantes. Valores indefinidos aparecem vazios em CSV e como traço no relatório.

Os resultados finais ficam em `results/pid-evaluation/`, com tabelas de métricas, predições por ID, resumo das três repetições e relatórios Markdown. Na classificação há matrizes de confusão e medidas por classe. Na regressão há gráficos de valores reais versus previstos e resíduos.

`make plots` refaz as comparações, os gráficos de convergência das configurações iniciais disponíveis e as figuras da avaliação final a partir dos resultados já exportados. As novas figuras são gravadas em PNG a 300 DPI e PDF. Os históricos dos modelos selecionados ficam disponíveis para os checkpoints produzidos pelo benchmark Full com a versão atual.

O benchmark Full ainda está pendente. Os relatórios de comparação Quick e as curvas históricas da configuração inicial estão disponíveis. O comando de avaliação para antes de acessar o teste quando o Full está ausente.
