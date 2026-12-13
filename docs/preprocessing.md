# Preparação supervisionada do PID

## Entradas e divisão

As únicas entradas da RNA são Kp, Ki e Kd, nessa ordem. As métricas temporais são calculadas a partir da simulação e usadas na construção dos alvos. A RNA pode, assim, receber uma trinca de ganhos sem exigir a curva simulada na predição.

Os identificadores são ordenados e permutados por um gerador NumPy com semente configurável, padrão 42. O Full separa 700 IDs para treino, 150 para validação e 150 para teste. O Quick separa 14, 3 e 3. A divisão ocorre antes da análise de elegibilidade e é independente das métricas e das classes. Os IDs continuam no manifesto quando um exemplar é inelegível. A divisão aleatória sem estratificação permite proporções diferentes de classe entre partições.

## Escalas e alvo de regressão

Com NumPy, cada coluna de entrada é transformada por Min-Max, $(x-x_{\min})/(x_{\max}-x_{\min})$, ou Z-score, $(x-\mu)/\sigma$, com desvio padrão populacional. As estatísticas de ambas as alternativas são ajustadas exclusivamente nos exemplares aptos do treino. Quando a amplitude ou o desvio é zero, usa-se divisor 1. A transformação das entradas preserva extrapolação. Em particular, a saída Min-Max das entradas pode ficar fora de $[0,1]$.

Para os alvos, o Min-Max das quatro métricas usa o treino apto e é truncado a $[0,1]$ em todas as partições. O peso de cada parcela é fixado antes da divisão.

| Métrica | Peso |
| --- | ---: |
| Tempo de subida entre 10% e 90% | 0,25 |
| Tempo de acomodação com faixa de 2% | 0,35 |
| Overshoot percentual | 0,25 |
| IAE na janela original | 0,15 |

Para as métricas transformadas $m_i$, $J=\sum_i w_i m_i$ e $\mathrm{Score}=1/(1+J)$. Com os pesos não negativos que somam 1 e o truncamento, $0\le J\le 1$ e $0{,}5\le\mathrm{Score}\le1$, inclusive em amostras fora dos limites do treino. Custos menores representam desempenho melhor neste critério. Extremos do treino influenciam a escala, e valores além de um extremo ficam empatados naquela métrica após o truncamento.

Para uma curva que não acomodou até 6 s, a acomodação censurada recebe 7 s apenas no cálculo do alvo. Se a mesma curva também não tiver tempo de subida definido, o tempo de subida recebe a mesma penalidade. Esse valor é uma convenção de custo, sem interpretação como medição ou estimativa física. A penalidade coloca a métrica no extremo desfavorável quando não há exemplos censurados no treino. Falhas de simulação, estados de acomodação indisponíveis ou inconsistentes, ganhos não finitos e métricas necessárias que continuam indefinidas, negativas ou não finitas tornam o exemplar inelegível para supervisão. O CSV fonte conserva as medições e os valores ausentes.

## Alvo de classificação

Uma curva apta recebe **Adequado** se acomodar dentro dos 6 s e tiver custo menor ou igual ao percentil configurado dos custos do treino apto. **Inadequado** é o complemento entre as curvas aptas. O percentil padrão é 50. A codificação one-hot segue a ordem (Adequado, Inadequado), com $(1,0)$ e $(0,1)$, respectivamente.

O limite é relativo à distribuição do treino, e a condição de acomodação é uma exigência adicional. Um percentil de 50 não garante classes igualmente frequentes. Esses rótulos descrevem desempenho transitório. Todo o domínio nominal do PID é assintoticamente estável conforme a [análise dos polos](mathematics.md#estabilidade-pelo-critério-de-routh-hurwitz).

## Execução e artefatos

~~~sh
make preprocess
make preprocess PREPROCESS_MODE=quick
make preprocess PREPROCESS_SEED=123 ADEQUATE_PERCENTILE=60
~~~

O modo padrão lê o CSV produzido por `make dataset`. Os arquivos Full ficam em `data/processed/supervised/`, e os Quick em `data/processed/quick/supervised/`.

- `splits.csv` registra cada identificador, sua partição e elegibilidade.
- `pid_supervised.csv` contém somente exemplares aptos. Para entrada do modelo, selecione um único trio de colunas, com sufixo `_minmax` ou `_zscore`. `quality_score` é o alvo de regressão. `class_adequado` e `class_inadequado` são as saídas de classificação. `quality_cost` permite auditar o alvo.
- `preprocessing.json` registra o SHA-256 do CSV fonte, a semente da divisão, versões, ordem de entradas, pesos, penalidade, percentil, corte efetivo e parâmetros de escala.
- Os histogramas de escores e os gráficos de contagens ficam em `results/pid-preprocess/full/` ou `results/pid-preprocess/quick/`. São descritivos após congelar o critério. O conjunto de teste fica reservado para a avaliação final do modelo.
