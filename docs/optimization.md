# Sintonia assistida pela RNA de regressão

Execute `make optimize-pid` após `make train-regression`. O experimento usa o modelo de regressão inicial salvo e seus metadados. A RNA estima a qualidade de trincas de ganhos. O PID continua a atuar na malha original com a planta e a realimentação do professor.

## Protocolo

1. Gerar um universo compartilhado de 1.000 trincas uniformes com semente 2027. A semente do dataset oficial é 42. Nenhuma das trincas desta execução coincide exatamente com as do banco oficial.
2. Transformar os ganhos com o Z-score já ajustado no treino e prever todos os escores em lote. Ordenar as saídas brutas da regressão por valor decrescente, com a ordem de geração como desempate.
3. Simular as dez primeiras trincas do ranking da RNA. Simular também dez trincas sorteadas uniformemente e sem reposição do mesmo universo, com fluxo aleatório separado. A seleção aleatória independe das saídas da RNA, embora seu escore previsto também seja registrado. Uma trinca selecionada pelas duas estratégias conta uma vez no orçamento de cada uma.
4. Nas duas estratégias, simular o mesmo degrau unitário de 0 a 6 s e usar as mesmas métricas e o mesmo critério para ordenar os controladores simulados. O escore é calculado a partir da subida, acomodação, overshoot e IAE, com os pesos, Min-Max e truncamento já definidos no treino. Tempos censurados são penalizados somente no cálculo do escore. A tabela preserva os tempos efetivamente observados e o estado de acomodação. O ITAE é informado como métrica adicional.

As variáveis `OPTIMIZE_SEED`, `OPTIMIZE_CANDIDATES` e `OPTIMIZE_BUDGET` permitem reproduzir o experimento com outra semente, quantidade de candidatos e orçamento por estratégia.

## Resultados da execução inicial

| Estratégia | Simulações válidas | Acomodaram em 6 s | Escore simulado médio | Melhor escore simulado |
| --- | ---: | ---: | ---: | ---: |
| RNA | 10 | 10 | 0,857920 | 0,916044 |
| Aleatória | 10 | 2 | 0,708340 | 0,814385 |

Melhor controlador de cada estratégia pelo escore medido:

| Estratégia | Kp | Ki | Kd | Escore previsto | Escore simulado | Subida (s) | Acomodação (s) | Overshoot (%) | IAE | ITAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RNA | 22,472411 | 9,738448 | 4,612743 | 0,867533 | 0,916044 | 0,535962 | 2,1399 | 0 | 0,300582 | 0,231153 |
| Aleatória | 11,306902 | 4,993308 | 0,136683 | 0,734532 | 0,814385 | 0,685788 | 4,1782 | 0 | 0,576902 | 0,517319 |

A inferência das 1.000 trincas, incluindo a transformação das entradas, levou cerca de 0,43 ms. As dez simulações, cálculos de métricas e escores levaram 4,14 s no grupo RNA e 4,23 s no grupo aleatório. Esses tempos excluem a escrita dos arquivos e os gráficos e são medições desta execução.

Os arquivos ficam em `results/pid-optimization/`. O CSV `candidates.csv` audita o universo e as seleções. `measurements.csv` registra todas as tentativas, `ranked.csv` ordena por escore simulado, e `best.csv` lista o melhor resultado de cada estratégia. Os três gráficos sobrepõem os melhores de cada grupo e os comparam diretamente.

## Limitações

A comparação descreve uma única semente e um orçamento finito. A ordem prevista pode diferir da ordem simulada. O candidato com maior escore previsto nesta execução obteve 0,829722 de escore simulado, enquanto o melhor resultado medido foi o nono indicado pela RNA. A triagem reduz o número de simulações necessárias para validar candidatos de um universo maior, e a simulação continua necessária para confirmar o desempenho. O experimento cobre somente a planta nominal, o degrau unitário e as faixas originais, sem estimar robustez a perturbações ou variações da planta.
