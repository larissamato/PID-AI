# Requisitos e rastreabilidade

Fonte primária do IFG em [enunciado.pdf](enunciado.pdf), com [PID.m](../data/raw/PID.m) como referência. A auditoria de 10 de dezembro de 2026 detalha implementações, testes e lacunas em [audit.md](audit.md).

| Origem | Requisito do professor | Implementação | Evidência e status |
| --- | --- | --- | --- |
| Descrição | Aplicativo próprio em MATLAB ou Python para simulação da RNA por retropropagação | `app.py`, `src/ui/`, `src/rna/` | **Atendido.** Aplicativo Python, nove páginas testadas e retropropagação manual verificada por diferenças finitas |
| Referência PID | Usar o programa distribuído como base | `src/pid/simulation.py`, `src/pid/metrics.py` | **Atendido.** Original preservado. Planta, realimentação, degrau e grade comparados com referência analítica |
| 1 | Gerar 1.000 trincas de ganhos aleatórios | `scripts/generate_dataset.py`, `src/pid/dataset.py` | **Atendido.** CSV e NPZ oficiais auditados, incluindo 1.000 IDs, ganhos, polos e curvas |
| 2 | Definir as entradas da RNA | `src/preprocessing/supervised.py`, `src/rna/pid_training.py` | **Atendido.** Kp, Ki, Kd. Alterações nos dados reservados preservam os ajustes do treino |
| 3 | Definir o critério de qualidade das curvas com métricas temporais | `src/pid/metrics.py`, `src/preprocessing/supervised.py` | **Atendido.** Fórmulas e pesos documentados, métricas validadas com casos analíticos |
| 4 | Segmentar o banco e atribuir os alvos | `src/preprocessing/supervised.py`, `scripts/preprocess_dataset.py` | **Atendido.** Manifesto oficial de 700/150/150 IDs e alvos recompostos na auditoria |
| 5 | Escolher regressão com escore ou classificação estável/instável em 1-de-n | `weighted_cost` e `prepare_supervised` | **Atendido pela regressão.** A classificação adicional one-hot representa adequação transitória. A estabilidade por polos tem uma classe no domínio original |
| 6 | Comparar RNAs próprias em treinamento e teste e identificar a melhor | `scripts/train_models.py`, `scripts/benchmark.py`, `scripts/evaluate_models.py` | **Parcial.** Treino inicial e integração Quick executados. Falta executar a grade Full e avaliar os vencedores no teste oficial |
| 6(a) | Variar a largura intermediária | `src/evaluation/benchmark.py` | **Parcial.** Quick compara larguras 3, 10 e 20 com outros fatores também variando. Full inclui 3, 5, 10, 15 e 20 |
| 6(b) | Variar taxas de aprendizagem e momento | `src/evaluation/benchmark.py`, `src/rna/training.py` | **Parcial.** Quick contém três níveis de cada fator em combinações conjuntas. A comparação fatorial Full ainda está pendente |
| 6(c) | Testar duas ativações intermediárias | `src/rna/neuron.py`, `src/evaluation/benchmark.py` | **Atendido no Quick.** Sigmoide e tanh comparadas com 10 neurônios, taxa 0,01 e momento 0,5. Falta a comparação Full |
| 7 | Comparar erro, índice R e matriz de confusão para classificação | `src/evaluation/metrics.py`, `scripts/evaluate_models.py` | **Parcial.** Métricas testadas e exportadas no Quick e nos exemplos auxiliares. Resultados oficiais de teste pendentes |
| 8 | Entregar o trabalho em formato paper de uma coluna | `docs/overleaf/main.tex` e seções modulares | **Redigido e exportado.** Fonte A4 de uma coluna e ZIP verificados estaticamente. Compilação e inclusão dos resultados oficiais pendentes |

O banco de exemplos auxiliares, o K-means didático opcional, a sintonia assistida e a imitação da ação do PID são extensões do projeto. O experimento de imitação mede comportamento em malha fechada na janela observada. A estabilidade matemática do modelo neural permanece em aberto.
