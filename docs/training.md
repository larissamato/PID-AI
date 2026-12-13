# Treinamento inicial no banco PID

Execute `make train` para as duas tarefas, ou `make train-regression` e `make train-classification` separadamente. Os comandos precisam dos arquivos oficiais de `make dataset` e `make preprocess`.

Ambas as tarefas usam somente Kp, Ki e Kd, com o Z-score já ajustado no treino durante o pré-processamento. A regressão tem topologia 3–10–1 e saída linear para o escore de qualidade. A classificação tem topologia 3–10–2 com saída softmax e ordem one-hot (adequado, inadequado). A camada intermediária usa sigmoide. Cada tarefa inicializa e treina sua própria rede.

O SGD manual usa MSE, taxa de aprendizagem 0,01, momento 0,5, até 1.000 épocas e tolerância de treino de 10⁻⁶. A paciência padrão é 40 épocas sem melhora estrita no MSE de validação. O modelo exportado corresponde ao menor MSE de validação observado, incluindo a possibilidade da época 0. As sementes padrão de inicialização e embaralhamento são 42. As variáveis `TRAIN_NETWORK_SEED`, `TRAIN_SHUFFLE_SEED`, `TRAIN_MAX_EPOCHS` e `TRAIN_PATIENCE` permitem repetir a execução com outros valores.

A configuração inicial é uma referência para a comparação posterior. O manifesto oficial fornece 700 exemplares de treino e 150 de validação, e os 150 IDs de teste ficam reservados para avaliação final. Nenhum parâmetro de pré-processamento é reajustado nesta etapa.

## Artefatos

Cada tarefa grava em sua pasta dentro de `results/pid-training/`:

- `model.npz` contém os pesos e biases restaurados, a topologia, as ativações e a semente de inicialização.
- `metadata.json` registra hiperparâmetros, sementes, normalização, metadados de construção dos alvos, hashes dos dados e do manifesto, melhor época, erros e duração do treinamento. O tempo inclui a chamada de treinamento e exclui a leitura dos dados e a geração dos arquivos.
- `history.csv` contém MSE de treino e validação por época, incluindo a época 0. `convergence.png` marca a melhor época. A última linha do histórico pode corresponder a parâmetros anteriores à restauração.

Para aplicar o modelo a ganhos brutos, transforme as entradas na ordem Kp, Ki e Kd com `(x - offset) / scale` usando `data.normalization` do JSON e passe o resultado ao modelo carregado com `FeedforwardNetwork.load`.

## Primeira execução

Resultados de `make -j2 train` com as sementes padrão e as partições oficiais:

| Tarefa | MSE de validação inicial | Menor MSE de validação | MSE de treino nessa época | Melhor época | Épocas executadas | Tempo |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Regressão | 1,165896 | 0,00345107 | 0,00391176 | 18 | 58 | 4,04 s |
| Classificação | 0,233242 | 0,02341046 | 0,01297676 | 464 | 504 | 39,71 s |

As duas execuções encerraram por paciência. Os modelos foram recarregados dos arquivos NPZ e reproduziram o menor MSE do histórico nas respectivas partições de validação. Os tempos foram medidos com as tarefas executadas em paralelo.
