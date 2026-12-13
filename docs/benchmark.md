# Benchmark de hiperparâmetros do PID

Execute `make benchmark-quick` ou `make benchmark` após gerar e preparar o banco oficial. As duas tarefas usam os mesmos 700 exemplares de treino, 150 de validação e o Z-score pré-ajustado no treino. Os 150 exemplares de teste permanecem reservados.

| Modo | Configurações por tarefa | Repetições | Épocas máximas | Paciência | Total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Quick | 4 | 3 | 20 | 10 | 24 |
| Full | 90 | 3 | 1.000 | 40 | 540 |

O Full cruza larguras 3, 5, 10, 15 e 20, taxas 0,001, 0,01 e 0,05, momentos 0, 0,5 e 0,9 e ativações sigmoide e tanh. O Quick usa as seguintes combinações (largura, taxa, momento, ativação):

- (3, 0,001, 0, sigmoide)
- (10, 0,01, 0,5, sigmoide)
- (10, 0,01, 0,5, tanh)
- (20, 0,05, 0,9, tanh)

Cada configuração repete as sementes 42, 73 e 101, compartilhadas entre configurações para a inicialização e o embaralhamento. O passo estocástico continua usando backpropagation manual. Como entradas e alvos são validados antes das épocas, a passagem interna reutiliza o caminho NumPy sem repetir essa validação para cada amostra. Os MSEs registrados são os da época restaurada pelo early stopping. O ranking por tarefa considera exclusivamente o MSE médio de validação e requer as três repetições concluídas. Os desvios-padrão entre sementes são amostrais.

## Retomada e saídas

Cada pasta em `results/pid-benchmark/<modo>/<tarefa>/` contém `runs.csv`, `ranking.csv` e o gráfico das até dez configurações mais bem classificadas. Os checkpoints JSON guardam hiperparâmetros, métrica, estado e metadados dos dados. Cada execução concluída também tem um NPZ do modelo restaurado. O identificador incorpora o protocolo, a configuração, as sementes e a proveniência da partição.

Após uma interrupção, execute o mesmo comando. A execução incompleta é reiniciada desde a semente original e os resultados concluídos são reutilizados. Falhas numéricas ficam registradas e podem ser tentadas novamente com `python -m scripts.benchmark --mode quick --retry-failed`, usando o ambiente do projeto e backend gráfico apropriado. O progresso e o tempo restante são estimados por tarefa com a média das durações concluídas. O bloqueio por pasta evita duas execuções concorrentes da mesma tarefa e modo.

## Primeira execução Quick e custo

O Quick completou 21 dos 24 treinamentos. As três falhas foram estouros numéricos na regressão com 20 neurônios, tanh, taxa 0,05 e momento 0,9. A configuração ficou fora do ranking de regressão.

| Tarefa | Melhor configuração entre as testadas no Quick | MSE médio ± desvio-padrão |
| --- | --- | --- |
| Regressão | 10 neurônios, taxa 0,01, momento 0,5, tanh | 0,001859 ± 0,000223 |
| Classificação | 20 neurônios, taxa 0,05, momento 0,9, tanh | 0,045779 ± 0,022660 |

As execuções concluídas somaram 28,1 s de treinamento. Foram observados 0,058 s por época de regressão e 0,076 s por época de classificação. Extrapolar essas médias para 270 execuções de 1.000 épocas em cada tarefa dá **cerca de 10,1 horas em sequência**. A duração real depende da topologia, da parada antecipada e da carga da máquina. O Quick limita a duração de treino e só cobre quatro configurações. O Full permanece pendente.
