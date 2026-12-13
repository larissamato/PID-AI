# Simulação do controlador PID

O [programa original](../data/raw/PID.m) foi analisado como referência. A implementação usa Python Control para construir e simular a malha, NumPy para a grade e o sorteio de ganhos e SciPy como referência independente nos testes numéricos. A simulação contínua do Python Control também usa SciPy nas rotinas de álgebra linear.

## Equivalências

| Trecho em PID.m | Equivalente em Python |
| --- | --- |
| Linhas 1–5, limpeza da sessão e símbolo auxiliar | Funções recebem entradas explícitas. O símbolo e o escalar auxiliar não são usados na dinâmica |
| Linhas 7–8, `tf([1], [1 5 3])` e `H = 1` | `build_plant()` usa `control.tf([1], [1, 5, 3])` |
| Linhas 21–25, três chamadas uniformes a `rand` com 1.000 valores | `sample_gains(seed, count=1000)` usa `numpy.random.default_rng`. A distribuição é equivalente, mas a sequência é própria do gerador NumPy |
| Linha 27, `pid(Kp, Ki, Kd)` | `build_controller(kp, ki, kd)` usa `control.tf([kd, kp, ki], [1, 0])` |
| Linha 28, `feedback(C*G,H,-1)` | `build_closed_loop(plant, controller)` usa `control.feedback(controller * plant, 1, sign=-1)` |
| Linhas 29–37, degrau sem deslocamento e grade explícita | `simulate_step()` executa `control.step_response()` para uma única malha SISO, com degrau unitário e condições iniciais nulas. A grade padrão inclui 0 e 6 s em 60.001 pontos |
| Linhas 38–48, estimativa de valor final e limiares | `steady_state_gain()` usa `control.dcgain()`. O exemplo registra separadamente `y(6 s)` e o ganho DC |
| Linhas 50–88, busca dos cruzamentos | O módulo de métricas opera separadamente sobre cada curva, com limiares baseados no ganho DC e acomodação avaliada em cada janela |
| Linhas 90–91, gráfico das respostas | Matplotlib sobrepõe curvas com identificação de cada caso e traça o regime permanente analítico |

A amostragem mantém Kp entre 0,5 e 50, Ki entre 0,2 e 10 e Kd entre 0,1 e 5. As funções de construção também permitem ganhos fixos para análises. Os comentários com outras faixas no MATLAB não participam da execução.

## Problemas identificados

- Na linha 35, `T(:,:,1,i)` pressupõe uma forma específica para o array de modelos. Uma única malha Python é construída para cada trinca, simulada individualmente e associada ao seu vetor de resposta.
- Nas linhas 55–87, `Y(i)` e `t(i)` usam indexação linear. Nas dimensões do script, a iteração percorre a primeira coluna, enquanto `DezPorCento`, `NoventaPorCento`, `UmPorCento` e `DoisPorCento` são vetores com um limiar por curva. Assim os testes em `if` produzem condições vetoriais a partir de uma única curva, e os tempos resultantes são escalares. Uma futura medição por curva deve operar em `Y(:,i)`, ou no vetor correspondente em Python, com os limiares daquela curva.
- Na linha 39, `Yinf(i)` é apenas `y_i(6 s)`. O horizonte pode terminar antes da acomodação. Na linha 40, `mean(Yinf(i))` calcula a média de um escalar e devolve o próprio valor.
- Na linha 42, a diferença absoluta entre o pico e o último ponto usa uma referência dependente do horizonte e não exprime o sobresinal percentual em relação ao regime. Na busca de acomodação, o último instante fora da faixa também difere do primeiro instante após esse ponto. A ausência de um cruzamento deve ser indicada explicitamente, pois zero pode ser um instante válido.

A [derivação matemática](mathematics.md) demonstra a função em malha fechada, a estabilidade e o ganho DC. Em código, `system_poles()` usa `control.poles()` e `is_asymptotically_stable()` verifica se a parte real de cada polo é estritamente negativa.

## Execução

```sh
make simulate-pid
make simulate-pid PID_SEED=123
```

O comando compara os ganhos nos dois extremos simultâneos, um caso fixo interno e um sorteio com semente configurável. O gráfico comparativo fica em `results/pid/step-responses.png`, junto dos quatro gráficos individuais. O sorteio de 1.000 trincas está disponível como função para a etapa do dataset.

Cada resposta individual traz as métricas anotadas. Se a curva não acomodar na janela de 6 s, o comando acrescenta um painel com o horizonte estendido de 80 s. Use `make simulate-pid PID_EXTENDED_HORIZON=100` para configurar o instante final total. O comparativo preserva a janela original.
