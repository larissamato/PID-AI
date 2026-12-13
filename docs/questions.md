# Perguntas para a apresentação

1. **Como funciona o PID?** A ação soma o erro atual, seu acumulado e uma medida de sua variação, ponderados pelos ganhos. No banco principal, build_controller em src/pid/simulation.py constrói o PID ideal.
2. **Como cada ganho influencia a resposta?** Kp tende a acelerar a reação; Ki atua sobre desvios persistentes; Kd reage à variação e pode amortecer o transitório. A influência depende da combinação. No banco, Kp teve correlação de −0,630 com a subida.
3. **Por que todas as combinações originais são estáveis?** No denominador cúbico, \(a=5+K_d\), \(b=3+K_p\), \(c=K_i\). A primeira coluna da tabela de Routh é \(1,a,(ab-c)/a,c\), positiva porque \(ab-c\ge7{,}85\).
4. **Se a curva não acomodou em seis segundos, ela é instável?** A ausência de acomodação descreve a janela. Nos ganhos mínimos, a saída em seis segundos foi 0,356579 e o regime analítico é 1. calculate_metrics caracteriza o transitório; system_poles retorna os polos.
5. **Como foram gerados os dados?** sample_gains faz sorteios uniformes independentes com semente 42. generate_dataset associa IDs, métricas, polos e curvas a mil trincas.
6. **Por que usar só os ganhos como entradas?** Eles são conhecidos antes da simulação. Subida, acomodação, overshoot e IAE formam o alvo e sua inclusão nas entradas adiantaria informação da própria resposta.
7. **Como se construiu o escore?** Min–Max do treino, truncamento em [0,1] e soma ponderada com pesos 0,25, 0,35, 0,25 e 0,15. weighted_cost calcula \(J\); prepare_supervised obtém \(S=1/(1+J)\).
8. **Como se tratam tempos indisponíveis?** effective_target_metrics atribui sete segundos à acomodação censurada e, nesse caso, à subida indefinida. O CSV de origem mantém a indisponibilidade.
9. **O que significa Adequado?** Acomodar em seis segundos e ter custo até a mediana do treino. A estabilidade continua sendo uma avaliação separada dos polos.
10. **Como se evitou vazamento na normalização?** Divide-se por ID e ajustam-se escalas com fit_scaling somente no treino. A validação escolhe configuração e época. Os 150 casos de teste oficiais estão reservados.
11. **O que distingue peso e bias?** Cada peso multiplica uma entrada; o bias desloca a soma. O neurônio em src/rna/neuron.py expõe soma, potencial e saída.
12. **Por que inicializar com Xavier?** O limite da uniforme depende do número de entradas e saídas da camada e controla a escala inicial dos potenciais. xavier_weights inicializa as matrizes e os biases iniciam em zero.
13. **Por que comparar sigmoide e tanh?** Ambas são não lineares e saturam, mas tanh é centrada em zero. Mantidos dez neurônios, taxa 0,01 e momento 0,5, tanh obteve menor MSE nessa grade Quick.
14. **Como funciona a propagação direta?** FeedforwardNetwork.forward multiplica matrizes, adiciona os biases e aplica ativações. A ativação intermediária alimenta a saída.
15. **Como a regra da cadeia aparece na implementação?** output_deltas transporta a derivada da perda aos potenciais da saída; hidden_deltas usa os pesos da saída e a derivada da ativação intermediária. Para softmax, cada saída depende dos demais potenciais da amostra.
16. **Como verificaram os gradientes?** check_gradients perturba cada peso e bias nas duas direções, calcula a diferença central e restaura o parâmetro. O valor numérico é comparado ao analítico.
17. **Como funciona o gradiente descendente?** O SGD atualiza os parâmetros uma vez por amostra embaralhada. A taxa de aprendizagem escala o passo em sentido oposto ao gradiente.
18. **O que o momento faz?** Adiciona parte do incremento anterior à atualização. A maior taxa e o maior momento coincidiram com divergências no Quick de regressão; o efeito isolado de cada fator permanece em aberto.
19. **Como se lidou com overfitting?** A validação é monitorada por época. O treino para após a paciência configurada e restaura o estado que minimizou o MSE de validação.
20. **Qual é a diferença entre R e R²?** Pearson R mede associação linear centrada. R² compara a soma de erros quadráticos com a variabilidade dos alvos. Uma previsão com deslocamento constante pode manter R igual a 1 e ter R² negativo.
21. **Como ler a matriz de confusão?** Linhas reais, colunas previstas e acertos na diagonal. Na integração só houve Inadequado. As medidas da outra classe com denominador zero são indefinidas.
22. **Qual foi a melhor RNA?** Entre as configurações Quick sobre o banco oficial, tanh com dez neurônios venceu na regressão e tanh com vinte na classificação. A seleção Full e a avaliação oficial estão pendentes.
23. **Como a rede generalizou em malha?** Acomodou em 4/4 referências inéditas dentro da faixa de treino e em 1/3 fora. simulate_controller usa as observações da própria malha; a imitação supervisionada usa trajetórias do PID.
24. **A RNA chegou a substituir o PID?** Sim, em um experimento separado de simulação. A RNA gera a ação a partir de \((e,I,D)\). Na sintonia assistida, o PID permanece responsável pela ação, enquanto a RNA ordena ganhos.
25. **Por que a referência linear reproduziu o PID?** O alvo do professor discreto é exatamente \(K_pe+K_iI+K_dD\). Mínimos quadrados com as mesmas três entradas recupera esses coeficientes para trajetórias suficientemente informativas.
26. **Quais são as limitações principais?** Planta nominal, faixa fixa, janela de seis segundos, grade Quick reduzida e extrapolação neural desfavorável. Faltam benchmark Full, teste oficial e estudo de robustez e estabilidade neural.
