# Roteiro de apresentação

Use os gráficos vetoriais em [docs/overleaf/images](overleaf/images/) e as tabelas do artigo. Distinga o benchmark Quick no banco oficial da avaliação de integração com três exemplos de teste.

## 1. Contextualização do problema
- **Slide.** Referência, controlador, planta, saída e realimentação.
- **Fala.** Uma medição permite ao controlador perceber o desvio e corrigir a ação durante a operação.
- **Equação.** \(e=r-y\), com referência \(r\) e saída \(y\).
- **Visual.** Diagrama da malha PID na Seção 2.1.
- **Interpretação.** Uma mesma planta admite transitórios diferentes com a mudança dos ganhos.

## 2. Objetivo do trabalho
- **Slide.** Predição da qualidade, comparação de redes e duas aplicações no controle.
- **Fala.** Primeiro a rede estima um escore a partir dos ganhos. Depois, em outro experimento, aprende a ação do controlador.
- **Equações.** \(\hat S=f(K_p,K_i,K_d)\) e \(\hat u_k=g(e_k,I_k,D_k)\).
- **Visual.** Diagrama dos dois modos de aplicação na Seção 5.
- **Interpretação.** A primeira tarefa avalia candidatos; a segunda muda a própria trajetória.

## 3. Funcionamento do PID
- **Slide.** Ações proporcional, integral e derivativa.
- **Fala.** A proporcional reage ao erro atual, a integral acumula desvios e a derivativa responde à taxa de mudança. Descreva o compromisso entre rapidez, oscilação e erro final.
- **Equações.** \(C=K_p+K_i/s+K_ds\), \(G=1/(s^2+5s+3)\), \(T=CG/(1+CG)\).
- **Visual.** Malha fechada e quadro com a primeira coluna de Routh.
- **Interpretação.** \(ab-c\ge7{,}85\) garante polos estáveis em todo o domínio nominal.

## 4. Geração dos 1.000 exemplares
- **Slide.** Amostragem uniforme com semente 42; 60.001 instantes por resposta.
- **Fala.** Cada ID liga os ganhos, polos e métricas do CSV à resposta no NPZ.
- **Equação.** \(K_j\sim\mathcal U[K_{j,\min},K_{j,\max}]\), para \(j=p,i,d\).
- **Visual.** Distribuições dos ganhos e quatro curvas reais.
- **Interpretação.** Todas as mil simulações foram válidas e respeitaram os intervalos fornecidos.

## 5. Métricas temporais
- **Slide.** Subida, pico, acomodação, overshoot, IAE, ISE e ITAE.
- **Fala.** Marque os cruzamentos de 10% e 90% e a banda de 2%. A IAE mede a área sob o módulo do erro.
- **Equações.** \(t_r=t_{90}-t_{10}\), \(\mathrm{IAE}=\int|e|dt\), \(\mathrm{ISE}=\int e^2dt\), \(\mathrm{ITAE}=\int t|e|dt\).
- **Visual.** Curva anotada e distribuição da acomodação.
- **Interpretação.** 413 respostas acomodaram em seis segundos, embora todas fossem estáveis por polos.

## 6. Entradas e alvos
- **Slide.** Kp, Ki e Kd nas entradas; combinações ponderadas das métricas nos alvos.
- **Fala.** Os ganhos são conhecidos antes da previsão. As métricas só aparecem depois da simulação.
- **Equações.** \(J=0{,}25m_{\rm sub}+0{,}35m_{\rm acom}+0{,}25m_{\rm over}+0{,}15m_{\rm IAE}\), \(S=1/(1+J)\).
- **Visual.** Distribuição do escore e contagem de classes.
- **Interpretação.** Adequado exige acomodação e custo até a mediana do treino. A classe descreve qualidade transitória.

## 7. Neurônio artificial
- **Slide.** Entradas, pesos, soma, viés e saída.
- **Fala.** Mostre a contribuição de cada peso e como o viés desloca o potencial antes da ativação.
- **Equação.** \(z=x^\top w+b\), \(\hat y=f(z)\).
- **Visual.** Diagrama do neurônio e exemplo de propagação com dados_00.txt.
- **Interpretação.** As dez linhas do arquivo servem à passagem direta com pesos fixos, pois só contêm entradas.

## 8. Arquitetura feedforward
- **Slide.** Três entradas, \(h\) neurônios intermediários, uma ou duas saídas.
- **Fala.** Uma camada combina simultaneamente todas as entradas e entrega as ativações à seguinte.
- **Equações.** \(A_h=f_h(XW_h+b_h)\), \(\hat Y=f_o(A_hW_o+b_o)\).
- **Visual.** Diagrama da arquitetura e dimensões.
- **Interpretação.** A largura aumenta o número de parâmetros e a flexibilidade da função.

## 9. Error Backpropagation
- **Slide.** Predição, erro, regra da cadeia e atualização.
- **Fala.** Comece pela diferença entre saída e alvo. Mostre como a regra da cadeia transporta o erro aos parâmetros intermediários.
- **Equações.** \(L=\|\hat Y-Y\|_F^2/(Bm)\), \(\Delta_h=(\Delta_o W_o^\top)\odot f'_h(Z_h)\).
- **Visual.** Fluxograma da retropropagação.
- **Interpretação.** Diferenças centrais validaram os gradientes, inclusive na softmax.

## 10. Funções de ativação
- **Slide.** Sigmoide, tanh e identidade.
- **Fala.** Compare as faixas das ativações e mostre as regiões em que as derivadas se aproximam de zero.
- **Equações.** \(\sigma'=\sigma(1-\sigma)\), \(\tanh'=1-\tanh^2\), \(f'_{\rm lin}=1\).
- **Visual.** Figura de ativações e derivadas.
- **Interpretação.** A identidade permite saída contínua. Tanh reduziu o MSE médio no contraste de dez neurônios do Quick.

## 11. Treinamento
- **Slide.** Divisão 700/150/150, Z-score, SGD e parada antecipada.
- **Fala.** Diferencie aprender os pesos, escolher pela validação e medir em dados reservados.
- **Equações.** \(v_t=-\eta\nabla L+\mu v_{t-1}\), \(\theta_{t+1}=\theta_t+v_t\).
- **Visual.** Curvas de aprendizado dos treinamentos iniciais.
- **Interpretação.** As melhores épocas foram 18 para regressão e 464 para classificação, ambas selecionadas pela validação.

## 12. Comparação dos hiperparâmetros
- **Slide.** Quatro configurações Quick, três sementes por configuração e 24 tentativas.
- **Fala.** Mostre a troca isolada de ativação a dez neurônios e o contraste em que largura, taxa e momento variam juntos.
- **Equação.** \(\overline L_{\rm val}=(L_1+L_2+L_3)/3\) para três execuções bem-sucedidas.
- **Visual.** Tabela de configurações e pontos das sementes.
- **Interpretação.** A divergência de três corridas de regressão é um resultado. A comparação fatorial continua pendente.

## 13. Resultados
- **Slide.** Melhor MSE médio Quick de 0,001859 na regressão e 0,045779 na classificação.
- **Fala.** Esses números vêm da validação oficial. No teste de integração, o baseline de média venceu a regressão e todos os exemplos de classificação pertenciam à mesma classe.
- **Equações.** \(R=\operatorname{corr}(y,\hat y)\), \(R^2=1-\mathrm{SSE}/\mathrm{SST}\), acurácia \(=\operatorname{tr}(C)/N\).
- **Visual.** Valores desejados versus previstos, resíduos e matriz de confusão Quick.
- **Interpretação.** R alto pode coexistir com erro alto; a integração não estima o desempenho no teste oficial.

## 14. Aplicação ao sistema de controle
- **Slide.** Escore médio 0,858 contra 0,708 na triagem; referência linear e extrapolação na imitação.
- **Fala.** Na sintonia, ambos os grupos simulam dez candidatos. Na substituição, cada controlador gera seus próximos dados pela própria malha.
- **Equações.** \(u_k=K_pe_k+K_iI_k+K_dD_k\) no PID e \(\hat u_k=g(e_k,I_k,D_k)\) na RNA.
- **Visual.** Respostas sobrepostas e trajetórias neurais dentro e fora da faixa.
- **Interpretação.** PID e linear acomodaram 7/7. A RNA acomodou 4/4 dentro da faixa e 1/3 fora.

## 15. Limitações
- **Slide.** Planta nominal, janela finita, benchmark Full pendente e extrapolação neural.
- **Fala.** Mostre a referência negativa, em que a saída neural ficou longe do alvo apesar de completar a janela de avaliação.
- **Equação.** Banda \([y_\infty-0{,}02|y_\infty|,y_\infty+0{,}02|y_\infty|]\).
- **Visual.** Trajetória para referência −0,65 e IAE correspondente.
- **Interpretação.** Comportamento em seis segundos não certifica estabilidade matemática da RNA.

## 16. Conclusão
- **Slide.** Equivalência matemática do PID, RNA manual, resultados Quick, aplicações e pendências.
- **Fala.** Retome a diferença entre estabilidade e qualidade. A rede ajudou a triagem na execução observada, mas teve dificuldade na extrapolação em malha.
- **Equações.** Retome \(ab-c\ge7{,}85\) para os PIDs e \(S=1/(1+J)\) para a triagem.
- **Visual.** Quadro final de evidências observadas e avaliações pendentes.
- **Interpretação.** O próximo passo experimental é executar o Full, avaliar as redes escolhidas no teste oficial e estudar robustez.
