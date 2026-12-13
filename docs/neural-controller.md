# Substituição direta do PID em simulação

Na sintonia assistida, a RNA avalia trincas de ganhos e o PID gera a ação de controle. Aqui, a RNA recebe informações do erro da malha e gera a ação a cada instante. O banco deste experimento é independente dos 1.000 exemplares de sintonia. A rede e o treinamento reutilizam a implementação manual NumPy do projeto.

## Referência e discretização

O professor usa $G(s)=1/(s^2+5s+3)$. Com $x=(y,\dot y)$,

$$
\dot x=Ax+Bu,\quad
A=\begin{bmatrix}0&1\\-3&-5\end{bmatrix},\quad B=\begin{bmatrix}0\\1\end{bmatrix}.
$$

Para o período $h=0{,}02$ s, a discretização exata com retenção de ordem zero usa $A_d=e^{Ah}$ e $B_d=\int_0^h e^{A\tau}B\,d\tau$, obtidos com SciPy. Cada ação $u_k$ permanece constante entre amostras, e $x_{k+1}=A_dx_k+B_du_k$. A janela tem 6 s e 301 observações, incluindo os extremos. A ação no ponto final é registrada para comparação.

Os ganhos de referência são $(22{,}472411,\ 9{,}738448,\ 4{,}612743)$, a trinca com melhor escore simulado entre as selecionadas pela RNA no [experimento de sintonia](optimization.md). A simulação anterior mediu escore 0,916044 com a malha contínua. Neste experimento, o desempenho da versão discreta com derivada filtrada foi medido novamente.

Em cada passo, $e_k=r_k-y_k$ e $I_{k+1}=I_k+h e_k$, com $I_0=0$. O filtro usa $\alpha=e^{-h/\tau}$, com $\tau=0{,}1$ s, e inicializa $D_0=0$. Para $k\ge1$,

$$
D_k=\alpha D_{k-1}+(1-\alpha)\frac{(e_k-e_{k-1})-(r_k-r_{k-1})}{h}
=\alpha D_{k-1}-(1-\alpha)\frac{y_k-y_{k-1}}{h}.
$$

Subtrair a mudança da referência equivale a derivar a medição com sinal negativo e elimina o salto de referência no termo derivativo. O filtro suaviza as diferenças amostradas. A ação do PID discreto de referência é $u_k=K_p e_k+K_i I_k+K_d D_k$. A rede usa exatamente $(e_k,I_k,D_k)$ como entradas e $u_k$ como alvo.

## Partições, treino e avaliação

Execute `make neural-controller`. A semente padrão é 2028, configurável via `NEURAL_CONTROLLER_SEED`. O manifesto e o NPZ em `data/processed/neural-controller/` guardam 12 trajetórias de treino, 4 de validação e 7 de teste. As partições são definidas por trajetória, antes da simulação. Posições iniciais variam uniformemente em $[-0{,}15,0{,}25]$ e velocidades em $[-0{,}35,0{,}35]$. Treino e validação usam degraus uniformes no intervalo $[0{,}6,1{,}4]$. O teste inclui quatro referências inéditas nesse intervalo e três referências externas de 0,35, 1,70 e −0,65.

A RNA 3–10–1 usa tanh na camada intermediária e saída linear. As escalas Z-score de entradas e ações são ajustadas somente nas trajetórias de treino. O treinamento usa o SGD com momento e escolhe a época pelo MSE de validação. A referência linear, sem intercepto, ajusta a ação por mínimos quadrados às mesmas três entradas e às mesmas trajetórias de treino. Ela serve como comparação porque a lei do professor é linear nessas características.

Em teste fechado, PID, RNA e referência linear recebem as mesmas referências e estados iniciais. Cada controlador calcula o erro e suas características a partir da própria trajetória. O MSE de imitação é medido separadamente usando as características produzidas pelo professor no teste. Na malha fechada, subida, acomodação e sobresinal usam o deslocamento $y-y_0$ e o alvo $r-y_0$, com banda de 2% da magnitude do degrau. O erro acumulado é $I$ ao fim da janela. IAE, erro final, pico absoluto e RMS da ação complementam a comparação.

Estados, características e ações não finitos ou acima de 1.000 em magnitude interrompem a simulação antes de aplicar a ação inválida. O CSV registra a causa e o índice do passo. A conclusão da janela e a acomodação constituem observações numéricas locais a cada caso. Uma demonstração de estabilidade matemática exigiria análise da dinâmica da malha neural.

## Resultados da execução

O menor MSE de validação normalizado foi 0,000845 na época 58. O ajuste linear recuperou os três ganhos e reproduziu as ações e as saídas do PID nos sete cenários até a precisão numérica. As 21 execuções em malha fechada completaram os 6 s sem disparar a proteção.

| Cenários de teste | Acomodação PID e linear | Acomodação RNA | IAE médio PID e linear | IAE médio RNA |
| --- | ---: | ---: | ---: | ---: |
| Referências inéditas no intervalo de treino | 4/4 | 4/4 | 0,514320 | 0,510104 |
| Referências fora do intervalo de treino | 3/3 | 1/3 | 0,415360 | 1,488115 |

A RNA ficou fora da banda aos 6 s com referências 0,35 e −0,65. No caso negativo, o IAE subiu de 0,269315 no PID para 3,426010 na RNA, que não atingiu o limiar de 90%. O MSE médio de imitação da RNA foi 0,01054 nos cenários dentro do intervalo e 4,77716 nos externos, em unidades de ação ao quadrado. Esses resultados mostram aproximação no intervalo observado e perda de desempenho em extrapolação.

Os CSVs, históricos e gráficos PNG a 300 DPI e PDF ficam em `results/neural-controller/`. O experimento cobre uma planta nominal, degraus e uma janela finita. Os limites numéricos são proteções da simulação. O comportamento sob saturação física, ruído, perturbações ou variação da planta requer ensaios próprios.
