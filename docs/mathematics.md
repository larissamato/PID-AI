# Matemática

## Planta e malha fechada

O programa original usa planta $G(s)=1/(s^2+5s+3)$ e controlador ideal $C(s)=K_p+K_i/s+K_ds$. Com realimentação negativa unitária, a resposta entre referência e saída tem função de transferência

$$
T(s)=\frac{C(s)G(s)}{1+C(s)G(s)}
=\frac{K_ds^2+K_ps+K_i}{s^3+(5+K_d)s^2+(3+K_p)s+K_i}.
$$

Para obter a expressão, escreva $C(s)G(s)=N(s)/D(s)$, com $N(s)=K_ds^2+K_ps+K_i$ e $D(s)=s(s^2+5s+3)$. A realimentação negativa unitária resulta em $T(s)=N(s)/(D(s)+N(s))$. Somar os polinômios produz o denominador cúbico acima.

## Estabilidade pelo critério de Routh-Hurwitz

Sejam $a=5+K_d$, $b=3+K_p$ e $c=K_i$. A tabela de Routh para $s^3+as^2+bs+c$ é

$$
\begin{array}{c|cc}
s^3 & 1 & b \\
s^2 & a & c \\
s^1 & (ab-c)/a & 0 \\
s^0 & c & 0
\end{array}
$$

Nos intervalos originais, $a\ge 5{,}1$, $b\ge 3{,}5$ e $0{,}2\le c\le 10$. Assim, $ab-c\ge 5{,}1\cdot 3{,}5-10=7{,}85>0$. A primeira coluna é estritamente positiva para toda combinação, inclusive nos extremos. Pelo critério de Routh-Hurwitz, todos os polos têm parte real estritamente negativa e todos os sistemas do domínio são assintoticamente estáveis. Um rótulo binário baseado nesses polos teria uma única classe.

## Resposta ao degrau

Para um degrau unitário, $Y(s)=T(s)/s$. A estabilidade permite aplicar o teorema do valor final, obtendo $y_\infty=\lim_{s\to0}sY(s)=T(0)=K_i/K_i=1$. O valor analítico de regime $y_\infty$ pode diferir do último ponto observado em seis segundos. Registrar qual referência é usada e sinalizar métricas indisponíveis.

Considere a resposta amostrada $y(t)$, o instante do degrau $t=0$, a referência constante $r=1$ no experimento PID e o erro $e(t)=r-y(t)$. Quando $y_\infty\ne0$, defina $m=|y_\infty|$ e $z(t)=\operatorname{sgn}(y_\infty)y(t)$. Para $p\in\{0{,}01,0{,}10,0{,}90\}$, $t_p$ é o primeiro cruzamento de $z(t)\ge pm$, estimado por interpolação linear entre as amostras que delimitam o cruzamento. Se a primeira amostra já satisfaz o limiar, usa-se seu instante.

| Métrica | Fórmula ou definição | Unidade e interpretação |
| --- | --- | --- |
| Tempo de subida | $t_{0{,}90}-t_{0{,}10}$, quando ambos os limiares são atingidos | s. Duração entre os cruzamentos iniciais |
| Tempo de acomodação | Primeira amostra após a última violação de $y_\infty-0{,}02m\le y(t)\le y_\infty+0{,}02m$ | s. A primeira amostra vale se toda a janela estiver na faixa. Se a amostra final estiver fora, registra-se ausência de acomodação na janela |
| Tempo de pico | Primeiro instante amostrado em que se observa $y_{\max}$ | s. Pode coincidir com o fim da janela, especialmente em curvas monótonas |
| Amplitude máxima | $y_{\max}=\max_i y(t_i)$ | Unidade da saída. Máximo algébrico observado na janela |
| Overshoot | $100\max(0,(\max_i z(t_i)-m)/m)$ | %. Excesso na direção do valor de regime |
| Valor de regime | $y_\infty=T(0)$ para a malha estável e o degrau unitário | Unidade da saída. Limite teórico da resposta |
| Erro em regime | $e_\infty=r-y_\infty$ | Unidade da saída. Erro com sinal |
| Tempo até 1% | $t_{0{,}01}$ | s. Indicador do início da resposta usado no script do professor. Um sistema sem atraso de transporte puro também pode atingir 1% após um tempo positivo |
| IAE | $\int_0^{t_f}\lvert e(t)\rvert\,dt$ | Unidade da saída × s. Erro absoluto acumulado |
| ISE | $\int_0^{t_f}e(t)^2\,dt$ | Unidade da saída² × s. Dá maior peso a erros de grande amplitude |
| ITAE | $\int_0^{t_f}t\lvert e(t)\rvert\,dt$ | Unidade da saída × s². Dá maior peso a erros tardios |
| Estabilidade matemática | $\Re(p_i)<0$ para todo polo $p_i$ da malha contínua | Booleana. Avaliada pelo modelo, independentemente da acomodação observada |

As três integrais usam a regra do trapézio entre a primeira e a última amostra fornecidas. As medidas relativas ao regime ficam indisponíveis quando ele é desconhecido ou quando o sistema é instável ou marginal. Com regime igual a zero, o valor e o erro de regime são calculáveis, enquanto a faixa percentual, os cruzamentos percentuais e o overshoot relativo ficam indisponíveis.

A janela original termina aos 6 s. Se a última amostra estiver fora da faixa de 2%, a simulação pode ser repetida até um horizonte total configurável, com passo de até 0,0001 s. O resultado estendido é armazenado separadamente e preserva as métricas da janela de 6 s. A acomodação é confirmada até o fim da janela observada. A duração finita da simulação não certifica permanência para todo tempo futuro.

A validação com Python Control usa a série temporal e o regime explícito em `control.step_info`. Essa referência usa amostras discretas para a subida, trata a igualdade com o limiar de acomodação como fora da faixa e define o pico pela magnitude absoluta. As convenções acima usam interpolação na subida, faixa de acomodação inclusiva e máximo algébrico para reproduzir `Ymax` do professor. As comparações consideram essas diferenças.

## Neurônio artificial

Para $n$ entradas, sejam $x=(x_1,\ldots,x_n)$ o vetor recebido, $w=(w_1,\ldots,w_n)$ os pesos sinápticos e $b$ o bias. A soma ponderada $u$, o potencial $z$ e a saída $\hat y$ são

$$
u=x^\top w=\sum_{i=1}^{n}x_iw_i,\qquad z=u+b,\qquad \hat y=f(z).
$$

Cada linha de uma matriz de entradas é processada pelo mesmo vetor de pesos e pelo mesmo bias. A inicialização Xavier uniforme para uma saída sorteia cada peso de $\mathcal{U}[-a,a]$, com $a=\sqrt{6/(n+1)}$, usando uma semente explícita. Na demonstração, os pesos são fixados em $(0{,}5,-0{,}75,0{,}25)$ e o bias em $-0{,}2$.

As ativações e suas derivadas em relação a $z$ são

$$
\begin{aligned}
\sigma(z)&=\frac{1}{1+e^{-z}},&
\sigma'(z)&=\sigma(z)(1-\sigma(z)),\\
\tanh(z)&=\frac{e^z-e^{-z}}{e^z+e^{-z}},&
\frac{d}{dz}\tanh(z)&=1-\tanh^2(z),\\
f_{\mathrm{linear}}(z)&=z,&
f_{\mathrm{linear}}'(z)&=1.
\end{aligned}
$$

Para evitar estouro exponencial, a implementação usa $q=e^{-\lvert z\rvert}$. A sigmoide vale $1/(1+q)$ quando $z\ge0$ e $q/(1+q)$ quando $z<0$. As derivadas são calculadas como $\sigma'(z)=q/(1+q)^2$ e $\tanh'(z)=4q^2/(1+q^2)^2$, formas que também preservam derivadas pequenas quando a própria ativação arredonda para o limite de saturação. A tangente hiperbólica usa a operação vetorizada do NumPy.

Execute `make neuron` para aplicar as três ativações ao mesmo potencial em cada amostra de `dados_00.txt`. O CSV registra as entradas, a soma ponderada, o potencial e as três saídas. O arquivo de origem contém somente entradas, de modo que a demonstração se limita à propagação direta.

## Rede feedforward totalmente conectada

A implementação recebe $n$ atributos, tem $h$ neurônios na camada intermediária e $m$ saídas. A convenção matricial usa uma amostra por linha. Para $B$ amostras, as dimensões são

| Símbolo | Dimensão | Conteúdo |
| --- | --- | --- |
| $X$ | $B\times n$ | Entradas |
| $W_h$ | $n\times h$ | Pesos intermediários |
| $b_h$ | $h$ | Bias intermediário |
| $Z_h$, $A_h$ | $B\times h$ | Potenciais e ativações intermediárias |
| $W_o$ | $h\times m$ | Pesos de saída |
| $b_o$ | $m$ | Bias de saída |
| $Z_o$, $\hat Y$ | $B\times m$ | Potenciais e ativações de saída |

A propagação direta é

$$
Z_h=XW_h+b_h,\qquad A_h=f_h(Z_h),\qquad
Z_o=A_h W_o+b_o,\qquad \hat Y=f_o(Z_o).
$$

Cada bias é somado a todas as linhas do potencial da camada. Para entrada individual de forma $(n,)$, os potenciais e as ativações intermediárias têm forma $(h,)$ e os resultados da camada de saída têm forma $(m,)$. `forward` retorna as entradas e os valores intermediários daquela passagem, e `predict` retorna somente a saída. Mesmo para regressão com $m=1$, a dimensão de saída é preservada.

A camada intermediária pode usar sigmoide, tangente hiperbólica ou identidade. A saída aceita essas ativações e softmax. Para regressão, uma configuração é saída linear com $m=1$. Para classificação one-hot, uma configuração é softmax com $m$ igual ao número de classes. Para cada amostra, com $c=\max_j z_{o,j}$,

$$
\operatorname{softmax}(z_o)_i =
\frac{\exp(z_{o,i}-c)}{\sum_j\exp(z_{o,j}-c)}.
$$

O deslocamento pelo maior potencial mantém os argumentos exponenciais não positivos e as saídas de cada linha somam 1.

Cada camada usa Xavier uniforme com $W_{ij}\sim\mathcal U[-a,a]$ e $a=\sqrt{6/(n_{\mathrm{in}}+n_{\mathrm{out}})}$, de modo que $\operatorname{Var}(W_{ij})=2/(n_{\mathrm{in}}+n_{\mathrm{out}})$. A dependência das duas dimensões equilibra a escala entre as camadas. Os biases começam em zero e um único gerador NumPy com semente configurável inicializa as duas matrizes.

`FeedforwardNetwork.save` grava dimensões, ativações, semente e parâmetros em NPZ. `FeedforwardNetwork.load` reconstrói a rede e valida as dimensões e a finitude dos parâmetros.

## Error Backpropagation

### 1. Propagação direta e perda

A propagação direta fornece $X$, $Z_h$, $A_h$, $Z_o$ e $\hat Y$ nas dimensões descritas acima. O alvo $Y$ tem a mesma forma que $\hat Y$. Para $B$ amostras e $m$ saídas, o erro quadrático médio (MSE) é

$$
L=\frac{1}{Bm}\sum_{i=1}^{B}\sum_{j=1}^{m}(\hat Y_{ij}-Y_{ij})^2,\qquad
G=\frac{\partial L}{\partial \hat Y}=\frac{2}{Bm}(\hat Y-Y).
$$

A média inclui amostras e saídas. O SGD processa uma amostra por atualização ($B=1$). O cálculo dos gradientes também aceita lotes, por exemplo para conferir a matemática com diferenças finitas. A regressão usa alvos contínuos e pode usar saída linear. A classificação pode usar alvos one-hot e saída softmax. O treinamento implementado usa MSE nas duas modalidades.

### 2. Deltas da saída

Se $f_o$ for linear, sigmoide ou tangente hiperbólica, a regra da cadeia fornece $\Delta_o=G\odot f_o'(Z_o)$, com dimensão $B\times m$. O produto $\odot$ é elemento a elemento. Para a saída linear, $f_o'(z)=1$ e $\Delta_o=G$.

Na softmax, cada saída depende de todos os potenciais da mesma linha. Para uma amostra de saída $p$, a derivada é $\partial p_j/\partial z_k=p_j(\delta_{jk}-p_k)$, onde $\delta_{jk}$ é o delta de Kronecker. A contração com $G$ pode ser calculada por linha, sem construir o jacobiano inteiro:

$$
(\Delta_o)_{ij}=\hat Y_{ij}\left(G_{ij}-\sum_{k=1}^{m}G_{ik}\hat Y_{ik}\right).
$$

### 3. Deltas intermediários e gradientes

O erro chega à camada intermediária pela matriz de pesos da saída. Primeiro se calculam todos os gradientes, incluindo os biases, usando os mesmos parâmetros da propagação direta:

$$
\begin{aligned}
\Delta_h &= (\Delta_o W_o^\top)\odot f_h'(Z_h) &&\in\mathbb R^{B\times h},\\
\nabla_{W_h}L &= X^\top\Delta_h &&\in\mathbb R^{n\times h},&
\nabla_{W_o}L &= A_h^\top\Delta_o &&\in\mathbb R^{h\times m},\\
\nabla_{b_h}L &= \mathbf 1_B^\top\Delta_h &&\in\mathbb R^{h},&
\nabla_{b_o}L &= \mathbf 1_B^\top\Delta_o &&\in\mathbb R^{m}.
\end{aligned}
$$

As somas sobre amostras dos gradientes de bias refletem a adição do mesmo bias a todas as linhas. A divisão por $Bm$ já está em $G$.

### 4. SGD, momento e critérios de parada

Para cada parâmetro $\theta\in\{W_h,b_h,W_o,b_o\}$, o incremento tem a mesma dimensão de $\theta$ e começa em zero. A atualização por amostra usa taxa de aprendizagem $\eta>0$ e momento $0\le\mu<1$:

$$
\Delta\theta_t=-\eta\,\nabla_{\theta_t}L+\mu\,\Delta\theta_{t-1},\qquad
\theta_{t+1}=\theta_t+\Delta\theta_t.
$$

O termo de momento usa o incremento imediatamente anterior e é mantido entre épocas. Uma época visita cada amostra de treino uma vez em ordem permutada. O gerador de permutações tem semente própria, independente da semente de inicialização da rede.

O histórico registra o MSE do treino e, quando fornecida, da validação antes da primeira atualização (época 0) e ao fim de cada época. O treinamento para se o MSE de treino observado atingir a tolerância configurada, se alcançar o limite de épocas ou se a validação passar o número configurado de épocas sem uma melhora estrita. Empates preservam o primeiro mínimo. Quando há validação, o modelo restaurado usa os parâmetros do menor MSE de validação observado, inclusive se for o da época 0 ou se a parada ocorrer por tolerância ou limite de épocas. O último ponto do histórico descreve o estado anterior à restauração. Sem validação, os parâmetros finais são mantidos.

### 5. Diferenças finitas

Em uma rede pequena, o verificador perturba cada elemento de cada tensor de parâmetro. Para o elemento $\theta_j$, com $e_j$ o vetor unitário dessa direção, calcula

$$
g_j^{\mathrm{num}}=\frac{L(\theta+\varepsilon e_j)-L(\theta-\varepsilon e_j)}{2\varepsilon}.
$$

O passo padrão é $\varepsilon=10^{-5}$. Na comparação, a discrepância aceita por componente é $\lvert g_j^{\mathrm{anal}}-g_j^{\mathrm{num}}\rvert\le\mathrm{atol}+\mathrm{rtol}\lvert g_j^{\mathrm{num}}\rvert$. O verificador retorna os dois conjuntos de gradientes, a maior diferença absoluta e o resultado da comparação. O procedimento restaura cada elemento ao valor original. A verificação é diagnóstica e o treinamento usa os gradientes analíticos.

## Métricas da avaliação final

Para $N$ alvos escalares, com resíduos $e_i=y_i-\hat y_i$,

$$
\mathrm{MSE}=\frac{1}{N}\sum_i e_i^2,\qquad
\mathrm{RMSE}=\sqrt{\mathrm{MSE}},\qquad
\mathrm{MAE}=\frac{1}{N}\sum_i\lvert e_i\rvert.
$$

O índice de Pearson mede associação linear centrada e pode ser negativo:

$$
R=\frac{\sum_i(y_i-\bar y)(\hat y_i-\overline{\hat y})}
{\sqrt{\sum_i(y_i-\bar y)^2\sum_i(\hat y_i-\overline{\hat y})^2}}.
$$

O coeficiente de determinação compara os erros de previsão com a dispersão do alvo no teste:

$$
R^2_{\mathrm{det}}=1-\frac{\sum_i (y_i-\hat y_i)^2}{\sum_i(y_i-\bar y)^2}.
$$

O coeficiente de determinação pode ser negativo e, em geral, difere do quadrado de Pearson. Por exemplo, previsões $\hat y_i=y_i+3$ preservam $R=1$ para um alvo variável, mas o deslocamento aumenta a soma de erros quadráticos e reduz o coeficiente de determinação. Pearson é indefinido quando qualquer série é constante. O coeficiente de determinação é indefinido quando os alvos são constantes.

Para classificação, a classe prevista é o índice da maior saída. A matriz de confusão $C$ usa as classes reais nas linhas e as previstas nas colunas. Para a classe $k$, sejam $TP=C_{kk}$, $S=\sum_j C_{kj}$ e $P=\sum_i C_{ik}$. A precisão é $TP/P$, o recall é $TP/S$ e o F1 é $2TP/(P+S)$. A acurácia global é $\mathrm{tr}(C)/N$. O MSE das saídas faz a média dos quadrados dos erros entre a matriz de saídas da rede e os alvos one-hot. Um denominador zero gera uma métrica indefinida. As médias macro usam as classes com métrica definida e ficam indefinidas se nenhuma classe contribuir.
