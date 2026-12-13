# RNA-PID Lab | Guia técnico para a defesa

**Pergunta central.** Conhecendo apenas três ganhos, conseguimos antecipar a qualidade da resposta ao degrau? A simulação da planta fornece as curvas, uma regra transforma medições em alvos e a RNA aproxima essa regra composta com a dinâmica. Uma segunda experiência troca a pergunta por “qual ação aplicar agora?”. Diferenciar as duas redes evita a principal ambiguidade da apresentação.

Leitura em ordem de dependência. [Ambiente](#ambiente) · [Planta](#planta) · [Banco](#banco) · [RNA](#rna) · [Exemplos](#exemplos) · [Treinos](#treinos) · [Avaliação](#avaliação) · [Controle](#controle) · [Verificação](#verificação) · [Publicação](#publicação) · [Defesa](#defesa).

Os trechos são transcrições literais, com linhas inclusivas, inclusive quando começam dentro de uma função. As receitas mostram o ponto de entrada. Em `-m scripts.nome`, o interpretador executa `scripts/nome.py` e o bloco de entrada chama `main()`. Todos os comandos Python pressupõem o ambiente verificado. Alvos administrativos e agregadores não têm equações ou matrizes próprias. Resultados abaixo vêm dos arquivos existentes em 13/12/2026. Os exemplos aritméticos didáticos são indicados separadamente.

```mermaid
flowchart TD
  A[install e check] --> B[inspect-data e exemplos]
  A --> C[simulate-pid opcional]
  A --> D[dataset ou dataset-quick]
  D --> E[preprocess no mesmo banco]
  E --> F[train]
  E --> G[benchmark-quick ou benchmark]
  G --> H[compare e plots]
  G --> I[evaluate com grade compatível]
  F --> J[optimize-pid]
  J -. ganhos fixados no código .-> K[neural-controller]
  F --> L[paper-assets]
  G --> L
  I --> L
  K --> L
  L --> M[paper-check]
  M --> N[paper ou paper-zip]
```

As setas expressam consumo de dados e ordem de estudo. O Makefile só encadeia explicitamente `examples`, `train` e `plots`. Os alvos são `.PHONY`, portanto invocá-los de novo pode regenerar saídas. `test` pode ser usado separadamente, `app` mantém um servidor ativo. Para estudar os resultados existentes basta lê-los. O artigo atual consome o Quick oficial e a avaliação de integração, sem depender da conclusão do Full.

## Ambiente

### `make install`

[Makefile](../Makefile#L25-L26) · `install` · linhas 25–26

```makefile
install:
	$(PYTHON) -m pip install -r requirements.txt
```

**Correção da lista.** Não existe `make setup`. O README orienta criar `.venv` com `python3.14 -m venv .venv` se necessário. `install` é o primeiro alvo, equivalente a `make` sem argumentos. O módulo pip lê `requirements.txt` com versões diretas e transitivas fixadas e instala no interpretador de `PYTHON` (padrão `.venv/bin/python`). Não executa scripts do projeto. A metodologia registra Linux, Python 3.14.10, NumPy 2.5.5, SciPy 1.18.1 e Control 0.10.2.

**Por que fixar versões?** O mesmo algoritmo pode depender de APIs, geradores e rotinas numéricas que mudam entre versões.

### `make check`

[Makefile](../Makefile#L28-L31) · `check` · linhas 28–31

```makefile
check:
	$(PYTHON) -c 'import sys; assert sys.version_info[:2] == (3, 14), sys.version; print(sys.version.split()[0])'
	$(PYTHON) -m pip --disable-pip-version-check --no-cache-dir check
	MPLBACKEND=Agg $(PYTHON) -c 'from importlib import import_module; from importlib.metadata import version; names = "numpy scipy control pandas matplotlib seaborn plotly streamlit pytest".split(); [print(name, version(import_module(name).__name__)) for name in names]'
```

O primeiro comando embutido exige a série 3.14. O segundo verifica dependências declaradas entre pacotes instalados. O último importa as nove bibliotecas e imprime versões. `Agg` permite renderizar sem janela. A saída é o diagnóstico no terminal e o código de retorno. Não há comparação automática de cada versão com o arquivo de requisitos.

**Isso comprova a RNA?** Verifica o ambiente da metodologia. A evidência matemática vem dos testes de gradiente e dos casos conhecidos.

### `make inspect-data`

[Makefile](../Makefile#L36-L38) · `inspect-data` · linhas 36–38

```makefile
inspect-data:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.inspect_data
```

Ramo didático independente. `scripts/inspect_data.py` usa o esquema `DATASETS` em `src/preprocessing/datasets.py` para ler os quatro TXT de `data/raw/`. Cada linha é uma amostra. `read_txt` preserva campos vazios no modo tabulado, `validate_dimensions` exige cabeçalho e forma, `parse_numeric` sinaliza valores inválidos e `split_inputs_targets` separa colunas.

[src/preprocessing/datasets.py](../src/preprocessing/datasets.py#L127-L129) · `split_inputs_targets` · linhas 127–129

```python
    inputs = frame.loc[:, list(spec.inputs)].copy()
    targets = frame.loc[:, list(spec.targets)].copy() if spec.targets else None
    return Dataset(inputs, targets)
```

[src/preprocessing/datasets.py](../src/preprocessing/datasets.py#L144-L151) · `load_dataset` · linhas 144–151

```python
    dataset = split_inputs_targets(numeric, spec)
    targets = dataset.targets
    if spec.one_hot and targets is not None:
        valid = targets.isin([0, 1]).all(axis=1) & targets.sum(axis=1).eq(1)
        if not valid.all():
            positions = (np.flatnonzero(~valid.to_numpy()) + 1).tolist()
            raise ValueError(f"{path.name}: alvo one-hot inválido nas amostras {positions}")
    return dataset
```

A última condição exige exatamente um 1 entre valores binários. Ausência de saídas declaradas produz `None`. `dados_00.txt` usa tabulação e vírgula decimal. Os demais usam espaços em branco e ponto.

|Arquivo|Entradas|Alvo|Correlação incluindo alvos|
|---|---|---|---|
|dados_00.txt|10 × 3|ausente|3 × 3|
|supervisionado_1.txt|18 × 4|18 × 3|7 × 7|
|supervisionado_2.txt|20 × 3|20 × 1|4 × 4|
|nao_supervisionado.txt|15 × 4|ausente|4 × 4|

[scripts/inspect_data.py](../scripts/inspect_data.py#L30-L36) · `main` · linhas 30–36

```python
        frame = dataset.inputs
        if dataset.targets is not None:
            frame = pd.concat([frame, dataset.targets], axis=1)
        groups = duplicate_groups(frame)
        correlations = correlation_matrix(frame)
        descriptive_statistics(frame).to_csv(destination / "statistics.csv")
        correlations.to_csv(destination / "correlation.csv")
```

Para cada coluna, `describe().T` resume contagem, média $\bar x=\sum x_i/N$, desvio amostral, extremos e quartis. Pearson normaliza a covariação pela dispersão de ambas as variáveis (fórmula na avaliação). `results/data-inspection/<nome>/` recebe `statistics.csv`, `correlation.csv`, `duplicates.csv`, `distributions.png` das entradas e `correlation.png`. A exploração contextualiza os exemplos auxiliares do artigo.

**Por que preservar duplicatas?** Podem ser observações repetidas. Removê-las silenciosamente altera frequências. No conjunto sem alvo, 10 e 14 coincidem.

## Planta

### `make simulate-pid`

[Makefile](../Makefile#L40-L43) · `simulate-pid` · linhas 40–43

```makefile
simulate-pid:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.simulate_pid \
		--seed $(PID_SEED) --extended-horizon $(PID_EXTENDED_HORIZON)
```

`scripts/simulate_pid.py` constrói quatro casos sem exigir dataset. Chama as fábricas de `src/pid/simulation.py`, depois `analyze_step` em `src/pid/metrics.py` e os gráficos em `src/visualization/pid.py`.

[scripts/simulate_pid.py](../scripts/simulate_pid.py#L30-L44) · `main` · linhas 30–44

```python
    plant = build_plant()
    cases = [
        ("lower-limits", "Limites inferiores", GAIN_MIN),
        ("fixed-gains", "Ganho fixo", (25.0, 5.0, 3.0)),
        ("upper-limits", "Limites superiores", GAIN_MAX),
        ("sampled-gains", f"Sorteio (semente {args.seed})", sample_gains(args.seed, count=1)[0]),
    ]
    curves = []
    for slug, name, gains in cases:
        system = build_closed_loop(plant, build_controller(*gains))
        analysis = analyze_step(system, extended_horizon=args.extended_horizon)
        original = analysis.original
        metrics = original.metrics
        curves.append((name, original.time, original.response))
        plot_response_metrics(analysis, name, output / f"{slug}.png")
```

### Do tempo à função de transferência

A transformada unilateral $Y(s)=\int_0^\infty y(t)e^{-st}\,dt$ representa um sinal por uma função da frequência complexa $s$. Por integração por partes, $\mathcal L\{\dot y\}=sY-y(0)$. Em repouso, derivar equivale a multiplicar por $s$ e integrar a dividir por $s$. Aplicando isso a $\ddot y+5\dot y+3y=u$, obtemos $(s^2+5s+3)Y=U$, logo $G(s)=Y/U=1/(s^2+5s+3)$.

[src/pid/simulation.py](../src/pid/simulation.py#L14-L16) · `build_plant` · linhas 14–16

```python
def build_plant() -> control.TransferFunction:
    """Construa G(s) = 1 / (s² + 5s + 3)."""
    return control.tf([1], [1, 5, 3])
```

`tf` lê coeficientes em potências decrescentes. O código já recebe polinômios transformados. Com $e=r-y$, o proporcional reage ao erro presente, a integral acumula erro persistente e a derivada responde à variação, podendo amplificar ruído. Para o PID ideal contínuo,


$$
u=K_pe+K_i\int_0^t e(\xi)d\xi+K_d\dot e,\qquad C(s)=\frac{K_ds^2+K_ps+K_i}{s}.
$$


[src/pid/simulation.py](../src/pid/simulation.py#L19-L23) · `build_controller` · linhas 19–23

```python
def build_controller(kp: float, ki: float, kd: float) -> control.TransferFunction:
    """Construa C(s) = (Kd s² + Kp s + Ki) / s."""
    if not np.isfinite([kp, ki, kd]).all():
        raise ValueError("Kp, Ki e Kd devem ser finitos")
    return control.tf([kd, kp, ki], [1, 0])
```

A assinatura usa P,I,D e o numerador usa D,P,I. O denominador `[1, 0]` é $s$. Com sensor unitário, $Y=GC(R-Y)$, portanto


$$
T(s)=\frac{Y}{R}=\frac{GC}{1+GC}=\frac{K_ds^2+K_ps+K_i}{s^3+(5+K_d)s^2+(3+K_p)s+K_i}.
$$


[src/pid/simulation.py](../src/pid/simulation.py#L26-L30) · `build_closed_loop` · linhas 26–30

```python
def build_closed_loop(
    plant: control.TransferFunction, controller: control.TransferFunction
) -> control.TransferFunction:
    """Conecte controlador e planta com realimentação negativa unitária."""
    return control.feedback(controller * plant, 1, sign=-1)
```

O sinal negativo no somador gera o sinal positivo no denominador. O degrau de amplitude 1 tem $R(s)=1/s$, então $Y=T/s$.

```mermaid
flowchart LR
  R[Referência] --> S((Σ))
  S -->|erro| C[PID]
  C -->|u| G[Planta]
  G --> Y[Saída]
  Y -->|menos y| S
```

### Prova de estabilidade para toda a caixa

[src/pid/simulation.py](../src/pid/simulation.py#L8-L11) · `módulo` · linhas 8–11

```python
GAIN_MIN = (0.5, 0.2, 0.1)
GAIN_MAX = (50.0, 10.0, 5.0)
HORIZON_SECONDS = 6.0
STEP_SECONDS = 0.0001
```

[src/pid/simulation.py](../src/pid/simulation.py#L64-L69) · `sample_gains` · linhas 64–69

```python
def sample_gains(seed: int, count: int = 1000) -> NDArray[np.float64]:
    """Gere linhas (Kp, Ki, Kd) uniformes independentes nas faixas do professor."""
    if count < 1:
        raise ValueError("A quantidade de amostras deve ser positiva")
    rng = np.random.default_rng(seed)
    return rng.uniform(GAIN_MIN, GAIN_MAX, size=(count, 3))
```

O gerador uniforme vetorizado sorteia $N\times3$ valores, com limites por coluna e semente `PID_SEED=42`. Conceitualmente $K=L+(U-L)q$ com $q$ uniforme em $[0,1)$. A prova inclui os extremos, mesmo os usados só para inspeção.

Um polo $p$ contribui com modos exponenciais $e^{pt}$, que decaem quando $\Re p<0$. Para $s^3+as^2+bs+c$ a tabela de Routh é


$$
\begin{array}{c|cc}s^3&1&b\\s^2&a&c\\s^1&(ab-c)/a&0\\s^0&c&0\end{array}.
$$


A primeira coluna precisa ser positiva. Temos $a=5+K_d\ge5.1$, $b=3+K_p\ge3.5$, $0.2\le c=K_i\le10$. Mesmo no pior extremo, $ab-c\ge5.1\cdot3.5-10=7.85>0$. Não há mudança de sinal nem caso marginal. A conclusão vale para **a malha contínua com cada PID**. O integrador isolado tem polo em zero. O código verifica cada realização numericamente.

[src/pid/simulation.py](../src/pid/simulation.py#L49-L61) · `system_poles, is_asymptotically_stable, steady_state_gain` · linhas 49–61

```python
def system_poles(system: control.TransferFunction) -> NDArray[np.complex128]:
    """Retorne os polos do sistema."""
    return np.asarray(control.poles(system))


def is_asymptotically_stable(system: control.TransferFunction) -> bool:
    """Verifique se todos os polos contínuos estão no semiplano esquerdo aberto."""
    return bool(np.all(system_poles(system).real < 0))


def steady_state_gain(system: control.TransferFunction) -> float:
    """Calcule o ganho DC, que dá o limite do degrau quando a malha é estável."""
    return float(control.dcgain(system))
```

Pelo teorema do valor final para esta malha estável, $y_\infty=\lim_{s\to0}sT(s)/s=T(0)=K_i/K_i=1$. O erro estacionário é zero. Um polo próximo de zero retarda a resposta e polos complexos podem gerar oscilações. Nos limites inferiores, o artigo mede $y(6)=0.356579$. Rotular por estabilidade forneceria só uma classe.

### Do degrau às medições


$$
t_j=j\,10^{-4}\ {\rm s},\quad j=0,\ldots,60000.
$$


[src/pid/simulation.py](../src/pid/simulation.py#L33-L46) · `time_grid, simulate_step` · linhas 33–46

```python
def time_grid() -> NDArray[np.float64]:
    """Retorne os 60.001 pontos de 0 a 6 s, incluindo os extremos."""
    steps = round(HORIZON_SECONDS / STEP_SECONDS)
    return np.linspace(0.0, HORIZON_SECONDS, steps + 1)


def simulate_step(
    system: control.TransferFunction, time: NDArray[np.float64] | None = None
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Simule um degrau unitário em um sistema SISO contínuo a partir do repouso."""
    response = control.step_response(
        system, time_grid() if time is None else time, squeeze=True
    )
    return np.asarray(response.time), np.asarray(response.outputs)
```

São 60.000 intervalos e dois vetores de 60.001 valores. `squeeze=True` remove eixos unitários do sistema de uma entrada e uma saída. A grade especifica instantes de observação da malha contínua.

Seja $v=\operatorname{sign}(y_\infty)y$, $A=|y_\infty|$ e $\ell=pA$. Entre a amostra anterior e o primeiro índice $j$ que atinge o nível, interpolamos


$$
t_p=t_{j-1}+(t_j-t_{j-1})\frac{\ell-v_{j-1}}{v_j-v_{j-1}}.
$$


[src/pid/metrics.py](../src/pid/metrics.py#L66-L75) · `_first_crossing` · linhas 66–75

```python
    hits = np.flatnonzero(directed_response >= level)
    if hits.size == 0:
        return None
    index = hits[0]
    if index == 0:
        return float(time[0])
    fraction = (level - directed_response[index - 1]) / (
        directed_response[index] - directed_response[index - 1]
    )
    return float(time[index - 1] + fraction * (time[index] - time[index - 1]))
```

Sem cruzamento o resultado fica ausente. O nível de 1% mede o início convencional, e $t_r=t_{90\%}-t_{10\%}$ mede a subida. A acomodação é a primeira amostra depois da última violação de $|y-y_\infty|\le0.02A$. O sobressinal percentual é $100\max(0,(\max v-A)/A)$.

[src/pid/metrics.py](../src/pid/metrics.py#L106-L123) · `calculate_metrics` · linhas 106–123

```python
    one = ten = ninety = rise = settling = overshoot = None
    if steady_state is not None and steady_state != 0:
        magnitude = abs(steady_state)
        directed = np.sign(steady_state) * response
        one, ten, ninety = (
            _first_crossing(time, directed, fraction * magnitude)
            for fraction in (0.01, 0.10, 0.90)
        )
        if ten is not None and ninety is not None:
            rise = ninety - ten
        half_width = SETTLING_TOLERANCE * magnitude
        outside = np.flatnonzero(
            (response < steady_state - half_width) | (response > steady_state + half_width)
        )
        first_inside = outside[-1] + 1 if outside.size else 0
        if first_inside < time.size:
            settling = float(time[first_inside])
        overshoot = float(100 * max(0.0, (directed.max() - magnitude) / magnitude))
```

Estar dentro da banda num instante intermediário não basta. Se a última amostra estiver fora, não há acomodação observada. Se todas estiverem dentro, o tempo é o inicial. A janela finita permite uma reentrada tardia sem garantir permanência futura. Regime desconhecido, nulo ou instabilidade impedem as métricas relativas. Pico e instante usam o máximo amostrado.


$$
IAE=\int_0^6 |e|dt,\quad ISE=\int_0^6 e^2dt,\quad ITAE=\int_0^6 t|e|dt.
$$


[src/pid/metrics.py](../src/pid/metrics.py#L125-L142) · `calculate_metrics` · linhas 125–142

```python
    peak = int(np.argmax(response))
    error = reference - response
    absolute_error = np.abs(error)
    return ResponseMetrics(
        time_to_one_percent=one,
        time_to_ten_percent=ten,
        time_to_ninety_percent=ninety,
        rise_time=rise,
        settling_time=settling,
        peak_time=float(time[peak]),
        maximum_amplitude=float(response[peak]),
        overshoot_percent=overshoot,
        steady_state_value=steady_state,
        steady_state_error=None if steady_state is None else reference - steady_state,
        iae=float(trapezoid(absolute_error, x=time)),
        ise=float(trapezoid(error**2, x=time)),
        itae=float(trapezoid(time * absolute_error, x=time)),
        stable=stable,
```

`trapezoid` soma $(t_{j+1}-t_j)(f_j+f_{j+1})/2$ para cada integrando. IAE mede área sem cancelamento, ISE dá mais peso relativo a erros grandes e ITAE aumenta a penalização tardia. Só IAE entra no alvo. O arquivo `PID.m` usa a última amostra como regime e diferença absoluta de pico, além de misturar índices lineares e limiares vetoriais. A metodologia documenta a correção por curva.

[src/pid/metrics.py](../src/pid/metrics.py#L163-L173) · `analyze_step` · linhas 163–173

```python
    time, response = simulate_step(system)
    metrics = calculate_metrics(time, response, steady_state=steady_state, stable=stable)
    original = ResponseWindow(time, response, metrics)
    if extended_horizon is None or metrics.settling_status != "not_settled":
        return StepAnalysis(original)

    # Uma grade uniforme terminando no instante pedido, com passo de no máximo 0,1 ms.
    steps = ceil(extended_horizon / STEP_SECONDS)
    extended_time, extended_response = simulate_step(
        system, np.linspace(0.0, extended_horizon, steps + 1)
    )
```

Se necessário, `PID_EXTENDED_HORIZON=80` produz 800.001 pontos para inspeção separada. `results/pid/` guarda `lower-limits.png`, `upper-limits.png`, `fixed-gains.png`, `sampled-gains.png` e a comparação abaixo. Observe a distância da curva lenta à referência na borda direita.

![Quatro respostas e regime](../results/pid/step-responses.png)

**A prova garante desempenho?** Garante decaimento assintótico dos modos da malha ideal. Não impõe prazo de acomodação nem limita o pico.

## Banco

### `make dataset-quick`

[Makefile](../Makefile#L45-L48) · `dataset-quick` · linhas 45–48

```makefile
dataset-quick dataset:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.generate_dataset \
		--mode $(if $(filter dataset-quick,$@),quick,full) --seed $(PID_SEED)
```

Ensaio opcional do fluxo de escrita. `$@` contém o alvo chamado. `scripts/generate_dataset.py` passa `quick` a `src/pid/dataset.py`. Essa função escolhe $N=20$, sorteia ganhos $20\times3$ e guarda 20 curvas de 60.001 pontos em `data/processed/quick/` e figuras em `results/pid-dataset/quick/`. Usa as mesmas equações da seção anterior.

[src/pid/dataset.py](../src/pid/dataset.py#L50-L56) · `generate_dataset` · linhas 50–56

```python
    count = SAMPLE_COUNTS[mode]
    gains = sample_gains(seed, count)
    destination = processed_root / "quick" if mode == "quick" else processed_root
    destination.mkdir(parents=True, exist_ok=True)
    time = time_grid()
    plant = build_plant()
    ids = [f"{mode}-{i:04d}" for i in range(1, count + 1)]
```

**Esta é uma replicação independente?** A semente e o início da sequência são iguais. Comparei as três colunas de ganhos dos dois CSVs. As 20 linhas coincidem em ordem com as primeiras 20 oficiais. A separação é de arquivos, IDs, partições e ajustes. Isso limita a expressão “base independente” da legenda de protocolos do artigo. Não use a integração para escolher hiperparâmetros oficiais.

### `make dataset`

[Makefile](../Makefile#L45-L48) · `dataset` · linhas 45–48

```makefile
dataset-quick dataset:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.generate_dataset \
		--mode $(if $(filter dataset-quick,$@),quick,full) --seed $(PID_SEED)
```

O mesmo script entra em `full` diretamente. Dispensa as figuras de `simulate-pid` e a execução Quick.

[scripts/generate_dataset.py](../scripts/generate_dataset.py#L22-L30) · `main` · linhas 22–30

```python
    summary = generate_dataset(
        root / "data" / "processed", mode=args.mode, seed=args.seed, on_sample=progress
    )
    plots = root / "results" / "pid-dataset" / args.mode
    plots.mkdir(parents=True, exist_ok=True)

    table = summary.table
    gains = table.loc[:, list(GAIN_COLUMNS)]
    plot_distributions(gains, plots / "gain-distributions.png")
```

[src/pid/dataset.py](../src/pid/dataset.py#L62-L69) · `generate_dataset` · linhas 62–69

```python
        responses = np.lib.format.open_memmap(
            staging / "responses.npy", mode="w+", dtype=np.float64, shape=(count, time.size)
        )
        for index, (sample_id, (kp, ki, kd)) in enumerate(zip(ids, gains)):
            record = {
                "sample_id": sample_id, "seed": seed,
                "kp": kp, "ki": ki, "kd": kd,
                **dict.fromkeys(METRIC_COLUMNS + POLE_COLUMNS),
```

[src/pid/dataset.py](../src/pid/dataset.py#L73-L99) · `generate_dataset` · linhas 73–99

```python
            try:
                with np.errstate(over="raise", divide="raise", invalid="raise"):
                    system = build_closed_loop(plant, build_controller(kp, ki, kd))
                    poles = np.sort_complex(system_poles(system))
                    if poles.shape != (3,) or not np.isfinite(poles).all():
                        raise FloatingPointError("Polos inválidos para a malha cúbica")
                    for i, pole in enumerate(poles, start=1):
                        record[f"pole_{i}_real"] = pole.real
                        record[f"pole_{i}_imag"] = pole.imag
                    stable = bool(np.all(poles.real < 0))
                    record["stable"] = stable
                    regime = steady_state_gain(system) if stable else None
                    _, response = simulate_step(system, time)
                    metrics = calculate_metrics(time, response, steady_state=regime, stable=stable)
                    values = asdict(metrics)
                    if not all(np.isfinite(value) for value in values.values() if value is not None):
                        raise FloatingPointError("Métrica não finita")
            except (FloatingPointError, ValueError, OverflowError, np.linalg.LinAlgError) as error:
                record["numerical_failure"] = f"{type(error).__name__}: {error}"
                responses[index] = np.nan
            else:
                record.update(values)
                status = metrics.settling_status
                record["settling_status"] = status
                if status != "unavailable":
                    record["settled_within_6s"] = status == "settled"
                responses[index] = response
```

A planta e o tempo são comuns. Cada trinca determina uma malha, três polos complexos ordenados e uma linha de resposta. O mapa de memória temporário evita acumular toda a matriz em uma lista Python. Falha numérica preserva ID, diagnóstico e linha NaN. Uma curva lenta válida mantém suas amostras. As primeiras quatro válidas são copiadas para visualização.

[src/pid/dataset.py](../src/pid/dataset.py#L107-L119) · `generate_dataset` · linhas 107–119

```python
        table = pd.DataFrame.from_records(records)
        table.to_csv(staging / CSV_NAME, index=False)
        responses.flush()
        np.savez_compressed(
            staging / CURVES_NAME,
            time=time, responses=responses, sample_ids=np.asarray(ids),
            mode=mode, seed=str(seed),
            numpy_version=np.__version__, scipy_version=scipy.__version__,
            control_version=control.__version__,
        )
        del responses
        (staging / CURVES_NAME).replace(destination / CURVES_NAME)
        (staging / CSV_NAME).replace(destination / CSV_NAME)
```

- `data/processed/pid_dataset.csv` tem 1.000 × 28 campos de dados. São ID, semente, três ganhos, 13 medições (três cruzamentos, subida, acomodação, instante e amplitude de pico, overshoot, regime e erro estacionário, três integrais), seis partes reais/imaginárias e quatro campos de estado (`stable`, `settling_status`, `settled_within_6s`, `numerical_failure`).
- `pid_curves.npz` contém `time` (60001,), `responses` (1000,60001), `sample_ids` (1000,), modo, semente e versões. Cada linha corresponde ao ID da mesma posição. A matriz float64 ocupa $1000\cdot60001\cdot8=480008000$ bytes antes da compressão. No original as curvas eram colunas.
- Em `results/pid-dataset/full/`, `gain-distributions.png`, `metric-distributions.png`, `correlations.png` e `step-examples.png` permitem conferir sorteio, dispersão, relações lineares e formas. O artigo recompõe figuras próprias e `descriptive.tex`. Houve mil curvas válidas, 960 subidas observadas e 413 acomodações. A média de acomodação 3,8307 s descreve essas 413.

![Quatro trajetórias oficiais](../results/pid-dataset/full/step-examples.png)

**Correlações perto de zero provam independência?** Não. O sorteio especifica independência. Os pares de ganhos apresentam associações lineares pequenas (−0,027 a 0,043). Já $K_p$ e IAE têm $R=-0.661$ e IAE e ITAE têm $R=0.937$. Correlações com acomodação excluem valores ausentes.

### `make preprocess`

[Makefile](../Makefile#L50-L54) · `preprocess` · linhas 50–54

```makefile
preprocess:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.preprocess_dataset \
		--mode $(PREPROCESS_MODE) --seed $(PREPROCESS_SEED) \
		--adequate-percentile $(ADEQUATE_PERCENTILE)
```

`scripts/preprocess_dataset.py` exige o CSV do modo selecionado, confere a contagem e chama `prepare_supervised`. O padrão é `full`. Para os 20 usa-se `make preprocess PREPROCESS_MODE=quick`. A divisão antecede o ajuste.

[src/preprocessing/supervised.py](../src/preprocessing/supervised.py#L57-L63) · `split_assignments` · linhas 57–63

```python
    permutation = np.random.default_rng(seed).permutation(np.argsort(ids))
    train_end = len(ids) * 70 // 100
    validation_end = train_end + len(ids) * 15 // 100
    assignments = np.empty(len(ids), dtype="U10")
    for rows, name in zip(np.split(permutation, [train_end, validation_end]), SPLITS):
        assignments[rows] = name
    return assignments
```

Ordenar IDs antes de permutar evita depender da ordem física das linhas. A semente `PREPROCESS_SEED=42` define 70/15/15 sem estratificação (700/150/150 ou 14/3/3). Uma máscara de aptidão exclui falhas e valores incompatíveis. Os ganhos formam $N\times3$ e as métricas $N\times4$.

[src/preprocessing/supervised.py](../src/preprocessing/supervised.py#L98-L103) · `effective_target_metrics` · linhas 98–103

```python
    values = np.array(metrics, dtype=float, copy=True)
    missing_settling = np.isnan(values[:, 1])
    consistent = (settled & (values[:, 1] <= HORIZON_SECONDS)) | (not_settled & missing_settling)
    values[not_settled & np.isnan(values[:, 0]), 0] = censored_time
    values[not_settled & missing_settling, 1] = censored_time
    return values, consistent & np.isfinite(values).all(axis=1) & (values >= 0).all(axis=1)
```

A censura registra que o evento não foi observado até 6 s. Para construir o alvo, uma cópia recebe 7 s quando falta acomodação em `not_settled` e também na subida se faltar nessa mesma condição. O CSV original continua com a lacuna. Isso impõe um custo convencional sem afirmar quando ocorreu o evento.


$$
z=(x-\bar x)/\sigma,\quad \sigma^2=\sum_{i=1}^{n}(x_i-\bar x)^2/n,\quad x'=(x-\min x)/(\max x-\min x).
$$


[src/preprocessing/supervised.py](../src/preprocessing/supervised.py#L26-L27) · `Scaling.transform` · linhas 26–27

```python
    def transform(self, values: ArrayLike) -> NDArray[np.float64]:
        return (np.asarray(values, dtype=float) - self.offset) / self.scale
```

[src/preprocessing/supervised.py](../src/preprocessing/supervised.py#L38-L49) · `fit_scaling` · linhas 38–49

```python
    minimum = values.min(axis=0)
    spread = values.max(axis=0) - minimum
    if method == "minmax":
        offset = minimum
        scale = spread
    elif method == "zscore":
        offset = np.where(spread == 0, minimum, values.mean(axis=0))
        scale = values.std(axis=0, ddof=0)
    else:
        raise ValueError(f"Método de escala desconhecido: {method}")

    return Scaling(offset, np.where((spread == 0) | (scale == 0), 1.0, scale))
```

Cada vetor de deslocamento ou divisor tem comprimento 3 para ganhos ou 4 para métricas. A subtração e divisão se repetem linha a linha. Coluna constante usa divisor 1. As duas escalas dos ganhos são exportadas, e o treino lê Z-score. Dados novos podem sair da faixa do treino. Apenas as métricas do custo sofrem truncamento.


$$
m=\operatorname{clip}(\mathrm{MinMax}(t_r,t_s,M_p,IAE),0,1),\quad J=m\cdot(0.25,0.35,0.25,0.15)^\top,\quad S=(1+J)^{-1}.
$$


[src/preprocessing/supervised.py](../src/preprocessing/supervised.py#L89-L90) · `weighted_cost` · linhas 89–90

```python
    normalized = np.clip(scaling.transform(metrics), 0, 1)
    return normalized @ _nonnegative_weights(weights)
```

[src/preprocessing/supervised.py](../src/preprocessing/supervised.py#L130-L153) · `prepare_supervised` · linhas 130–153

```python
    metrics, metrics_usable = effective_target_metrics(metrics, settled, not_settled)
    usable = ~failed & metrics_usable & np.isfinite(gains).all(axis=1)
    training = (assignments == "train") & usable
    if not training.any():
        raise ValueError("Nenhum exemplar de treino está apto à preparação supervisionada")

    minmax = fit_scaling(gains[training], "minmax")
    zscore = fit_scaling(gains[training], "zscore")
    metric_scaling = fit_scaling(metrics[training], "minmax")
    training_cost = weighted_cost(metrics[training], metric_scaling, weights)
    cost_limit = float(np.percentile(training_cost, adequate_percentile))

    cost = weighted_cost(metrics[usable], metric_scaling, weights)
    adequate = settled[usable] & (cost <= cost_limit)
    split_table = pd.DataFrame(
        {"sample_id": ids.to_numpy(), "split": assignments, "usable": usable}
    )
    supervised = split_table.loc[usable, ["sample_id", "split"]].reset_index(drop=True)
    for name, transform in (("minmax", minmax), ("zscore", zscore)):
        supervised[[f"{gain}_{name}" for gain in GAIN_COLUMNS]] = transform.transform(gains[usable])
    supervised["quality_cost"] = cost
    supervised["quality_score"] = 1 / (1 + cost)
    supervised[f"class_{CLASSES[0]}"] = adequate.astype(int)
    supervised[f"class_{CLASSES[1]}"] = (~adequate).astype(int)
```

[src/preprocessing/supervised.py](../src/preprocessing/supervised.py#L14-L18) · `módulo` · linhas 14–18

```python
METRICS = ("rise_time", "settling_time", "overshoot_percent", "iae")
DEFAULT_WEIGHTS = (0.25, 0.35, 0.25, 0.15)
SPLITS = ("train", "validation", "test")
CLASSES = ("adequado", "inadequado")
CENSORED_TIME = HORIZON_SECONDS + 1.0
```

A ordem de `METRICS` fixa qual peso multiplica cada coluna. A constante `CENSORED_TIME` depende do horizonte original.

O produto $(N,4)@(4,)$ retorna $(N,)$. Pesos não negativos de soma um asseguram $0\le J\le1$ e $0.5\le S\le1$. A transformação é decrescente. O peso maior prioriza acomodação. A saturação perde distinção entre extremos. Adequado exige acomodação **e** custo até o percentil `ADEQUATE_PERCENTILE=50` do treino apto (0,37828000836). Na ordem adequado/inadequado, os alvos são $(1,0)$ e $(0,1)$. Contagens oficiais 257/443, 70/80 e 62/88 por partição. O artigo registra escores de 0,5714 a 0,9794.

### Reconstrução real de full-0001

Dados da primeira linha dos CSVs e de `supervised/preprocessing.json`. É treino. $K=(38.8108244,4.5010087,4.3071298)$ produz denominador $s^3+9.3071298s^2+41.8108244s+4.5010087$. Polos $-4.5984003\pm4.4329294i$ e $-0.1103293$. O modo lento tem constante de tempo próxima de $1/0.11033=9.06$ s. Leia as operações abaixo componente a componente.

|Ganho|Min-Max do treino|Z-score do treino|
|---|---|---|
|P|$(38.810824-0.528122)/49.413945=0.774735$|$(38.810824-25.079894)/14.487377=0.947786$|
|I|$(4.501009-0.244101)/9.747125=0.436735$|$(4.501009-5.114517)/2.894266=-0.211974$|
|D|$(4.307130-0.105231)/4.880239=0.861003$|$(4.307130-2.571507)/1.409946=1.230985$|

Subida $0.31386018-0.02337477=0.29048541$ s. Pico 0,99908139 em 0,5309 s, logo overshoot zero. A curva voltou a sair da banda, com `not_settled` e IAE 0,37742846. O máximo perto de 1 não assegura permanência.

|Componente|Cálculo normalizado|Parcela|
|---|---|---|
|Subida|$(0.2904854-0.2022148)/6.7977852=0.0129852$|0,00324630|
|Acomodação|$(7-0.7753)/6.2247=1$|0,35000000|
|Overshoot|$(0-0)/41.390136=0$|0|
|IAE|$(0.37742846-0.25526352)/2.56628383=0.04760383$|0,00714057|

Somando com precisão integral, $J=0.36038687435$, $S=1/1.36038687435=0.73508501064$. Embora abaixo da mediana de custo, falha a condição temporal. A linha de entrada tem três Z-scores, o alvo regressivo é $[0.73508501]$ e o classificatório é $[0,1]$.

[scripts/preprocess_dataset.py](../scripts/preprocess_dataset.py#L47-L57) · `main` · linhas 47–57

```python
    output = processed / "supervised"
    output.mkdir(parents=True, exist_ok=True)
    prepared.splits.to_csv(output / "splits.csv", index=False)
    prepared.supervised.to_csv(output / "pid_supervised.csv", index=False)
    scalers = {
        name: {"offset": scaling.offset.tolist(), "scale": scaling.scale.tolist()}
        for name, scaling in (
            ("input_minmax", prepared.minmax),
            ("input_zscore", prepared.zscore),
            ("metric_minmax", prepared.metric_scaling),
        )
```

Em `data/processed/[quick/]supervised/`, `splits.csv` contém ID, partição e aptidão. `pid_supervised.csv` contém ID, partição, seis atributos transformados, custo, escore e duas colunas de classe (12 colunas). O JSON preserva escalas, ordem, pesos, censura, percentil, versões, semente e SHA-256 da fonte. `results/pid-preprocess/<modo>/` contém `score-distribution.png` e `class-balance.png`.

![Balanceamento oficial](../results/pid-preprocess/full/class-balance.png)

**Onde ocorreria vazamento?** Usar a média global ou o percentil global faria os dados reservados alterarem as entradas ou os rótulos do treino. Incluir IAE como entrada também exigiria conhecer a resposta que se quer evitar simular.

## RNA

### `make neuron`

[Makefile](../Makefile#L56-L58) · `neuron` · linhas 56–58

```makefile
neuron:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.demo_neuron
```

O exemplo `scripts/demo_neuron.py` lê `dados_00.txt` via `load_dataset`. Dez vetores de três entradas alimentam um único neurônio, sem alvo nem aprendizado. Aqui começa a fundamentação do artigo. Os próximos subtópicos ampliam a operação para as redes que serão treinadas pelos comandos seguintes. `neuron` sozinho executa apenas a demonstração escalar e os gráficos.

### Sinapse, potencial e saída


$$
s_i=\sum_{j=1}^3 x_{ij}w_j,\quad z_i=s_i+b,\quad a_i=f(z_i).
$$


[src/rna/neuron.py](../src/rna/neuron.py#L27-L34) · `weighted_sum` · linhas 27–34

```python
    values = np.asarray(inputs, dtype=float)
    synapses = np.asarray(weights, dtype=float)
    if (
        values.ndim not in (1, 2) or synapses.ndim != 1 or not synapses.size
        or values.shape[-1] != synapses.size
    ):
        raise ValueError("As entradas devem ter uma coluna por peso sináptico")
    return values @ synapses
```

[src/rna/neuron.py](../src/rna/neuron.py#L85-L87) · `forward` · linhas 85–87

```python
    total = weighted_sum(inputs, weights)
    potential = total + bias
    return NeuronResponse(total, potential, activation(potential))
```

`values` (10,3) vezes `synapses` (3,) produz `total` (10,). O bias escalar desloca a fronteira $z=0$, mesmo para entrada nula. `NeuronResponse` preserva soma, potencial e saída separadamente.

[scripts/demo_neuron.py](../scripts/demo_neuron.py#L15-L21) · `módulo` · linhas 15–21

```python
WEIGHTS = (0.5, -0.75, 0.25)
BIAS = -0.2
ACTIVATIONS = (
    ("Sigmoide logística", sigmoid, sigmoid_derivative),
    ("Tangente hiperbólica", tanh, tanh_derivative),
    ("Linear", linear, linear_derivative),
)
```

[scripts/demo_neuron.py](../scripts/demo_neuron.py#L43-L53) · `main` · linhas 43–53

```python
    filename = "dados_00.txt"
    dataset = load_dataset(root / "data" / "raw" / filename, DATASETS[filename])
    inputs = dataset.inputs.to_numpy()
    response = forward(inputs, WEIGHTS, BIAS, sigmoid)
    table = dataset.inputs.assign(
        weighted_sum=response.weighted_sum,
        potential=response.potential,
        sigmoid=response.output,
        tanh=tanh(response.potential),
        linear=linear(response.potential),
    )
```

Primeiro registro real de `data/processed/neuron/forward.csv`. A soma é $(-0.3665)(0.5)+(0.062)(-0.75)+(5.9891)(0.25)=1.267525$. Com bias, $z=1.067525$. As saídas sigmoide, tanh e linear são 0,744126, 0,788527 e 1,067525. O CSV tem 10 linhas e 9 colunas com índice de amostra. `results/neuron/sample-comparison.png` contrasta respostas por linha.

**O bias é outro peso?** É equivalente ao peso de uma entrada constante 1. A derivada do potencial em relação ao bias, $\partial z/\partial b$, vale 1.

### Ativações e condicionamento numérico

**Sigmoide.** Derivar o inverso do denominador produz o fator exponencial e o denominador ao quadrado.


$$
\sigma(z)=\frac1{1+e^{-z}},\qquad \sigma'(z)=\frac{e^{-z}}{(1+e^{-z})^2}=\sigma(z)(1-\sigma(z))=\frac{q}{(1+q)^2},\quad q=e^{-|z|}.
$$


[src/rna/neuron.py](../src/rna/neuron.py#L39-L42) · `sigmoid` · linhas 39–42

```python
    z = np.asarray(potential, dtype=float)
    with np.errstate(under="ignore"):
        q = np.exp(-np.abs(z))
    return np.where(z >= 0, 1 / (1 + q), q / (1 + q))
```

[src/rna/neuron.py](../src/rna/neuron.py#L47-L50) · `sigmoid_derivative` · linhas 47–50

```python
    z = np.asarray(potential, dtype=float)
    with np.errstate(under="ignore"):
        q = np.exp(-np.abs(z))
        return q / (1 + q) ** 2
```

Para $z<0$ multiplicamos numerador e denominador por $e^z$ e obtemos $q/(1+q)$. Assim o expoente computado nunca é positivo. Uma exponencial minúscula pode arredondar para zero, mas não há explosão de $e^{1000}$. A inclinação máxima é 1/4 em zero. Para potenciais extremos ela tende a zero. Repetir multiplicações por inclinações pequenas enfraquece o sinal de aprendizagem.

**Tangente hiperbólica.** Pela regra do quociente, o numerador da derivada simplifica para 4 na expressão com exponenciais opostas.


$$
\tanh z=\frac{e^z-e^{-z}}{e^z+e^{-z}},\qquad f'(z)=1-\tanh^2z=\frac4{(e^z+e^{-z})^2}=\frac{4q^2}{(1+q^2)^2}.
$$


[src/rna/neuron.py](../src/rna/neuron.py#L53-L54) · `tanh` · linhas 53–54

```python
def tanh(potential: ArrayLike) -> np.float64 | NDArray[np.float64]:
    return np.tanh(np.asarray(potential, dtype=float))
```

[src/rna/neuron.py](../src/rna/neuron.py#L59-L62) · `tanh_derivative` · linhas 59–62

```python
    z = np.asarray(potential, dtype=float)
    with np.errstate(under="ignore"):
        q = np.exp(-np.abs(z))
        return (4 * q) * q / (1 + q**2) ** 2
```

A saída é centrada em zero e varia entre −1 e 1. A inclinação na origem é 1. Quando a saída arredonda para 1, subtrair seu quadrado de 1 poderia perder uma derivada ainda representável. Por isso a implementação usa o potencial armazenado.

**Linear.**


$$
f(z)=z,\qquad f'(z)=1.
$$


[src/rna/neuron.py](../src/rna/neuron.py#L65-L70) · `linear, linear_derivative` · linhas 65–70

```python
def linear(potential: ArrayLike) -> NDArray[np.float64]:
    return np.asarray(potential, dtype=float)


def linear_derivative(potential: ArrayLike) -> NDArray[np.float64]:
    return np.ones_like(linear(potential))
```

Cada ativação escalar e derivada preserva as dimensões da entrada. A linear permite prever valores contínuos fora dos limites observados. Mesmo que $S\in[0.5,1]$, a rede pode prever fora desse intervalo. Duas camadas lineares consecutivas equivaleriam a uma única transformação afim. A camada oculta não linear dá flexibilidade.

![Ativações em 601 potenciais de −6 a 6](../results/neuron/activations.png)

![Compare a queda das derivadas com a identidade](../results/neuron/activation-derivatives.png)

**Softmax.** Na classificação cada linha é normalizada em conjunto. O deslocamento divide todos os exponenciais pelo mesmo fator, preservando a razão.


$$
p_j=\frac{\exp(z_j-c)}{\sum_k\exp(z_k-c)},\qquad c=\max_k z_k.
$$


[src/rna/feedforward.py](../src/rna/feedforward.py#L15-L18) · `softmax` · linhas 15–18

```python
    values = np.asarray(potential, dtype=float)
    with np.errstate(over="ignore", under="ignore"):
        exp = np.exp(values - values.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)
```

Para $(B,m)$ o máximo é $(B,1)$ e é subtraído por difusão. Exponenciais $(B,m)$ divididas pela soma $(B,1)$ dão $(B,m)$. Há pelo menos um termo 1 por linha finita. As saídas somam 1, sem garantia de calibração probabilística. Um único logit daria sempre 1. A classe é o índice de maior saída.

### Inicialização e percurso dos tensores

```mermaid
flowchart LR
  X["X (B,3)"] --> Z["Zh (B,h)"]
  Z --> H["sigmoide ou tanh (B,h)"]
  H --> O["Zo (B,m)"]
  O --> S["linear (B,1)"]
  O --> P["softmax (B,2)"]
```

Os ramos são modelos distintos. A entrada só fornece atributos. Cada coluna de uma matriz de pesos reúne as sinapses que chegam a um neurônio. O construtor valida tamanhos, nomes e semente. Xavier uniforme usa


$$
W_{ij}\sim U(-a,a),\qquad a=\sqrt{\frac6{n_{\rm in}+n_{\rm out}}}.
$$


[src/rna/neuron.py](../src/rna/neuron.py#L16-L17) · `xavier_weights` · linhas 16–17

```python
    limit = np.sqrt(6.0 / (input_count + output_count))
    return rng.uniform(-limit, limit, size=(input_count, output_count))
```

[src/rna/feedforward.py](../src/rna/feedforward.py#L67-L71) · `FeedforwardNetwork.__init__` · linhas 67–71

```python
        rng = np.random.default_rng(seed)
        self.hidden_weights = xavier_weights(input_size, hidden_size, rng)
        self.hidden_bias = np.zeros(hidden_size)
        self.output_weights = xavier_weights(hidden_size, output_size, rng)
        self.output_bias = np.zeros(output_size)
```

Como a variância de uma uniforme simétrica é $a^2/3$, resulta $2/(n_{\rm in}+n_{\rm out})$. Isso considera as larguras de ambos os lados para controlar a escala das ativações e dos gradientes. Inicializar sinapses de forma diferente quebra a simetria entre neurônios. Os biases podem começar iguais. Um gerador avança entre os dois sorteios.

Para $B$ linhas, $n$ atributos, $h$ ocultos e $m$ saídas, cada produto soma ao longo da dimensão compartilhada.


$$
Z_h=XW_h+b_h,\qquad A_h=f_h(Z_h).
$$


[src/rna/feedforward.py](../src/rna/feedforward.py#L106-L107) · `FeedforwardNetwork._forward` · linhas 106–107

```python
        hidden_potential = values @ self.hidden_weights + self.hidden_bias
        hidden = HIDDEN_ACTIVATIONS[self.hidden_activation](hidden_potential)
```

`values` $(B,n)$ @ `hidden_weights` $(n,h)$ produz $(B,h)$. Soma-se `hidden_bias` $(h,)$ em cada linha. `hidden_potential` e `hidden` são $(B,h)$. O dicionário escolhe a função pelo nome.


$$
Z_o=A_hW_o+b_o,\qquad \hat Y=f_o(Z_o).
$$


[src/rna/feedforward.py](../src/rna/feedforward.py#L108-L110) · `FeedforwardNetwork._forward` · linhas 108–110

```python
        output_potential = hidden @ self.output_weights + self.output_bias
        output = OUTPUT_ACTIVATIONS[self.output_activation](output_potential)
        return ForwardPass(values, hidden_potential, hidden, output_potential, output)
```

`hidden` $(B,h)$ @ `output_weights` $(h,m)$ produz $(B,m)$. `output_bias` $(m,)$ é difundido. `output_potential` e `output` são $(B,m)$. `ForwardPass` armazena entrada, potenciais e ativações usados na volta. `predict` extrai só a saída. Para entrada vetorial $(n,)$, os intermediários perdem a dimensão inicial e ficam $(h,)$ e $(m,)$.

|Caso|$X$|$W_h,b_h$|$A_h$|$W_o,b_o$|$\hat Y$|Parâmetros|
|---|---|---|---|---|---|---|
|Regressão inicial|700 × 3|3 × 10, 10|700 × 10|10 × 1, 1|700 × 1|51|
|Classificação inicial|700 × 3|3 × 10, 10|700 × 10|10 × 2, 2|700 × 2|62|
|Classificação Quick ID 4|150 × 3|3 × 20, 20|150 × 20|20 × 2, 2|150 × 2|122|
|Imitação em treino|3612 × 3|3 × 10, 10|3612 × 10|10 × 1, 1|3612 × 1|51|

Contagem $(n+1)h+(h+1)m$. A tabela descreve inferência vetorizada sobre uma partição. A atualização estocástica visita uma linha de cada vez.

### Retropropagação do erro, da perda a cada parâmetro

**1. Resíduo e MSE.** Denote $Y$ o alvo e $\hat Y$ a predição. A forma exigida é idêntica para evitar que, por exemplo, $(B,1)-(B,)$ gere involuntariamente $(B,B)$.


$$
E=\hat Y-Y.
$$


[src/rna/backpropagation.py](../src/rna/backpropagation.py#L38-L42) · `_residual` · linhas 38–42

```python
    if predictions.shape != targets.shape or not predictions.size:
        raise ValueError("Predições e alvos devem ter a mesma forma não vazia")
    if not np.isfinite(predictions).all() or not np.isfinite(targets).all():
        raise ValueError("Predições e alvos devem ser finitos")
    return predictions - targets
```


$$
L=\frac{1}{Bm}\sum_{i=1}^{B}\sum_{j=1}^{m}E_{ij}^2.
$$


[src/rna/backpropagation.py](../src/rna/backpropagation.py#L45-L47) · `mean_squared_error` · linhas 45–47

```python
def mean_squared_error(predictions: ArrayLike, targets: ArrayLike) -> float:
    """Calcule a média dos erros quadráticos sobre amostras e saídas."""
    return float(np.mean(_residual(predictions, targets) ** 2))
```

O MSE é escalar. Cada termo depende diretamente de uma única saída. Pela regra da cadeia, derivar o quadrado fornece $2E_{ij}$ e derivar o resíduo em relação à predição fornece 1.


$$
G_{ij}=\frac{\partial L}{\partial\hat Y_{ij}}=\frac{2}{Bm}E_{ij}\frac{\partial E_{ij}}{\partial\hat Y_{ij}}=\frac{2}{Bm}E_{ij}.
$$


[src/rna/backpropagation.py](../src/rna/backpropagation.py#L52-L53) · `mse_derivative` · linhas 52–53

```python
    residual = _residual(predictions, targets)
    return 2 * residual / residual.size
```

`residual.size` conta todos os elementos. `prediction_gradient` é $(B,m)$. Para duas saídas e uma amostra, $2/(1\cdot2)=1$. Para regressão escalar e uma amostra o fator é 2. O laço otimizado reproduz exatamente esse caso.

[src/rna/training.py](../src/rna/training.py#L129-L132) · `train` · linhas 129–132

```python
        for sample in rng.permutation(len(x)):
            cache = network._forward(x[sample])
            prediction_gradient = 2 * (cache.output - y[sample]) / network.output_size
            gradients = _backward(network, cache, prediction_gradient)
```

**2. Delta de saída.** Delta mede sensibilidade ao potencial, antes da ativação. Para função elemento a elemento, apenas a saída de mesmo índice depende do potencial.


$$
\Delta_{o,ij}=\frac{\partial L}{\partial Z_{o,ij}}=\sum_k G_{ik}\frac{\partial \hat Y_{ik}}{\partial Z_{o,ij}}=G_{ij}f'_o(Z_{o,ij}).
$$


[src/rna/backpropagation.py](../src/rna/backpropagation.py#L66-L66) · `output_deltas` · linhas 66–66

```python
    return prediction_gradient * DERIVATIVES[activation_name](potentials)
```

O produto ponto a ponto $(B,m)\odot(B,m)$ mantém $(B,m)$. Na linear, `DERIVATIVES` devolve uns. Na softmax, aumentar um logit altera todas as saídas. O deslocamento comum cancela algebricamente, então podemos derivar a razão sem ele. Para uma linha, com $D=\sum_\ell e^{z_\ell}$,

$$\frac{\partial p_k}{\partial z_j}=\frac{\mathbf1_{k=j}e^{z_k}D-e^{z_k}e^{z_j}}{D^2}=p_k(\mathbf1_{k=j}-p_j),\qquad
\Delta_{o,j}=\sum_k G_k p_k(\mathbf1_{k=j}-p_j)=p_j\left(G_j-\sum_kG_kp_k\right).$$

[src/rna/backpropagation.py](../src/rna/backpropagation.py#L63-L65) · `output_deltas` · linhas 63–65

```python
    if activation_name == "softmax":
        projection = np.sum(prediction_gradient * activations, axis=-1, keepdims=True)
        return activations * (prediction_gradient - projection)
```

O jacobiano $\operatorname{diag}(p)-pp^\top$ seria $(m,m)$ por linha. O código contrai diretamente. `prediction_gradient * activations` é $(B,m)$, `projection` é $(B,1)$, a diferença por difusão e o produto final são $(B,m)$. Para vetor isolado, a projeção tem forma (1,). A soma dos deltas dessa linha vale zero, como esperado pela invariância a deslocamento comum. Usar simplesmente $p-Y$ como delta de logits corresponderia à combinação usual com entropia cruzada, incompatível com este MSE.

**Cheque à mão.** Para $p=(0.8,0.2)$ e $Y=(1,0)$, $L=(0.04+0.04)/2=0.04$, $G=(-0.2,0.2)$ e a projeção vale $-0.16+0.04=-0.12$. O delta resulta $(0.8(-0.08),0.2(0.32))=(-0.064,0.064)$. Exemplo aritmético, sem uso de teste.

**3. Delta intermediário.** Como $Z_{o,ij}=\sum_r A_{h,ir}W_{o,rj}+b_{o,j}$, a derivada em relação a $A_{h,ir}$ é $W_{o,rj}$. Cada oculto influencia todas as saídas. Somamos esses caminhos e aplicamos a derivada local.


$$
\frac{\partial L}{\partial Z_{h,ir}}=\left(\sum_j\Delta_{o,ij}W_{o,rj}\right)f'_h(Z_{h,ir}),\quad \Delta_h=(\Delta_oW_o^\top)\odot f'_h(Z_h).
$$


[src/rna/backpropagation.py](../src/rna/backpropagation.py#L74-L74) · `hidden_deltas` · linhas 74–74

```python
    return (deltas @ weights.T) * DERIVATIVES[activation_name](potentials)
```

`deltas` $(B,m)$ @ `weights.T` $(m,h)$ dá $(B,h)$, multiplicado elemento a elemento pela derivada $(B,h)$. Em classificação inicial, $(B,2)@(2,10)$ devolve dez sensibilidades por linha. Os pesos ainda são os da ida. Atualizá-los antes mudaria a função que está sendo derivada.

**4. Gradientes das sinapses.** Para uma camada qualquer, chame a entrada de $U$ e o potencial de $Z$. Um peso $W_{rj}$ só contribui à coluna $j$ de $Z$, com derivada $U_{ir}$ em cada amostra. O mesmo peso participa de todas as linhas.


$$
\frac{\partial L}{\partial W_{rj}}=\sum_i\frac{\partial L}{\partial Z_{ij}}\frac{\partial Z_{ij}}{\partial W_{rj}}=\sum_i\Delta_{ij}U_{ir},\quad \nabla_{W_o}L=A_h^\top\Delta_o,\quad \nabla_{W_h}L=X^\top\Delta_h.
$$


[src/rna/backpropagation.py](../src/rna/backpropagation.py#L77-L80) · `weight_gradients` · linhas 77–80

```python
def weight_gradients(
    inputs: NDArray[np.float64], deltas: NDArray[np.float64]
) -> NDArray[np.float64]:
    return np.atleast_2d(inputs).T @ np.atleast_2d(deltas)
```

Para saída, $(h,B)@(B,m)=(h,m)$. Para oculta, $(n,B)@(B,h)=(n,h)$. Em SGD `atleast_2d` converte vetores em linhas antes de transpor. Assim $(n,1)@(1,h)$ é um produto externo, com uma derivada por sinapse. Dividir de novo pelo lote duplicaria a média.

**5. Gradientes dos vieses.** Cada viés é somado uma vez em cada linha. Logo $\partial Z_{ij}/\partial b_j=1$.


$$
\frac{\partial L}{\partial b_j}=\sum_i\Delta_{ij},\qquad \nabla_{b_o}L=\mathbf1_B^\top\Delta_o,\quad \nabla_{b_h}L=\mathbf1_B^\top\Delta_h.
$$


[src/rna/backpropagation.py](../src/rna/backpropagation.py#L83-L84) · `bias_gradients` · linhas 83–84

```python
def bias_gradients(deltas: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.atleast_2d(deltas).sum(axis=0)
```

A redução no eixo 0 equivale a $(B,)@(B,m)=(m,)$ ou $(B,)@(B,h)=(h,)$. A montagem efetiva associa cada delta à entrada de sua camada.

[src/rna/backpropagation.py](../src/rna/backpropagation.py#L98-L108) · `_backward` · linhas 98–108

```python
    delta_out = output_deltas(
        prediction_gradient, cache.output_potential,
        cache.output, network.output_activation,
    )
    delta_hidden = hidden_deltas(
        delta_out, network.output_weights, cache.hidden_potential, network.hidden_activation
    )
    return ParameterArrays(
        weight_gradients(cache.inputs, delta_hidden), bias_gradients(delta_hidden),
        weight_gradients(cache.hidden_activation, delta_out), bias_gradients(delta_out),
    )
```

`ParameterArrays` mantém a ordem pesos ocultos, bias oculto, pesos de saída e bias de saída. `compute_gradients` chama `forward` e `_backward` para o lote recebido, sem atualizar parâmetros. `train` usa a mesma volta para uma observação.

**6. Descida e momento.** A aproximação local $L(\theta+v)\approx L(\theta)+\nabla L^\top v$ explica o sinal. Se o passo é pequeno e $v=-\eta\nabla L$, a variação de primeira ordem é $-\eta\|\nabla L\|^2$. O momento soma uma fração do incremento anterior.


$$
v_t=-\eta\nabla_{\theta_t}L+\mu v_{t-1},\qquad\theta_{t+1}=\theta_t+v_t.
$$


[src/rna/training.py](../src/rna/training.py#L64-L65) · `momentum_update` · linhas 64–65

```python
    delta = -learning_rate * gradient + momentum * previous_delta
    return parameter + delta, delta
```

`parameter`, `gradient`, `previous_delta`, `delta` e o novo parâmetro têm a mesma forma, uma das quatro já derivadas. `learning_rate` é $\eta>0$ e `momentum` é $0\le\mu<1$. `delta` aqui é deslocamento de parâmetro. `delta_hidden` e `delta_out` são derivadas de potenciais. Confundir esses sinais inverte a atualização.

[src/rna/training.py](../src/rna/training.py#L73-L81) · `sgd_step` · linhas 73–81

```python
    current = parameters(network)
    if any(p.shape != g.shape or p.shape != d.shape for p, g, d in zip(current, gradients, deltas)):
        raise ValueError("Gradientes e incrementos devem ter as dimensões dos parâmetros")
    updated, increments = zip(*(
        momentum_update(p, g, d, learning_rate=learning_rate, momentum=momentum)
        for p, g, d in zip(current, gradients, deltas)
    ))
    network.set_parameters(*updated)
    return ParameterArrays(*increments)
```

Cada par é calculado antes de `set_parameters`. O próximo passo recebe os incrementos. Para gradientes persistentes, o momento acumula direção. Para sinais alternados pode reduzir oscilações, mas também pode ultrapassar um mínimo. Não há garantia de queda do erro global por amostra.

**7. Época zero, embaralhamento e parada.** A época zero avalia os parâmetros iniciais. Os incrementos começam nulos.

[src/rna/training.py](../src/rna/training.py#L108-L118) · `train` · linhas 108–118

```python
    x, y = _training_arrays(network, inputs, targets)
    val = _training_arrays(network, *validation) if validation is not None else None
    rng = np.random.default_rng(config.seed)
    deltas = ParameterArrays(*(np.zeros_like(value) for value in parameters(network)))
    train_error = mean_squared_error(network.predict(x), y)
    val_error = mean_squared_error(network.predict(val[0]), val[1]) if val is not None else None
    history = [EpochMetrics(0, train_error, val_error)]
    if on_epoch is not None:
        on_epoch(history[-1])
    if train_error <= config.tolerance:
        return TrainingHistory(tuple(history), 0 if val is not None else None, "tolerance")
```

[src/rna/training.py](../src/rna/training.py#L120-L143) · `train` · linhas 120–143

```python
    best_epoch = None
    best_error = val_error
    best_parameters = None
    if val is not None:
        best_epoch = 0
        best_parameters = ParameterArrays(*(value.copy() for value in parameters(network)))

    stop_reason = "max_epochs"
    for epoch in range(1, config.max_epochs + 1):
        for sample in rng.permutation(len(x)):
            cache = network._forward(x[sample])
            prediction_gradient = 2 * (cache.output - y[sample]) / network.output_size
            gradients = _backward(network, cache, prediction_gradient)
            deltas = sgd_step(
                network, gradients, deltas,
                learning_rate=config.learning_rate, momentum=config.momentum,
            )
        train_error = mean_squared_error(network.predict(x), y)
        if val is not None:
            val_error = mean_squared_error(network.predict(val[0]), val[1])
            if val_error < best_error:
                best_error = val_error
                best_epoch = epoch
                best_parameters = ParameterArrays(*(value.copy() for value in parameters(network)))
```

Uma época visita uma permutação das 700 linhas de treino, sem reposição, e executa 700 atualizações. A cada fim de época a rede fixa calcula MSE de treino e validação completos. A validação não gera passos. Uma melhora estrita substitui a cópia dos parâmetros. Com validação a época zero também pode vencer.


$$
t_\star=\arg\min_{0\le j\le t}L_{\rm val}(j),\qquad L_{\rm treino}\le\epsilon\quad\text{ou}\quad t-t_\star\ge P\quad\text{ou}\quad t=T_{\max}.
$$


[src/rna/training.py](../src/rna/training.py#L148-L157) · `train` · linhas 148–157

```python
        if train_error <= config.tolerance:
            stop_reason = "tolerance"
            break
        if best_epoch is not None and config.patience is not None and epoch - best_epoch >= config.patience:
            stop_reason = "early_stopping"
            break

    if best_parameters is not None:
        network.set_parameters(*best_parameters)
    return TrainingHistory(tuple(history), best_epoch, stop_reason)
```

O limite máximo vem do `range` anterior. A tolerância é erro absoluto de treino, não variação entre épocas. Sem validação não há restauração por validação. Com validação o estado restaurado pode ser bem anterior à última linha do histórico. Esse mecanismo reduz sobreajuste, sem provar convergência ao mínimo global.

**8. Divergência.** Valores não finitos invalidam o passo. A classe valida todas as formas e finitude antes da atribuição.

[src/rna/feedforward.py](../src/rna/feedforward.py#L81-L92) · `FeedforwardNetwork.set_parameters` · linhas 81–92

```python
        expected = (
            (self.input_size, self.hidden_size), (self.hidden_size,),
            (self.hidden_size, self.output_size), (self.output_size,),
        )
        parameters = tuple(np.array(value, dtype=float, copy=True) for value in (
            hidden_weights, hidden_bias, output_weights, output_bias
        ))
        if tuple(value.shape for value in parameters) != expected:
            raise ValueError(f"Dimensões esperadas para os parâmetros: {expected}")
        if not all(np.isfinite(value).all() for value in parameters):
            raise ValueError("Os parâmetros da rede devem ser finitos")
        self.hidden_weights, self.hidden_bias, self.output_weights, self.output_bias = parameters
```

A grade envolve o treino em `np.errstate` e registra falhas. Um erro alto finito, uma parada por paciência e um estouro numérico são diagnósticos diferentes.

### Exercício didático completo 2–2–1

Escolha manual de parâmetros permitida por `set_parameters`. A camada oculta é tanh, a saída linear e o lote tem uma linha. Use $x=(1,2)$, $Y=(0.75)$, $\eta=0.1$, $\mu=0.5$ e todos os incrementos anteriores zero. Para obter ativações simples tome $a=\ln(3)/2-0.5=0.0493061443$. O exercício foi conferido com `forward` e `compute_gradients`. Não representa treinamento experimental.

**1. Estado inicial.**


$$
W_h=\begin{bmatrix}0.25&-0.25\\0.125&-0.125\end{bmatrix},\quad b_h=(a,-a),\quad W_o=\begin{bmatrix}0.6\\-0.2\end{bmatrix},\quad b_o=(0.1).
$$


**2. Oculta.** $(1,2)@(2,2)$ em dimensões dá $(1,2)$. Numere as colunas.


$$
z_1=1(0.25)+2(0.125)+0.0493061443=0.5493061443,
$$


$$
z_2=1(-0.25)+2(-0.125)-0.0493061443=-0.5493061443.
$$


Como $\tanh z=(e^{2z}-1)/(e^{2z}+1)$, $h_1=(3-1)/(3+1)=0.5$ e $h_2=(1/3-1)/(1/3+1)=-0.5$.

**3. Saída e perda.** $(1,2)@(2,1)$ produz $(1,1)$.


$$
z_o=0.5(0.6)+(-0.5)(-0.2)+0.1=0.3+0.1+0.1=0.5,\quad \hat y=0.5.
$$


$$
E=0.5-0.75=-0.25,\quad L=(-0.25)^2/(1\cdot1)=0.0625.
$$


**4. Volta.** $G=2(-0.25)/1=-0.5$ e $\Delta_o=-0.5(1)=-0.5$. Ambas as derivadas ocultas valem $1-(\pm0.5)^2=0.75$.


$$
\Delta_{h1}=(-0.5)(0.6)(0.75)=-0.225,\qquad \Delta_{h2}=(-0.5)(-0.2)(0.75)=0.075.
$$


**5. Todos os nove gradientes.**


$$
\nabla W_o=\begin{bmatrix}0.5(-0.5)\\-0.5(-0.5)\end{bmatrix}=\begin{bmatrix}-0.25\\0.25\end{bmatrix},\quad\nabla b_o=(-0.5).
$$


$$
\nabla W_h=\begin{bmatrix}1(-0.225)&1(0.075)\\2(-0.225)&2(0.075)\end{bmatrix}=\begin{bmatrix}-0.225&0.075\\-0.45&0.15\end{bmatrix},\quad\nabla b_h=(-0.225,0.075).
$$


**6. Incrementos e novos valores.** A coluna do passo aplica $-0.1g+0.5(0)$ em cada linha.

|Parâmetro|Passo|Soma|
|---|---|---|
|$W_{h,11}$|$-0.1(-0.225)=0.0225$|$0.25+0.0225=0.2725$|
|$W_{h,12}$|$-0.1(0.075)=-0.0075$|$-0.25-0.0075=-0.2575$|
|$W_{h,21}$|$-0.1(-0.45)=0.045$|$0.125+0.045=0.17$|
|$W_{h,22}$|$-0.1(0.15)=-0.015$|$-0.125-0.015=-0.14$|
|$b_{h,1}$|$-0.1(-0.225)=0.0225$|$0.0493061443+0.0225=0.0718061443$|
|$b_{h,2}$|$-0.1(0.075)=-0.0075$|$-0.0493061443-0.0075=-0.0568061443$|
|$W_{o,11}$|$-0.1(-0.25)=0.025$|$0.6+0.025=0.625$|
|$W_{o,21}$|$-0.1(0.25)=-0.025$|$-0.2-0.025=-0.225$|
|$b_o$|$-0.1(-0.5)=0.05$|$0.1+0.05=0.15$|

**7. Nova ida sobre a mesma observação.**


$$
z'_1=1(0.2725)+2(0.17)+0.0718061443=0.6843061443,\qquad h'_1=\frac{e^{1.3686122886}-1}{e^{1.3686122886}+1}=0.59431171.
$$


$$
z'_2=1(-0.2575)+2(-0.14)-0.0568061443=-0.5943061443,\qquad h'_2=\frac{e^{-1.1886122886}-1}{e^{-1.1886122886}+1}=-0.53298556.
$$


$$
\hat y'=z'_o=0.59431171(0.625)+(-0.53298556)(-0.225)+0.15=0.37144482+0.11992175+0.15=0.64136657.
$$


$$
E'=0.64136657-0.75=-0.10863343,\quad L'=(-0.10863343)^2\approx0.01180122.
$$


A queda é $0.0625-0.01180122=0.05069878$. No passo seguinte o bias de saída carregaria $0.5(0.05)=0.025$ de momento antes da contribuição do novo gradiente. A queda numa linha não informa generalização.

## Exemplos

### `make supervised-1`

[Makefile](../Makefile#L60-L62) · `supervised-1` · linhas 60–62

```makefile
supervised-1 supervised-2:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.supervised_examples $@ --seed $(EXAMPLES_SEED)
```

O argumento `$@` seleciona `supervisionado_1.txt`. Aprendizado supervisionado usa pares $(x_i,d_i)$ para minimizar a perda. Aqui $X$ tem 18 × 4 e $Y$ tem 18 × 3 (`d1,d2,d3` one-hot). A meta é conferir classificação multiclasse. A configuração é compartilhada com o próximo alvo.

[scripts/supervised_examples.py](../scripts/supervised_examples.py#L31-L38) · `main` · linhas 31–38

```python
    inputs, targets = dataset.inputs.to_numpy(), dataset.targets.to_numpy()
    config = TrainingConfig(
        learning_rate=0.03, momentum=0.6, max_epochs=100, tolerance=0,
        patience=None, seed=args.seed,
    )
    hidden_size = 4
    predicted, folds = cross_validate(inputs, targets, classification=classification,
                                      config=config, hidden_size=hidden_size)
```

[src/evaluation/examples.py](../src/evaluation/examples.py#L29-L34) · `held_out_folds` · linhas 29–34

```python
    classes = targets.argmax(axis=1)
    by_class = [
        np.array_split(rng.permutation(indices[classes == label]), 3)
        for label in range(targets.shape[1])
    ]
    return [np.sort(np.concatenate(group)) for group in zip(*by_class)]
```

[src/evaluation/examples.py](../src/evaluation/examples.py#L42-L56) · `cross_validate` · linhas 42–56

```python
    predictions = np.empty_like(targets, dtype=float)
    folds = []
    for number, test_indices in enumerate(
        held_out_folds(targets, classification=classification, seed=config.seed), start=1
    ):
        train_indices = np.setdiff1d(np.arange(len(inputs)), test_indices)
        scaler = fit_scaling(inputs[train_indices], "zscore")
        model = FeedforwardNetwork(
            inputs.shape[1], hidden_size, targets.shape[1],
            output_activation="softmax" if classification else "linear",
            seed=config.seed + number,
        )
        history = train(model, scaler.transform(inputs[train_indices]), targets[train_indices], config=config)
        predictions[test_indices] = model.predict(scaler.transform(inputs[test_indices]))
        folds.append(FoldResult(train_indices, test_indices, history))
```

`held_out_folds` permuta os índices dentro de cada classe e reparte cada grupo em três. Os suportes 6, 5 e 7 produzem blocos retidos de 7, 6 e 5, com 11, 12 e 13 linhas complementares. `cross_validate` ajusta Z-score só no complemento, recria 4–4–3 tanh/softmax por dobra com sementes 43, 44 e 45 e preenche `predictions` nas posições originais. O embaralhamento usa 42. Até 100 épocas com $\eta=0.03$, $\mu=0.6$, tolerância zero, sem validação interna. Cada linha é avaliada uma vez fora do ajuste.

Em `results/examples/supervised-1/`, `predictions.csv` traz dobra, valores e classes, `history.csv` os MSEs de treino por época, `report.json` os índices e métricas e `confusion.csv/png` a matriz. Lendo por linha real,


$$
C=\begin{bmatrix}5&1&0\\0&4&1\\0&0&7\end{bmatrix},\qquad Acc=(5+4+7)/18=0.888889.
$$


MSE 0,0677701. O artigo cita 16/18 como verificação auxiliar.

![Erros d1 para d2 e d2 para d3](../results/examples/supervised-1/confusion.png)

**Por que não dividir tudo em três grupos de seis?** O código distribui cada classe separadamente. Os restos de divisão se acumulam nas primeiras dobras.

### `make supervised-2`

[Makefile](../Makefile#L60-L62) · `supervised-2` · linhas 60–62

```makefile
supervised-1 supervised-2:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.supervised_examples $@ --seed $(EXAMPLES_SEED)
```

`scripts/supervised_examples.py` escolhe `supervisionado_2.txt` (20 × 3, alvo escalar `d` de forma 20 × 1). O mesmo fluxo substitui estratificação por permutação global.

[src/evaluation/examples.py](../src/evaluation/examples.py#L24-L27) · `held_out_folds` · linhas 24–27

```python
    rng = np.random.default_rng(seed)
    indices = np.arange(len(targets))
    if not classification:
        return list(np.array_split(rng.permutation(indices), 5))
```

[scripts/supervised_examples.py](../scripts/supervised_examples.py#L65-L70) · `main` · linhas 65–70

```python
    else:
        metrics = regression_metrics(targets, predicted)
        plot_regression(targets[:, 0], predicted[:, 0], pd.DataFrame(history), output)

    rows.to_csv(output / "predictions.csv", index=False)
    pd.DataFrame(history)[["fold", "epoch", "train_mse"]].to_csv(output / "history.csv", index=False)
```

Cada uma das cinco redes 3–4–1 tanh/linear aprende com 16 × 3 e 16 × 1 e prevê 4 × 1, sementes 43 a 47. Combinam-se 20 previsões fora da amostra para calcular as métricas, sem tirar média de cinco correlações. Em `results/examples/supervised-2/` os mesmos três arquivos comuns acompanham `training-error.png` e `desired-vs-predicted.png`. MSE 0,00119722, RMSE 0,034601, MAE 0,024698, $R=0.972769$ e $R^2=0.944528$.

![Valores desejados e previstos no exemplo auxiliar](../results/examples/supervised-2/desired-vs-predicted.png)

**Esse R valida os ganhos PID?** O artigo cita o valor como exercício de regressão. Os atributos fornecidos não estão identificados como ganhos. A tarefa e a escala são diferentes.

### `make unsupervised`

[Makefile](../Makefile#L64-L66) · `unsupervised` · linhas 64–66

```makefile
unsupervised:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.unsupervised_example
```

`scripts/unsupervised_example.py` lê `nao_supervisionado.txt`, 15 × 4 sem target. Em aprendizagem sem supervisão procura-se estrutura em $X$ sem saídas desejadas. Este comando fica na exploração descritiva. Calcula Pearson 4 × 4, estatísticas, duplicatas (10,14) e distribuições. Usa os 15 registros em ambas as escalas porque não há avaliação preditiva.

[scripts/unsupervised_example.py](../scripts/unsupervised_example.py#L31-L37) · `main` · linhas 31–37

```python
    plot_distributions(inputs, output / "distributions.png")
    values = inputs.to_numpy()
    for method in ("minmax", "zscore"):
        scaled = pd.DataFrame(fit_scaling(values, method).transform(values), columns=inputs.columns)
        scaled.index = scaled.index + 1
        scaled.to_csv(output / f"{method}.csv", index_label="sample")
        plot_distributions(scaled, output / f"{method}-distributions.png")
```

Em `results/examples/unsupervised/` há `statistics.csv`, `correlation.csv/png`, `duplicates.csv`, `distributions.png`, `minmax.csv`, `zscore.csv` e os dois `*-distributions.png`. Cada matriz transformada mantém 15 × 4 além do índice exportado. A normalização altera unidade e dispersão, mantendo a duplicata. Não há acurácia ou resultado de agrupamento no artigo.

**O comando executa K-means?** Não. A menção opcional em documentos não corresponde a uma chamada nessa receita.

### `make examples`

[Makefile](../Makefile#L68-L68) · `examples` · linhas 68–68

```makefile
examples: neuron supervised-1 supervised-2 unsupervised
```

Atalho para os quatro alvos anteriores. Em execução serial passa pelo neurônio, as duas validações cruzadas e a análise sem alvo. Os quatro TXT bastam. Herda dimensões, equações e arquivos de cada ramo. Não cria uma rede conjunta. Os dois experimentos supervisionados fornecem os números auxiliares da seção de resultados.

**É preciso rodar o agregado após as partes?** Não. Uma nova invocação apenas refaz esses trabalhos.

## Treinos

### `make train-regression`

[Makefile](../Makefile#L72-L77) · `train-regression` · linhas 72–77

```makefile
train-regression train-classification:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.train_models \
		$(patsubst train-%,%,$@) --network-seed $(TRAIN_NETWORK_SEED) \
		--shuffle-seed $(TRAIN_SHUFFLE_SEED) --max-epochs $(TRAIN_MAX_EPOCHS) \
		--patience $(TRAIN_PATIENCE) --data-mode $(TRAIN_DATA_MODE)
```

`patsubst` retira `train-` do nome. `scripts/train_models.py` recebe `regression`, lê o pré-processamento oficial por padrão e configura o SGD já estudado. A classe genérica `TrainingConfig` tem outros padrões, substituídos pelo script.

[scripts/train_models.py](../scripts/train_models.py#L44-L54) · `main` · linhas 44–54

```python
    config = TrainingConfig(
        learning_rate=0.01, momentum=0.5, tolerance=1e-6,
        max_epochs=args.max_epochs, patience=args.patience, seed=args.shuffle_seed,
    )
    for task in TARGETS if args.task == "all" else (args.task,):
        data = load_training_data(processed, task, data_mode=args.data_mode)
        print(f"Treinando {task}...", flush=True)
        model, history, seconds = train_pid_model(data, task, config=config, network_seed=args.network_seed)
        output = root / "results" / ("pid-training-quick" if args.data_mode == "quick" else "pid-training") / task
        output.mkdir(parents=True, exist_ok=True)
        best = history.epochs[history.best_epoch]
```

[src/rna/pid_training.py](../src/rna/pid_training.py#L68-L81) · `load_training_data` · linhas 68–81

```python
    columns = [f"{name}_zscore" for name in feature_names]
    table_path = directory / "pid_supervised.csv"
    table = pd.read_csv(table_path, usecols=["sample_id", "split", *columns, *target_names])
    arrays = []
    counts = {}
    for split in ("train", "validation"):
        expected = manifest.loc[manifest["split"].eq(split) & manifest["usable"], "sample_id"]
        subset = table.loc[table["split"].eq(split)].set_index("sample_id")
        if subset.index.has_duplicates or subset.empty or set(subset.index) != set(expected):
            raise ValueError(f"IDs da partição {split} divergem do manifesto")
        subset = subset.loc[expected]
        x = subset[columns].to_numpy(dtype=float)
        y = subset[list(target_names)].to_numpy(dtype=float)
        if not np.isfinite(x).all() or not np.isfinite(y).all():
```

`load_training_data` confere SHA-256 do CSV original, modo, semente única, contagens e ordem das colunas. Embora leia a tabela, extrai apenas IDs aptos de treino e validação na ordem do manifesto. Atributos são `kp_zscore`, `ki_zscore`, `kd_zscore`. O alvo é `quality_score`. As formas são $(700,3)\to(700,1)$ e $(150,3)\to(150,1)$.

[src/rna/pid_training.py](../src/rna/pid_training.py#L105-L120) · `train_pid_model` · linhas 105–120

```python
def train_pid_model(
    data: PIDTrainingData, task: Task, *,
    config: TrainingConfig, network_seed: int = 42,
    hidden_size: int = 10, hidden_activation: str = "sigmoid",
) -> tuple[FeedforwardNetwork, TrainingHistory, float]:
    """Treine uma das tarefas e devolva a rede restaurada e seu histórico."""
    model = FeedforwardNetwork(
        3, hidden_size, len(TARGETS[task]), hidden_activation=hidden_activation,
        output_activation=OUTPUT_ACTIVATION[task], seed=network_seed,
    )
    start = perf_counter()
    history = train(
        model, data.inputs, data.targets, config=config,
        validation=(data.validation_inputs, data.validation_targets),
    )
    return model, history, perf_counter() - start
```

A referência 3–10–1 sigmoide/linear recebe sementes de inicialização e embaralhamento 42, taxa 0,01, momento 0,5, limite 1.000 e paciência 40. No artigo, época 18 restaurada ao parar em 58. MSE treino 0,003912 e validação 0,003451. Validação ligeiramente menor pode ocorrer pela composição da amostra.

![Treino inicial de regressão](../results/pid-training/regression/convergence.png)

**Qual modelo alimenta a sintonia?** O restaurado aqui, salvo em `results/pid-training/regression/model.npz` junto a `metadata.json`, `history.csv` e `convergence.png`. A seleção do benchmark é independente.

### `make train-classification`

[Makefile](../Makefile#L72-L77) · `train-classification` · linhas 72–77

```makefile
train-regression train-classification:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.train_models \
		$(patsubst train-%,%,$@) --network-seed $(TRAIN_NETWORK_SEED) \
		--shuffle-seed $(TRAIN_SHUFFLE_SEED) --max-epochs $(TRAIN_MAX_EPOCHS) \
		--patience $(TRAIN_PATIENCE) --data-mode $(TRAIN_DATA_MODE)
```

O argumento é `classification`. O mesmo carregador verifica a ordem e a exclusividade dos alvos. Agora $(700,3)\to(700,2)$ e $(150,3)\to(150,2)$.

[src/rna/pid_training.py](../src/rna/pid_training.py#L19-L23) · `módulo` · linhas 19–23

```python
TARGETS = {
    "regression": ("quality_score",),
    "classification": ("class_adequado", "class_inadequado"),
}
OUTPUT_ACTIVATION = {"regression": "linear", "classification": "softmax"}
```

[src/rna/pid_training.py](../src/rna/pid_training.py#L83-L88) · `load_training_data` · linhas 83–88

```python
        if task == "classification" and (
            not np.isin(y, [0, 1]).all() or not np.all(y.sum(axis=1) == 1)
        ):
            raise ValueError(f"Alvos one-hot inválidos na partição {split}")
        arrays.extend((x, y))
        counts[split] = len(subset)
```

O SGD é o mesmo, com $L=\sum_{ij}(\hat Y_{ij}-Y_{ij})^2/(2B)$ e jacobiano softmax. As colunas representam as classes mutuamente exclusivas, e a decisão usa `argmax`. Referência 3–10–2, época 464 restaurada ao parar em 504. MSE treino 0,012977 e validação 0,023410. Os quatro arquivos estão sob `results/pid-training/classification/`.

![Treino inicial de classificação](../results/pid-training/classification/convergence.png)

Leia as duas curvas pela evolução e pela linha vertical do melhor estado. Se o treino continuar caindo enquanto a validação piora sistematicamente, há sinal de sobreajuste (overfitting). Erros persistentemente altos em ambos sugerem subajuste (underfitting), que também pode vir de orçamento curto ou otimização ruim. Uma única diferença entre dois valores não fecha o diagnóstico.

**Por que o MSE não é a taxa de erro?** A decisão usa apenas a maior saída. O MSE mede também o afastamento de cada componente do vetor desejado.

### `make train`

[Makefile](../Makefile#L70-L70) · `train` · linhas 70–70

```makefile
train: train-regression train-classification
```

Atalho para os dois scripts de treino por tarefa acima, cada um com seus próprios pesos. Os arquivos iniciais alimentam `initial-training.tex` e, via `compare`, as convergências do artigo. Para integrar com a base de 20, a auditoria usou `make train TRAIN_DATA_MODE=quick TRAIN_MAX_EPOCHS=20`, com 14/3 para ajuste/validação e saídas `pid-training-quick/`. Mudar só o banco não muda automaticamente o teto de épocas do treino inicial.

[scripts/train_models.py](../scripts/train_models.py#L75-L86) · `main` · linhas 75–86

```python
        with TemporaryDirectory(dir=output) as temporary:
            stage = Path(temporary)
            model.save(stage / "model.npz")
            pd.DataFrame([asdict(epoch) for epoch in history.epochs]).to_csv(
                stage / "history.csv", index=False
            )
            plot_convergence(history, stage / "convergence.png")
            (stage / "metadata.json").write_text(
                json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )
            for name in ("model.npz", "history.csv", "convergence.png", "metadata.json"):
                (stage / name).replace(output / name)
```

[src/rna/feedforward.py](../src/rna/feedforward.py#L121-L133) · `FeedforwardNetwork.save` · linhas 121–133

```python
            np.savez_compressed(
                staged,
                format_version=FORMAT_VERSION,
                sizes=(self.input_size, self.hidden_size, self.output_size),
                hidden_activation=self.hidden_activation,
                output_activation=self.output_activation,
                seed=str(self.seed),
                hidden_weights=self.hidden_weights,
                hidden_bias=self.hidden_bias,
                output_weights=self.output_weights,
                output_bias=self.output_bias,
            )
            staged.replace(destination)
```

[src/rna/feedforward.py](../src/rna/feedforward.py#L138-L151) · `FeedforwardNetwork.load` · linhas 138–151

```python
        with np.load(path, allow_pickle=False) as archive:
            if archive["format_version"].item() != FORMAT_VERSION:
                raise ValueError("Versão do arquivo de parâmetros não suportada")
            network = cls(
                *archive["sizes"].tolist(),
                hidden_activation=archive["hidden_activation"].item(),
                output_activation=archive["output_activation"].item(),
                seed=int(archive["seed"].item()),
            )
            network.set_parameters(
                archive["hidden_weights"], archive["hidden_bias"],
                archive["output_weights"], archive["output_bias"],
            )
        return network
```

O histórico inclui época zero, então os treinos oficiais geraram 59 e 505 registros. Os metadados guardam configuração, erros, versões e proveniência. O NPZ contém arquitetura, ativações, semente e os quatro parâmetros. `load` desativa pickle, verifica versão, reconstrói a arquitetura e substitui as matrizes sorteadas. O JSON acompanha a escala necessária à inferência.

**É possível continuar exatamente o SGD do NPZ?** Ele permite inferência. Não conserva momento, posição na permutação nem estado completo do gerador.

### Protocolos que não devem ser confundidos

|Caminho|Banco e divisão|Teto e paciência|Evidência|
|---|---|---|---|
|Inicial oficial|1.000, 700/150/150|1.000 e 40|uma referência por tarefa|
|Grade Quick oficial|1.000, 700/150/150|20 e 10|21 sucessos, 3 divergências|
|Grade Quick de integração|20, 14/3/3|20 e 10|24 sucessos, teste de 3|
|Grade Full|1.000, 700/150/150|1.000 e 40|incompleta|

O nome do alvo escolhe a grade. `BENCHMARK_DATA_MODE` escolhe o banco. `BENCHMARK_MODE` controla a leitura de `compare`. `EVALUATE_DATA_MODE` escolhe o caminho de avaliação. As variáveis não se propagam entre invocações independentes.

### `make benchmark-quick`

[Makefile](../Makefile#L79-L82) · `benchmark-quick` · linhas 79–82

```makefile
benchmark-quick benchmark:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.benchmark \
		--mode $(if $(filter benchmark-quick,$@),quick,full) --data-mode $(BENCHMARK_DATA_MODE)
```

`scripts/benchmark.py` → `benchmark_task` → `load_training_data` → `run_specs` → `run_one` → `train_pid_model` → `summarize`. Pré-requisito é o pré-processamento correspondente. A grade inicializa novas redes para as tentativas sem checkpoint reutilizável. No banco oficial os lotes de avaliação são de 150 linhas. Na integração são três. As formas de pesos variam com $h$ e a tarefa.

[src/evaluation/benchmark.py](../src/evaluation/benchmark.py#L19-L21) · `módulo` · linhas 19–21

```python
SEEDS = (42, 73, 101)
BUDGETS = {"quick": (20, 10), "full": (1000, 40)}
PROTOCOL_VERSION = 1
```

[src/evaluation/benchmark.py](../src/evaluation/benchmark.py#L32-L42) · `configurations` · linhas 32–42

```python
def configurations(mode: str) -> list[Hyperparameters]:
    if mode == "quick":
        return [
            Hyperparameters(3, 0.001, 0.0, "sigmoid"),
            Hyperparameters(10, 0.01, 0.5, "sigmoid"),
            Hyperparameters(10, 0.01, 0.5, "tanh"),
            Hyperparameters(20, 0.05, 0.9, "tanh"),
        ]
    return [Hyperparameters(*values) for values in product(
        (3, 5, 10, 15, 20), (0.001, 0.01, 0.05), (0.0, 0.5, 0.9), ("sigmoid", "tanh")
    )]
```

[scripts/benchmark.py](../scripts/benchmark.py#L94-L100) · `main` · linhas 94–100

```python
    if args.data_mode == "quick" and (args.mode != "quick" or args.filters is not None):
        parser.error("A base Quick está disponível para a grade Quick de integração.")
    root = Path(__file__).resolve().parents[1]
    tasks = TARGETS if args.task == "all" else (args.task,)
    failures = sum(benchmark_task(root, args.mode, task, retry_failed=args.retry_failed,
                                  filters=args.filters, data_mode=args.data_mode)
                   for task in tasks)
```

[src/evaluation/benchmark.py](../src/evaluation/benchmark.py#L46-L60) · `run_specs` · linhas 46–60

```python
    max_epochs, patience = BUDGETS[mode]
    specs = []
    for hyper, seed in product(configurations(mode), SEEDS):
        spec = {
            **asdict(hyper),
            "task": task, "mode": mode, "seed": seed,
            "shuffle_seed": seed, "max_epochs": max_epochs,
            "patience": patience, "tolerance": 1e-6, "protocol_version": PROTOCOL_VERSION,
            "input_size": 3, "output_size": len(TARGETS[task]),
            "output_activation": OUTPUT_ACTIVATION[task],
            "data": data.provenance,
        }
        identity = json.dumps(spec, sort_keys=True).encode()
        specs.append({"id": sha256(identity).hexdigest()[:24], **spec})
    return specs
```

O laço externo percorre duas tarefas. O produto cartesiano interno combina quatro tuplas previamente definidas com três sementes. São $2\cdot4\cdot3=24$ tentativas em cada execução de grade Quick. Em cada repetição a mesma semente numérica inicializa rede e embaralhamento em geradores próprios. A partição permanece fixa. Os desvios entre sementes medem variabilidade de treinamento nessa divisão.

[scripts/benchmark.py](../scripts/benchmark.py#L58-L68) · `benchmark_task` · linhas 58–68

```python
        records = []
        completed = failures = 0
        seconds = 0.0
        for index, spec in enumerate(specs, start=1):
            record = run_one(spec, data, checkpoints, retry_failed=retry_failed)
            records.append(record)
            if record["status"] == "completed":
                completed += 1
                seconds += record["training_seconds"]
            else:
                failures += 1
```

[src/evaluation/benchmark.py](../src/evaluation/benchmark.py#L139-L154) · `summarize` · linhas 139–154

```python
    completed = table.loc[table["status"].eq("completed")]
    if completed.empty:
        return table, pd.DataFrame()
    metrics = ["train_mse", "validation_mse", "best_epoch", "epochs", "training_seconds",
               *(name for name in completed if name in (
                   "validation_accuracy", "validation_rmse", "validation_mae", "validation_r", "validation_r2"
               ))]
    keys = list(Hyperparameters.__dataclass_fields__)
    grouped = completed.groupby(keys, as_index=False)
    summary = grouped[metrics].agg(["mean", "std"])
    summary.columns = ["_".join(filter(None, names)) for names in summary.columns]
    summary["repetitions"] = grouped.size()["size"].to_numpy()
    summary = summary.loc[summary["repetitions"].eq(len(SEEDS))]
    summary = summary.sort_values(["validation_mse_mean", *keys], ignore_index=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    return table, summary
```

Para uma configuração com três sucessos, $\bar L=(L_{42}+L_{73}+L_{101})/3$ e $s=\sqrt{\sum_k(L_k-\bar L)^2/2}$. Cada $L_k$ vem da época restaurada. Ordena-se pela média crescente, com os fatores como desempate. A tabela de `results/pid-benchmark/quick/<tarefa>/` inclui `runs.csv` (12 linhas), `ranking.csv` (3 ou 4 configurações elegíveis), `comparison.png` e `checkpoints/`.

|ID do artigo|$(h,\eta,\mu,f)$|Validação regressão|Validação classificação|
|---|---|---|---|
|1|3, 0.001, 0, sigmoide|0,005096 ± 0,001312|0,212824 ± 0,073077|
|2|10, 0.01, 0.5, sigmoide|0,003367 ± 0,000093|0,066120 ± 0,000899|
|3|10, 0.01, 0.5, tanh|**0,001859 ± 0,000223**|0,055443 ± 0,000922|
|4|20, 0.05, 0.9, tanh|três falhas|**0,045779 ± 0,022660**|

![Classificação no Quick oficial, barras de dispersão entre sementes](../results/pid-benchmark/quick/classification/comparison.png)

O contraste 2–3 fixa largura, taxa, momento, sementes e orçamento. A tanh obteve menor média nas duas tarefas nesse cenário. Já a ID 4 muda vários fatores e tem dispersão alta na classificação. A saída linear não limita as previsões em regressão e atualizações grandes podem amplificar sucessivamente o erro. Os registros demonstram estouro, sem identificar uma causa isolada. A melhor época média próxima de 20 na ID 1 sugere que o orçamento pode restringir configurações lentas.

**Por que a classificação inicial teve menor MSE que a melhor Quick?** Chegou à época 464. O Quick permite no máximo 20. São orçamentos e agregações diferentes.

### `make benchmark`

[Makefile](../Makefile#L79-L82) · `benchmark` · linhas 79–82

```makefile
benchmark-quick benchmark:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.benchmark \
		--mode $(if $(filter benchmark-quick,$@),quick,full) --data-mode $(BENCHMARK_DATA_MODE)
```

A receita compartilhada seleciona `full`. A função `configurations` acima usa `product` de cinco larguras, três taxas, três momentos e duas funções. São $5\cdot3\cdot3\cdot2=90$ configurações por tarefa, $90\cdot3=270$ tentativas por tarefa e $270\cdot2=540$ totais. No teto seriam $540\cdot1000\cdot700=378000000$ passos. A projeção histórica de 10,1 horas é estimativa. O script rejeita grade Full com banco Quick.

[scripts/benchmark.py](../scripts/benchmark.py#L50-L57) · `benchmark_task` · linhas 50–57

```python
    checkpoints = output / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)

    with (output / ".lock").open("a") as lock:
        try:
            flock(lock, LOCK_EX | LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Benchmark já em execução para {mode}/{task}") from None
```

[src/evaluation/benchmark.py](../src/evaluation/benchmark.py#L75-L87) · `run_one` · linhas 75–87

```python
    identifier = spec["id"]
    checkpoint = directory / f"{identifier}.json"
    archive = directory / f"{identifier}.npz"
    if checkpoint.is_file():
        previous = json.loads(checkpoint.read_text())
        if previous["status"] == "completed" and archive.is_file():
            return previous
        if previous["status"] == "failed" and "training_seconds" in previous and not retry_failed:
            return previous

    record = {**spec, "status": "running"}
    save_checkpoint(checkpoint, record)
    start = perf_counter()
```

[src/evaluation/benchmark.py](../src/evaluation/benchmark.py#L94-L123) · `run_one` · linhas 94–123

```python
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            model, history, seconds = train_pid_model(
                data, spec["task"], config=config, network_seed=spec["seed"],
                hidden_size=spec["hidden_size"], hidden_activation=spec["hidden_activation"],
            )
        predictions = model.predict(data.validation_inputs)
        best = history.epochs[history.best_epoch]
        if spec["task"] == "regression":
            metrics = regression_metrics(data.validation_targets, predictions)
        else:
            metrics, confusion = classification_metrics(data.validation_targets, predictions)
            metrics["confusion"] = confusion.tolist()
        model.save(archive)
        pd.DataFrame([asdict(epoch) for epoch in history.epochs]).to_csv(
            directory / f"{identifier}.history.csv", index=False
        )
        record.update(
            status="completed", train_mse=best.train_mse, validation_mse=best.validation_mse,
            best_epoch=best.epoch, epochs=history.epochs[-1].epoch,
            training_seconds=seconds, stop_reason=history.stop_reason, metrics=metrics,
        )
    except KeyboardInterrupt:
        save_checkpoint(checkpoint, {**record, "status": "interrupted"})
        raise
    except (FloatingPointError, ValueError) as error:
        record.update(
            status="failed", error=f"{type(error).__name__}: {error}",
            training_seconds=perf_counter() - start,
        )
    save_checkpoint(checkpoint, record)
```

`flock` protege a pasta. A chave de 24 caracteres hexadecimais deriva do SHA-256 da especificação serializada, inclusive proveniência. JSON é publicado por substituição em `save_checkpoint`. Um `completed` com NPZ é reutilizado. Falha cronometrada permanece registrada salvo `--retry-failed` do script. Interrupção ou estado em andamento sem conclusão leva a novo treino daquela repetição a partir da semente. O código atual também escreve `.history.csv` em sucesso. Checkpoints antigos reutilizados podem não ter histórico. Não há retomada intraépoca.

**Estado local observado.** Em `results/pid-benchmark/full/regression/checkpoints/` contei 171 JSONs, sendo 165 `completed`, 5 `failed` e 1 `interrupted`. Faltam 99 especificações de regressão sem registro e as 270 de classificação. Não há `runs.csv` Full consolidado nem avaliação oficial. O texto da metodologia chama a execução de pendente. Aqui a formulação precisa é **iniciada, interrompida e sem conclusão**. Não use o subconjunto parcial para anunciar um vencedor. Ao terminar uma tarefa a receita escreveria `runs.csv`, `ranking.csv` e `comparison.png` no ramo Full.

**A média de dois sucessos basta?** Não. `summarize` exige três, evitando promover uma configuração com base apenas nas sementes favoráveis.

## Avaliação

### `make evaluate`

[Makefile](../Makefile#L84-L86) · `evaluate` · linhas 84–86

```makefile
evaluate:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.evaluate_models --data-mode $(EVALUATE_DATA_MODE)
```

`scripts/evaluate_models.py` congela a escolha das duas tarefas antes de inferir. Oficialmente requer grade Full consolidada. A integração usa `make benchmark-quick BENCHMARK_DATA_MODE=quick` depois do pré-processamento Quick e `make evaluate EVALUATE_DATA_MODE=quick`. Essa variante lê `pid-benchmark-smoke/quick/`. Não existe caminho nesta receita que avalie a grade Quick oficial nos 150 reservados.

[scripts/evaluate_models.py](../scripts/evaluate_models.py#L129-L136) · `main` · linhas 129–136

```python
    try:
        benchmark = root / "results" / ("pid-benchmark-smoke" if smoke else "pid-benchmark") / args.data_mode
        selected = {task: (select_models(benchmark / task, task, mode="quick") if smoke
                           else select_full_models(benchmark / task, task)) for task in TARGETS}
        for task, selection in selected.items():
            evaluate_task(root, task, selection, data_mode=args.data_mode)
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2, f"{error}\n")
```

[src/evaluation/final.py](../src/evaluation/final.py#L30-L35) · `select_models` · linhas 30–35

```python
    runs = pd.read_csv(path, dtype={"id": str})
    expected = {(*vars(config).values(), seed) for config, seed in product(configurations(mode), SEEDS)}
    actual = set(runs[[*HYPERPARAMETERS, "seed"]].itertuples(index=False, name=None))
    if (len(runs) != len(expected) or actual != expected or runs["id"].duplicated().any()
            or not runs["mode"].eq(mode).all() or not runs["task"].eq(task).all()):
        raise ValueError(f"A grade {label} de {task} está incompleta ou incompatível")
```

[src/evaluation/final.py](../src/evaluation/final.py#L46-L54) · `select_models` · linhas 46–54

```python
    if any(record["status"] not in {"completed", "failed"} for record in records):
        raise ValueError(f"A grade {label} de {task} contém execuções em aberto")
    _, ranking = summarize(records)
    if ranking.empty:
        raise ValueError(f"Nenhuma configuração de {task} tem as três repetições concluídas")
    winner = ranking.iloc[0]
    selected = [row for row in records if row["status"] == "completed"
                and all(row[key] == winner[key] for key in HYPERPARAMETERS)]
    return sorted(selected, key=lambda row: row["seed"])
```

São conferidos o conjunto de combinações com semente, os IDs e a concordância entre linhas e JSONs. Falhas encerradas podem existir. Execuções abertas impedem avaliação. Recalcula-se o ranking, conservando as três sementes vencedoras separadas. `evaluate_task` valida arquitetura, ativações e semente do NPZ. `test_partition` compara hashes e pré-processamento com os checkpoints, alinha IDs e calcula referências só com treino.

[src/evaluation/final.py](../src/evaluation/final.py#L87-L98) · `test_partition` · linhas 87–98

```python
    evaluation = partitions["test"]
    training_targets = partitions["train"].loc[:, list(names)].to_numpy(dtype=float)
    if task == "regression":
        baseline = np.full((len(evaluation), 1), training_targets.mean())
    else:
        majority = training_targets.sum(axis=0).argmax()
        baseline = np.zeros((len(evaluation), len(names)))
        baseline[:, majority] = 1.0

    columns = [f"{name}_zscore" for name in selection[0]["data"]["input_columns"]]
    return (evaluation.index.to_numpy(), evaluation[columns].to_numpy(dtype=float),
            evaluation.loc[:, list(names)].to_numpy(dtype=float), baseline)
```

[scripts/evaluate_models.py](../scripts/evaluate_models.py#L48-L51) · `evaluate_task` · linhas 48–51

```python
    ids, inputs, actual, baseline = test_partition(processed, task, selection)
    outputs = {f"seed-{run['seed']}": model.predict(inputs) for run, model in zip(selection, models)}
    outputs["baseline"] = baseline
    output = root / "results" / ("pid-evaluation-smoke" if smoke else "pid-evaluation") / task
```

Para $N=3$ na integração ou 150 no desenho oficial, `inputs` é $(N,3)$, `actual` e cada previsão têm $(N,m)$. A regressão constante usa $\bar y_{\rm treino}$. A classificação escolhe $\arg\max_j\sum_iY_{ij}^{\rm treino}$ e devolve o vetor unitário correspondente. O baseline mede o que seria obtido ignorando os atributos.

### Regressão e interpretação dos gráficos

Na avaliação $e_i=y_i-\hat y_i$ tem sinal oposto ao resíduo usado para derivar a perda. Erro positivo aqui significa subestimação.


$$
MSE=\frac{\sum e_i^2}{N},\quad RMSE=\sqrt{MSE},\quad MAE=\frac{\sum |e_i|}{N}.
$$


$$
R=\frac{\sum(y_i-\bar y)(\hat y_i-\overline{\hat y})}{\sqrt{\sum(y_i-\bar y)^2\sum(\hat y_i-\overline{\hat y})^2}},\qquad R^2_{\rm det}=1-\frac{\sum e_i^2}{\sum(y_i-\bar y)^2}.
$$


[src/evaluation/metrics.py](../src/evaluation/metrics.py#L25-L35) · `regression_metrics` · linhas 25–35

```python
    desired, predicted = targets.ravel(), predictions.ravel()
    mse = mean_squared_error(predicted, desired)
    correlation = None
    if np.ptp(desired) > 0 and np.ptp(predicted) > 0:
        correlation = float(np.corrcoef(desired, predicted)[0, 1])
    total = float(np.sum((desired - desired.mean()) ** 2))
    determination = 1 - float(np.sum((desired - predicted) ** 2)) / total if total > 0 else None
    return {
        "mse": mse, "rmse": float(np.sqrt(mse)),
        "mae": float(np.mean(np.abs(predicted - desired))), "r": correlation, "r2": determination,
    }
```

`ravel` achata os dois vetores de uma coluna. MSE dá peso quadrático a desvios grandes, RMSE volta à unidade do escore e MAE usa distâncias absolutas. `ptp` verifica variação antes de Pearson. Uma série constante deixa $R$ indefinido. Alvo constante impede $R^2_{\rm det}$. Este último compara com a média da própria amostra avaliada. Difere do quadrado da correlação. Uma previsão deslocada por constante pode preservar a ordenação e a correlação, mas perder em erro.

|Integração, três IDs|MSE|RMSE|MAE|R|Determinação|
|---|---|---|---|---|---|
|42|0,0137|0,1172|0,1106|0,8864|−16,8331|
|73|0,0032|0,0567|0,0481|0,8429|−3,1728|
|101|0,0069|0,0828|0,0609|−0,9687|−7,8970|
|Média do treino|0,0013|0,0361|0,0231|indefinido|−0,6943|

Para `quick-0002`, semente 42, $0.72638344-0.59495058=0.13143286$. Os outros resíduos são 0,14416944 e 0,05612919. Assim $MAE=(0.131433+0.144169+0.056129)/3\approx0.110577$. Todos ficam abaixo da diagonal de previsão perfeita. A média do treino venceu as redes em MSE mesmo com determinação negativa, pois a média do teste difere.

![Diagonal ideal e predições de integração](../results/pid-evaluation-smoke/regression/actual-vs-predicted.png)

![Distribuição dos resíduos por modelo na integração](../results/pid-evaluation-smoke/regression/residuals.png)

### Classificação


$$
C_{ab}=\sum_i\mathbf1[\arg\max Y_i=a,\arg\max\hat Y_i=b],\qquad Acc=\operatorname{tr}(C)/N.
$$


[src/evaluation/metrics.py](../src/evaluation/metrics.py#L12-L19) · `classification_metrics` · linhas 12–19

```python
    true_class = targets.argmax(axis=1)
    predicted_class = predictions.argmax(axis=1)
    confusion = np.zeros((targets.shape[1], targets.shape[1]), dtype=np.int64)
    np.add.at(confusion, (true_class, predicted_class), 1)
    return {
        "mse": mean_squared_error(predictions, targets),
        "accuracy": float(np.mean(true_class == predicted_class)),
    }, confusion
```

`np.add.at` incrementa as células mesmo com índices repetidos. Linhas são reais e colunas previstas. Para classe $k$, $T_k=C_{kk}$, $S_k=\sum_jC_{kj}$ é o suporte e $P_k=\sum_iC_{ik}$ conta as previsões.


$$
\mathrm{Precisão}_k=T_k/P_k,\quad \mathrm{Recall}_k=T_k/S_k,\quad F1_k=2T_k/(P_k+S_k).
$$


[src/evaluation/metrics.py](../src/evaluation/metrics.py#L40-L56) · `per_class_metrics` · linhas 40–56

```python
    true_positive = np.diag(confusion)
    support = confusion.sum(axis=1)
    predicted = confusion.sum(axis=0)

    def ratio(numerator, denominator):
        return np.divide(
            numerator, denominator, out=np.full(support.shape, np.nan),
            where=denominator != 0,
        )

    return {
        "support": support,
        "predicted_count": predicted,
        "precision": ratio(true_positive, predicted),
        "recall": ratio(true_positive, support),
        "f1": ratio(2 * true_positive, predicted + support),
    }
```

Precisão pergunta quantos dos anunciados eram reais. Recall pergunta quantos dos reais foram encontrados. F1 é a média harmônica quando definida pelas duas razões positivas. A fórmula por contagens também dá zero se não há acertos mas existe suporte ou previsão. Denominador zero gera NaN. O Pandas calcula a média macro com os valores definidos.

[scripts/evaluate_models.py](../scripts/evaluate_models.py#L65-L79) · `evaluate_task` · linhas 65–79

```python
        if task == "regression":
            metrics = regression_metrics(actual, prediction)
            rows["actual"], rows["predicted"] = actual[:, 0], prediction[:, 0]
            rows["residual"] = rows["actual"] - rows["predicted"]
        else:
            metrics, confusion = classification_metrics(actual, prediction)
            classes = ("adequado", "inadequado")
            pd.DataFrame(confusion, index=classes, columns=classes).to_csv(
                output / f"confusion-{name}.csv", index_label="actual"
            )
            per_class = pd.DataFrame(per_class_metrics(confusion))
            for metric in ("precision", "recall", "f1"):
                metrics[f"macro_{metric}"] = per_class[metric].mean()
            per_class.insert(0, "class", classes)
            per_class.insert(0, "model", name)
```

Na integração $C=\left[\begin{smallmatrix}0&0\\0&3\end{smallmatrix}\right]$ para as três redes e o baseline. Precisão, recall e F1 de adequado ficam indefinidos, de inadequado valem 1 e as médias macro valem 1. Acurácia 100% sem exemplo positivo não demonstra discriminação. MSE das saídas 0,1253, 0,1238 e 0,1093 nas sementes 42, 73 e 101. A maioria constante teve MSE zero.

![Matriz da semente 42 na integração](../results/pid-evaluation-smoke/classification/confusion-seed-42.png)

`results/pid-evaluation-smoke/<tarefa>/` contém `selection.json`, `metrics.csv`, `repetition-summary.csv` sem baseline, `predictions.csv` com $4N$ linhas, `report.md`, históricos disponíveis e figuras PNG/PDF. A classificação inclui `per-class.csv` e `confusion-*.csv`. O destino oficial seria `results/pid-evaluation/`. As tabelas `smoke-*` do artigo são exclusivamente da integração.

**Validação e teste respondem à mesma pergunta?** Validação participa da escolha da época e configuração. Teste mede a escolha congelada. Ajustar hiperparâmetros após observar o teste comprometeria essa interpretação.

### `make compare`

[Makefile](../Makefile#L88-L90) · `compare` · linhas 88–90

```makefile
compare:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.compare_models --mode $(BENCHMARK_MODE) --data-mode $(BENCHMARK_DATA_MODE)
```

Lê `runs.csv` consolidado das duas tarefas. Padrão `BENCHMARK_MODE=quick` com `BENCHMARK_DATA_MODE=full`. Pode ser usado antes de `evaluate`. `make compare BENCHMARK_MODE=full` exigiria a consolidação ausente.

[scripts/compare_models.py](../scripts/compare_models.py#L17-L32) · `compare_task` · linhas 17–32

```python
    runs = pd.read_csv(benchmark / "runs.csv", dtype={"id": str})
    output = root / "results" / f"pid-comparison{suffix}" / mode / task
    output.mkdir(parents=True, exist_ok=True)
    groups = runs.groupby(list(HYPERPARAMETERS), sort=True, dropna=False)
    runs.insert(0, "configuration", groups.ngroup() + 1)
    runs.to_csv(output / "runs.csv", index=False)
    completed = runs["status"].eq("completed")
    failed = runs["status"].eq("failed")
    configurations = runs.assign(
        completed=completed, failed=failed, validation_mse=runs["validation_mse"].where(completed)
    ).groupby(["configuration", *HYPERPARAMETERS], as_index=False).agg(
        attempts=("status", "size"), completed=("completed", "sum"), failed=("failed", "sum"),
        validation_mse_mean=("validation_mse", "mean"),
        validation_mse_std=("validation_mse", "std"),
    )
    configurations.to_csv(output / "configurations.csv", index=False)
```

`compare_task` agrupa pelas quatro características da configuração, conta falhas e calcula média e desvio dos MSEs disponíveis. O resumo descritivo aceita sucessos parciais, enquanto o ranking exige três. Por tarefa Quick, 12 linhas viram quatro grupos. `results/pid-comparison/quick/<tarefa>/` guarda `runs.csv`, `configurations.csv`, `report.md` e pares PNG/PDF de `hidden_size`, `hidden_activation`, `learning_rate`, `momentum`, `configuration` e `training-time`. `plot_initial_training` relê os históricos oficiais disponíveis para `pid-comparison/initial-training/`. A integração usa sufixo `-smoke` nas comparações.

![MSE de validação por configuração em regressão](../results/pid-comparison/quick/regression/configuration.png)

**Os pontos isolam o efeito de momento?** Só se os demais fatores forem controlados. Os grupos marginais misturam configurações. O artigo trata os contrastes conjuntos como descritivos.

### `make plots`

[Makefile](../Makefile#L92-L93) · `plots` · linhas 92–93

```makefile
plots: compare
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.evaluate_models --plots-only --data-mode $(BENCHMARK_DATA_MODE)
```

Primeiro refaz `compare`. Depois `scripts/evaluate_models.py` recebe `--plots-only` com `BENCHMARK_DATA_MODE`, não com a variável de `evaluate`.

[scripts/evaluate_models.py](../scripts/evaluate_models.py#L121-L127) · `main` · linhas 121–127

```python
    smoke = args.data_mode == "quick"
    if args.plots_only:
        for task in TARGETS:
            output = root / "results" / ("pid-evaluation-smoke" if smoke else "pid-evaluation") / task
            if (output / "selection.json").is_file():
                render_plots(output, task)
        return
```

[scripts/evaluate_models.py](../scripts/evaluate_models.py#L18-L27) · `render_plots` · linhas 18–27

```python
def render_plots(output: Path, task: str) -> None:
    if task == "regression":
        plot_test_regression(pd.read_csv(output / "predictions.csv"), output)
    else:
        for file in sorted(output.glob("confusion-*.csv")):
            plot_test_confusion(pd.read_csv(file, index_col=0), output / file.stem)
    for file in sorted(output.glob("history-seed-*.csv")):
        history = pd.read_csv(file)
        best = history.loc[history["validation_mse"].idxmin(), "epoch"]
        plot_history(history, int(best), output / file.stem.replace("history-", "convergence-"))
```

`render_plots` usa os CSVs já exportados para diagonal $\hat y=y$, histograma de $y-\hat y$, matrizes $m\times m$ e curvas com mínimo de validação. A integração pode ser redesenhada por `make plots BENCHMARK_DATA_MODE=quick`. A figura de convergência inicial chega ao artigo por `compare`. O gráfico de benchmark do artigo é recomposto diretamente dos registros.

**Por que o alvo pode terminar sem figuras de teste?** Sem `selection.json` o ramo correspondente é pulado. Desenhar não gera previsões.

## Controle

### `make optimize-pid`

[Makefile](../Makefile#L95-L98) · `optimize-pid` · linhas 95–98

```makefile
optimize-pid:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.optimize_pid \
		--seed $(OPTIMIZE_SEED) --candidates $(OPTIMIZE_CANDIDATES) --budget $(OPTIMIZE_BUDGET)
```

A pergunta é como gastar dez simulações de confirmação quando há mil alternativas. A RNA de regressão inicial estima $S$ antes da simulação. `scripts/optimize_pid.py` carrega os artefatos oficiais de `train-regression` e valida arquitetura e protocolo.

[scripts/optimize_pid.py](../scripts/optimize_pid.py#L20-L32) · `main` · linhas 20–32

```python
    trained = root / "results" / "pid-training" / "regression"
    archive, sidecar = trained / "model.npz", trained / "metadata.json"
    if not archive.is_file() or not sidecar.is_file():
        parser.error("Modelo de regressão ausente. Execute make train-regression.")
    metadata = json.loads(sidecar.read_text())
    model = FeedforwardNetwork.load(archive)
    protocol = ScoreProtocol.from_training(metadata)
    if list(metadata["topology"]) != [model.input_size, model.hidden_size, model.output_size] or (
        metadata["network_seed"], metadata["hidden_activation"], metadata["output_activation"]
    ) != (model.seed, model.hidden_activation, model.output_activation):
        parser.error("O modelo de regressão diverge dos metadados de treinamento.")
    result = optimize_pid(model, protocol, seed=args.seed, candidate_count=args.candidates,
                          budget=args.budget)
```

[src/pid/optimization.py](../src/pid/optimization.py#L46-L50) · `ScoreProtocol.from_training` · linhas 46–50

```python
        return cls(
            scaling(data["normalization"], len(GAIN_COLUMNS)),
            scaling(preprocessing["scalers"]["metric_minmax"], len(METRICS)),
            preprocessing["weights"], preprocessing["censored_time_seconds"], data["dataset_seed"],
        )
```

`ScoreProtocol.from_training` recupera deslocamentos e divisores de comprimento 3 para ganhos, 4 para métricas, pesos, censura e semente. Evita ajustar novamente escalas na população candidata. A função de domínio recusa repetir a semente do dataset e requer 3 entradas, 1 saída e orçamento válido.

[src/pid/optimization.py](../src/pid/optimization.py#L96-L103) · `optimize_pid` · linhas 96–103

```python
    gains = sample_gains(seed, candidate_count)
    start = perf_counter()
    predictions = model.predict(protocol.inputs.transform(gains))[:, 0]
    timings = {"inference_batch_seconds": perf_counter() - start}
    selections = select_candidates(predictions, budget, seed=seed)
    candidates = pd.DataFrame(gains, columns=GAIN_COLUMNS)
    candidates.insert(0, "candidate_id", [f"pid-{i:05d}" for i in range(1, len(gains) + 1)])
    candidates["predicted_score"] = predictions
```

Com `OPTIMIZE_SEED=2027`, `OPTIMIZE_CANDIDATES=1000` e `OPTIMIZE_BUDGET=10`, $K$ de forma $(1000,3)$ vira $(K-\bar K_{\rm treino})/\sigma_{\rm treino}$ de mesma forma. A rede 3–10–1 gera $(1000,1)$ e `[:, 0]` extrai $(1000,)$. ID e previsão ficam associados antes da ordenação.

[src/pid/optimization.py](../src/pid/optimization.py#L79-L81) · `select_candidates` · linhas 79–81

```python
    ranked = np.argsort(-predictions, kind="stable")[:budget]
    random = np.random.default_rng(np.random.SeedSequence([seed, 1]))
    return {"rna": ranked, "aleatorio": random.choice(len(predictions), budget, replace=False)}
```

`argsort` crescente sobre o negativo escolhe os maiores escores e preserva a ordem nos empates. O segundo gerador deriva uma sequência de `[seed,1]` e extrai dez índices distintos do mesmo conjunto. Pode haver interseção entre estratégias. O custo comparado é dez validações por estratégia.

[src/pid/optimization.py](../src/pid/optimization.py#L107-L111) · `optimize_pid` · linhas 107–111

```python
    for strategy, indices in selections.items():
        candidates[f"selected_{strategy}"] = candidates.index.isin(indices)
        times = []
        for order, index in enumerate(indices, start=1):
            entry = candidates.iloc[index]
```

[src/pid/optimization.py](../src/pid/optimization.py#L120-L131) · `optimize_pid` · linhas 120–131

```python
            start = perf_counter()
            try:
                with np.errstate(over="raise", invalid="raise", divide="raise"):
                    system = build_closed_loop(plant, build_controller(*gains[index]))
                    window = analyze_step(system).original
                record.update({name: getattr(window.metrics, name) for name in REPORTED_METRICS})
                record.update(settling_status=window.metrics.settling_status, stable=window.metrics.stable)
                curves[record["candidate_id"]] = (window.time, window.response)
                record["simulated_score"] = protocol.quality(window.metrics)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                record["error"] = f"{type(error).__name__}: {error}"
            record["simulation_seconds"] = perf_counter() - start
```

[src/pid/optimization.py](../src/pid/optimization.py#L54-L62) · `ScoreProtocol.quality` · linhas 54–62

```python
        effective, valid = effective_target_metrics(
            [[getattr(metrics, name) for name in METRICS]],
            np.asarray([metrics.settling_status == "settled"]),
            np.asarray([metrics.settling_status == "not_settled"]),
            censored_time=self.censored_time,
        )
        if not valid[0]:
            raise ValueError("Métricas de qualidade indisponíveis")
        return float(1 / (1 + weighted_cost(effective, self.metrics, self.weights)[0]))
```

Cada índice selecionado reconstrói $T(s)$, simula 60.001 pontos e recalcula $S=1/(1+J)$ com a mesma regra de censura. Essa é a medida de referência do simulador. Não houve ensaio físico. Falhas ficam registradas, e a decisão final considera o escore simulado.

[scripts/optimize_pid.py](../scripts/optimize_pid.py#L38-L43) · `main` · linhas 38–43

```python
    valid = result.measured.dropna(subset=["simulated_score"])
    ranked = valid.sort_values(["strategy", "simulated_score", "candidate_id"],
                               ascending=[True, False, True])
    ranked.to_csv(output / "ranked.csv", index=False)
    best = ranked.groupby("strategy", sort=False).head(1)
    best.to_csv(output / "best.csv", index=False)
```

Em `results/pid-optimization/` há `candidates.csv` (1.000), `measurements.csv` (20), `ranked.csv` (medições válidas), `best.csv` (2), `summary.csv`, `metadata.json`, `responses-rna.png`, `responses-aleatorio.png` e `responses-best.png`. As figuras de cada estratégia mostram até três melhores medidos.

|Estratégia|Escore médio|Acomodaram|Ganhos do melhor simulado|Previsto → medido|Subida, acomodação, IAE, ITAE|
|---|---|---|---|---|---|
|RNA|0,857920|10/10|(22,47241 / 9,73845 / 4,61274)|0,86753 → 0,91604|0,53596 / 2,13990 / 0,30058 / 0,23115|
|Aleatória|0,708340|2/10|(11,30690 / 4,99331 / 0,13668)|0,73453 → 0,81438|0,68579 / 4,17820 / 0,57690 / 0,51732|

Ambos os melhores tiveram overshoot zero. A diferença média foi 0,149580. O primeiro previsto atingiu 0,829722 simulado e o vencedor medido estava em nono lugar na previsão. `tuning.tex` e `tuning-response.tex` comparam os melhores confirmados. Os tempos locais de aproximadamente 0,54 ms para normalização e previsão e 4,38/4,37 s para cada grupo de simulações medem operações diferentes. Não incluem o custo de formar o banco e treinar a rede.

![Comparação dos melhores medidos](../results/pid-optimization/responses-best.png)

**Encontrou o ótimo global?** Só foram medidos os selecionados. Uma única população e um sorteio de referência não estimam variabilidade entre buscas. A triagem foi favorável neste ensaio. Quem produz $u(t)$ continua sendo o PID.

### `make neural-controller`

[Makefile](../Makefile#L100-L103) · `neural-controller` · linhas 100–103

```makefile
neural-controller:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.neural_controller \
		--seed $(NEURAL_CONTROLLER_SEED)
```

Agora `scripts/neural_controller.py` constrói outra RNA e utiliza `src/pid/neural_controller.py`. A ligação com a sintonia é histórica. Os ganhos estão fixos no código. Reexecutar a otimização com outra semente não troca o professor automaticamente.

[src/pid/neural_controller.py](../src/pid/neural_controller.py#L13-L18) · `módulo` · linhas 13–18

```python
REFERENCE_GAINS = (22.472411127462284, 9.738448047982839, 4.612743369096533)
STEP_SECONDS = 0.02
HORIZON_SECONDS = 6.0
FILTER_SECONDS = 0.1
NUMERICAL_LIMIT = 1000.0
FEATURE_NAMES = ("error", "integral_error", "filtered_derivative")
```

```mermaid
flowchart TD
  S[Cenários separados] --> P[Trajetórias do PID professor]
  P --> T[Ajustar escalas e RNA no treino]
  T --> V[Restaurar pela validação]
  V --> Q[Política neural]
  X[Estado da planta] --> F[Calcular e I D]
  F --> Q
  Q --> U[Desnormalizar ação]
  U --> Z[Avançar planta discreta]
  Z --> X
  P --> M[MSE em entradas do professor]
  V --> M
```

### Discretização e memória

Definindo $x=(y,\dot y)^\top$ na mesma equação diferencial, $\dot x=Ax+Bu$ e $y=[1\ 0]x$. A primeira linha de $A$ devolve velocidade e a segunda implementa $\ddot y=-3y-5\dot y+u$. Com ação constante no intervalo $h=0.02$ s, integrar a solução linear fornece


$$
A=\begin{bmatrix}0&1\\-3&-5\end{bmatrix},\ B=\begin{bmatrix}0\\1\end{bmatrix},\quad A_d=e^{Ah},\quad B_d=\int_0^h e^{A\xi}B\,d\xi,\quad x_{k+1}=A_dx_k+B_du_k.
$$


[src/pid/neural_controller.py](../src/pid/neural_controller.py#L55-L62) · `discretize_plant` · linhas 55–62

```python
def discretize_plant(step: float = STEP_SECONDS) -> tuple[NDArray, NDArray]:
    """Discretize a dinâmica em estados (y, dy/dt) por retenção de ordem zero."""
    a, b, _, _, _ = cont2discrete(
        (np.array([[0., 1.], [-3., -5.]]), np.array([[0.], [1.]]),
         np.array([[1., 0.]]), np.zeros((1, 1))),
        step, method="zoh",
    )
    return a, b[:, 0]
```

SciPy calcula retenção de ordem zero (`zoh`). $A_d$ é 2 × 2 e `b[:,0]` converte 2 × 1 em vetor (2,). Assim $(2,2)@(2,)+(2,)\cdot\text{escalar}$ resulta em (2,). A discretização da planta é distinta da atualização retangular da integral do controlador.

[src/pid/neural_controller.py](../src/pid/neural_controller.py#L43-L52) · `generate_scenarios` · linhas 43–52

```python
    rng = np.random.default_rng(seed)
    scenarios = []
    for split, count in (("train", 12), ("validation", 4), ("test", 4)):
        draws = rng.uniform([0.6, -0.15, -0.35], [1.4, 0.25, 0.35], size=(count, 3))
        for i, (reference, y0, velocity) in enumerate(draws, start=1):
            scenarios.append(Scenario(f"{split}-{i:02}", split, reference, y0, velocity))
    for i, reference in enumerate((0.35, 1.70, -0.65), start=5):
        y0, velocity = rng.uniform([-0.15, -0.35], [0.25, 0.35])
        scenarios.append(Scenario(f"test-{i:02}", "test", reference, y0, velocity, "outside_range"))
    return scenarios
```

Semente 2028. Sorteiam-se referências de 0,6 a 1,4, posições de −0,15 a 0,25 e velocidades de −0,35 a 0,35. Há 12 trajetórias de treino, quatro de validação, quatro de teste na faixa e mais três referências externas 0,35, 1,70 e −0,65. A divisão é por cenário antes da simulação. Separar linhas vizinhas aleatoriamente colocaria estados quase idênticos em treino e avaliação.


$$
e_k=r-y_k,\quad I_{k+1}=I_k+he_k,\quad \alpha=e^{-h/0.1}\approx0.818731,\quad D_k=\alpha D_{k-1}-(1-\alpha)(y_k-y_{k-1})/h.
$$


[src/pid/neural_controller.py](../src/pid/neural_controller.py#L80-L111) · `simulate_controller` · linhas 80–111

```python
    ad, bd = discretize_plant(step)
    alpha = np.exp(-step / filter_time)
    state = np.array([scenario.initial_output, scenario.initial_velocity], dtype=float)
    previous_output = scenario.initial_output
    integral = derivative = 0.0
    time = np.arange(steps + 1) * step
    output = np.empty_like(time)
    inputs = np.empty((len(time), len(FEATURE_NAMES)))
    action = np.empty_like(time)
    stopped_step = stop_reason = None
    for k in range(len(time)):
        if not np.isfinite(state).all() or np.max(np.abs(state)) > limit:
            stopped_step, stop_reason = k, "estado_excede_limite"
            break

        y = state[0]
        error = scenario.reference - y
        derivative = alpha * derivative - (1 - alpha) * (y - previous_output) / step
        feature = np.asarray([error, integral, derivative])
        if not np.isfinite(feature).all() or np.max(np.abs(feature)) > limit:
            stopped_step, stop_reason = k, "entrada_excede_limite"
            break
        u = float(policy(feature))
        if not np.isfinite(u) or abs(u) > limit:
            stopped_step, stop_reason = k, "acao_excede_limite"
            break

        output[k], inputs[k], action[k] = y, feature, u
        if k < steps:
            state = ad @ state + bd * u
            integral += step * error
            previous_output = y
```

`previous_output` começa em $y_0$, então $D_0=0$. Derivar a medição com sinal negativo evita o salto da referência na derivada. O filtro preserva cerca de 81,9% do termo anterior. A política recebe $[e_k,I_k,D_k]$ antes de integrar o erro atual. Primeiro calcula-se $u_k$, depois atualizam-se estado, integral e medição anterior. Há 300 transições e 301 instantes, com a última ação registrada sem avançar de novo. O limite 1.000 interrompe valores excessivos ou não finitos. É uma proteção numérica, sem modelagem de saturação física.

### Professor, treino e referência linear


$$
u_k=[e_k,I_k,D_k]\begin{bmatrix}K_p\\K_i\\K_d\end{bmatrix}.
$$


[scripts/neural_controller.py](../scripts/neural_controller.py#L44-L61) · `main` · linhas 44–61

```python
    scenarios = generate_scenarios(args.seed)
    gains = np.asarray(REFERENCE_GAINS)

    def pid_policy(features):
        return features @ gains

    teacher = [simulate_controller(scenario, pid_policy) for scenario in scenarios]
    if any(path.stop_reason is not None for path in teacher):
        raise RuntimeError("O PID de referência não completou todas as trajetórias")
    features = np.stack([path.inputs for path in teacher])
    actions = np.stack([path.action for path in teacher])
    assignments = np.asarray([scenario.split for scenario in scenarios])
    pd.DataFrame([asdict(scenario) for scenario in scenarios]).to_csv(data / "trajectories.csv", index=False)
    np.savez_compressed(
        data / "trajectories.npz", time=teacher[0].time,
        ids=[scenario.identifier for scenario in scenarios], features=features, actions=actions,
        outputs=np.stack([path.output for path in teacher]), feature_names=FEATURE_NAMES,
    )
```

O produto de vetores (3,) devolve um escalar. Em `data/processed/neural-controller/`, `trajectories.csv` identifica cenário e partição. `trajectories.npz` contém tempo (301,), 23 IDs, três nomes de atributos, `features` (23,301,3), `actions` e `outputs` (23,301). O alvo supervisionado é a ação, enquanto a saída da planta mede o efeito dessa ação.

[scripts/neural_controller.py](../scripts/neural_controller.py#L63-L80) · `main` · linhas 63–80

```python
    def partition(name):
        mask = assignments == name
        return features[mask].reshape((-1, len(FEATURE_NAMES))), actions[mask].reshape((-1, 1))

    x_train, y_train = partition("train")
    x_valid, y_valid = partition("validation")
    input_scale = fit_scaling(x_train, "zscore")
    output_scale = fit_scaling(y_train, "zscore")
    model = FeedforwardNetwork(3, 10, 1, hidden_activation="tanh", seed=args.seed)
    config = TrainingConfig(
        learning_rate=0.005, momentum=0.5, max_epochs=60, tolerance=1e-6,
        patience=12, seed=args.seed + 1,
    )
    print("Treinando a RNA nas trajetórias do PID...", flush=True)
    history = train(
        model, input_scale.transform(x_train), output_scale.transform(y_train), config=config,
        validation=(input_scale.transform(x_valid), output_scale.transform(y_valid)),
    )
```

A máscara é aplicada antes de achatar o tempo. Treino $(3612,3)$ e $(3612,1)$, validação $(1204,3)$ e $(1204,1)$. Os sete testes somam 2.107 instantes em trajetórias separadas. A RNA 3–10–1 tanh/linear usa Z-score tanto nas características quanto em $u$, $\eta=0.005$, $\mu=0.5$, limite 60, paciência 12, tolerância $10^{-6}$, inicialização 2028 e embaralhamento 2029. Melhor validação normalizada aproximadamente 0,000845 na época 58.


$$
\hat K=\arg\min_w\|Xw-u\|_2^2,\qquad X^\top X\hat K=X^\top u,\qquad \hat u=\sigma_u f((x-\bar x)/\sigma_x)+\bar u.
$$


[scripts/neural_controller.py](../scripts/neural_controller.py#L86-L93) · `main` · linhas 86–93

```python
    linear_weights = np.linalg.lstsq(x_train, y_train[:, 0], rcond=None)[0]

    def neural_policy(x):
        value = model.predict(input_scale.transform(x))[0]
        return value * output_scale.scale[0] + output_scale.offset[0]

    def linear_policy(x):
        return x @ linear_weights
```

Derivar a soma dos quadrados fornece $2X^\top(Xw-u)=0$. Aqui $X$ é 3612 × 3, $u$ tem 3612 valores e $X^\top X$ é 3 × 3. Como $u=XK$, com posto de coluna 3 a solução única é $K$. `lstsq` resolve diretamente sem inversão explícita. Não há intercepto. Com estados iniciais iguais e mesma ação, a atualização dá o mesmo estado seguinte. Por indução as trajetórias coincidem até arredondamentos. A memória integral e derivativa já está nas características, o que explica a força da referência linear.

### Fechar a malha muda o problema

[scripts/neural_controller.py](../scripts/neural_controller.py#L96-L115) · `main` · linhas 96–115

```python
    for scenario, reference in zip(scenarios, teacher):
        if scenario.split != "test":
            continue
        predictions = (
            model.predict(input_scale.transform(reference.inputs))[:, 0] * output_scale.scale[0]
            + output_scale.offset[0]
        )
        linear_predictions = reference.inputs @ linear_weights
        trajectories = {
            "PID": reference,
            "RNA": simulate_controller(scenario, neural_policy),
            "Linear": simulate_controller(scenario, linear_policy),
        }
        for name, path in trajectories.items():
            prediction = {"PID": reference.action, "RNA": predictions, "Linear": linear_predictions}[name]
            rec = {"trajectory": scenario.identifier, "regime": scenario.regime,
                   "reference": scenario.reference, "controller": name,
                   "imitation_mse": float(np.mean((prediction - reference.action)**2)),
                   **response_summary(scenario, path)}
            records.append(rec)
```

`predictions` avalia 301 entradas do professor e mede $301^{-1}\sum_k(\hat u_k-u_k^{PID})^2$ em unidades de ação ao quadrado. Já `simulate_controller(scenario, neural_policy)` chama a rede sobre o estado que ela própria produziu. O valor desnormalizado entra em `bd * u`. O professor deixa de fornecer a ação nessa malha. Um pequeno desvio altera os estados futuros, podendo levar a rede a regiões pouco vistas.

[src/pid/neural_controller.py](../src/pid/neural_controller.py#L125-L137) · `response_summary` · linhas 125–137

```python
    offset = scenario.initial_output
    target = scenario.reference - offset
    metrics = calculate_metrics(
        trajectory.time, trajectory.output - offset, steady_state=target, reference=target,
    )
    return {
        "observed_status": "janela_concluida", "stop_reason": None, "stopped_step": None,
        "rise_time": metrics.rise_time, "settling_time": metrics.settling_time,
        "settling_status": metrics.settling_status, "overshoot_percent": metrics.overshoot_percent,
        "integrated_error": float(trajectory.inputs[-1, 1]), "iae": metrics.iae,
        "final_error": float(trajectory.inputs[-1, 0]),
        "peak_action": float(np.abs(trajectory.action).max()),
        "action_rms": float(np.sqrt(np.mean(trajectory.action**2))),
```

As métricas usam deslocamento $y-y_0$ e meta $r-y_0$, logo o erro continua $r-y$. A banda é relativa ao deslocamento solicitado. `integrated_error` guarda erro com sinal, IAE integra módulo e `action_rms` mede $\sqrt{\sum u_k^2/N}$. A meta informada não prova que a saída neural tenderá a ela.

|Referências|Controlador|Acomodação|IAE médio|MSE de imitação|
|---|---|---|---|---|
|Internas|PID / linear|4/4 cada|0,51432|0 / abaixo de $10^{-28}$|
|Internas|RNA|4/4|0,51010|0,01054|
|Externas|PID / linear|3/3 cada|0,41536|0 / abaixo de $10^{-28}$|
|Externas|RNA|1/3|1,48811|4,77716|

`results/neural-controller/` reúne `model.npz`, `metadata.json`, `history.csv`, `convergence.png/pdf`, `test-metrics.csv` com 21 linhas e `test-01` a `test-07` em CSV, PNG e PDF. O painel superior mostra saída e o inferior ação. Para 1,37838 (`test-01`), veja o acompanhamento. Para −0,65 (`test-07`), compare o esforço inicial e o erro persistente.

![Teste interno](../results/neural-controller/test-01.png)

![Teste externo negativo](../results/neural-controller/test-07.png)

A RNA não acomodou em 0,35 e −0,65. No último caso, IAE passou de 0,269315 para 3,426012 no CSV e faltou atingir 90% do deslocamento. Uma camada tanh seguida de soma linear com pesos finitos tem saída globalmente limitada, enquanto uma lei linear pode crescer sem limite. Isso ajuda a entender o risco de extrapolação, sem provar a causa de cada falha.

**A prova de Routh ainda vale?** O cúbico contínuo não descreve esta política não linear, discreta e com memória externa. As 21 janelas terminaram sem disparar a proteção. Faltam análise de estabilidade, perturbações, ruído, saturação e variação da planta.

## Verificação

### `make test`

[Makefile](../Makefile#L33-L34) · `test` · linhas 33–34

```makefile
test:
	$(PYTHON) -m pytest
```

`python -m pytest` descobre os módulos `tests/test_*.py`. Combina casos de referência, parametrização, diretórios temporários, artefatos existentes e testes de interface. A saída principal é o relatório no terminal. A auditoria anterior registrou 139 aprovações. Para este guia executei só 25 casos rápidos de neurônio, rede e derivação, todos aprovados, preservando os experimentos.

### Como conferir o gradiente sem usar o próprio backpropagation

Fixe todos os parâmetros menos uma coordenada $\theta_j$. Para $g(t)=L(\theta+t\,e_j)$, a expansão de Taylor dá


$$
g(\epsilon)=g(0)+\epsilon g'(0)+\epsilon^2g''(0)/2+\epsilon^3g'''(0)/6+O(\epsilon^4),
$$


$$
g(-\epsilon)=g(0)-\epsilon g'(0)+\epsilon^2g''(0)/2-\epsilon^3g'''(0)/6+O(\epsilon^4).
$$


Subtrair cancela os termos pares. Dividir por $2\epsilon$ deixa erro de truncamento de ordem $\epsilon^2$.


$$
\partial_j L\approx\frac{L(\theta+\epsilon e_j)-L(\theta-\epsilon e_j)}{2\epsilon}.
$$


[src/rna/backpropagation.py](../src/rna/backpropagation.py#L125-L148) · `check_gradients` · linhas 125–148

```python
        raise ValueError("Epsilon deve ser finito e positivo")
    analytic = compute_gradients(network, inputs, targets)
    numerical = []
    for parameter in parameters(network):
        approximations = np.empty_like(parameter)
        for index in np.ndindex(parameter.shape):
            value = parameter[index]
            try:
                parameter[index] = value + epsilon
                above = mean_squared_error(network.predict(inputs), targets)
                parameter[index] = value - epsilon
                below = mean_squared_error(network.predict(inputs), targets)
                approximations[index] = (above - below) / (2 * epsilon)
            finally:
                parameter[index] = value
        numerical.append(approximations)

    pairs = list(zip(analytic, numerical))
    return GradientCheck(
        analytic=analytic,
        numerical=ParameterArrays(*numerical),
        max_absolute_error=max(float(np.max(np.abs(a - n))) for a, n in pairs),
        passed=all(np.allclose(a, n, atol=atol, rtol=rtol) for a, n in pairs),
    )
```

Para $p$ parâmetros são $2p$ avaliações de perda mais o gradiente analítico. O `finally` restaura a coordenada. O passo padrão é $10^{-5}$, pois um passo grande prejudica a aproximação local e um pequeno demais perde precisão na subtração. `allclose` exige $|a-n|\le10^{-8}+10^{-5}|n|$. A discrepância máxima histórica citada no artigo é $8.57\cdot10^{-11}$.

[tests/test_backpropagation.py](../tests/test_backpropagation.py#L29-L44) · `test_gradient_check_all_parameter_groups` · linhas 29–44

```python
@pytest.mark.parametrize(("hidden", "output", "output_size"), [
    ("tanh", "linear", 1), ("sigmoid", "softmax", 3),
    ("linear", "sigmoid", 2), ("tanh", "tanh", 2),
])
def test_gradient_check_all_parameter_groups(hidden, output, output_size):
    network = FeedforwardNetwork(
        2, 3, output_size, hidden_activation=hidden, output_activation=output, seed=7
    )
    inputs = [[0.2, -0.4], [0.3, 0.1]]
    targets = np.eye(output_size)[np.arange(2) % output_size]
    original = [p.copy() for p in parameters(network)]
    result = check_gradients(network, inputs, targets)
    assert result.passed
    assert result.max_absolute_error < 1e-8
    for before, after in zip(original, parameters(network)):
        np.testing.assert_array_equal(before, after)
```

Duas amostras de duas entradas, três ocultos e 1, 2 ou 3 saídas. O teste exige ainda erro absoluto máximo abaixo de $10^{-8}$ e parâmetros idênticos após o procedimento. Isso cobre jacobiano e transpostas sem usar autodiferenciação.

[tests/test_backpropagation.py](../tests/test_backpropagation.py#L21-L26) · `test_manual_deltas_and_parameter_gradients` · linhas 21–26

```python
def test_manual_deltas_and_parameter_gradients():
    network = FeedforwardNetwork(1, 1, 1, hidden_activation="linear")
    network.set_parameters([[3]], [1], [[4]], [-2])
    gradients = compute_gradients(network, [2], [20])
    for actual, expected in zip(gradients, ([[96]], [48], [[84]], [12])):
        np.testing.assert_array_equal(actual, expected)
```

Neste teste linear $h=2(3)+1=7$, $\hat y=7(4)-2=26$, $G=2(26-20)=12$. O peso de saída recebe $7(12)=84$, o delta oculto é $12(4)=48$ e o peso oculto recebe $2(48)=96$. Os biases recebem 48 e 12. Para o bias de saída, $(6+\epsilon)^2-(6-\epsilon)^2=24\epsilon$, logo a diferença central dá 12 exatamente em aritmética real.

[tests/test_backpropagation.py](../tests/test_backpropagation.py#L47-L57) · `test_sgd_updates_weights_and_biases_and_carries_momentum` · linhas 47–57

```python
def test_sgd_updates_weights_and_biases_and_carries_momentum():
    network = FeedforwardNetwork(1, 1, 1)
    network.set_parameters([[1]], [2], [[3]], [4])
    gradients = ParameterArrays(np.array([[2.]]), np.array([4.]), np.array([[6.]]), np.array([8.]))
    increments = ParameterArrays(*(np.zeros_like(g) for g in gradients))
    increments = sgd_step(network, gradients, increments, learning_rate=0.125, momentum=0.5)
    assert [p.item() for p in parameters(network)] == [0.75, 1.5, 2.25, 3]
    assert [delta.item() for delta in increments] == [-0.25, -0.5, -0.75, -1]
    increments = sgd_step(network, gradients, increments, learning_rate=0.125, momentum=0.5)
    assert [p.item() for p in parameters(network)] == [0.375, 0.75, 1.125, 1.5]
    assert [delta.item() for delta in increments] == [-0.375, -0.75, -1.125, -1.5]
```

O primeiro peso passa de 1 a 0,75. No segundo passo soma $-0.125(2)+0.5(-0.25)=-0.375$, chegando a 0,375. O teste detecta esquecer o momento ou aplicá-lo só aos pesos.

[tests/test_feedforward.py](../tests/test_feedforward.py#L7-L18) · `test_manual_regression_forward_preserves_layer_values` · linhas 7–18

```python
def test_manual_regression_forward_preserves_layer_values():
    network = FeedforwardNetwork(2, 2, 1, hidden_activation="sigmoid")
    network.set_parameters(
        [[1, 0], [0, 1]], [np.log(3) - 1, -2], [[2], [-1]], [0.25]
    )
    result = network.forward([1, 2])
    np.testing.assert_array_equal(result.inputs, [1, 2])
    np.testing.assert_allclose(result.hidden_potential, [np.log(3), 0])
    np.testing.assert_allclose(result.hidden_activation, [0.75, 0.5])
    np.testing.assert_allclose(result.output_potential, [1.25])
    np.testing.assert_allclose(result.output, [1.25])
    assert network.predict([1, 2]).shape == (1,)
```

Este 2–2–1 do repositório é outro exemplo. $\sigma(\ln 3)=0.75$, $\sigma(0)=0.5$, então $2(0.75)-0.5+0.25=1.25$. Conferir cada camada localiza o erro antes que compensações escondam o defeito.

[tests/test_pid.py](../tests/test_pid.py#L37-L49) · `test_closed_loop_coefficients_poles_and_dc_gain` · linhas 37–49

```python
def test_closed_loop_coefficients_poles_and_dc_gain(kp, ki, kd):
    system = build_closed_loop(build_plant(), build_controller(kp, ki, kd))
    numerator = [kd, kp, ki]
    denominator = [1, 5 + kd, 3 + kp, ki]

    np.testing.assert_allclose(system.num[0][0], numerator)
    np.testing.assert_allclose(system.den[0][0], denominator)
    _, expected_poles, _ = signal.tf2zpk(numerator, denominator)
    np.testing.assert_allclose(
        np.sort_complex(system_poles(system)), np.sort_complex(expected_poles)
    )
    assert is_asymptotically_stable(system)
    assert steady_state_gain(system) == pytest.approx(1.0)
```

Coeficientes e polos confrontam a montagem com SciPy para ganhos fixos e vértices da caixa. A prova por desigualdade complementa os casos finitos.

### Mapa da suíte

|Arquivo em `tests/`|Propriedade verificada e erro que ajuda a detectar|
|---|---|
|`test_neuron.py`|Soma, bias, lote, derivadas analíticas e potenciais extremos. Verifica Xavier, semente e dimensões incompatíveis.|
|`test_feedforward.py`|Valores internos, lote multiclasse igual a previsões individuais, softmax extrema, dimensões Xavier, persistência e rejeição de versões e parâmetros inválidos.|
|`test_backpropagation.py`|MSE 7/4 sobre 2 × 2, quatro grupos de gradientes, diferenças centrais, dois passos com momento, tolerância e embaralhamento. Na parada antecipada a época 1 vence, a 3 encerra e a previsão volta a 0,5. Há também restauração da época zero.|
|`test_datasets.py`|Integridade dos originais, separadores, nomes e ordem de colunas, ausências, one-hot, duplicatas, estatísticas e Pearson.|
|`test_examples.py`|Cada ID aparece uma vez fora da dobra de ajuste e previsões constantes deixam Pearson indefinido.|
|`test_pid.py`|Planta, PID, polos, ganho DC, marginais e instáveis, sorteio. A expansão em frações parciais de $T(s)/s$ reconstrói a resposta com soma de exponenciais.|
|`test_pid_metrics.py`|Resposta de primeira ordem, caso subamortecido contra `step_info`, banda inclusiva, última saída, empate de pico, regime negativo, dados inválidos e janela estendida sem alterar a original.|
|`test_pid_dataset.py`|Dimensão da grade, alinhamento CSV/NPZ inclusive em falha, reprodutibilidade e isolamento Quick, gráfico de regime quase constante.|
|`test_supervised.py`|Partições disjuntas, escala constante, custo truncado, censura, inelegibilidade, percentil inclusivo e IDs. Perturbar dados reservados não deve afetar os ajustes.|
|`test_pid_training.py`|Integração do manifesto, treino e exportação restaurada, rejeição de fonte desatualizada.|
|`test_benchmark.py`|Tamanho das grades, sementes, retomada, reutilização, exigência de três conclusões e preservação de colunas em falhas.|
|`test_final_evaluation.py`|Distingue correlação e determinação, verifica métricas indefinidas, bloqueio de Full ausente ou parcial, baseline só de treino e IDs de teste.|
|`test_pid_optimization.py`|Seleção reprodutível e aleatória independente do ranking, censura com escalas congeladas e mesmo orçamento de simulação.|
|`test_neural_controller.py`|Equilíbrio por ZOH, derivada inicial, proteção, cenários disjuntos e recuperação linear de ações e trajetórias.|
|`test_audit_artifacts.py`|Hash do enunciado, arquivos de curvas e pré-processamento. Verifica consistência além dos casos sintéticos.|
|`test_streamlit_ui.py`|Páginas abrem sem disparar trabalho, formulário compara curvas, mostra MSE e inicia uma época só por solicitação.|

**O teste de diferenças finitas valida a escolha do alvo?** Ele verifica a derivação da perda implementada nos pontos testados. Uma perda mal escolhida ainda poderia ter gradientes corretos. Por isso existem testes físicos, de rotulagem e integração.

## Publicação

### `make app`

[Makefile](../Makefile#L105-L108) · `app` · linhas 105–108

```makefile
app:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m streamlit run app.py \
		--server.address $(APP_ADDRESS) --server.port $(APP_PORT) --server.headless true
```

Streamlit serve `app.py` em `http://127.0.0.1:8501` por padrão, configurável por `APP_ADDRESS` e `APP_PORT`. O servidor fica ativo. A página selecionada executa a função `render` do módulo correspondente em `src/ui/`.

[app.py](../app.py#L21-L34) · `módulo` · linhas 21–34

```python
pages = [
    (overview.render, "Visão geral", "overview"),
    (datasets.render, "Datasets", "datasets"),
    (pid.render, "Simulação PID", "pid"),
    (neuron.render, "Neurônio artificial", "neuron"),
    (network.render, "Rede neural", "network"),
    (training.render, "Treinamento", "training"),
    (benchmark.render, "Benchmark", "benchmark"),
    (results.render, "Resultados", "results"),
    (controllers.render, "Comparação de controladores", "controllers"),
]
st.navigation([
    st.Page(render, title=title, url_path=path) for render, title, path in pages
]).run()
```

|Página e módulo|Percurso e uso na apresentação|
|---|---|
|Visão geral, `overview`|Localizar módulos e disponibilidade de artefatos.|
|Datasets, `datasets`|Ler originais e banco, escolher coluna, exibir histograma, correlação e manifesto. `PID.m` é texto de referência.|
|Simulação PID, `pid`|`run_case` recebe três ganhos, usa a malha e métricas comuns, compara curvas e permite exportação.|
|Neurônio, `neuron`|Alterar pesos e bias e observar potencial, saída e inclinação.|
|Rede neural, `network`|Construir ou carregar NPZ, conferir dimensões, testar vetor de tamanho $n$ com alvo de tamanho $m$.|
|Treinamento, `training`|`prepare` usa manifesto PID ou primeira dobra auxiliar para demonstração. `on_epoch` atualiza progresso. Modelo e histórico da sessão ficam disponíveis para download.|
|Benchmark, `benchmark`|Selecionar grade, filtros e acompanhar execução. Filtros geram pasta própria `pid-benchmark-ui`.|
|Resultados, `results`|Consultar avaliações disponíveis, previsões e matrizes. Ausência de resultado oficial é visível.|
|Controladores, `controllers`|Comparar ganhos selecionados e curvas de saída e ação nos cenários arquivados.|

[src/ui/network.py](../src/ui/network.py#L77-L88) · `render` · linhas 77–88

```python
    try:
        inputs, targets = [list(map(float, value.split())) for value in (input_text, target_text)]
        forward = model.forward(inputs)
        gradients = compute_gradients(model, inputs, targets)
        st.write({"Potenciais intermediários": forward.hidden_potential.tolist(),
                  "Ativações intermediárias": forward.hidden_activation.tolist(),
                  "Potenciais de saída": forward.output_potential.tolist(), "Saída": forward.output.tolist()})
        st.latex(r"\Delta_h=(\Delta_o W_o^\top)\odot f'_h(Z_h)")
        st.metric("MSE da amostra", f"{mean_squared_error(forward.output, targets):.6g}")
        for name, gradient in zip(gradients._fields, gradients):
            with st.expander(f"Gradiente · {name} {np.shape(gradient)}"):
                st.dataframe(gradient)
```

O cálculo exibido usa o mesmo `forward`, `compute_gradients` e MSE da implementação. Para um modelo do PID, o vetor digitado chega diretamente à rede. A demonstração exige fornecer os valores já na escala esperada. `src/ui/network.py` linha 67 escreve `quad` sem a barra de comando LaTeX na fórmula exibida. Trata-se de um problema de apresentação da fórmula, sem efeito nas multiplicações.

[src/ui/common.py](../src/ui/common.py#L73-L84) · `start_job` · linhas 73–84

```python
    log = TemporaryFile()
    try:
        process = subprocess.Popen(
            [sys.executable, "-u", "-m", module, *args], cwd=ROOT, stdout=log,
            stderr=subprocess.STDOUT, env={**os.environ, "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(config)},
        )
    except OSError as error:
        log.close()
        st.session_state.pop(key, None)
        st.error(str(error))
        return
    st.session_state[key] = (process, log)
```

`common.py` abre subprocessos para operações solicitadas de geração, preparação e grade e guarda processo e log na sessão. CSVs são cacheados com tamanho e data, e a simulação por ganhos. Plotly fornece interação. Matplotlib e Seaborn apoiam as visualizações estáticas de `src/visualization/`. A interface demonstra os métodos do artigo e não é pré-requisito de publicação.

**Abrir a página inicia o Full?** Não. Para a defesa, consulte o histórico salvo sem submeter nova execução.

### `make paper-assets`

[Makefile](../Makefile#L110-L112) · `paper-assets` · linhas 110–112

```makefile
paper-assets:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.paper_assets
```

Este alvo **reescreve** tabelas e imagens em `docs/overleaf/`. Não foi executado para elaborar o guia. `scripts/paper_assets.py` lê os CSVs e NPZ oficiais, modelos resumidos e figuras prévias.

[scripts/paper_assets.py](../scripts/paper_assets.py#L198-L205) · `main` · linhas 198–205

```python
def main():
    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.22})
    raw = pd.read_csv(DATA / "pid_dataset.csv")
    prepared = pd.read_csv(DATA / "supervised/pid_supervised.csv")
    runs = {t: pd.read_csv(RESULTS / "pid-benchmark/quick" / t / "runs.csv") for t in TASKS}
    rank = {t: pd.read_csv(RESULTS / "pid-benchmark/quick" / t / "ranking.csv").set_index(KEYS) for t in TASKS}
    tables(raw, prepared, runs, rank)
    figures(raw, prepared, runs)
```

[scripts/paper_assets.py](../scripts/paper_assets.py#L24-L29) · `tab` · linhas 24–29

```python
def tab(name, headers, rows):
    lines = [r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}", r"\toprule",
             " & ".join(headers) + r" \\", r"\midrule"]
    lines.extend(" & ".join(map(str, row)) + r" \\" for row in rows)
    lines += [r"\bottomrule", r"\end{tabular}"]
    (PAPER / "tables" / f"{name}.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
```

`tables` calcula estatísticas sobre medições disponíveis, soma indicadores de classe e consulta médias e desvios do ranking. `num` formata vírgula decimal e ausências. `tab` escreve ambientes `tabular` para inclusão. `figures` lê quatro linhas de 60.001 amostras diretamente do membro `responses.npy` do ZIP e plota um ponto a cada 20, totalizando 3.001 por curva. Essa redução é só gráfica.

[scripts/paper_assets.py](../scripts/paper_assets.py#L174-L183) · `figures` · linhas 174–183

```python
    for target, relative in {
        "convergence-regression": "pid-comparison/initial-training/regression.pdf",
        "convergence-classification": "pid-comparison/initial-training/classification.pdf",
        "smoke-predictions": "pid-evaluation-smoke/regression/actual-vs-predicted.pdf",
        "smoke-residuals": "pid-evaluation-smoke/regression/residuals.pdf",
        "smoke-confusion": "pid-evaluation-smoke/classification/confusion-seed-42.pdf",
        "neural-in-range": "neural-controller/test-01.pdf",
        "neural-out-range": "neural-controller/test-07.pdf",
    }.items():
        copyfile(RESULTS / relative, PAPER / "images" / f"{target}.pdf")
```

[scripts/paper_assets.py](../scripts/paper_assets.py#L185-L191) · `figures` · linhas 185–191

```python
    # Somente os dois ganhos já medidos, para exportação vetorial dos traços.
    fig, ax = plt.subplots(figsize=(6.5, 2.9), layout="constrained")
    for row in pd.read_csv(RESULTS / "pid-optimization/best.csv").itertuples():
        system = build_closed_loop(build_plant(), build_controller(row.kp, row.ki, row.kd))
        time, response = simulate_step(system)
        ax.plot(time[::20], response[::20],
                label="Triagem pela RNA" if row.strategy == "rna" else "Seleção aleatória")
```

A figura da sintonia recalcula duas respostas já selecionadas. O script depende dos PDFs de `compare`, da integração e do controle direto. Não recalcula os treinos. A geração é específica ao estudo atual. Em `tables` (linhas 48–57) uma configuração ausente no ranking é impressa como “3 falhas”. Aqui os três registros confirmam a frase. Em outra execução com sucesso parcial essa regra poderia induzir erro.

### Origem de cada seção em docs/overleaf

|Fonte incluída por `main.tex`|Dados e elementos da publicação|
|---|---|
|`main.tex` e `sections/introduction.tex`|Resumo, abstract, problema e objetivos. Sintetizam contagens do banco, Quick, sintonia e imitação.|
|`theoretical_foundation.tex`|Equações da planta, Routh, rede e gradientes. Diagramas TikZ no texto e `activations.pdf`.|
|`methodology.tex`|Ambiente e auditoria, parâmetros, divisão e protocolos no texto, `descriptive.tex` a partir do CSV de 1.000 linhas.|
|`results.tex` — banco|`gains`, `correlation`, `temporal`, `pid-examples`, `targets` em PDF e `class-balance.tex`. Exemplos auxiliares citados em prosa.|
|`results.tex` — escolha|`benchmark.tex`, `best-models.tex` e `benchmark.pdf` usam os 12 registros Quick por tarefa e rankings. `initial-training.tex` vem dos JSONs iniciais e os PDFs `convergence-*` vêm da comparação.|
|`results.tex` — integração|`smoke-regression.tex`, `smoke-classification.tex`, `smoke-classes.tex`, gráficos `smoke-predictions`, `smoke-residuals`, `smoke-confusion`. Somente três IDs.|
|`control_application.tex`|`tuning.tex`, `tuning-response.tex`, `tuning.pdf` usam `best.csv`. Médias e tempos vêm da execução de sintonia. `controllers.tex` agrega `test-metrics.csv` e `neural-in-range`, `neural-out-range` vêm dos casos 01 e 07.|
|`limitations.tex` e `conclusion.tex`|Delimitam evidência, custo projetado, falhas de extrapolação e pendências. Bibliografia `references.bib` com estilo plain.|

**Uma nova grade atualizaria o artigo inteiro?** Não. Há caminhos Quick explícitos, valores em prosa e legendas que exigem conferência editorial. O alvo não altera a narrativa.

### `make paper-check`

[Makefile](../Makefile#L114-L115) · `paper-check` · linhas 114–115

```makefile
paper-check:
	$(PYTHON) -m scripts.paper check
```

`scripts/paper.py` → `main` → `checked_files` percorre o grafo de inclusões desde `main.tex`, verifica existência, assinatura dos PDFs, caminhos internos, rótulos, referências, citações e bibliografia, figuras e tabelas usadas, formato A4 de uma coluna e README.

[scripts/paper.py](../scripts/paper.py#L51-L61) · `checked_files` · linhas 51–61

```python
    source = "\n".join(sources)
    labels = Counter(re.findall(r"\\label\{([^}]+)\}", source))
    duplicate = [label for label, n in labels.items() if n > 1]
    if duplicate:
        raise ValueError(f"Rótulos duplicados: {duplicate}")
    missing_refs = set(re.findall(REFERENCES, source)) - labels.keys()
    citations = {key.strip() for group in re.findall(r"\\cite(?:\[[^\]]*\])?\{([^}]+)\}", source)
                 for key in group.split(",")}
    if missing_refs or citations != bibliography:
        raise ValueError(f"Referências cruzadas ausentes: {missing_refs}; citações ausentes: "
                         f"{citations - bibliography}; BibTeX não citado: {bibliography - citations}")
```

A diferença entre conjuntos detecta referências sem destino e chaves bibliográficas órfãs. A execução desta revisão confirmou 36 arquivos, 56 rótulos, sete fontes e 15 figuras PDF. Sem `kpsewhich`, a disponibilidade dos pacotes não foi testada. A saída é o diagnóstico, sem matrizes científicas.

**Uma validação estática prova que o PDF compila?** Não. Ela verifica estrutura. A composição tipográfica depende do compilador e do log.

### `make paper`

[Makefile](../Makefile#L117-L118) · `paper` · linhas 117–118

```makefile
paper:
	$(PYTHON) -m scripts.paper compile
```

`scripts/paper.py` executa a mesma validação antes de `compile_paper`. Precisa das fontes e de pdfLaTeX e BibTeX para gerar PDF.

[scripts/paper.py](../scripts/paper.py#L89-L92) · `compile_paper` · linhas 89–92

```python
    latex, bibtex = which("pdflatex"), which("bibtex")
    if latex is None or bibtex is None:
        print("Compilação não executada: pdfLaTeX e BibTeX são necessários e não estão ambos disponíveis.")
        return
```

[scripts/paper.py](../scripts/paper.py#L100-L110) · `compile_paper` · linhas 100–110

```python
        tex = [latex, "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
        for command in (tex, [bibtex, "main"], tex, tex):
            result = subprocess.run(command, cwd=build, capture_output=True, text=True)
            if result.returncode:
                raise ValueError(result.stdout[-4000:] + result.stderr[-4000:])
        log = (build / "main.log").read_text(encoding="utf-8", errors="replace")
        if re.search(r"undefined|Overfull \\[hv]box", log, re.IGNORECASE):
            issues = [line for line in log.splitlines() if re.search(
                r"undefined|Overfull \\[hv]box", line, re.IGNORECASE)]
            raise ValueError("Pendências de compilação: " + "\n".join(issues))
        copyfile(build / "main.pdf", OUTPUT / "RNA-PID.pdf")
```

A primeira passagem escreve auxiliares, BibTeX resolve referências e outras duas passagens estabilizam numeração. O programa usa cópia temporária e rejeita referências indefinidas ou caixas excedentes no log. O destino previsto é `results/article/RNA-PID.pdf`. Não há esse PDF no conjunto consultado. A execução documentada não compilou por falta de ferramentas. Autoria e docente ainda são espaços reservados.

**O retorno sem erro garante PDF?** A ausência das ferramentas produz mensagem e retorno normal. Confira o arquivo e a mensagem final.

### `make paper-zip`

[Makefile](../Makefile#L120-L121) · `paper-zip` · linhas 120–121

```makefile
paper-zip:
	$(PYTHON) -m scripts.paper zip
```

`scripts/paper.py` → `checked_files` → ramo `zip`. Precisa dos fontes prontos, independentemente de PDF final. O pacote mantém os caminhos relativos.

[scripts/paper.py](../scripts/paper.py#L118-L130) · `main` · linhas 118–130

```python
    files = checked_files()
    if action == "compile":
        compile_paper(files)
    elif action == "zip":
        OUTPUT.mkdir(parents=True, exist_ok=True)
        archive = OUTPUT / "RNA-PID-Overleaf.zip"
        with ZipFile(archive, "w", compression=ZIP_DEFLATED) as package:
            for relative in sorted(files):
                package.write(PAPER / relative, relative.as_posix())
        with ZipFile(archive) as package:
            assert set(package.namelist()) == {path.as_posix() for path in files}
            assert package.testzip() is None
        print(archive.relative_to(ROOT))
```

O conjunto de nomes precisa coincidir com o validado e `testzip` testa integridade. O produto existente é [RNA-PID-Overleaf.zip](../results/article/RNA-PID-Overleaf.zip). No Overleaf o documento principal é `main.tex`, com pdfLaTeX e BibTeX. Os arquivos de figuras estão incluídos. A compilação não requer Python.

**O ZIP inclui os dados para reproduzir o treinamento?** Contém os insumos editoriais. A reprodução científica depende do repositório, dos manifestos e dos ambientes registrados.

## Defesa

### Síntese científica e decisões

|Evidência observada|Conclusão que se pode defender|Limite|
|---|---|---|
|1.000 válidas, 413 acomodadas|A estabilidade de toda a caixa decorre de Routh. O transitório distingue os ganhos.|Planta e janela fixas.|
|Auxiliares 16/18 e $R=0.97277$|A RNA resolve exemplos pequenos com predições fora da dobra.|As dobras compartilham dados e não medem desempenho PID.|
|Iniciais 0,003451 e 0,023410|Há modelos restaurados pela validação para as duas tarefas.|Uma semente por referência.|
|Quick oficial 21/24, melhores médias 0,001859 e 0,045779|Tanh foi favorecida no contraste controlado a dez ocultos.|Só quatro tuplas, vinte épocas, Full e teste oficial incompletos.|
|Integração com três casos|O fluxo chega a métricas e gráficos. A média venceu as redes na regressão e a maioria empatou em acurácia.|Uma única classe observada.|
|Sintonia 0,857920 contra 0,708340|Ordenar candidatos ajudou sob o orçamento usado.|Uma semente, sem busca exaustiva.|
|Imitação 4/4 internas e 1/3 externas|A realimentação neural funcionou melhor no domínio amostrado. A solução linear reproduz o professor.|Sete cenários, sem prova de estabilidade nem robustez física.|

**Decisões para justificar.** Usar ganhos disponíveis antes da simulação dá utilidade à triagem. O regime analítico evita avaliar uma curva lenta contra um destino falso. A regra de adequação diferencia desempenho onde a estabilidade é constante. A separação por IDs e o ajuste no treino protegem o protocolo. A repetição com sementes compartilhadas permite contrastes pareados. A referência linear testa se a não linearidade agrega valor quando a própria engenharia de atributos já explicita a lei de controle.

### Ressalvas para citar com precisão

1. **Independência da integração.** Na legenda de `tab:protocols` em `sections/methodology.tex`, “base independente” precisa de qualificação. Os arquivos são separados, porém os ganhos Quick reproduzem o prefixo oficial. Pelos dois `splits.csv`, as trincas de `full-0002`, `full-0006`, `full-0011` e `full-0016` estão no teste oficial. A primeira também está no teste Quick e as outras três no treino Quick. Os ajustes oficiais continuam separados pelo manifesto oficial. A integração não deve orientar a seleção oficial nem ser apresentada como validação externa.
2. **Full.** O artigo e a auditoria histórica registram a pendência. Os 171 IDs locais de regressão correspondem a especificações da grade atual. O acervo documenta execução parcial. O resultado consolidado continua pendente.
3. **IAE do teste negativo.** Em `sections/control_application.tex` e `docs/neural-controller.md` aparece 3,426010. `results/neural-controller/test-metrics.csv`, linha com `test-07` e `RNA`, contém 3,426012265973516. A seis casas o valor atual é 3,426012. A pequena diferença não altera a conclusão e sua causa não está estabelecida.
4. **Constantes editoriais.** O professor em `REFERENCE_GAINS` coincide com `pid-00398` em `best.csv`. A ligação é manual. `scripts/paper_assets.py`, função `tables`, linhas 88–94, imprime o limite linear $<10^{-28}$ literalmente. A conferência no CSV dá médias de aproximadamente $1.59\cdot10^{-29}$ dentro e $1.33\cdot10^{-29}$ fora. A indicação está correta para estes dados. O mesmo cuidado vale para a frase fixa de três falhas.
5. **Disponibilidade.** `docs/audit.md` antecede a exportação descrita em `docs/progress.md`. O ZIP existe. A compilação local não está comprovada. Os gráficos em `results/` e os dados derivados são arquivos locais de execução e podem faltar em outra cópia do projeto.

### Glossário

|Termo|Significado operacional|
|---|---|
|Planta e malha|Processo físico modelado e conexão que devolve sua saída ao controlador.|
|Polo e ganho DC|Raiz do denominador e razão estática no limite de frequência zero.|
|Transitório e regime|Evolução após a mudança e comportamento limite.|
|Censura|Evento cujo instante não foi observado até o fim da janela.|
|Atributo, alvo, predição|Informação disponível, resposta desejada e estimativa da rede.|
|One-hot|Vetor binário com uma posição ativa.|
|Feedforward|Processamento da entrada até a saída sem ciclos internos.|
|Bias e potencial|Deslocamento treinável e valor antes da ativação.|
|Saturação|Região em que grandes variações de potencial alteram pouco a saída.|
|Jacobiano|Matriz das derivadas de cada saída em relação a cada entrada.|
|Gradiente e delta|Derivadas da perda pelos parâmetros e pelos potenciais, respectivamente, na retropropagação.|
|SGD e momento|Atualização estocástica e memória do passo anterior.|
|Época e paciência|Passagem pelo treino e número tolerado de épocas sem melhora.|
|Baseline|Referência simples para quantificar o benefício do modelo.|
|Checkpoint|Registro recuperável de uma tentativa da grade.|
|Generalização e extrapolação|Desempenho em casos inéditos e, em particular, fora da faixa conhecida.|
|ZOH|Retenção da ação constante entre instantes discretos.|

### Dicionário matemático

|Símbolos|Variáveis ou dimensão|Leitura|
|---|---|---|
|$s,t,j$|`time`, índices|Frequência complexa, tempo e posição na grade.|
|$G(s),C(s),T(s)$|`plant`, `controller`, `system`|Planta, PID ideal e malha.|
|$K_p,K_i,K_d$|`kp, ki, kd`|Ganhos em ordem de entrada.|
|$a,b,c,p$|coeficientes, `poles`|Cúbico e suas raízes.|
|$r,y,u,e$|`reference, output, action, error`|Meta, medição, comando e diferença.|
|$y_\infty,t_r,t_s,M_p$|`steady_state_value, rise_time, settling_time, overshoot_percent`|Regime e métricas temporais.|
|$m_i,w_i,J,S$|`normalized, weights, quality_cost, quality_score`|Métrica, peso, custo e escore.|
|$\bar x,\sigma$|`offset, scale` em Z-score|Média e desvio populacional do treino.|
|$B,n,h,m$|lote, `input_size, hidden_size, output_size`|Dimensões da rede.|
|$X,Y,\hat Y$|`inputs, targets, output`|$(B,n),(B,m),(B,m)$.|
|$W_h,b_h,W_o,b_o$|`hidden_weights, hidden_bias, output_weights, output_bias`|$(n,h),(h,),(h,m),(m,)$.|
|$Z_h,A_h,Z_o$|`hidden_potential, hidden_activation, output_potential` do cache|Potenciais e saída oculta.|
|$f_h,f_o,p$|funções dos dicionários e vetor softmax|Não linearidades e distribuição prevista.|
|$L,E,G$|`mean_squared_error, residual, prediction_gradient`|Perda, diferença e derivada pela previsão.|
|$\Delta_o,\Delta_h$|`delta_out, delta_hidden`|$(B,m),(B,h)$.|
|$\theta,\nabla L,v_t$|`parameter, gradient, delta`|Parâmetro, sensibilidade e incremento.|
|$\eta,\mu,P,T_{\max},t_\star$|`learning_rate, momentum, patience, max_epochs, best_epoch`|Passo, memória e critérios temporais.|
|$\epsilon$|`epsilon` em verificação ou `tolerance` em treino|Perturbação local ou limite de MSE conforme contexto.|
|$N,R,R^2_{\rm det}$|contagem, `r, r2`|Amostras, correlação e determinação.|
|$C_{ij},T_k,S_k,P_k$|`confusion, true_positive, support, predicted`|Matriz, acertos, reais e previstos por classe.|
|$x_k,A_d,B_d,h$|`state, ad, bd, step`|Estado, transição, entrada e período discreto.|
|$I_k,D_k,\alpha,\tau$|`integral, derivative, alpha, filter_time`|Memória, derivada filtrada, retenção e constante de tempo.|

### Quinze trechos para demonstrar, em ordem de exposição

Esta tabela também localiza cada equação nas funções Python. As linhas remetem aos blocos transcritos nas seções anteriores ou ao intervalo que os contém.

|Nº|Equação ou decisão|Arquivo, linhas e função|O que apontar|
|---|---|---|---|
|1|$T=CG/(1+CG)$|`src/pid/simulation.py` 14–30, `build_plant`, `build_controller`, `build_closed_loop`|Ordem dos coeficientes e sinal.|
|2|$t_r,t_s,M_p,IAE$|`src/pid/metrics.py` 106–142, `calculate_metrics`|Última saída da banda e erro integrado.|
|3|$K\mapsto y(t)$|`src/pid/dataset.py` 73–99, `generate_dataset`|ID e curva permanecem alinhados.|
|4|$S=1/(1+J)$|`src/preprocessing/supervised.py` 130–153, `prepare_supervised`|Máscara de treino e conjunção da classe.|
|5|$f(xw+b)$|`src/rna/neuron.py` 85–87, `forward`|Diferença entre soma e potencial.|
|6|$A_h,\hat Y$|`src/rna/feedforward.py` 106–110, `FeedforwardNetwork._forward`|Cache e orientação das matrizes.|
|7|$2E/(Bm)$|`src/rna/backpropagation.py` 45–53, `mean_squared_error`, `mse_derivative`|Divisor inclui saídas.|
|8|$\Delta_o$|`src/rna/backpropagation.py` 63–66, `output_deltas`|Projeção da softmax.|
|9|$\Delta_h,\nabla W,\nabla b$|`src/rna/backpropagation.py` 69–84, `hidden_deltas`, `weight_gradients`, `bias_gradients`|Transpostas e soma das linhas.|
|10|$v_t=-\eta g+\mu v_{t-1}$|`src/rna/training.py` 64–65, `momentum_update`|Sinal e memória.|
|11|$t_\star$|`src/rna/training.py` 128–157, `train`|SGD, melhor cópia e restauração.|
|12|Diferença central|`src/rna/backpropagation.py` 125–148, `check_gradients`|Perturbação reversível.|
|13|$\bar L$ e desvio|`src/evaluation/benchmark.py` 139–154, `summarize`|Filtrar três sementes completas.|
|14|$\hat S\to S$|`src/pid/optimization.py` 96–128, `optimize_pid`|Triagem seguida de confirmação.|
|15|$x_{k+1}=A_dx_k+B_du_k$|`src/pid/neural_controller.py` 95–111, `simulate_controller`|A linha que aplica a política à planta.|

### Comandos, entradas e saídas em uma página

Os nomes na primeira coluna são alvos de `make`. `D` representa `data/processed/` e `R` representa `results/`. A barra entre opções indica alternativas.

|Alvo|Entrada necessária|Saída principal|
|---|---|---|
|`install`|Python 3.14 e requirements|Ambiente com dependências|
|`check`|Ambiente|Versões e diagnósticos|
|`inspect-data`|Quatro TXT|R/data-inspection|
|`simulate-pid`|Ganhos e semente|R/pid|
|`dataset-quick`|20 sorteios|D/quick e R/pid-dataset/quick|
|`dataset`|1.000 sorteios|D/pid_dataset.csv, D/pid_curves.npz e gráficos|
|`preprocess`|CSV do modo|D/[quick/]supervised e R/pid-preprocess|
|`neuron`|dados_00|D/neuron e R/neuron|
|`supervised-1`|supervisionado_1|R/examples/supervised-1|
|`supervised-2`|supervisionado_2|R/examples/supervised-2|
|`unsupervised`|nao_supervisionado|R/examples/unsupervised|
|`examples`|Quatro TXT|Quatro ramos auxiliares|
|`train-regression`|Ganhos Z e escore|R/pid-training/regression|
|`train-classification`|Ganhos Z e one-hot|R/pid-training/classification|
|`train`|Pré-processamento|Ambos os treinos iniciais|
|`benchmark-quick`|Pré-processamento|R/pid-benchmark/quick ou ramo smoke|
|`benchmark`|Pré-processamento oficial|R/pid-benchmark/full, parcial|
|`evaluate`|Grade compatível e teste|R/pid-evaluation ou R/pid-evaluation-smoke|
|`compare`|runs.csv|R/pid-comparison ou ramo smoke|
|`plots`|Comparação e avaliações disponíveis|PNG e PDF|
|`optimize-pid`|Regressor inicial e metadados|R/pid-optimization|
|`neural-controller`|Professor fixo e cenários|D/neural-controller e R/neural-controller|
|`test`|Suíte e dados aplicáveis|Relatório pytest|
|`app`|Streamlit e módulos|Servidor local|
|`paper-assets`|Dados e resultados salvos|docs/overleaf/images e tables|
|`paper-check`|Projeto LaTeX|Diagnóstico estático|
|`paper`|Projeto e compiladores|R/article/RNA-PID.pdf se compilado|
|`paper-zip`|Projeto validado|R/article/RNA-PID-Overleaf.zip|

### Simulado oral com 45 perguntas

#### Controle e banco

1. **O que a Laplace simplifica?** Sob repouso inicial troca derivadas por potências de $s$, permitindo compor blocos por álgebra.
2. **Como reconhecer realimentação negativa no denominador?** Ao substituir $e=r-y$, o termo $GCY$ passa para a esquerda somando a $Y$.
3. **O PID isolado é assintoticamente estável?** O ideal tem integrador em zero. A prova trata da malha fechada nominal.
4. **Qual é o pior caso de Routh?** Menores $K_p,K_d$ e maior $K_i$. A margem algébrica $ab-c$ ainda vale 7,85.
5. **Por que o ganho DC é unitário?** Em zero restam termos iguais $K_i$ com $K_i>0$. A estabilidade permite usar o valor final.
6. **Pode haver pico sem overshoot?** Sim. Em `full-0001` o máximo observado fica abaixo de 1.
7. **O que significa acomodação aos seis segundos exatos?** A última amostra pode ser a primeira após a última violação. Não há observações posteriores para confirmar permanência.
8. **Como a interpolação melhora a subida?** Estima a fração do intervalo necessária para cruzar o nível, reduzindo a quantização temporal.
9. **Por que registrar ITAE se ele não entra no custo?** Permite analisar erros tardios sem alterar a regra de rotulagem.
10. **Que dado ocupa mais espaço?** As 60.001.000 amplitudes float64. Um eixo compartilhado evita mil cópias de tempo.
11. **Por que penalizar em vez de excluir as lentas?** Excluir 587 curvas alteraria o domínio aprendido. A censura conserva informação de mau desempenho com uma convenção explícita.
12. **A mediana garante classes equilibradas?** A exigência adicional de acomodação reduz os adequados a 257 dos 700 de treino.
13. **Qual o preço do truncamento?** Duas medições além do máximo de treino recebem a mesma parcela de custo, perdendo ordenação nesse extremo.
14. **Por que não usar o escore diretamente como entrada?** Seria fornecer ao modelo a resposta desejada e exigir simulação prévia.

#### Rede e aprendizagem

15. **Qual a unidade de uma coluna de $W_h$?** É o conjunto de pesos das $n$ entradas que chegam ao mesmo neurônio oculto.
16. **O que ocorre se todos os ocultos começarem idênticos?** Com conexões simétricas recebem gradientes iguais e deixam de explorar representações diferentes.
17. **Qual o limite Xavier para 3–10?** $\sqrt{6/13}\approx0.6794$. A camada 10–1 calcula outro limite, $\sqrt{6/11}$.
18. **Como explicar broadcasting?** O vetor de dez vieses é somado a cada linha de dez potenciais sem exigir dez novos parâmetros por amostra.
19. **Por que armazenar potenciais?** As derivadas recebem os valores anteriores à ativação, úteis para preservar precisão na saturação.
20. **Qual a diferença entre linear e afim?** $XW+b$ é afim. A ativação linear preserva esse potencial. A rede completa pode ser não linear pela oculta.
21. **Por que não usar uma softmax de uma saída?** Sua razão seria sempre 1 e o gradiente seria zero.
22. **O máximo subtraído altera o vencedor?** Não. O mesmo fator cancela no numerador e denominador e a ordem é preservada.
23. **Por que o jacobiano tem termos fora da diagonal?** Cada logit participa do denominador de todas as probabilidades.
24. **Por que a soma dos deltas softmax é zero?** Ao somar $p_j(G_j-p^\top G)$ aparece $p^\top G-(p^\top G)\sum p_j=0$.
25. **Qual o erro de usar $p-Y$ diretamente nos logits?** Omitiria a derivada acoplada da softmax aplicada à perda quadrática.
26. **Qual o erro de atualizar $W_o$ antes de calcular $\Delta_h$?** A volta passaria a usar parâmetros diferentes daqueles que geraram o cache.
27. **Por que transpor $W_o$?** A volta agrega contribuições das $m$ saídas para cada um dos $h$ ocultos. A dimensão interna deve ser $m$.
28. **Por que somar deltas de bias?** Um único bias afeta todas as linhas com derivada local 1. A média já entrou na perda.
29. **Quantos passos numa época oficial inicial?** 700 atualizações. A medição da época zero não atualiza pesos.
30. **Como distinguir momento de taxa de aprendizagem?** A taxa escala a informação nova e o momento preserva parte do deslocamento anterior.
31. **Se a primeira atualização tem momento zero, por que testá-la duas vezes?** Só a segunda revela se a memória foi efetivamente transportada.
32. **Como reconhecer divergência registrada?** Na regressão Quick ID 4 os três registros indicam overflow em `matmul`. Parar por paciência tem outra causa.
33. **Por que aceitar a época zero?** Um treinamento que só piora a validação não deve eliminar a melhor solução inicial observada.
34. **Por que não aprender com diferenças finitas?** Exigiria duas perdas por coordenada a cada passo. A retropropagação reutiliza os intermediários em uma volta.

#### Evidência e limites

35. **O que distingue as dobras auxiliares do PID?** Nos TXT cada amostra é retida uma vez. O PID mantém uma divisão fixa para comparar configurações.
36. **Repetir sementes mede incerteza sobre novas plantas?** Mede variação do ajuste na mesma planta e divisão. Não há sorteio de plantas.
37. **Como provar que o Quick não é um fatorial?** Há quatro tuplas específicas em vez das 90 combinações possíveis do Full.
38. **A semente com menor erro deve ir sozinha ao teste?** O protocolo preserva as três repetições da configuração vencedora, evitando escolher uma execução excepcional.
39. **Por que o baseline pode ter determinação negativa?** A média ajustada no treino difere da média do teste usada no denominador da comparação.
40. **Qual o problema com a acurácia de 100%?** Os três alvos são inadequados. A política de sempre prever essa classe também acerta tudo.
41. **O que significa precisão indefinida?** Nenhuma previsão da classe fornece denominador para estimar a fração correta.
42. **A sintonia dispensa simulação?** Não. O nono candidato na previsão superou o primeiro após simulação.
43. **Como uma feedforward atua num sistema com memória?** A malha mantém integral, derivada filtrada e estado externamente e fornece o vetor atualizado a cada passo.
44. **Por que comparar com mínimos quadrados?** O professor é linear nas três características. Uma solução simples recupera a ação e estabelece uma referência exigente.
45. **Qual seria a próxima evidência científica necessária?** Concluir a grade, congelar configurações por validação e avaliar as três sementes e os baselines no teste oficial. Na malha neural, ampliar cenários e analisar estabilidade separadamente.

### Prioridades para a apresentação

1. **No quadro**, derive o cúbico, a desigualdade de Routh e o contraste entre regime e acomodação. Mostre `full-0001` para ligar a dinâmica ao alvo.
2. **No código**, faça a ida 2–2–1 e volte dos logits aos biases. Diga em voz alta as dimensões, o divisor do MSE e o sinal do incremento.
3. **Nos resultados**, identifique banco, partição, orçamento e quantidade de sementes antes de citar qualquer valor. Explique por que a matriz de três exemplos é insuficiente.
4. **Na conclusão**, aponte quem calcula $u_k$ em cada experimento e mostre `test-07`. Termine com o que permanece sem medição ou demonstração.

