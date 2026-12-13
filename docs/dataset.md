# Dataset principal do PID

Cada exemplar usa uma trinca independente sorteada com `numpy.random.default_rng(seed)`. Os ganhos seguem distribuições uniformes dentro de Kp ∈ [0,5; 50], Ki ∈ [0,2; 10] e Kd ∈ [0,1; 5]. Os dois modos usam semente padrão 42, alterável por `PID_SEED`. Com a mesma semente e versão do ambiente, as 20 trincas do Quick correspondem ao prefixo das trincas do Full.

| Comando | Exemplares | CSV | Arquivo de curvas |
| --- | ---: | --- | --- |
| `make dataset-quick` | 20 | `data/processed/quick/pid_dataset.csv` | `data/processed/quick/pid_curves.npz` |
| `make dataset` | 1.000 | `data/processed/pid_dataset.csv` | `data/processed/pid_curves.npz` |

Use, por exemplo, `make dataset-quick PID_SEED=123`. Cada modo grava gráficos em sua própria pasta dentro de `results/pid-dataset/`. Os gráficos incluem histogramas de ganhos e métricas, correlações de Pearson das colunas com variação e as primeiras quatro respostas bem-sucedidas. Colunas praticamente constantes são representadas com um único intervalo no histograma e omitidas das correlações.

## CSV

- `sample_id` identifica o exemplar e inclui o modo. `seed`, `kp`, `ki` e `kd` registram a configuração.
- As colunas de métricas seguem as definições em [Matemática](mathematics.md#resposta-ao-degrau). A mesma janela de 0 a 6 s é usada para todos os exemplares e inclui os cruzamentos de 1%, 10% e 90%. As métricas em horizonte estendido ficam fora do banco principal para manter a comparabilidade.
- `pole_1_real`, `pole_1_imag` e equivalentes dos outros dois polos registram os três polos em ordem lexicográfica por parte real e imaginária. `stable` registra a estabilidade assintótica.
- `settling_status` pode ser `settled`, `not_settled` ou `unavailable`. `settled_within_6s` registra verdadeiro ou falso quando essa avaliação foi possível. Os valores indisponíveis ficam em branco, como o tempo de acomodação de uma curva que não acomodou.
- `numerical_failure` registra o tipo e a mensagem de uma falha numérica. O exemplar mantém seu identificador, seus ganhos, sua posição na tabela e os polos e a estabilidade caso tenham sido calculados antes da falha. A curva correspondente contém somente NaN.

O banco contém dados de simulação. A [preparação supervisionada](preprocessing.md) documenta as entradas da RNA, o critério de qualidade e os alvos.

## NPZ e uso de memória

O membro `time` é um vetor compartilhado com 60.001 instantes em segundos, de 0 a 6 s. O membro `responses` é uma matriz `float64` com uma linha por exemplar, na ordem de `sample_ids` e do CSV. O NPZ também registra modo, semente e versões de NumPy, SciPy e Python Control. Abra o arquivo com `numpy.load(..., allow_pickle=False)`. Confira modo, semente e alinhamento dos identificadores ao combinar o CSV e o NPZ.

A geração simula e mede uma curva por vez e grava a matriz em um arquivo mapeado em disco, compactado ao final. No modo Full, a matriz temporária ocupa cerca de 458 MiB, além do espaço para o NPZ durante a compactação. A leitura do membro `responses` pelo NumPy descompacta a matriz inteira. A tabela, os metadados e o vetor `time` podem ser lidos separadamente.
