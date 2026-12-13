# Interface Streamlit

Execute `make app` a partir da raiz do projeto e abra `http://127.0.0.1:8501`. Para trocar a porta, use `make app APP_PORT=8513`. A aplicação é local por padrão. A navegação da barra lateral dá acesso às nove páginas.

| Página | Funcionalidades |
| --- | --- |
| Visão geral | Objetivo acadêmico, organização dos módulos, fluxo e disponibilidade dos artefatos |
| Datasets | Originais, histogramas, correlações, geração Quick ou Full, escalas e manifesto das partições |
| Simulação PID | Controle dos ganhos, curvas sobrepostas, pico, acomodação, polos e exportação da figura científica |
| Neurônio artificial | Entradas, pesos, bias, soma ponderada, potencial, ativações e derivadas |
| Rede neural | Diagrama, dimensões, demonstração do forward e inspeção dos gradientes. Aceita modelos locais e NPZ exportados |
| Treinamento | Dados PID ou auxiliares, hiperparâmetros, acompanhamento por época e download do modelo da sessão |
| Benchmark | Grade Quick ou Full, filtros, progresso, histórico, gráfico de validação e ranking |
| Resultados | Avaliação final quando disponível, resultados auxiliares, observações versus predições, matrizes e exportações |
| Comparação de controladores | Sintonia assistida e trajetórias do PID, da referência linear e do controlador neural |

Os cálculos da interface chamam os módulos existentes. Plotly exibe curvas, diagramas e gráficos interativos. Os gráficos científicos são gerados pelo Matplotlib ou carregados dos artefatos exportados pelo projeto.

A geração, o pré-processamento e o benchmark só começam quando o botão correspondente é acionado. Eles executam em subprocessos e exibem mensagens, andamento e códigos de erro. Após a operação, recarregue a página para ler a tabela atualizada. O modo Full de benchmark pode durar horas. O treinamento interativo atualiza o progresso por época e preserva seu modelo e histórico na sessão para download.

As tabelas salvas mostram o caminho e a data do arquivo. O cache de CSV inclui o horário de modificação e o tamanho, e a simulação PID é cacheada pelos ganhos. Grupos de benchmark filtrados na interface usam uma pasta própria. O treinamento interativo mantém resultados separados dos modelos oficiais e usa o manifesto do PID, ou a primeira dobra do protocolo auxiliar como validação de demonstração. A avaliação final depende dos artefatos do benchmark Full e é apresentada somente quando seus arquivos existem.

O projeto pressupõe os materiais originais em `data/raw/`. Os artefatos de etapas anteriores podem ser gerados pelos comandos do README. Um resultado ausente aparece como pendente ou indisponível.
