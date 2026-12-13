# RNA-PID Lab

Projeto acadêmico da disciplina de Inteligência Artificial do IFG.

- Use Python. O arquivo `data/raw/PID.m` é referência e não deve ser executado como dependência. Não adote MATLAB, GNU Octave ou Simulink.
- Preserve `docs/enunciado.pdf` e todos os arquivos em `data/raw/` byte a byte. Grave dados derivados em `data/processed/` e saídas experimentais em `results/`.
- Implemente a RNA feedforward, a retropropagação do erro e a atualização com momento manualmente em NumPy. Não use TensorFlow, PyTorch, Keras, MLPClassifier, MLPRegressor ou outras redes prontas.
- Use SciPy para cálculos científicos, Python Control para sistemas de controle e Pandas para dados. Use Matplotlib, Seaborn e Plotly nas visualizações, Streamlit na interface, pytest nos testes e Makefile na automação.
- Receba sementes configuráveis na amostragem do PID, na divisão dos dados e no treinamento. Registre sementes, configuração, versões, critérios de rotulagem e divisão do dataset em cada experimento.
- Ajuste transformações e selecione modelos com dados de treino e validação. Reserve o teste para a avaliação final. Identifique os resultados executados e nunca invente valores experimentais.
- Mantenha simulação, preparação dos dados, RNA, avaliação e visualização em módulos testáveis, com regras de domínio fora da interface. Justifique qualquer ampliação de escopo.
- Consulte a matriz em `docs/requirements.md` antes de implementar e registre o andamento e as verificações em `docs/progress.md`.
