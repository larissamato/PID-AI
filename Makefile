PYTHON ?= .venv/bin/python
PID_SEED ?= 42
PID_EXTENDED_HORIZON ?= 80
PREPROCESS_MODE ?= full
PREPROCESS_SEED ?= 42
ADEQUATE_PERCENTILE ?= 50
EXAMPLES_SEED ?= 42
TRAIN_NETWORK_SEED ?= 42
TRAIN_SHUFFLE_SEED ?= 42
TRAIN_MAX_EPOCHS ?= 1000
TRAIN_PATIENCE ?= 40
TRAIN_DATA_MODE ?= full
BENCHMARK_MODE ?= quick
BENCHMARK_DATA_MODE ?= full
EVALUATE_DATA_MODE ?= full
OPTIMIZE_SEED ?= 2027
OPTIMIZE_CANDIDATES ?= 1000
OPTIMIZE_BUDGET ?= 10
NEURAL_CONTROLLER_SEED ?= 2028
APP_ADDRESS ?= 127.0.0.1
APP_PORT ?= 8501

.PHONY: install check test inspect-data simulate-pid dataset-quick dataset preprocess neuron supervised-1 supervised-2 unsupervised examples train train-regression train-classification benchmark-quick benchmark evaluate compare plots optimize-pid neural-controller app paper-assets paper-check paper paper-zip

install:
	$(PYTHON) -m pip install -r requirements.txt

check:
	$(PYTHON) -c 'import sys; assert sys.version_info[:2] == (3, 14), sys.version; print(sys.version.split()[0])'
	$(PYTHON) -m pip --disable-pip-version-check --no-cache-dir check
	MPLBACKEND=Agg $(PYTHON) -c 'from importlib import import_module; from importlib.metadata import version; names = "numpy scipy control pandas matplotlib seaborn plotly streamlit pytest".split(); [print(name, version(import_module(name).__name__)) for name in names]'

test:
	$(PYTHON) -m pytest

inspect-data:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.inspect_data

simulate-pid:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.simulate_pid \
		--seed $(PID_SEED) --extended-horizon $(PID_EXTENDED_HORIZON)

dataset-quick dataset:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.generate_dataset \
		--mode $(if $(filter dataset-quick,$@),quick,full) --seed $(PID_SEED)

preprocess:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.preprocess_dataset \
		--mode $(PREPROCESS_MODE) --seed $(PREPROCESS_SEED) \
		--adequate-percentile $(ADEQUATE_PERCENTILE)

neuron:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.demo_neuron

supervised-1 supervised-2:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.supervised_examples $@ --seed $(EXAMPLES_SEED)

unsupervised:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.unsupervised_example

examples: neuron supervised-1 supervised-2 unsupervised

train: train-regression train-classification

train-regression train-classification:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.train_models \
		$(patsubst train-%,%,$@) --network-seed $(TRAIN_NETWORK_SEED) \
		--shuffle-seed $(TRAIN_SHUFFLE_SEED) --max-epochs $(TRAIN_MAX_EPOCHS) \
		--patience $(TRAIN_PATIENCE) --data-mode $(TRAIN_DATA_MODE)

benchmark-quick benchmark:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.benchmark \
		--mode $(if $(filter benchmark-quick,$@),quick,full) --data-mode $(BENCHMARK_DATA_MODE)

evaluate:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.evaluate_models --data-mode $(EVALUATE_DATA_MODE)

compare:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.compare_models --mode $(BENCHMARK_MODE) --data-mode $(BENCHMARK_DATA_MODE)

plots: compare
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.evaluate_models --plots-only --data-mode $(BENCHMARK_DATA_MODE)

optimize-pid:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.optimize_pid \
		--seed $(OPTIMIZE_SEED) --candidates $(OPTIMIZE_CANDIDATES) --budget $(OPTIMIZE_BUDGET)

neural-controller:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.neural_controller \
		--seed $(NEURAL_CONTROLLER_SEED)

app:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m streamlit run app.py \
		--server.address $(APP_ADDRESS) --server.port $(APP_PORT) --server.headless true

paper-assets:
	mkdir -p results/.matplotlib
	MPLBACKEND=Agg MPLCONFIGDIR=results/.matplotlib $(PYTHON) -m scripts.paper_assets

paper-check:
	$(PYTHON) -m scripts.paper check

paper:
	$(PYTHON) -m scripts.paper compile

paper-zip:
	$(PYTHON) -m scripts.paper zip
