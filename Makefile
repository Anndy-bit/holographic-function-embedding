# HFE — Holographic Function Embedding
# Complete workflow from holographization to inference benchmarks

.PHONY: help holographize infer evaluate all clean test

VENV = .venv
PYTHON = $(VENV)/bin/python
PIP = $(VENV)/bin/pip

MODEL ?= Qwen/Qwen2.5-7B-Instruct
D ?= 1048576
CONFIG ?= experiments/configs/standard.yaml
DEVICE ?= cuda:0

help:
	@echo "HFE — Holographic Function Embedding Pipeline"
	@echo ""
	@echo "Usage:"
	@echo "  make venv              Create virtual environment"
	@echo "  make holographize      Build hologram from trained LLM (offline)"
	@echo "  make infer             Run HFE inference"
	@echo "  make evaluate          Compare HFE output vs original model"
	@echo "  make all               Full pipeline"
	@echo "  make test              Run unit tests"
	@echo ""
	@echo "Variables:"
	@echo "  MODEL                  Source LLM (default: Qwen/Qwen2.5-7B-Instruct)"
	@echo "  D                      Phase space dimension (default: 2^20 = 1048576)"
	@echo "  CONFIG                 YAML config"

venv:
	@if [ ! -d $(VENV) ]; then \
		python3 -m venv $(VENV); \
		$(PIP) install --upgrade pip; \
		$(PIP) install -r requirements.txt; \
	fi

_ensure_venv:
	@if [ ! -d $(VENV) ]; then \
		echo "[Error] venv not found. Run: make venv"; exit 1; \
	fi

holographize: _ensure_venv
	@echo "[HFE] Building hologram from $(MODEL)..."
	$(PYTHON) -m src.holographizer.extract \
		--model $(MODEL) \
		--phase-dim $(D) \
		--output ./holograms/

infer: _ensure_venv
	@echo "[HFE] Running inference via hologram..."
	$(PYTHON) -m src.inference.engine \
		--hologram ./holograms/ \
		--device $(DEVICE)

evaluate: _ensure_venv
	@echo "[HFE] Evaluating fidelity vs original model..."
	$(PYTHON) -m src.evaluation.benchmarks \
		--hologram ./holograms/ \
		--model $(MODEL)

all: venv holographize evaluate
	@echo "[HFE] Full pipeline complete."

test: _ensure_venv
	$(VENV)/bin/pytest tests/ -v --tb=short

clean:
	rm -rf ./holograms/ ./experiments/results/*.csv ./checkpoints/