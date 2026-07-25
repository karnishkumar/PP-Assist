# PP-Assist developer entry points. Thin wrappers over the documented commands,
# so `make <thing>` and the README's shell snippets never drift apart.
#
# PYTHON is the project virtualenv interpreter (created by `make setup`). BOOTSTRAP
# is a hint for which interpreter builds that venv -- `make setup` auto-detects a
# usable Python 3.11-3.13, but you can force one: `make setup BOOTSTRAP=python3.12`
# (or SETUP_PYTHON=/full/path ./setup.sh). Newcomers: just run `make quickstart`.

# Windows puts the venv interpreter under Scripts\ and has no ./*.sh launchers,
# so the wrapper targets point at the PowerShell mirrors instead. $(OS) is set to
# Windows_NT by Windows itself and is unset everywhere else, so the POSIX branch
# -- and therefore the macOS/Linux behaviour this file already had -- is
# untouched. GNU make is not installed by default on Windows; the supported entry
# point there is setup.bat / start.bat, and these targets are for a developer who
# has make (scoop, choco, or Git for Windows).
ifeq ($(OS),Windows_NT)
PYTHON := .venv/Scripts/python.exe
PWSH := powershell -NoProfile -ExecutionPolicy Bypass -File
SETUP_CMD := $(PWSH) setup.ps1
START_CMD := $(PWSH) start.ps1
DOCTOR_CMD := $(PWSH) scripts/doctor.ps1
OLLAMA_CMD := $(PWSH) scripts/setup_ollama.ps1
BACKEND_CMD := $(PWSH) scripts/run_backend.ps1
FRONTEND_CMD := $(PWSH) scripts/run_frontend.ps1
TEST_CMD := $(PWSH) scripts/test.ps1
# setup.ps1 auto-detects a supported Python and takes SETUP_PYTHON from the
# environment; there is no POSIX-style `VAR=x cmd` prefix in cmd.exe, so the
# Windows arm relies on the auto-detection rather than inventing a syntax.
SETUP_WITH_BOOTSTRAP := $(SETUP_CMD)
else
PYTHON := .venv/bin/python
SETUP_CMD := ./setup.sh
START_CMD := ./start.sh
DOCTOR_CMD := ./scripts/doctor.sh
OLLAMA_CMD := ./scripts/setup_ollama.sh
BACKEND_CMD := ./scripts/run_backend.sh
FRONTEND_CMD := ./scripts/run_frontend.sh
TEST_CMD := ./scripts/test.sh
SETUP_WITH_BOOTSTRAP := SETUP_PYTHON="$(BOOTSTRAP)" ./setup.sh
endif

BOOTSTRAP := python3.12

TRAIN := 500
TEST := 150

.PHONY: help quickstart setup start doctor ollama setup-train gen-data run-backend run-frontend \
        eval calibration pareto compare ablation adversarial errors limitations test lint study \
        study-qual train eval-model enron-eval clean

help: ## Show this help.
	@echo "PP-Assist -- make targets:"
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) \
		| sed -E 's/^([a-zA-Z_-]+):.*## /  \1\t/' \
		| expand -t 16

quickstart: ## New here? Run this, then `make start`. Installs everything (one command).
	$(SETUP_CMD)

setup: ## Install everything: venv + pinned deps + package + spaCy model (auto-picks Python).
	$(SETUP_WITH_BOOTSTRAP)

start: ## Start the API and the web interface together, and open the browser.
	$(START_CMD)

doctor: ## Check that everything is ready and print how to fix anything that isn't.
	$(DOCTOR_CMD)

ollama: ## Set up a free local LLM: install/start Ollama, pull the model, switch .env.
	$(OLLAMA_CMD)

setup-train: ## Install the OPTIONAL training extras (torch/transformers/...) for the custom detector.
	$(PYTHON) -m pip install -r requirements-train.txt
	@echo "training extras installed. Next: make train"

gen-data: ## Regenerate the synthetic corpus (byte-identical for a given SEED).
	$(PYTHON) -m ppassist.data_gen.build_dataset --train $(TRAIN) --test $(TEST)

run-backend: ## Serve the FastAPI backend on 127.0.0.1:8000 (auto-reload).
	$(BACKEND_CMD)

run-frontend: ## Serve the React interface on 127.0.0.1:5173 (needs the backend).
	$(FRONTEND_CMD)

eval: ## Run all eight evaluations -> eval/results/ (CSVs, figures, summary.md).
	$(PYTHON) -m eval.run_all

errors: ## Sort every detection error into a labelled failure taxonomy -> eval/results/.
	$(PYTHON) -m eval.error_analysis

limitations: ## Write eval/results/limitations.md from whatever the other runs measured.
	$(PYTHON) -m eval.limitations

calibration: ## Calibrate the risk meter: reliability diagram, ECE, Brier -> eval/results/.
	$(PYTHON) -m eval.calibration

pareto: ## Sweep sanitisation policies for the privacy-utility frontier -> eval/results/.
	$(PYTHON) -m eval.pareto

compare: ## Compare baselines B0-B4 (detection F1, leakage, utility) with bootstrap CIs -> eval/results/.
	$(PYTHON) -m eval.compare_all

ablation: ## Ablate detection layers and the co-occurrence multiplier -> eval/results/.
	$(PYTHON) -m eval.ablation

adversarial: ## Probe detection robustness under obfuscation (F1 degradation per attack) -> eval/results/.
	$(PYTHON) -m eval.adversarial

test: ## Run the whole gate: ruff + mypy + pytest + frontend typecheck/vitest.
	$(TEST_CMD)

lint: ## Static checks only: ruff + mypy --strict.
	$(PYTHON) -m ruff check .
	$(PYTHON) -m mypy

study: ## Analyse the usability study: descriptives, paired stats, themes, synthesis JSON.
	$(PYTHON) scripts/analyze_study.py

study-qual: ## Create an EMPTY thematic-coding workspace (no codes, no themes) for the interviews.
	$(PYTHON) scripts/analyze_study.py --init-qual data/study_qualitative

train: ## Fine-tune the custom sensitive-span detector (needs setup-train; downloads a base model).
	$(PYTHON) -m ppassist.model_training.train

eval-model: ## Evaluate the trained detector -> eval/results/ (metrics CSV, F1 chart, generalisation notes).
	$(PYTHON) -m ppassist.model_training.evaluate_model

enron-eval: ## Build a real-text (Enron) eval set for hand annotation (needs ENRON_CORPUS_PATH; git-ignored).
	$(PYTHON) scripts/build_enron_eval.py build

clean: ## Remove caches and regenerable eval/study output (keeps the committed corpus and the DB).
ifeq ($(OS),Windows_NT)
	@powershell -NoProfile -ExecutionPolicy Bypass -Command "foreach ($$d in '.pytest_cache','.mypy_cache','.ruff_cache') { if (Test-Path $$d) { Remove-Item -Recurse -Force $$d } }; Get-ChildItem -Path ppassist,backend,eval,tests,scripts -Recurse -Directory -Filter __pycache__ -ErrorAction SilentlyContinue | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue; Remove-Item -Force -ErrorAction SilentlyContinue eval/results/*.csv,eval/results/*.png,eval/results/*.md,data/study_analysis/*.png,data/study_analysis/*.json"
else
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find ppassist backend eval tests scripts -type d -name __pycache__ -prune -exec rm -rf {} +
	rm -f eval/results/*.csv eval/results/*.png eval/results/*.md
	rm -f data/study_analysis/*.png data/study_analysis/*.json
endif
	@echo "cleaned caches and eval/study output."
