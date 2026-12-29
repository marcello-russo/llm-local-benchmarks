PYTHON ?= python3
RUFF ?= ruff
SHELLCHECK ?= shellcheck

.PHONY: all check validate test lint shellcheck plot plot-check summary summary-check experiments experiments-check syntax fingerprint agent-eval

all: check

check: validate test lint shellcheck plot-check experiments-check summary-check syntax

validate:
	$(PYTHON) bench/validate_repo.py

test:
	$(PYTHON) -m unittest discover -s tests -v

lint:
	$(RUFF) check bench tests

shellcheck:
	$(SHELLCHECK) -x bench/*.sh bench/legacy/*.sh configs/llm-server-coder.sh

plot:
	$(PYTHON) bench/plot_gpu_svg.py

plot-check:
	$(PYTHON) bench/plot_gpu_svg.py --check

experiments:
	$(PYTHON) bench/plot_experiments_svg.py

experiments-check:
	$(PYTHON) bench/plot_experiments_svg.py --check

summary:
	$(PYTHON) bench/summarize.py --format markdown --output results/summary.md

summary-check:
	$(PYTHON) bench/summarize.py --format markdown --check

syntax:
	$(PYTHON) -m compileall -q bench tests

fingerprint:
	bench/fingerprint.sh > results/fingerprint.txt

agent-eval:
	$(PYTHON) bench/agent_eval.py
