PYTHON ?= python3
SHELLCHECK ?= shellcheck

.PHONY: all check validate test shellcheck plot plot-check summary fingerprint

all: check

check: validate test shellcheck plot-check

validate:
	$(PYTHON) bench/validate_repo.py

test:
	$(PYTHON) -m unittest discover -s tests -v

shellcheck:
	$(SHELLCHECK) -x bench/*.sh bench/legacy/*.sh configs/llm-server-coder.sh

plot:
	$(PYTHON) bench/plot_gpu_svg.py

plot-check:
	$(PYTHON) bench/plot_gpu_svg.py --check

summary:
	$(PYTHON) bench/summarize.py

fingerprint:
	bench/fingerprint.sh > results/fingerprint.txt
