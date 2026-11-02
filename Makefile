PYTHON ?= python3

.PHONY: lint format test test-changed test-quick test-full paper-figures accuracy-sweep paper tables tables-draft studies-smoke studies

# style checks, writing nothing (pip install -e ".[lint]")
lint:
	ruff format --check .
	ruff check .

# rewrites files: applies the formatter and the safe lint fixes
format:
	ruff check --fix .
	ruff format .

# relevant tests for the diff from origin/main (working tree included), plus the security invariants
test test-changed:
	$(PYTHON) tests/run_tiers.py changed

# every test file, without the slow matrices
test-quick:
	$(PYTHON) tests/run_tiers.py quick

# everything, slow matrices included: what CI requires before publishing to PyPI
test-full:
	$(PYTHON) tests/run_tiers.py full

paper-figures:
	$(PYTHON) benchmarks/plot_paper.py

accuracy-sweep:
	JAX_PLATFORMS=cpu $(PYTHON) benchmarks/accuracy_sweep.py

# paper tables from benchmarks/results: refuses results without provenance or with an insecure PRG
tables:
	PYTHONPATH=. $(PYTHON) benchmarks/make_tables.py

# drafts only: also renders legacy (pre-provenance, SplitMix64) results
tables-draft:
	PYTHONPATH=. $(PYTHON) benchmarks/make_tables.py --allow-insecure-prg --allow-legacy

# every study stage in SMOKE mode (< 5 min each); results go to /tmp
studies-smoke:
	SMOKE=1 PY=$(PYTHON) bash benchmarks/run_studies.sh all

# FULL runs of the named stages, e.g. make studies STAGES="fss_main prg"
studies:
	PY=$(PYTHON) bash benchmarks/run_studies.sh $(STAGES)

paper:
	cd paper && pdflatex -interaction=nonstopmode prix.tex && bibtex prix && pdflatex -interaction=nonstopmode prix.tex && pdflatex -interaction=nonstopmode prix.tex && rm -f prix.aux prix.blg prix.out prix.log
