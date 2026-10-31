PYTHON ?= python3

.PHONY: test test-audit paper-figures accuracy-sweep paper tables tables-draft studies-smoke studies

test:
	JAX_PLATFORMS=cpu $(PYTHON) -m pytest tests/ -q

# regression tests of the 2027 benchmark-validity audit (fast)
test-audit:
	JAX_PLATFORMS=cpu PYTHONPATH=. $(PYTHON) -m pytest -p no:cacheprovider -q tests/test_audit_2027_benchmarks.py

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
