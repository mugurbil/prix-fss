PYTHON ?= python3

.PHONY: lint format test paper-figures accuracy-sweep paper paper-prix paper-system paper-spline paper-comparison tables studies-smoke studies

# style checks, writing nothing (pip install -e ".[lint]")
lint:
	ruff format --check .
	ruff check .

# rewrites files: applies the formatter and the safe lint fixes
format:
	ruff check --fix .
	ruff format .

# full test suite (each test file in its own process)
test:
	$(PYTHON) tests/run.py

accuracy-sweep:
	JAX_PLATFORMS=cpu $(PYTHON) benchmarks/accuracy_sweep.py

# paper tables from benchmarks/results: refuses results without provenance or with an insecure PRG
tables:
	PYTHONPATH=. $(PYTHON) benchmarks/make_tables.py

figures:
	$(PYTHON) benchmarks/plot_paper.py

# every study stage in SMOKE mode (< 5 min each); results go to /tmp
studies-smoke:
	SMOKE=1 PY=$(PYTHON) bash benchmarks/run_studies.sh all

# FULL runs of the named stages, e.g. make studies STAGES="fss_main prg"
studies:
	PY=$(PYTHON) bash benchmarks/run_studies.sh $(STAGES)

paper-prix:
	cd paper && pdflatex -interaction=nonstopmode prix.tex && (grep -q '\\citation' prix.aux && bibtex prix || true) && pdflatex -interaction=nonstopmode prix.tex && pdflatex -interaction=nonstopmode prix.tex && rm -f prix.aux prix.blg prix.out prix.log comment.cut

paper-system:
	cd paper && pdflatex -interaction=nonstopmode system.tex && bibtex system && pdflatex -interaction=nonstopmode system.tex && pdflatex -interaction=nonstopmode system.tex && rm -f system.aux system.blg system.out system.log comment.cut

paper-spline:
	cd paper && pdflatex -interaction=nonstopmode spline.tex && bibtex spline && pdflatex -interaction=nonstopmode spline.tex && pdflatex -interaction=nonstopmode spline.tex && rm -f spline.aux spline.blg spline.out spline.log comment.cut

paper-comparison:
	cd paper && pdflatex -interaction=nonstopmode comparison.tex && bibtex comparison && pdflatex -interaction=nonstopmode comparison.tex && pdflatex -interaction=nonstopmode comparison.tex && rm -f comparison.aux comparison.blg comparison.out comparison.log comment.cut

paper: paper-prix paper-system paper-spline paper-comparison
