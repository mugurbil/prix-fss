PYTHON ?= python3

.PHONY: test paper-figures accuracy-sweep paper

test:
	JAX_PLATFORMS=cpu $(PYTHON) -m pytest tests/ -q

paper-figures:
	$(PYTHON) benchmarks/plot_results.py

accuracy-sweep:
	JAX_PLATFORMS=cpu $(PYTHON) benchmarks/accuracy_sweep.py

paper:
	cd paper && pdflatex -interaction=nonstopmode main.tex && bibtex main && pdflatex -interaction=nonstopmode main.tex && pdflatex -interaction=nonstopmode main.tex && rm -f main.aux main.blg main.out main.log
