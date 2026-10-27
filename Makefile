PYTHON ?= python3

.PHONY: test paper-figures accuracy-sweep paper

test:
	JAX_PLATFORMS=cpu $(PYTHON) -m pytest tests/ -q

paper-figures:
	$(PYTHON) benchmarks/plot_paper.py

accuracy-sweep:
	JAX_PLATFORMS=cpu $(PYTHON) benchmarks/accuracy_sweep.py

paper:
	cd paper && pdflatex -interaction=nonstopmode prix.tex && bibtex prix && pdflatex -interaction=nonstopmode prix.tex && pdflatex -interaction=nonstopmode prix.tex && rm -f prix.aux prix.blg prix.out prix.log
