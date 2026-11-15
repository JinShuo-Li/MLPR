.PHONY: all clean snapshot main.pdf supplementary.pdf
PYTHON ?= python
LATEX ?= lualatex
all: main.pdf supplementary.pdf

main.pdf: main.tex typography.tex references.bib iccv.sty $(wildcard sections/*.tex) $(wildcard evidence/*.tex) $(wildcard figures/*.pdf)
	$(LATEX) -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	$(LATEX) -interaction=nonstopmode -halt-on-error main.tex
	$(LATEX) -interaction=nonstopmode -halt-on-error main.tex

supplementary.pdf: supplementary.tex typography.tex iccv.sty evidence/numbers.tex
	$(LATEX) -interaction=nonstopmode -halt-on-error supplementary.tex
	$(LATEX) -interaction=nonstopmode -halt-on-error supplementary.tex

snapshot:
	$(PYTHON) scripts/snapshot_results.py

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc
