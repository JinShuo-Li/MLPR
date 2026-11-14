.PHONY: all clean snapshot main.pdf supplementary.pdf
PYTHON ?= python
all: main.pdf supplementary.pdf

main.pdf: main.tex references.bib iccv.sty $(wildcard sections/*.tex) evidence/numbers.tex evidence/results_table.tex figures/trajectory.pdf
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	bibtex main
	pdflatex -interaction=nonstopmode -halt-on-error main.tex
	pdflatex -interaction=nonstopmode -halt-on-error main.tex

supplementary.pdf: supplementary.tex iccv.sty evidence/numbers.tex
	pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex
	pdflatex -interaction=nonstopmode -halt-on-error supplementary.tex

snapshot:
	$(PYTHON) scripts/snapshot_results.py

clean:
	rm -f *.aux *.bbl *.blg *.log *.out *.toc
