# PU SoE MSc Proposal — LaTeX Build

.PHONY: all clean watch

MAIN = main.tex

all:
	latexmk -pdf -interaction=nonstopmode -file-line-error $(MAIN)

clean:
	latexmk -C $(MAIN)

watch:
	latexmk -pdf -pvc -interaction=nonstopmode $(MAIN)

# Manual sequence (if latexmk unavailable):
# pdflatex main
# biber main
# pdflatex main
# pdflatex main
