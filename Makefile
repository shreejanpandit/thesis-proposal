# PU SoE MSc Proposal — LaTeX Build

.PHONY: all clean clean-keep-pdf watch figures

MAIN = main.tex
PYTHON = .venv/bin/python
PIP = .venv/bin/pip

figures: venv
	$(PYTHON) scripts/generate_approach_comparison.py
	$(PYTHON) scripts/generate_timeline.py

venv:
	@test -x $(PYTHON) || python3 -m venv .venv
	@$(PIP) install -q -r requirements-figures.txt

all:
	latexmk -xelatex -interaction=nonstopmode -file-line-error $(MAIN)

# Remove all build files including PDF
clean:
	latexmk -C $(MAIN)

# Remove build artifacts but keep main.pdf
clean-keep-pdf:
	latexmk -c $(MAIN)
	rm -f main.xdv main.synctex.gz

watch:
	latexmk -xelatex -pvc -interaction=nonstopmode $(MAIN)

# Manual sequence (if latexmk unavailable):
# pdflatex main
# biber main
# pdflatex main
# pdflatex main
