rm -f quantum-error-correction.aux quantum-error-correction.out
pdflatex -interaction=nonstopmode quantum-error-correction
bibtex quantum-error-correction
pdflatex -interaction=nonstopmode quantum-error-correction
pdflatex -interaction=nonstopmode quantum-error-correction
open quantum-error-correction.pdf
