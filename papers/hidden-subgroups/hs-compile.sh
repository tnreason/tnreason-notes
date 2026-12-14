cd arXiv-preprint
rm -f arXiv-hs.out arXiv-hs.aux
pdflatex -shell-escape arXiv-hs
bibtex arXiv-hs
pdflatex -shell-escape arXiv-hs
pdflatex -shell-escape arXiv-hs
open arXiv-hs.pdf
