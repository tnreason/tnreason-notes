cd arXiv-preprint
mkdir -p _minted
rm -f arXiv-qi.out arXiv-qi.aux
pdflatex -shell-escape arXiv-qi
bibtex arXiv-qi
pdflatex -shell-escape arXiv-qi
pdflatex -shell-escape arXiv-qi
pdflatex -shell-escape arXiv-qi
open arXiv-qi.pdf
