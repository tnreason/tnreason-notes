rm -f basis-monad.aux basis-monad.out
pdflatex basis-monad
bibtex basis-monad
pdflatex basis-monad
pdflatex basis-monad
open basis-monad.pdf
