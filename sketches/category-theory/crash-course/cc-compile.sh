rm -f crash-course.aux crash-course.out
pdflatex crash-course
bibtex crash-course
pdflatex crash-course
pdflatex crash-course
open crash-course.pdf
