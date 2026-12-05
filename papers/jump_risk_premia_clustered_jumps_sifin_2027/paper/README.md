# Author manuscript and build

Francis Liu, Natalie Packham and Artur Sepp, *Jump risk premia in the presence of clustered jumps*. Accepted for publication in the *SIAM Journal on Financial Mathematics*.

[Read the PDF](hawkes.pdf) · [LaTeX source](hawkes.tex) · [Bibliography](finance.bib) · [Figures](figures/) · [Replication scope](../README.md) · [Preprint](https://arxiv.org/abs/2510.21297)

This edition uses the text and figures submitted to SIAM on 3 December 2026. The standard LaTeX `article` class sets the manuscript on A4 paper with 11-point type and section-numbered equations.

## Build

Run these commands from this directory with TeX Live or MiKTeX. The build uses pdfLaTeX, BibTeX with the `chicago` style, and the figures included here.

```console
pdflatex hawkes.tex
bibtex hawkes
pdflatex hawkes.tex
pdflatex hawkes.tex
```
