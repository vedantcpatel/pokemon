# The paper

"Gotta catch 'em all: how much do open team sheets reveal about competitive Pokémon battles?", written in the
format of the Journal of Quantitative Analysis in Sports.

| file | what it is |
|---|---|
| `manuscript.pdf` | the main article |
| `supplement.pdf` | the Supplementary Material (sections, tables and figures numbered S1, S2, ...) |
| `title-page.pdf` | the title page |
| `declarations.pdf` | the ethical and legal declarations |
| `main/` | LaTeX source of the main article: `main.tex`, `sections/`, `tables/`, `figures/`, and `titlepage.tex`, `declarations.tex` |
| `supp/` | LaTeX source of the Supplementary Material: `supp.tex`, `sections/`, `tables/`, `figures/` |
| `build.sh` | builds both PDFs |
| `build_refs.py` | writes each document's reference list from `sections/references_full.tex`, keeping the entries it cites |
| `layout_tables.py`, `layout_tables_supp.py` | lay out the generated table bodies (`tables/tab_*.tex`) at a fixed type size (`tables/lay_*.tex`, `tables/lays_*.tex`) |

## Building

Needs `pdflatex` (TinyTeX is enough) and Python 3.

```bash
bash nn/paper/build.sh
```

This writes `main/main.pdf` and `supp/supp.pdf`. The two documents cross-reference each other, so the script
compiles each three times. The title page and the declarations are compiled on their own:

```bash
cd nn/paper/main && pdflatex titlepage.tex && pdflatex declarations.tex
```

The files `tables/tab_*.tex` are generated table bodies, written from the saved results of the model runs and of
the additional analyses for the paper; the scripts that write them are not in this folder. The layout scripts check
that every number in a laid-out table equals the number in its source.
