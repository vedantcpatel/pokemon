#!/bin/bash
cd "$(dirname "$0")"
python3 layout_tables.py main/tables >/dev/null; python3 layout_tables_supp.py supp/tables >/dev/null
python3 build_refs.py main >/dev/null; python3 build_refs.py supp >/dev/null
for i in 1 2 3; do (cd supp && pdflatex -interaction=nonstopmode supp.tex >/dev/null 2>&1); (cd main && pdflatex -interaction=nonstopmode main.tex >/dev/null 2>&1); done
for d in main supp; do echo "$d: $(grep -o 'Output written.*' $d/$d.log) undefined=$(grep -c 'undefined' $d/$d.log) overfull=$(grep -c Overfull $d/$d.log) multiply=$(grep -c 'multiply defined' $d/$d.log)"; done
