#!/usr/bin/env bash
# Rebuild report/capstone_report.docx from the LaTeX sources.
# Needs: pdflatex (run first so capstone_report.aux is current), pandoc >= 3, poppler (pdftoppm).
set -euo pipefail
cd "$(dirname "$0")/.."
pdflatex -interaction=nonstopmode capstone_report.tex >/dev/null
pdflatex -interaction=nonstopmode capstone_report.tex >/dev/null
python3 scripts/to_docx.py
pandoc flat.tex -o raw.docx
python3 scripts/post_docx.py raw.docx capstone_report.docx
rm -f flat.tex raw.docx
echo "capstone_report.docx rebuilt (open in Word; accept the field-update prompt to fill TOC / lists)"
