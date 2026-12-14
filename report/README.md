# Final Report

IEEE conference-style paper for the index-lifecycle advisor project, authored by
John Yun.

## Files

```
report/
  final-report.tex      the paper (IEEEtran, conference mode)
  make_figures.py       regenerates the data figures from docs/*-results.json
  uml/*.puml            UML diagram source (6 diagrams)
  figures/*.png         rendered figures (6 data + 6 UML) referenced by the .tex
```

## Compiling the PDF

No TeX toolchain is assumed on this machine. Two options:

**Overleaf (no install):** create a project, upload `final-report.tex` and the
`figures/` folder (keep the relative path `figures/`), set the compiler to
pdfLaTeX, and compile. `\graphicspath{{figures/}}` already points at the images.

**Local TeX (TeX Live / MiKTeX):**
```bash
cd report
pdflatex final-report.tex
pdflatex final-report.tex     # run twice so references/citations resolve
```

The `IEEEtran` class ships with every standard TeX distribution; no extra
packages are needed beyond what the preamble lists.

## Regenerating the figures

Data figures (reads the committed result JSONs; needs `matplotlib`):
```bash
python report/make_figures.py
```

For UML diagrams, download [PlantUML 1.2024.7](https://github.com/plantuml/plantuml/releases/tag/v1.2024.7) as `report/plantuml.jar` and install Java. The rendered diagrams are already included.
```bash
java -jar report/plantuml.jar -tpng -o figures report/uml/*.puml
```

Both are deterministic and need no database or GPU — the numbers come from the
committed `docs/week4-results.json`, `docs/week5-results.json`, and
`docs/week6-results.json`.
