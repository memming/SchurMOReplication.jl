# The report and the technical record

`schurmo_core.tex` builds the report, *SchurMO: Method, Interpretation, and
Replication*; `schurmo_record.tex` builds the technical record, which holds the
extraction, proofs, audits and every numerical observation behind it. The built
PDFs are attached to the GitHub release.

Build with `make` (pdflatex, BibTeX, latexmk, and the LaTeX packages that
`catniplab.sty` loads, such as lato, tcolorbox and algorithmicx).

- `figures/`: the figures as rendered PDFs.
- `data/`: the generated tables the record inputs, and the data files it names:
  the published-protocol comparison (`published-comparison.csv`, with the earlier
  Armijo-line-search run in `solver-armijo/`), our readings of the published
  figures (`published-readings.json`), the paired chain outcomes
  (`published-chain-pairs.csv`), the two sensitivity tables' condition summaries
  (`naive_sizes_conditions.csv`, `greedy_angles_conditions.csv`) and the speed
  benchmark (`benchmark-runs.csv`, `benchmark-summary.toml`).
- `catniplab.sty` and `math_preamble.tex`: copies of the lab's style files.

The experiment runners, independent checks, run outputs, figure pipeline and
working notes are not part of this release. The text is released under CC BY 4.0.
