# pymetrix-r

R scripts into [pymetrix](https://github.com/GeoffHeenan/pymetrix): a readable pymetrix script, a report with a row
for every line, and the same work as recorded steps. No R is needed: the plugin parses R itself.

R is a trademark of the R Foundation; this plugin is not affiliated with or endorsed by it.

```python
from pymetrix_r import translate_r

t = translate_r("analysis.R", data={"wages.csv": "C:/work/wages.csv"})
print(t.script)           # Python that uses pymetrix's public API, each R line as a comment above what it became
t.report.summary()        # a Table: line, status, R, Python, reason
out = t.run(session)      # steps mode: each data and estimation statement a recorded step
```

From a terminal: `python -m pymetrix_r analysis.R` prints the script; `--report` prints the report, `--data
wages.csv=C:/work/wages.csv` says where a file is now, `--run` runs the steps.

**Phase 1** ([the design note](https://github.com/GeoffHeenan/pymetrix/blob/main/docs/design/r-translator.md)): reading data (`read.csv`, readr, readxl, haven's `read_dta`); dplyr's
verbs and base subsetting; `lm` and `glm` with `summary`; sandwich's `vcovHC`, `vcovCL` and `NeweyWest` in lmtest's
`coeftest`, `bptest`, `bgtest`; fixest's `feols` with fixed effects and clusters; `plm`; `ts` and `window`; tseries'
and urca's ADF and KPSS tests; vars' `VAR`, `VARselect`, `irf` and `fevd`. Every line has a status (translated,
translated with a note, left out, error) and a reason; R's defaults that differ from pymetrix's (vcovHC's HC3, factor
levels, `round`, `NA` in summaries, dplyr's `lag`, fixest's covariance) are notes on their lines.

Not yet: control flow and functions (phase 3), the File → Translate R script… dialog and the R translation panel,
and the validation workflow that runs R. See the help topic *R scripts (the pymetrix-r plugin)*.

Experimental, 0.1.0a1. Install it from PyPI with `python -m pip install "pymetrix[r]"` (it is not yet in
`"pymetrix[all]"`), or in a clone of pymetrix with `python -m pip install -e packages/pymetrix-r`. BSD-3-Clause.
