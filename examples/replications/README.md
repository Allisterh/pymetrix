# Replication gallery

Published results reproduced with pymetrix, each a notebook that prints the reference value (a published table, or the
reference software's printed output, as each says) beside pymetrix's. The table of them, with the match each achieves,
is on the documentation site's [replication gallery](../../docs/replications.md) page.

- `*.ipynb`: the notebooks, written (and run) by `make_notebooks.py`: edit the cells there, then
  `python examples/replications/make_notebooks.py` (`--network` also runs the ones that download data).
- `gallery.py`: the comparison table and the published numbers, shared with the tests; `haldane_mcmahon.py` and
  `hansen_mcmahon_prat.py`: those entries' fetching, text extraction and regressions, shared with their tests;
  `cran.py`: benchmark data that ship only in R packages (GPL), fetched from CRAN and kept outside the repository
  (with a reader for R's .rda data files);
  `stata_press.py` and `greene.py`: Stata Press's example data and Greene's textbook tables (no stated licence to
  redistribute), fetched the same way; `jae.py`: files from the Journal of Applied Econometrics data archive (the
  German health care data, for scientific use only), fetched the same way.
- `haldane_mcmahon_2018.ipynb` is a **sketch**, not a replication: the paper does not publish what a replication
  would need, so it redoes the analysis under stated assumptions.
- `data/`: the data extracts, each with the `make_*.py` script that made it (its source and licence in the
  docstring); `data/published/`: each paper's published numbers, with where they come from.
- `tests/test_replication_<name>.py` (in the repository's tests): each replication's numbers, asserted offline;
  `tests/test_replication_notebooks.py` runs the notebooks that need no network.

Run the notebooks from this folder (Jupyter does), so that `gallery` imports.
