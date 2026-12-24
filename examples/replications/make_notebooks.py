"""Write the replication notebooks (examples/replications/*.ipynb) from the cells below, and run them.

    python examples/replications/make_notebooks.py            # write and run every notebook
    python examples/replications/make_notebooks.py hamilton_1989 --no-run

Each notebook loads its data, estimates the model as the paper does and prints the published numbers beside
pymetrix's. The notebooks that need the network (they fetch data that may not be kept in this repository) are written
but run only with --network. tests/test_replication_*.py assert the same comparisons, offline.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat

HERE = Path(__file__).resolve().parent

SETUP = """\
import warnings

import numpy as np
import pandas as pd

import pymetrix as pmx
from gallery import DATA, compare, published

pd.set_option("display.float_format", lambda v: f"{v:.4f}")
warnings.simplefilter("ignore")"""


NOTEBOOKS: dict[str, dict] = {}


def notebook(name: str, title: str, cells: list[tuple[str, str]], network: bool = False) -> None:
    NOTEBOOKS[name] = {"title": title, "cells": cells, "network": network}


# -- Hamilton (1989) -----------------------------------------------------------------------------------------------

notebook("hamilton_1989", "Hamilton (1989): a Markov-switching model of US GNP growth", [
    ("md", """\
# Hamilton (1989): a Markov-switching model of US GNP growth

Hamilton, J. D. (1989), "A new approach to the economic analysis of nonstationary time series and the business
cycle", *Econometrica* 57(2), 357-384.

Hamilton models quarterly growth of US real GNP as an AR(4) around a mean that switches between two unobserved
regimes, expansion and recession, which follow a first-order Markov chain. The autoregressive coefficients and the
variance are the same in both regimes. He estimates it by maximum likelihood on 1952Q2-1984Q4 (the first four
quarters of the series are the presample) and reports the estimates in Table I.

**Data.** 100 times the change in the log of real GNP, 1951Q2-1984Q4, the series Hamilton used, as statsmodels
ships it (BSD-3-Clause; the GNP figures are the BEA's, in the public domain): `data/hamilton_gnp.csv`, made by
`data/make_hamilton_gnp.py`.

**In pymetrix.** `MarkovSwitching("g ~ 1", regimes=2, ar=4)` with statsmodels' `switching_ar=False` (through
`backend_options`), so that only the mean switches, as in Hamilton's model."""),
    ("code", SETUP),
    ("code", """\
frame = pd.read_csv(DATA / "hamilton_gnp.csv", comment="#")
data = pmx.Dataset.from_frame(frame.set_index(pd.PeriodIndex(frame.pop("quarter"), freq="Q")))
fit = pmx.MarkovSwitching("g ~ 1", regimes=2, ar=4, backend_options={"model.switching_ar": False}).fit(data)
print(fit.summary())"""),
    ("md", """\
Regimes are numbered as estimated: the one with the higher mean is the expansion. Hamilton's p is the probability
of staying in expansion, q of staying in recession; he reports sigma, the standard deviation of the shocks."""),
    ("code", """\
c = fit.inference["coef"]
up = int(c["const[1]"] > c["const[0]"])  # the expansion regime
down = 1 - up
ours = {"mu_expansion": c[f"const[{up}]"], "mu_recession": c[f"const[{down}]"],
        "phi1": c["g[-1]"], "phi2": c["g[-2]"], "phi3": c["g[-3]"], "phi4": c["g[-4]"],
        "sigma": np.sqrt(c["sigma2"]),
        "p": fit.transition.iloc[up, up], "q": fit.transition.iloc[down, down]}
pub = published("hamilton1989")
compare(pub["values"], ours, pub["printed_decimals"])"""),
    ("md", """\
Every estimate agrees with Table I to within 0.001, one unit in the last decimal Hamilton printed; six of the nine
round to the printed value. The log likelihood is -181.26, as EViews and statsmodels give on the same data (their
recorded fits are in statsmodels' test suite). Hamilton maximised the likelihood with his own EM-style algorithm in
1989; the last-digit differences are of the size a different optimiser's stopping point gives.

The quarters with a smoothed probability of recession above one half fall in the NBER's recessions of the
period:"""),
    ("code", """\
recession = fit.probabilities()[f"regime {down}"]
print(", ".join(str(q) for q in recession.index[recession > 0.5]))"""),
])


def build(name: str) -> nbformat.NotebookNode:
    spec = NOTEBOOKS[name]
    nb = nbformat.v4.new_notebook()
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.cells = [nbformat.v4.new_markdown_cell(src) if kind == "md" else nbformat.v4.new_code_cell(src)
                for kind, src in spec["cells"]]
    return nb


def main(argv: list[str]) -> None:
    run = "--no-run" not in argv
    network = "--network" in argv
    names = [a for a in argv if not a.startswith("--")] or list(NOTEBOOKS)
    for name in names:
        nb = build(name)
        if run and (network or not NOTEBOOKS[name]["network"]):
            from nbclient import NotebookClient

            NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": str(HERE)}}).execute()
        path = HERE / f"{name}.ipynb"
        nbformat.write(nb, path)
        print("wrote", path.relative_to(HERE.parents[1]))


if __name__ == "__main__":
    main(sys.argv[1:])
