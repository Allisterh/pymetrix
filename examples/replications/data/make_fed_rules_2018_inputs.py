"""How fed_rules_2018_inputs.csv was made: the inputs of the Federal Reserve Board's 2018 policy-rules page (Policy
Rules and How Policymakers Use Them, last updated 24 January 2018, Figure 1) as they stood that day, from ALFRED (the
Federal Reserve Bank of St. Louis's archive of past vintages), vintage 24 January 2018:

- PCEPILFE, the price index of personal consumption expenditures excluding food and energy (BEA), monthly, averaged
  to quarters here, as the page's note says;
- GDPC1, real GDP (BEA), and GDPPOT, real potential GDP (Congressional Budget Office), quarterly.

All three are US government works in the public domain. 1997Q1-2017Q3 (the four-quarter changes need the year before
2000). Fetched with the URLs below (no key is needed), on 24 December 2026:

    https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=<series>&vintage_date=2018-01-24

    python -I examples/replications/data/make_fed_rules_2018_inputs.py PCEPILFE.csv GDPC1.csv GDPPOT.csv
"""

import sys
from pathlib import Path

import pandas as pd


def _read(path: str) -> pd.Series:
    table = pd.read_csv(path, na_values=["."])
    series = table.set_index(pd.to_datetime(table.iloc[:, 0])).iloc[:, 1].astype(float)
    assert series.name.endswith("_20180124"), series.name  # the vintage asked for
    return series


def main(pce: str, gdp: str, potential: str) -> None:
    core = _read(pce)
    quarterly = core.groupby(core.index.to_period("Q")).agg(["mean", "count"])
    quarterly = quarterly.loc[quarterly["count"] == 3, "mean"]
    frame = pd.DataFrame({"pcepilfe": quarterly,
                          "gdpc1": _read(gdp).set_axis(_read(gdp).index.to_period("Q")),
                          "gdppot": _read(potential).set_axis(_read(potential).index.to_period("Q"))}).loc["1997Q1":"2017Q3"]
    assert frame.notna().all().all()
    frame.index = frame.index.astype(str).rename("quarter")
    header = ("# ALFRED vintage 2018-01-24: PCEPILFE (quarterly average of the monthly index), GDPC1 and GDPPOT; public domain\n"
              "# (BEA, CBO). Made by make_fed_rules_2018_inputs.py.\n")
    target = Path(__file__).with_name("fed_rules_2018_inputs.csv")
    target.write_text(header + frame.to_csv(lineterminator="\n"), encoding="utf-8")


if __name__ == "__main__":
    main(*sys.argv[1:4])
