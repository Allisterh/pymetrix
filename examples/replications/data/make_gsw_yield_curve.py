"""How gsw_yield_curve.csv was made: ten days of the Federal Reserve Board's US Treasury yield curve (Gürkaynak, Sack
and Wright 2007), the last business day of the months below, from the file the Board publishes,

    https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv

(downloaded 24 December 2026). Kept: the Svensson parameters (BETA0 to BETA3, TAU1, TAU2; TAU2 -999.99 and BETA3 0
where the curve is Nelson-Siegel, before 1980) and the published zero-coupon yields (SVENY01-30, continuously
compounded), instantaneous forward rates (SVENF01-30, continuously compounded) and par yields (SVENPY01-30,
coupon-equivalent), in percent, at 1 to 30 years; blank where the curve was not published that far. The Board's
website terms put its information in the public domain, asking that the Board be cited as the source; the file notes
that it is a staff research product, not an official statistical release.

    python -I examples/replications/data/make_gsw_yield_curve.py feds200628.csv
"""

import sys
from pathlib import Path

import pandas as pd

MONTHS = ("1961-06", "1975-06", "1985-12", "1995-06", "2000-01", "2008-12", "2015-06", "2020-03", "2024-06", "2026-11")


def main(path: str) -> None:
    table = pd.read_csv(path, skiprows=9)
    table["Date"] = pd.to_datetime(table["Date"])
    rows = [table[table["Date"].dt.strftime("%Y-%m") == month].iloc[-1] for month in MONTHS]
    keep = ["Date", "BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]
    keep += [f"{kind}{n:02d}" for kind in ("SVENY", "SVENF", "SVENPY") for n in range(1, 31)]
    out = pd.DataFrame(rows)[keep]
    out["Date"] = out["Date"].dt.strftime("%Y-%m-%d")
    header = ("# Federal Reserve Board, the US Treasury yield curve (Gurkaynak, Sack and Wright 2007), feds200628.csv, ten days;\n"
              "# public domain (the Board's website terms). Made by make_gsw_yield_curve.py.\n")
    target = Path(__file__).with_name("gsw_yield_curve.csv")
    target.write_text(header + out.to_csv(index=False, lineterminator="\n"), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
