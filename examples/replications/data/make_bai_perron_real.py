"""How bai_perron_real.csv was made: the US ex-post real interest rate (the three-month Treasury bill rate less CPI
inflation, per cent a year), quarterly, 1961Q1-1986Q3, 103 values, as Bai and Perron (2003) used it in their
Section 6.1 (their source: Garcia, R. and Perron, P. (1996), An analysis of the real interest rate under regime
shifts, Review of Economics and Statistics 78, 111-125).

The file is real.dat from Bai and Perron's replication files in the Journal of Applied Econometrics data archive,
now kept by ZBW (journaldata.zbw.eu, dataset "Computation and analysis of multiple structural change models"),
licensed CC BY 4.0 (creativecommons.org/licenses/by/4.0). Changed here: the quarters added as a column, and the file
written as CSV.

    python examples/replications/data/make_bai_perron_real.py
"""

import urllib.request
from pathlib import Path

import pandas as pd

URL = ("https://journaldata.zbw.eu/dataset/24884e91-a797-43dd-873f-1f03445b98c3/resource/"
       "a76ae446-58b5-45d1-98cb-8ce441cf4049/download/real.dat")


def main() -> None:
    with urllib.request.urlopen(URL, timeout=60) as response:
        text = response.read().decode("ascii")
    values = [float(line) for line in text.split() if line.strip()]
    assert len(values) == 103, len(values)
    frame = pd.DataFrame({"quarter": pd.period_range("1961Q1", periods=103, freq="Q").astype(str), "rate": values})
    out = Path(__file__).with_name("bai_perron_real.csv")
    header = ("# Bai and Perron (2003), Section 6.1: the US ex-post real interest rate, 1961Q1-1986Q3 (Garcia and Perron,\n"
              "# 1996). real.dat from Bai and Perron's replication files, Journal of Applied Econometrics data archive\n"
              "# (journaldata.zbw.eu), CC BY 4.0; quarters added. Made by make_bai_perron_real.py.\n")
    out.write_text(header + frame.to_csv(index=False, lineterminator="\n"), encoding="utf-8")


if __name__ == "__main__":
    main()
