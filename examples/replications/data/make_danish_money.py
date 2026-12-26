"""How danish_money.csv was made: Johansen and Juselius's (1990) Danish money-demand data, 1974Q1-1987Q3, as statsmodels
ships it (statsmodels.datasets.danish_data, which marks it public domain): lrm (log real money, M2), lry (log real
income), lpy (log prices), ibo (the bond rate) and ide (the deposit rate).

    python examples/replications/data/make_danish_money.py
"""

from pathlib import Path

import pandas as pd
from statsmodels.datasets import danish_data


def main() -> None:
    frame = danish_data.load_pandas().data
    frame.index = pd.period_range("1974Q1", periods=len(frame), freq="Q").astype(str).rename("quarter")
    assert len(frame) == 55
    header = ("# Johansen and Juselius (1990), Danish money demand, 1974Q1-1987Q3, as statsmodels ships it (public domain).\n"
              "# Made by make_danish_money.py.\n")
    Path(__file__).with_name("danish_money.csv").write_text(header + frame.to_csv(lineterminator="\n"), encoding="utf-8")


if __name__ == "__main__":
    main()
