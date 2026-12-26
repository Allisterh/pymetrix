"""How hamilton_gnp.csv was made: Hamilton's (1989) series, 100 times the change in the log of US real GNP (1982
dollars), quarterly, 1951Q2-1984Q4, 135 values, as statsmodels (BSD-3-Clause) ships it in its test suite
(statsmodels/tsa/regime_switching/tests/test_markov_autoregression.py, the list ``rgnp``). The underlying GNP figures
are the US Bureau of Economic Analysis's, a US government work in the public domain.

    python examples/replications/data/make_hamilton_gnp.py

The list is read from the installed statsmodels' source with ``ast``: nothing of it is imported or run.
"""

import ast
from pathlib import Path

import pandas as pd
import statsmodels

SOURCE = Path(statsmodels.__file__).parent / "tsa" / "regime_switching" / "tests" / "test_markov_autoregression.py"


def main() -> None:
    tree = ast.parse(SOURCE.read_text(encoding="utf-8"))
    node = next(n for n in tree.body if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "rgnp")
    values = ast.literal_eval(node.value)
    assert len(values) == 135, len(values)
    frame = pd.DataFrame({"quarter": pd.period_range("1951Q2", periods=len(values), freq="Q").astype(str), "g": values})
    out = Path(__file__).with_name("hamilton_gnp.csv")
    header = ("# Hamilton (1989): 100 x the change in log US real GNP, 1951Q2-1984Q4, as statsmodels ships it (BSD-3-Clause;\n"
              "# the GNP figures are the BEA's, public domain). Made by make_hamilton_gnp.py.\n")
    out.write_text(header + frame.to_csv(index=False, lineterminator="\n"), encoding="utf-8")


if __name__ == "__main__":
    main()
