"""How engel.csv was made: Engel's (1857) Belgian working-class household budgets, 235 households, as used by
Koenker and Bassett (1982) and shipped by statsmodels (statsmodels.datasets.engel, which marks it public domain):
income and food expenditure (foodexp), in Belgian francs per year. The households are numbered in statsmodels' order.

    python examples/replications/data/make_engel.py
"""

from pathlib import Path

from statsmodels.datasets import engel


def main() -> None:
    frame = engel.load_pandas().data[["income", "foodexp"]]
    frame.index = (frame.index + 1).rename("household")
    assert len(frame) == 235
    header = ("# Engel's (1857) household budgets, 235 Belgian households: income and food expenditure (Belgian francs a year),\n"
              "# as statsmodels ships them (public domain; used by Koenker and Bassett 1982). Made by make_engel.py.\n")
    Path(__file__).with_name("engel.csv").write_text(header + frame.to_csv(lineterminator="\n"), encoding="utf-8")


if __name__ == "__main__":
    main()
