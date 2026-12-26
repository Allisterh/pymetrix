"""Shared by the replication notebooks (examples/replications/*.ipynb) and their tests (tests/test_replication_*.py).

Each replication's published numbers are in data/published/<name>.json, written by hand from the paper and named
there (table, page, units): the notebook prints them beside pymetrix's, and the test asserts the same comparison.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
# the IMF QNA Manual's worked examples, transcribed once for the test suite and read from there
QNA_EXAMPLES = HERE.parents[1] / "tests" / "fixtures" / "reference" / "imf_qna_2017.json"


def published(name: str) -> dict:
    """The published numbers of replication ``name`` and where they come from."""
    return json.loads((DATA / "published" / f"{name}.json").read_text(encoding="utf-8"))


def compare(values: dict, ours: dict, decimals: int | dict | None = None, label: str = "published") -> pd.DataFrame:
    """Published value, pymetrix's value and the difference, one row per name in ``values``; ``decimals`` (a number,
    or one per name) rounds pymetrix's value as the paper printed it, in the column "pymetrix (as printed)". ``label`` names the reference's column."""
    rows = []
    for name, value in values.items():
        mine = float(ours[name])
        row = {label: value, "pymetrix": mine, "difference": mine - value}
        if decimals is not None:
            d = decimals.get(name) if isinstance(decimals, dict) else decimals
            row["pymetrix (as printed)"] = round(mine, d)
        rows.append(pd.Series(row, name=name))
    return pd.DataFrame(rows)


# Files that may not be kept in this repository (licences that do not allow it, such as the GPL replication files of
# Smets and Wouters 2007), fetched by the notebooks that need them and read from here by their tests
CACHE = Path.home() / ".cache" / "pymetrix" / "replications"
