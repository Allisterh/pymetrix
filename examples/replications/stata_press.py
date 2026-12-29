"""Example data that Stata Press publishes with its manuals: the code shared by the notebooks that use them
(arellano_bond_1991.ipynb) and their tests.

Stata Press states no licence for redistributing these files, so they are not kept in this repository. ``fetch()``
downloads a pinned file once, checks its SHA-256 and keeps it in ~/.cache/pymetrix/replications/stata-press/. The
file is a Stata dataset, read as data by pandas; nothing in it is run.

- ``abdata()``: Arellano and Bond's (1991) panel of 140 UK companies, 1976-1984, the data of their Table 4.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

FOLDER = Path.home() / ".cache" / "pymetrix" / "replications" / "stata-press"  # gallery.CACHE / "stata-press"
# name: (URL, SHA-256 of the file)
FILES = {
    "abdata": ("https://www.stata-press.com/data/r18/abdata.dta",
               "9c8e04dac33d01a36ce14a7071637ef88b0d900880a798993a2464f48b96fe53"),
}


def fetch(name: str, folder: Path = FOLDER) -> Path:
    """The file ``name`` (a key of FILES), downloaded once and checked against its pinned SHA-256."""
    url, digest = FILES[name]
    target = folder / f"{name}.dta"
    if target.exists():
        return target
    request = urllib.request.Request(url, headers={"User-Agent": "pymetrix-replications"})  # the default is refused
    with urllib.request.urlopen(request, timeout=120) as response:
        body = response.read()
    if hashlib.sha256(body).hexdigest() != digest:
        raise ValueError(f"{url} is not the file this replication was checked with (its SHA-256 differs)")
    folder.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    return target


def available(name: str, folder: Path = FOLDER) -> bool:
    return (folder / f"{name}.dta").exists()


def abdata(folder: Path = FOLDER) -> pd.DataFrame:
    """The panel in logs: company ``id``, ``year``, employment ``n``, the real wage ``w``, gross capital ``k`` and
    industry output ``ys`` (1,031 company-years)."""
    frame = pd.read_stata(folder / "abdata.dta", convert_categoricals=False)[["id", "year", "n", "w", "k", "ys"]]
    frame = frame.astype({"id": int, "year": int})
    if len(frame) != 1031 or frame["id"].nunique() != 140:
        raise ValueError(f"expected 1,031 observations on 140 companies, found {len(frame)} on {frame['id'].nunique()}")
    return frame
