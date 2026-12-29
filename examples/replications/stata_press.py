"""Example data that Stata Press publishes with its manuals: the code shared by the notebooks that use them
(arellano_bond_1991.ipynb, blundell_bond_1998.ipynb, xtpoisson_ships.ipynb, xtnbreg_airacc.ipynb) and their tests.

Stata Press states no licence for redistributing these files, so they are not kept in this repository. ``fetch()``
downloads a pinned file once, checks its SHA-256 and keeps it in ~/.cache/pymetrix/replications/stata-press/. The
file is a Stata dataset, read as data by pandas; nothing in it is run.

- ``abdata()``: Arellano and Bond's (1991) panel of 140 UK companies, 1976-1984, the data of their Table 4.
- ``ships()``: McCullagh and Nelder's (1989, p. 205) ship accidents, the data of Stata's xtpoisson examples.
- ``airacc()``: injury incidents at 20 airlines over 4 years, fictional data of Stata's xtnbreg examples.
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
    "ships": ("https://www.stata-press.com/data/r19/ships.dta",
              "08671aa4671fa75385eb21a22c37c55551a03f00aa4a4c8fe610f7ff0834f07c"),
    "airacc": ("https://www.stata-press.com/data/r19/airacc.dta",
               "b78873928906cd4ef0ed17d0dee25cccc2f11b284bc1226df22254d3aeb1eb6c"),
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


def ships(folder: Path = FOLDER) -> pd.DataFrame:
    """Accidents to five types of ship (``ship``), by period of construction (``yr_con``: 1960-64, 1965-69, 1970-74,
    1975-79) and of operation (``yr_op``: 1960-74, 1975-79), with ``service`` the aggregate months of service and the
    dummies Stata's examples use. Six cells have neither service nor accidents (ships built in 1975-79 could not
    operate in 1960-74, and type 5 built in 1960-64 has none recorded for 1975-79). A ``cell`` column numbers each
    ship's eight cells as the years 1961-1968: pymetrix's panels need a time axis, and these labels stand in for one
    (no model here uses their order)."""
    frame = pd.read_stata(folder / "ships.dta", convert_categoricals=False)
    if len(frame) != 40 or frame["ship"].nunique() != 5:
        raise ValueError(f"expected 40 cells on 5 types of ship, found {len(frame)} on {frame['ship'].nunique()}")
    frame = frame.astype({"ship": int, "yr_con": int, "yr_op": int})
    frame["cell"] = pd.PeriodIndex(1960 + (frame["yr_con"] - 1) * 2 + frame["yr_op"], freq="Y")
    return frame


def airacc(folder: Path = FOLDER) -> pd.DataFrame:
    """Stata's fictional injury ``i_cnt`` incidents at 20 airlines (``airline``) in each of 4 years (``time``, as
    the years 1-4), with ``inprog`` whether the airline was in a safety training programme that year and ``pmiles``
    its passenger miles. ``year`` gives the four years as the periods 2001-2004, a time axis for pymetrix's panels."""
    frame = pd.read_stata(folder / "airacc.dta", convert_categoricals=False)
    if len(frame) != 80 or frame["airline"].nunique() != 20:
        raise ValueError(f"expected 80 observations on 20 airlines, found {len(frame)} on {frame['airline'].nunique()}")
    frame = frame.astype({"airline": int, "time": int, "inprog": int, "i_cnt": float, "pmiles": float})
    frame["year"] = pd.PeriodIndex(2000 + frame["time"], freq="Y")
    return frame[["airline", "time", "year", "i_cnt", "inprog", "pmiles"]]
