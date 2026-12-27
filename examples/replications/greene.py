"""Data tables that William Greene publishes with his textbook *Econometric Analysis*: the code shared by the
notebooks that use them (greene_mroz.ipynb, greene_heckman.ipynb) and their tests.

The tables state no licence for redistribution, so they are not kept in this repository. ``fetch()`` downloads a
pinned file once from Greene's pages at NYU Stern, checks its SHA-256 and keeps it in
~/.cache/pymetrix/replications/greene/. The files are plain CSV, read as data.

- ``mroz()``: Mroz's (1987) 753 married women from the 1975 Panel Study of Income Dynamics, the 7th edition's
  Table F5.1.
"""

from __future__ import annotations

import hashlib
import urllib.request
from pathlib import Path

import pandas as pd

FOLDER = Path.home() / ".cache" / "pymetrix" / "replications" / "greene"  # gallery.CACHE / "greene"
# name: (URL, SHA-256 of the file)
FILES = {
    "mroz": ("https://pages.stern.nyu.edu/~wgreene/Text/Edition7/TableF5-1.csv",
             "67530d9edd00ada741da7a28aa3c24f93b5b80cae8fc60871af325365f357d41"),
}


def fetch(name: str, folder: Path = FOLDER) -> Path:
    """The file ``name`` (a key of FILES), downloaded once and checked against its pinned SHA-256."""
    url, digest = FILES[name]
    target = folder / f"{name}.csv"
    if target.exists():
        return target
    request = urllib.request.Request(url, headers={"User-Agent": "pymetrix-replications"})
    with urllib.request.urlopen(request, timeout=120) as response:
        body = response.read()
    if hashlib.sha256(body).hexdigest() != digest:
        raise ValueError(f"{url} is not the file this replication was checked with (its SHA-256 differs)")
    folder.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
    return target


def available(name: str, folder: Path = FOLDER) -> bool:
    return (folder / f"{name}.csv").exists()


def mroz(folder: Path = FOLDER) -> pd.DataFrame:
    """Table F5.1, numbered by woman (``obs``, 1-753), with Greene's names: labour force participation ``LFP``, the
    wife's age ``WA`` and education ``WE``, the husband's hours ``HHRS``, age ``HA`` and education ``HE``, children
    under 6 ``KL6`` and 6 to 18 ``K618``, and family income ``FAMINC`` (dollars), among others. Two variables are
    added as Greene's example uses them: ``KIDS``, 1 if any children under 18, and ``FAMINC_K``, family income in
    thousands of dollars."""
    frame = pd.read_csv(folder / "mroz.csv")
    frame.columns = [column.strip() for column in frame.columns]
    if len(frame) != 753:
        raise ValueError(f"expected 753 women, found {len(frame)}")
    frame.insert(0, "obs", range(1, len(frame) + 1))
    frame["KIDS"] = ((frame["KL6"] + frame["K618"]) > 0).astype(int)
    frame["FAMINC_K"] = frame["FAMINC"] / 1000
    return frame
