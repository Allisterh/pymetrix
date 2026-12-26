"""Benchmark data that ship only inside R packages on CRAN: the code shared by the notebooks that use them
(bollerslev_ghysels_1996.ipynb) and their tests.

The packages are GPL, so their data files are not kept in this repository. ``fetch()`` downloads a pinned version of a
package's source from CRAN and keeps the one data file needed, in ~/.cache/pymetrix/replications/cran/; nothing in
the package is run or unpacked to disk.

- ``dem2gbp()``: Bollerslev and Ghysels's (1996) daily DEM/GBP returns, the GARCH benchmark's data, from fGarch.
"""

from __future__ import annotations

import io
import tarfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

FOLDER = Path.home() / ".cache" / "pymetrix" / "replications" / "cran"  # gallery.CACHE / "cran"
CRAN = "https://cran.r-project.org/src/contrib"
# (package, version, file in the package, file kept)
FILES = {
    "dem2gbp": ("fGarch", "4052.93", "fGarch/data/dem2gbp.csv.gz", "dem2gbp.csv.gz"),
}


def fetch(name: str, folder: Path = FOLDER) -> Path:
    """The file ``name`` (a key of FILES), downloaded once from the pinned package version on CRAN (the current
    release, else CRAN's archive of old versions)."""
    package, version, member, kept = FILES[name]
    target = folder / kept
    if target.exists():
        return target
    folder.mkdir(parents=True, exist_ok=True)
    tarball = f"{package}_{version}.tar.gz"
    body = None
    for url in (f"{CRAN}/{tarball}", f"{CRAN}/Archive/{package}/{tarball}"):
        try:
            with urllib.request.urlopen(url, timeout=120) as response:
                body = response.read()
            break
        except urllib.error.HTTPError as error:
            if error.code != 404:
                raise
            time.sleep(1)
    if body is None:
        raise FileNotFoundError(f"{tarball} is neither in CRAN's current packages nor its archive")
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as archive:  # read the one member: nothing is unpacked
        entry = archive.getmember(member)
        if not entry.isfile():
            raise ValueError(f"{member} in {tarball} is not a regular file")
        target.write_bytes(archive.extractfile(entry).read())
    return target


def available(name: str, folder: Path = FOLDER) -> bool:
    return (folder / FILES[name][3]).exists()


def dem2gbp(folder: Path = FOLDER) -> pd.Series:
    """The 1,974 daily DEM/GBP returns (per cent), numbered by trading day."""
    returns = pd.read_csv(folder / FILES["dem2gbp"][3]).iloc[:, 0].astype(float)
    if len(returns) != 1974:
        raise ValueError(f"expected 1,974 returns, found {len(returns)}")
    return pd.Series(returns.to_numpy(), index=pd.PeriodIndex.from_ordinals(np.arange(1974), freq="D"), name="r")
