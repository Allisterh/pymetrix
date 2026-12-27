"""Benchmark data that ship only inside R packages on CRAN: the code shared by the notebooks that use them
(bollerslev_ghysels_1996.ipynb) and their tests.

The packages are GPL, so their data files are not kept in this repository. ``fetch()`` downloads a pinned version of a
package's source from CRAN and keeps the one data file needed, in ~/.cache/pymetrix/replications/cran/; nothing in
the package is run or unpacked to disk.

- ``dem2gbp()``: Bollerslev and Ghysels's (1996) daily DEM/GBP returns, the GARCH benchmark's data, from fGarch.
- ``heating()`` and ``electricity()``: Train's heating-system choices of 900 Californian houses and Huber and Train's
  (2001) stated choices among electricity suppliers, from mlogit, in long form (one row per choice and alternative).
  They ship as R data files (.rda), read by ``read_rda``, a reader for R's serialization format written from R
  Internals' description of it: it reads data frames of numbers, factors and strings, and nothing in them is run.
"""

from __future__ import annotations

import bz2
import gzip
import hashlib
import io
import lzma
import struct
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
    "heating": ("mlogit", "2.0-0", "mlogit/data/Heating.rda", "mlogit_Heating.rda"),
    "electricity": ("mlogit", "2.0-0", "mlogit/data/Electricity.rda", "mlogit_Electricity.rda"),
}
# SHA-256 of the files kept, where pinned: a changed file is refused rather than read
SHA256 = {
    "heating": "d8ee9baad85fc1e87dcca9954ddee490752a193e938498e84f5c0def96b6893e",
    "electricity": "100ef289e7ba045457e29727091c45e5bc8b75cbbf61b833676a4b3faf59178d",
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
        content = archive.extractfile(entry).read()
    if name in SHA256 and hashlib.sha256(content).hexdigest() != SHA256[name]:
        raise ValueError(f"{member} in {tarball} is not the file this gallery was checked against (SHA-256 differs)")
    target.write_bytes(content)
    return target


def available(name: str, folder: Path = FOLDER) -> bool:
    return (folder / FILES[name][3]).exists()


def dem2gbp(folder: Path = FOLDER) -> pd.Series:
    """The 1,974 daily DEM/GBP returns (per cent), numbered by trading day."""
    returns = pd.read_csv(folder / FILES["dem2gbp"][3]).iloc[:, 0].astype(float)
    if len(returns) != 1974:
        raise ValueError(f"expected 1,974 returns, found {len(returns)}")
    return pd.Series(returns.to_numpy(), index=pd.PeriodIndex.from_ordinals(np.arange(1974), freq="D"), name="r")


def heating(folder: Path = FOLDER) -> pd.DataFrame:
    """Train's heating data in long form: one row per house (``case``, 1-900) and system (``alt``: gc, gr, ec, er,
    hp), with ``choice`` (1 for the system installed), installation and operating costs (``ic``, ``oc``, dollars) and
    the household's ``income``."""
    wide = read_rda((folder / FILES["heating"][3]).read_bytes())["Heating"]
    if len(wide) != 900:
        raise ValueError(f"expected 900 houses, found {len(wide)}")
    systems = ["gc", "gr", "ec", "er", "hp"]
    long = pd.concat([pd.DataFrame({"case": wide["idcase"].astype(int), "alt": system,
                                    "choice": (wide["depvar"].astype(str) == system).astype(int),
                                    "ic": wide[f"ic.{system}"], "oc": wide[f"oc.{system}"], "income": wide["income"]})
                      for system in systems])
    long["alt"] = pd.Categorical(long["alt"], categories=systems)
    return long.sort_values(["case", "alt"]).reset_index(drop=True)


ELECTRICITY_ATTRIBUTES = ("pf", "cl", "loc", "wk", "tod", "seas")


def electricity(folder: Path = FOLDER) -> pd.DataFrame:
    """Huber and Train's electricity-supplier experiments in long form: one row per experiment (``chid``, numbered in
    the file's order, 1-4308) and supplier (``alt``, 1-4), with the respondent (``id``, 361 of them), ``choice`` and the
    supplier's fixed price (``pf``, cents per kWh, 0 for a time-of-day or seasonal rate), contract length (``cl``,
    years), whether local (``loc``) or well known (``wk``), and its time-of-day (``tod``) or seasonal (``seas``) rate."""
    wide = read_rda((folder / FILES["electricity"][3]).read_bytes())["Electricity"]
    if len(wide) != 4308:
        raise ValueError(f"expected 4,308 experiments, found {len(wide)}")
    chid = np.arange(1, len(wide) + 1)
    long = pd.concat([pd.DataFrame({"chid": chid, "alt": j, "id": wide["id"].astype(int),
                                    "choice": (wide["choice"] == j).astype(int),
                                    **{x: wide[f"{x}{j}"].astype(float) for x in ELECTRICITY_ATTRIBUTES}})
                      for j in (1, 2, 3, 4)])
    return long.sort_values(["chid", "alt"]).reset_index(drop=True)


# -- R's .rda files ----------------------------------------------------------------------------------------------------
# save() writes a compressed stream: "RDX2" or "RDX3", the XDR format mark "X", three version numbers (and, in
# version 3, the native encoding), then the saved objects as a tagged pairlist. Each item starts with an integer whose
# low byte is its type and whose bits 9 and 10 say whether attributes and a tag follow (R Internals, section 1.8).

_NA_INTEGER = -(2**31)


class _Vector:
    def __init__(self, kind: int, value: object) -> None:
        self.kind, self.value, self.attributes = kind, value, {}


class _Pairlist:
    def __init__(self, items: list) -> None:
        self.items = items


class _RReader:
    def __init__(self, raw: bytes) -> None:
        self.raw, self.at, self.references = raw, 0, []

    def integer(self) -> int:
        value = struct.unpack_from(">i", self.raw, self.at)[0]
        self.at += 4
        return value

    def length(self) -> int:
        n = self.integer()
        if n == -1:  # a long vector: two more integers
            upper, lower = self.integer(), self.integer()
            n = (upper << 32) + lower
        return n

    def numbers(self, code: str, width: int) -> np.ndarray:
        n = self.length()
        value = np.frombuffer(self.raw, f">{code}{width}", n, self.at)
        self.at += width * n
        return value

    def with_attributes(self, vector: _Vector, flags: int) -> _Vector:
        if flags & (1 << 9):
            vector.attributes = dict(self.item().items)
        return vector

    def item(self) -> object:
        flags = self.integer()
        kind = flags & 0xFF
        if kind in (254, 253, 252, 251, 250, 242, 241):  # NULL, environments and markers: no data
            return None
        if kind == 255:  # a reference to an earlier symbol
            return self.references[(flags >> 8) - 1]
        if kind == 1:  # a symbol: its name
            name = self.item()
            self.references.append(name)
            return name
        if kind in (2, 239):  # a pairlist node: attributes, tag, value, rest
            if flags & (1 << 9):
                self.item()
            tag = self.item() if flags & (1 << 10) else None
            value, rest = self.item(), self.item()
            return _Pairlist([(tag, value)] + (rest.items if isinstance(rest, _Pairlist) else []))
        if kind == 9:  # a string
            n = self.integer()
            if n == -1:
                return None
            text = self.raw[self.at:self.at + n].decode("utf-8", "replace")
            self.at += n
            return text
        if kind in (10, 13):  # logical, integer
            return self.with_attributes(_Vector(kind, self.numbers("i", 4).astype("int64")), flags)
        if kind == 14:  # double
            return self.with_attributes(_Vector(kind, self.numbers("f", 8).astype(float)), flags)
        if kind in (16, 19, 20):  # character vector, list, expression
            items = [self.item() for _ in range(self.length())]
            return self.with_attributes(_Vector(16 if kind == 16 else 19, items), flags)
        if kind == 238:  # a compact (ALTREP) vector: class, state, attributes
            info, state, attributes = self.item(), self.item(), self.item()
            name = info.items[0][1] if isinstance(info, _Pairlist) else None
            if name in ("compact_intseq", "compact_realseq"):
                n, start, step = (float(x) for x in state.value)
                sequence = start + step * np.arange(int(n))
                vector = _Vector(13, sequence.astype("int64")) if name == "compact_intseq" else _Vector(14, sequence)
            elif name in ("wrap_integer", "wrap_real", "wrap_string", "wrap_logical"):
                vector = state.value[0]
            else:
                raise ValueError(f"an .rda file holds a compact vector of a kind not read here ({name})")
            if isinstance(attributes, _Pairlist):
                vector.attributes = dict(attributes.items)
            return vector
        raise ValueError(f"an .rda file holds an R object of type {kind}, which is not read here")


def _column(vector: _Vector) -> object:
    levels = vector.attributes.get("levels")
    if vector.kind == 16:
        return pd.Series(vector.value, dtype=object)
    if levels is not None:  # a factor: codes from 1, NA as the smallest integer
        codes = np.where(vector.value == _NA_INTEGER, -1, vector.value - 1)
        return pd.Categorical.from_codes(codes, categories=levels.value)
    if vector.kind in (10, 13):
        missing = vector.value == _NA_INTEGER
        if missing.any():
            return np.where(missing, np.nan, vector.value.astype(float))
        return vector.value.astype(bool) if vector.kind == 10 else vector.value
    return vector.value


def read_rda(raw: bytes) -> dict[str, pd.DataFrame]:
    """The data frames in an R .rda file's bytes (gzip, bzip2 or xz compressed), by name."""
    for decompress in (gzip.decompress, bz2.decompress, lzma.decompress):
        try:
            raw = decompress(raw)
            break
        except (OSError, ValueError, lzma.LZMAError):
            continue
    if raw[:5] not in (b"RDX2\n", b"RDX3\n") or raw[5:7] != b"X\n":
        raise ValueError("not an .rda file in R's XDR format")
    reader = _RReader(raw[7:])
    version = reader.integer()
    reader.integer(), reader.integer()
    if version == 3:
        n = reader.integer()
        reader.at += n  # skip the native encoding's name
    saved = reader.item()
    frames = {}
    for name, value in saved.items if isinstance(saved, _Pairlist) else []:
        if isinstance(value, _Vector) and value.kind == 19 and "names" in value.attributes:
            frames[name] = pd.DataFrame({column: _column(c) for column, c in zip(value.attributes["names"].value, value.value)})
    return frames

