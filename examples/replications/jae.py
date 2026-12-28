"""Data from the Journal of Applied Econometrics data archive: the code shared by the notebooks that use them
(greene_count.ipynb) and their tests.

The archive's files keep the terms their authors set. Riphahn, Wambach and Million's (2003) extract of the German
Socio-Economic Panel may be used only for scientific studies, its readme says, so it is not kept in this repository.
``fetch()`` downloads a pinned archive once, checks its SHA-256 (over plain HTTP: the archive's HTTPS certificate does
not verify, and the pin is what vouches for the file), and keeps the one data file it needs, unpacked, in
~/.cache/pymetrix/replications/jae/. The data file is plain text, read as data.

- ``rwm()``: Riphahn, Wambach and Million's 27,326 person-years of the German Socio-Economic Panel, 1984-1994, the
  data of Greene's Table F7.1 (the German health care data).
"""

from __future__ import annotations

import hashlib
import io
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

FOLDER = Path.home() / ".cache" / "pymetrix" / "replications" / "jae"  # gallery.CACHE / "jae"
ARCHIVE = "http://qed.econ.queensu.ca/jae"
# name: (URL of the zip, SHA-256 of the zip, the member kept)
FILES = {
    "rwm": (f"{ARCHIVE}/2003-v18.4/riphahn-wambach-million/rwm-data.zip",
            "a7ce0f03df7a9bf887417c903e2761767ba9cc76d3012c4c89572ec9903e7672", "rwm.data"),
}
MAX_BYTES = 16 * 2**20  # an archive or a member larger than this is refused
RWM_COLUMNS = ("id female year age hsat handdum handper hhninc hhkids educ married haupts reals fachhs abitur univ "
               "working bluec whitec self beamt docvis hospvis public addon").split()


def fetch(name: str, folder: Path = FOLDER) -> Path:
    """The data file of ``name`` (a key of FILES): the zip downloaded once, checked against its pinned SHA-256, and
    its one member unpacked."""
    url, digest, member = FILES[name]
    target = folder / member
    if target.exists():
        return target
    request = urllib.request.Request(url, headers={"User-Agent": "pymetrix-replications"})
    with urllib.request.urlopen(request, timeout=120) as response:
        body = response.read(MAX_BYTES + 1)
    if len(body) > MAX_BYTES:
        raise ValueError(f"{url} is larger than expected")
    if hashlib.sha256(body).hexdigest() != digest:
        raise ValueError(f"{url} is not the file this replication was checked with (its SHA-256 differs)")
    with zipfile.ZipFile(io.BytesIO(body)) as archive:
        info = archive.getinfo(member)
        if info.file_size > MAX_BYTES:
            raise ValueError(f"{member} in {url} is larger than expected")
        data = archive.read(info)
    folder.mkdir(parents=True, exist_ok=True)
    target.with_suffix(".part").write_bytes(data)
    target.with_suffix(".part").replace(target)
    return target


def available(name: str, folder: Path = FOLDER) -> bool:
    return (folder / FILES[name][2]).exists()


def rwm(folder: Path = FOLDER) -> pd.DataFrame:
    """The person-years, numbered ``obs`` (0-27,325), with the archive's 25 variables under Greene's names (its
    readme describes them; upper case, as in his Table F7.1): among them ``DOCVIS``, doctor visits in the last three
    months; ``FEMALE``, ``AGE``, ``EDUC`` (years), ``MARRIED``, ``HHKIDS`` (children under 16 in the household),
    ``HSAT`` (health satisfaction, 0-10) and ``HHNINC``, household monthly net income, here in tens of thousands of
    marks as Greene uses it (mean .35208; the archive's is in marks). Two are added: ``AGESQ``, age squared over
    1,000, and ``CIVIL``, the civil servants (the archive's ``beamt``)."""
    frame = pd.read_csv(folder / "rwm.data", sep=r"\s+", header=None, names=RWM_COLUMNS)
    if len(frame) != 27326:
        raise ValueError(f"expected 27,326 person-years, found {len(frame)}")
    frame.columns = [c.upper() for c in frame.columns]
    frame.insert(0, "obs", range(len(frame)))
    frame["HHNINC"] = frame["HHNINC"] / 10000
    frame["AGESQ"] = frame["AGE"] ** 2 / 1000
    frame["CIVIL"] = frame["BEAMT"]
    return frame
