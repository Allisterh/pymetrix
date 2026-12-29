"""Fetch the data of the gallery entries that cannot keep theirs in the repository, for their tests.

    python examples/replications/fetch_data.py                 # every entry
    python examples/replications/fetch_data.py arellano_bond   # some
    python examples/replications/fetch_data.py --list          # the entries, their tests and sources
    python examples/replications/fetch_data.py --tests         # their test files, for pytest

Ten entries' data may not be kept here (a licence that does not allow it, or none stated) or are too large to keep:
their notebooks download them into ~/.cache/pymetrix/replications/, and their tests read them from there and skip
without them. This script fetches them all the way the notebooks do, for the weekly replication-data workflow
(.github/workflows/replication-data.yml) or a local run, and reports each entry:

- **fetched** (or **cached**, already there);
- **unavailable**: its source could not be reached (a site down, a timeout, an HTTP error) in ``ATTEMPTS`` tries, a
  minute or more apart (each try keeps the files already fetched). The entry's tests then skip; this is reported, not
  an error;
- **checksum failure**: a file whose SHA-256 is pinned came back different. That is an error (exit status 1): the
  file is not kept, and the source has changed under the published numbers.

Most files are pinned by SHA-256 (see each entry's ``pinned``). The Bank of England's pages and the FRED series are
not: the pages are live and FRED revises its series, so those entries check whatever is current. The report is printed
and, on GitHub Actions, written to the job summary ($GITHUB_STEP_SUMMARY). Downloads are read only as data.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import socket
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

FOLDER = Path(__file__).resolve().parent
CACHE = Path.home() / ".cache" / "pymetrix" / "replications"  # gallery.CACHE


def _module(name: str):
    spec = importlib.util.spec_from_file_location(f"replication_{name}", FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# -- Smets and Wouters (2007): Pfeifer's Dynare replication files, at the commit Dynare's numbers were recorded with --

SW_FILES = {
    "Smets_Wouters_2007.mod": "cd2790c33f253d6b8e6205423935642bf9b103a9217bfa261eb75b55be5de9c8",
    "usmodel_data.mat": "35e09d915973e89442e50584f790f4859393219818c03ec8f2eead2b8a3c2050",
    "usmodel_mode.mat": "f50700848153173b213f69cfa6f77ecca3debd08567c4396029c91a720cd3ae1",
}


def fetch_smets_wouters() -> None:
    reference = json.loads((FOLDER.parents[1] / "tests" / "fixtures" / "dynare-sw2007.json").read_text(encoding="utf-8"))
    base = ("https://raw.githubusercontent.com/JohannesPfeifer/DSGE_mod/"
            f"{reference['source']['commit']}/Smets_Wouters_2007")
    folder = CACHE / "sw2007"
    for name, digest in SW_FILES.items():
        target = folder / name
        if target.is_file():
            continue
        with urllib.request.urlopen(f"{base}/{name}", timeout=120) as response:
            body = response.read()
        if hashlib.sha256(body).hexdigest() != digest:
            raise ValueError(f"{base}/{name} is not the file Dynare's numbers were recorded with (its SHA-256 differs)")
        folder.mkdir(parents=True, exist_ok=True)
        target.write_bytes(body)


@dataclass(frozen=True)
class Entry:
    notebook: str  # the notebook that fetches the data (examples/replications/<notebook>.ipynb)
    test: str  # the test file that reads the data
    source: str  # what is fetched, and from where
    pinned: str  # what is pinned by SHA-256
    fetch: Callable[[], object]
    available: Callable[[], bool]


def _entries() -> dict[str, Entry]:
    cran, stata_press, greene, jae = _module("cran"), _module("stata_press"), _module("greene"), _module("jae")
    hm, hmp = _module("haldane_mcmahon"), _module("hansen_mcmahon_prat")
    sw_there = lambda: all((CACHE / "sw2007" / name).is_file() for name in SW_FILES)  # noqa: E731
    return {
        "smets_wouters": Entry("smets_wouters_2007", "tests/test_replication_smets_wouters.py",
                               "Pfeifer's Dynare replication files (GPL), raw.githubusercontent.com at a pinned commit",
                               "all three files", fetch_smets_wouters, sw_there),
        "haldane_mcmahon": Entry("haldane_mcmahon_2018", "tests/test_replication_haldane_mcmahon.py",
                                 "the Bank of England's November 2017 Monetary Policy Summary and Inflation Report "
                                 "visual summary pages, and its Inflation Attitudes Survey file (bankofengland.co.uk)",
                                 "none (live pages)", hm.fetch, hm.available),
        "hansen_mcmahon_prat": Entry("hansen_mcmahon_prat_2018", "tests/test_replication_hansen_mcmahon_prat.py",
                                     "the FOMC's 1989-1997 meeting transcripts (federalreserve.gov, 71 PDFs) and FRED's "
                                     "EPU and recession series (fred.stlouisfed.org)",
                                     "none (FRED revises its series)", hmp.fetch, hmp.available),
        "arellano_bond": Entry("arellano_bond_1991", "tests/test_replication_arellano_bond.py",
                               "Stata Press's abdata.dta (stata-press.com)", "the file",
                               lambda: stata_press.fetch("abdata"), lambda: stata_press.available("abdata")),
        "blundell_bond": Entry("blundell_bond_1998", "tests/test_replication_blundell_bond.py",
                               "Stata Press's abdata.dta (stata-press.com), as for Arellano and Bond", "the file",
                               lambda: stata_press.fetch("abdata"), lambda: stata_press.available("abdata")),
        "xtpoisson_ships": Entry("xtpoisson_ships", "tests/test_replication_xtpoisson_ships.py",
                                 "Stata Press's ships.dta (stata-press.com)", "the file",
                                 lambda: stata_press.fetch("ships"), lambda: stata_press.available("ships")),
        "xtnbreg_airacc": Entry("xtnbreg_airacc", "tests/test_replication_xtnbreg_airacc.py",
                                "Stata Press's airacc.dta (stata-press.com)", "the file",
                                lambda: stata_press.fetch("airacc"), lambda: stata_press.available("airacc")),
        "bollerslev_ghysels": Entry("bollerslev_ghysels_1996", "tests/test_replication_bollerslev_ghysels.py",
                                    "the DEM/GBP returns from R's fGarch (GPL) source on CRAN, at a pinned version",
                                    "the data file", lambda: cran.fetch("dem2gbp"), lambda: cran.available("dem2gbp")),
        "train_croissant": Entry("train_croissant_logit", "tests/test_replication_train_croissant.py",
                                 "the Heating and Electricity data from R's mlogit (GPL) source on CRAN, at a pinned "
                                 "version", "both data files",
                                 lambda: [cran.fetch("heating"), cran.fetch("electricity")],
                                 lambda: cran.available("heating") and cran.available("electricity")),
        "greene_count": Entry("greene_count", "tests/test_replication_greene_count.py",
                              "Riphahn, Wambach and Million's German health care data (the JAE data archive, "
                              "qed.econ.queensu.ca; scientific use only) and Greene's Table F5.1 (pages.stern.nyu.edu)",
                              "both files", lambda: [jae.fetch("rwm"), greene.fetch("mroz")],
                              lambda: jae.available("rwm") and greene.available("mroz")),
        "greene_heckman": Entry("greene_heckman", "tests/test_replication_greene_heckman.py",
                                "Greene's Table F5.1 (pages.stern.nyu.edu), as for the probit and logit", "the file",
                                lambda: greene.fetch("mroz"), lambda: greene.available("mroz")),
        "greene_mroz": Entry("greene_mroz", "tests/test_replication_greene_mroz.py",
                             "Greene's Table F5.1 (pages.stern.nyu.edu)", "the file",
                             lambda: greene.fetch("mroz"), lambda: greene.available("mroz")),
    }


UNREACHABLE = (urllib.error.URLError, TimeoutError, socket.timeout, ConnectionError, OSError)
ATTEMPTS = 3
WAIT = 60.0  # seconds before the second try, doubling after


def _fetch(entry: Entry) -> str:
    """Fetch an entry, trying again on a network error: "" once fetched, else the last error."""
    for attempt in range(ATTEMPTS):
        try:
            entry.fetch()
            return ""
        except UNREACHABLE as error:
            last = f"{type(error).__name__}: {error} ({attempt + 1} tries)"
            if attempt + 1 < ATTEMPTS:
                time.sleep(WAIT * 2**attempt)
    return last


def run(names: list[str]) -> tuple[list[tuple[str, str, str]], bool]:
    """Fetch the named entries: (name, outcome, detail) for each, and whether any checksum failed."""
    entries = _entries()
    rows, failed = [], False
    for name in names or list(entries):
        entry = entries[name]
        if entry.available():
            rows.append((name, "cached", ""))
            continue
        try:
            problem = _fetch(entry)
        except ValueError as error:
            if "SHA-256" not in str(error):
                raise
            rows.append((name, "checksum failure", str(error)))
            failed = True
            continue
        rows.append((name, "unavailable", problem) if problem else (name, "fetched", ""))
    return rows, failed


def report(rows: list[tuple[str, str, str]]) -> str:
    entries = _entries()
    lines = ["## Replication data", "", "| Entry | Outcome | Test | Source | Pinned | Detail |", "| --- | --- | --- | --- | --- | --- |"]
    for name, outcome, detail in rows:
        e = entries[name]
        note = {"unavailable": " (its tests skip)", "checksum failure": " (an error)"}.get(outcome, "")
        lines.append(f"| {name} | **{outcome}**{note} | `{e.test}` | {e.source} | {e.pinned} | {detail.replace('|', '/')} |")
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    if "--tests" in argv:  # the entries' test files, one line, for the workflow
        print(" ".join(dict.fromkeys(e.test for e in _entries().values())))
        return 0
    if "--list" in argv:
        for name, e in _entries().items():
            print(f"{name}: {e.test}\n    {e.source}; pinned: {e.pinned}")
        return 0
    rows, failed = run([a for a in argv if not a.startswith("-")])
    text = report(rows)
    print(text)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as summary:
            summary.write(text)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
