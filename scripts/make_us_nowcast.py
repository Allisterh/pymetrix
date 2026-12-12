"""Build the GDP nowcast demo's data (src/pymetrix/datasets) from FRED and ALFRED (run from the repository root).

    python scripts/make_us_nowcast.py [--cache DIR]

Three files, read through pymetrix's FRED connector, so the demo's offline build (``pymetrix.demo("gdp_nowcast")``)
and its live one (``live=True``, which reads FRED and ALFRED) run the same steps on the same kind of data:

    us_activity                 Dataset.read("fred://PAYEMS,INDPRO,RSAFS,HOUST,PCEC96?vintage=<AS_OF>&start=1999-01")
    us_gdp                      Dataset.read("fred://GDPC1?vintage=<AS_OF>&start=1999Q1")
    us_nowcast_vintages.csv     every ALFRED vintage of the six series published from VINTAGES_FROM to LAST_VINTAGE
                                (and the one before), as a long table: series, period, released, value, each row a
                                value first published, or revised, on that day (File > Import vintages... reads it)

The first two are the data as they stood on AS_OF, the day the Bureau of Economic Analysis published its advance
estimate of TRACKED's GDP: the monthly indicators and real GDP as ALFRED keeps them for that day (the GDP figure of
TRACKED is that first estimate). The vintages are what ALFRED keeps of each series' releases, values from 1999 on.

The series, all in the public domain (FRED tags them "Public Domain: Citation Requested"): real GDP (BEA, GDPC1),
total nonfarm payroll employment (BLS, PAYEMS), industrial production (Federal Reserve Board, INDPRO), advance retail
and food services sales (Census Bureau, RSAFS), housing starts (Census Bureau and HUD, HOUST) and real personal
consumption expenditures (BEA, PCEC96). Purchasing managers' surveys are left out: the ISM's are copyrighted and not
redistributable, and the regional Federal Reserve surveys (Philadelphia, New York) are "Copyrighted: Citation
Required" on FRED.

No values are changed: as ALFRED gives them (the vintage file keeps a value only where it is new or changed, which
is the same information). One cut: real personal consumption by month (PCEC96) starts in 2007 since BEA's
comprehensive update of September 2023, so its vintages are kept from 2007-01 (the earlier vintages also had
1999-2006), as the snapshot of 30 July 2025 has it. ALFRED's answers are read without an API key: through the connector's ALFRED download
(``fred://ID?vintage=``), the list of each series' vintage dates from ALFRED's series page (or, with FRED_API_KEY
set, from ``pymetrix.vintages.read_vintages``, which then gives the values too). ``--cache DIR`` keeps each
download in DIR (``<ID>_<vintage>.csv``, and each series' vintage dates as ``<ID>.vintages.txt``) and reuses it
on the next run; ALFRED's site is slow and refuses requests now and then (each is tried again, waiting longer each
time), and a download can be put in the cache by hand, e.g. ``curl -o DIR/PAYEMS_2025-07-30.csv
"https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=PAYEMS&vintage_date=2025-07-30"``. Needs the network to alfred.stlouisfed.org
(and api.stlouisfed.org with a key).
"""

from __future__ import annotations

import argparse
import http.client
import re
import time
import urllib.parse
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from pymetrix import Dataset
from pymetrix.connectors import api_key
from pymetrix.ext import connectors
from pymetrix.metadata import DatasetMeta

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix" / "datasets"
MONTHLY = ("PAYEMS", "INDPRO", "RSAFS", "HOUST", "PCEC96")
QUARTERLY = ("GDPC1",)
FIRST_MONTH, FIRST_QUARTER = "1999-01", "1999Q1"  # the values kept: from 1999 (growth rates from 1999-02 and 1999Q2)
TRACKED, AS_OF = "2025Q2", "2025-07-30"  # the quarter the demo follows, and the day its GDP's advance estimate came out
VINTAGES_FROM, LAST_VINTAGE = "2021-06-01", AS_OF  # the vintages kept (and the last one before VINTAGES_FROM)
SINCE = {"PCEC96": "2007-01"}  # real PCE by month starts in 2007 since BEA's 2023 comprehensive update: earlier vintages' values before are left out
PAUSE = 1.0  # seconds between requests to ALFRED
LICENSE = ("Source: U.S. Bureau of Economic Analysis (GDPC1, PCEC96), U.S. Bureau of Labor Statistics (PAYEMS), Board of "
           "Governors of the Federal Reserve System (INDPRO), U.S. Census Bureau (RSAFS; HOUST with the U.S. Department of "
           "Housing and Urban Development), retrieved from FRED and ALFRED, Federal Reserve Bank of St. Louis, "
           "https://fred.stlouisfed.org and https://alfred.stlouisfed.org. Works of the U.S. federal government, in the "
           "public domain (FRED: \"Public Domain: Citation Requested\"); cite the source agencies and FRED/ALFRED. Not "
           "endorsed by them.")


CACHE: Path | None = None  # --cache


def _patient(fetch: object) -> object:
    """ALFRED drops or refuses a request now and then: try again, waiting longer each time."""

    def get(url: str) -> bytes:
        for attempt in range(8):
            try:
                return fetch(url)  # type: ignore[operator]
            except (ConnectionError, OSError, http.client.HTTPException) as exc:
                if attempt == 7:
                    raise
                print(f"  again in {5 * (attempt + 1)} s: {exc}")
                time.sleep(5 * (attempt + 1))
        raise AssertionError

    return get


def _cached(cache: Path | None) -> None:
    """Serve ALFRED's downloads from ``cache`` (<ID>_<vintage>.csv) when there, and keep each new one there."""
    global CACHE
    fetch = _patient(connectors._get)
    if cache is None:
        connectors._get = fetch
        return
    CACHE = cache
    cache.mkdir(parents=True, exist_ok=True)

    def get(url: str) -> bytes:
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        if "alfredgraph.csv" not in url or "vintage_date" not in query:
            return fetch(url)
        path = cache / f"{query['id']}_{query['vintage_date']}.csv"
        if path.is_file():
            return path.read_bytes()
        time.sleep(PAUSE)
        body = fetch(url)
        path.write_bytes(body)
        return body

    connectors._get = get


def _vintage_dates(sid: str) -> list[str]:
    """Every vintage date ALFRED lists for ``sid`` (its series page's download form; kept in the cache as <ID>.vintages.txt)."""
    kept = CACHE / f"{sid}.vintages.txt" if CACHE is not None else None
    if kept is not None and kept.is_file():
        return kept.read_text().split()
    page = connectors._get(f"https://alfred.stlouisfed.org/series/downloaddata?seid={sid}").decode()
    start = page.find("form_selected_vintage_dates")
    dates = sorted(set(re.findall(r'value="(\d{4}-\d{2}-\d{2})"', page[start:page.find("</select>", start)])))
    if kept is not None:
        kept.write_text("\n".join(dates))
    return dates


def _wanted(dates: list[str]) -> list[str]:
    before = [d for d in dates if d < VINTAGES_FROM]
    return ([before[-1]] if before else []) + [d for d in dates if VINTAGES_FROM <= d <= LAST_VINTAGE]


def _vintages(sid: str, first: str) -> dict[str, pd.Series]:
    """{vintage date: the series as published that day} for the vintages kept, through the FRED connector."""
    name = sid.lower()
    if api_key("fred"):  # ALFRED's API: every vintage in one answer
        from pymetrix.vintages import read_vintages

        table = read_vintages(sid, start=first)
        return {str(d.date()): table.values[d].dropna() for d in table.vintage_dates if str(d.date()) in _wanted([str(c.date()) for c in table.vintage_dates])}
    out = {}
    for day in _wanted(_vintage_dates(sid)):
        data = Dataset.read(f"fred://{sid}?vintage={day}&start={first}")
        out[day] = data.frame[name].dropna()
    return out


def _since(sid: str, vintages: dict[str, pd.Series]) -> dict[str, pd.Series]:
    """Each vintage from the first period every vintage kept has (``SINCE``)."""
    if sid not in SINCE:
        return vintages
    first = pd.Period(SINCE[sid])
    return {day: values[values.index >= first] for day, values in vintages.items()}


def _changes(vintages: dict[str, pd.Series]) -> pd.DataFrame:
    """Each vintage's values that are new or changed since the vintage before (all of the first one's)."""
    rows, before = [], pd.Series(dtype=float)
    for day, values in sorted(vintages.items()):
        old = before.reindex(values.index)
        new = values[old.isna() | ~np.isclose(values.to_numpy(float), old.to_numpy(float), rtol=0, atol=0)]
        rows += [(str(p), day, float(v)) for p, v in new.items()]
        gone = before.index.difference(values.index)
        if len(gone):
            raise SystemExit(f"{day}: periods dropped from a vintage ({', '.join(map(str, gone))}): not kept by this layout")
        before = values
    return pd.DataFrame(rows, columns=["period", "released", "value"])


def _snapshot(ids: tuple[str, ...], first: str, title: str, what: str) -> Dataset:
    data = Dataset.read(f"fred://{','.join(ids)}?vintage={AS_OF}&start={first}")
    description = (f"{what}, as published by {AS_OF} (ALFRED's vintage of that day), the day the advance estimate of "
                   f"{TRACKED}'s GDP came out; read through pymetrix's FRED connector, exactly as it returns them (no "
                   "values changed). scripts/make_us_nowcast.py builds it; pymetrix.demo(\"gdp_nowcast\", live=True) reads "
                   "the same data live. Each series' releases since 2021 are in us_nowcast_vintages.csv.")
    extra = {"vintage": AS_OF, "tracked": TRACKED, "fred_ids": list(ids)}
    return replace(data, meta=DatasetMeta(title=title, description=description, license=LICENSE, extra=extra, vintage=data.meta.vintage))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=None, help="keep (and reuse) ALFRED's downloads in this folder")
    _cached(parser.parse_args().cache)
    frames = []
    for sid in (*MONTHLY, *QUARTERLY):
        first = FIRST_QUARTER if sid in QUARTERLY else FIRST_MONTH
        changes = _changes(_since(sid, _vintages(sid, first)))
        frames.append(changes.assign(series=sid.lower()))
        print(f"{sid}: {changes['released'].nunique()} vintages, {len(changes)} values new or revised")
    table = pd.concat(frames)[["series", "period", "released", "value"]]
    path = OUT / "us_nowcast_vintages.csv"
    table.to_csv(path, index=False, float_format="%.10g", lineterminator="\n")
    print(f"{path.name}: {len(table)} rows, {path.stat().st_size} bytes")
    monthly = _snapshot(MONTHLY, FIRST_MONTH, f"US monthly activity indicators, {FIRST_MONTH} on, as of {AS_OF} (FRED/ALFRED)",
                        "Payroll employment (PAYEMS, thousands), industrial production (INDPRO, an index), retail and "
                        "food services sales (RSAFS, millions of dollars), housing starts (HOUST, thousands of units, annual "
                        "rate) and real personal consumption expenditures (PCEC96, billions of chained dollars, annual "
                        "rate), monthly, seasonally adjusted")
    gdp = _snapshot(QUARTERLY, FIRST_QUARTER, f"US real GDP, {FIRST_QUARTER} on, as of {AS_OF} (FRED/ALFRED)",
                    "Real gross domestic product (GDPC1, billions of chained dollars, seasonally adjusted annual rate), "
                    "quarterly")
    from pymetrix.vintage_files import read_vintage_file

    archive = read_vintage_file(str(path))
    for data in (monthly, gdp):  # the snapshots are the vintages as they stood that day
        known = archive.as_of(AS_OF, series=data.names)
        assert np.allclose(known.frame[data.names].loc[data.frame.index].to_numpy(float), data.frame.to_numpy(float),
                           equal_nan=True), data.names
        assert data.frame.dropna(how="all").index[-1] == known.frame.dropna(how="all").index[-1]
    for name, data in (("us_activity", monthly), ("us_gdp", gdp)):
        out = OUT / f"{name}.parquet"
        data.write(str(out))
        print(f"{out.name}: {len(data.frame)} rows, {len(data.names)} series, {out.stat().st_size} bytes")


if __name__ == "__main__":
    main()
