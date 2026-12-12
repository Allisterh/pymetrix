"""Build the QPM demo's data (src/pymetrix/datasets) from Statistics Canada and FRED (run from the repository root).

    python scripts/make_ca_qpm.py [--cache DIR]

Three files, one per frequency, each column exactly as pymetrix's connectors read it (statcan:// and fred://), so the
demo's offline build (``pymetrix.demo("qpm")``) and its live one (``live=True``, which reads the same addresses) run
on the same kind of data:

    ca_quarterly   statcan://v62305752 (real GDP)                      fred://GDPC1,GDPPOT (US real GDP, CBO potential)
    ca_monthly     statcan://v41690914,v2062815 (CPI, the unemployment rate; both seasonally adjusted)
                                                                       fred://CPIAUCSL,FEDFUNDS (US CPI, federal funds rate)
    ca_daily       statcan://v39079 (the Bank of Canada's target rate) fred://DEXCAUS (Canadian dollars per US dollar)

each from 1999 to the end of 2026Q3, the last quarter of Canadian GDP published when they were read (StatCan's
release of 28 November 2026). No values are changed. The sources and their terms: Statistics Canada, tables
36-10-0104-01 (GDP, expenditure-based), 18-10-0006-01 (CPI, seasonally adjusted), 14-10-0287-01 (the Labour Force
Survey's unemployment rate, 15 years and over, seasonally adjusted) and 10-10-0139-01 (the Bank of
Canada's target for the overnight rate, business daily), under the Statistics Canada Open Licence; FRED, Federal
Reserve Bank of St. Louis: GDPC1 (BEA), GDPPOT (Congressional Budget Office), CPIAUCSL (BLS), FEDFUNDS and DEXCAUS
(Board of Governors, H.15 and H.10), all public domain ("Citation Requested"). No key is needed. Needs the network
to www150.statcan.gc.ca and fred.stlouisfed.org; FRED's site is slow now and then, so each request is tried again,
waiting longer each time. ``--cache DIR`` reads a FRED download from DIR when it is there (``<ID>.csv``), as the
connector would have read it, and keeps the others there: a download FRED refuses to a script can be put there by
hand, e.g. ``curl -o DIR/DEXCAUS.csv "https://fred.stlouisfed.org/graph/fredgraph.csv?id=DEXCAUS"``.
"""

from __future__ import annotations

import argparse
import http.client
import time
import urllib.parse
from dataclasses import replace
from datetime import date
from pathlib import Path

import pandas as pd

from pymetrix import Dataset
from pymetrix.ext import canada, connectors
from pymetrix.metadata import DatasetMeta

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix" / "datasets"
END = "2026Q3"  # the last quarter of Canadian GDP (StatCan, 28 November 2026)
READS = {  # file -> (address, what), each read from 1999 to the end of END
    "ca_quarterly": (("statcan://v62305752?start=1999Q1", "Canada's real GDP"),
                     ("fred://GDPC1,GDPPOT?start=1999Q1", "US real GDP and the CBO's real potential GDP")),
    "ca_monthly": (("statcan://v41690914,v2062815?start=1999-01", "Canada's CPI and unemployment rate, seasonally adjusted"),
                   ("fred://CPIAUCSL,FEDFUNDS?start=1999-01", "the US CPI and the effective federal funds rate")),
    "ca_daily": (("statcan://v39079?start=1999-01-01", "the Bank of Canada's target for the overnight rate"),
                 ("fred://DEXCAUS?start=1999-01-01", "Canadian dollars per US dollar (H.10)")),
}
TITLES = {"ca_quarterly": "Canada and the US, quarterly: real GDP; US potential GDP",
          "ca_monthly": "Canada and the US, monthly: consumer prices; Canada's unemployment rate; the federal funds rate",
          "ca_daily": "Canada, business daily: the policy rate; the Canadian dollar per US dollar"}
LICENSE = ("Statistics Canada Open Licence (Statistics Canada series); public domain, citation requested (FRED series: "
           "BEA, CBO, BLS, Federal Reserve Board)")


def _patient(fetch):
    def get(url, *args):
        for attempt in range(6):
            try:
                return fetch(url, *args)
            except (ConnectionError, http.client.HTTPException, TimeoutError):
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))
        raise AssertionError("unreachable")
    return get


def _cached(fetch, cache: Path | None):
    def get(url, *args):
        sid = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query)).get("id")
        path = cache / f"{sid}.csv" if cache is not None and sid else None
        if path is not None and path.exists():
            return path.read_bytes()
        body = fetch(url, *args)
        if path is not None:
            path.write_bytes(body)
        return body
    return get


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=None, help="keep and reuse FRED's downloads here (<ID>.csv)")
    cache = parser.parse_args().cache
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    connectors._get = _cached(_patient(connectors._get), cache)
    canada._fetch = _patient(canada._fetch)
    today = date.today().isoformat()
    for file, reads in READS.items():
        parts = []
        for address, _ in reads:
            data = Dataset.read(address)
            parts.append(data.select(span=(None, _last(data, END))))
        frame = pd.concat([p.frame for p in parts], axis=1).sort_index()
        variables = {k: v for p in parts for k, v in p.variables.items()}
        merged = Dataset.from_frame(frame, variables=variables)
        reads_text = "; ".join(f"{a} ({w})" for a, w in reads)
        meta = DatasetMeta(title=TITLES[file], license=LICENSE,
                           description=f"Read on {today} by pymetrix's connectors, to {END}: {reads_text}. No values changed "
                                       "(scripts/make_ca_qpm.py).",
                           extra={"retrieved": today, "reads": [a for a, _ in reads], "end": END})
        merged = replace(merged, meta=meta)
        merged.write(OUT / f"{file}.parquet")
        print(file, merged.frame.shape, merged.frame.index[0], merged.frame.index[-1])


def _last(data: Dataset, quarter: str) -> str:
    """The last period of ``data``'s frequency in ``quarter``."""
    freq = data.frame.index.freqstr
    return str(pd.Period(quarter, "Q").asfreq("D" if freq.startswith(("D", "B")) else freq[0], "end"))


if __name__ == "__main__":
    main()
