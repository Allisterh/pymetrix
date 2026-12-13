"""Build the consumption demo's data (src/pymetrix/datasets/us_macro.parquet) from FRED (run from the repository root).

    python scripts/make_us_macro.py [--cache DIR]

One quarterly file, read through pymetrix's FRED connector at one ALFRED vintage (``VINTAGE``: the data as published
by that day), so the demo's offline build (``pymetrix.demo("consumption")``) and its live one (``live=True``, which
reads the same addresses) run the same steps on the same kind of data:

    Dataset.read("fred://PCECC96,GDPC1,GPDIC1,TNWBSHNO,GDPPOT?vintage=<VINTAGE>&start=1960Q1")      quarterly
    Dataset.read("fred://DSPIC96,PCEPI,TB3MS,FEDFUNDS?vintage=<VINTAGE>&start=1960-01")             monthly

the monthly series averaged to quarters (``Dataset.to_freq("Q", how="mean")``, as Data > Convert frequency... does:
a quarter missing a month is left missing), both cut at ``END``, the last quarter of real consumption and household
net worth published by VINTAGE. Nothing else is done: the logs, and net worth deflated by the PCE price index, are
the demo's own steps.

    pcecc96    real personal consumption expenditures, billions of chained 2017 dollars, SAAR (BEA)
    dspic96    real disposable personal income, billions of chained 2017 dollars, SAAR (BEA; monthly, averaged)
    tnwbshno   households and nonprofit organisations' net worth, millions of dollars, end of quarter (Federal
               Reserve Board, Financial Accounts of the United States Z.1, table B.101)
    tb3ms      3-month Treasury bill, secondary market rate, percent (Federal Reserve Board, H.15; monthly, averaged)
    gdpc1      real GDP, billions of chained 2017 dollars, SAAR (BEA)
    gpdic1     real gross private domestic investment, billions of chained 2017 dollars, SAAR (BEA)
    pcepi      PCE price index, 2017=100 (BEA; monthly, averaged)
    fedfunds   effective federal funds rate, percent (Federal Reserve Board, H.15; monthly, averaged)
    gdppot     real potential GDP, billions of chained 2017 dollars (Congressional Budget Office; its projection
               beyond the data is cut)

All are in the public domain (FRED: "Public Domain: Citation Requested"). No key is needed: ALFRED's download
(alfredgraph.csv) is read as the connector reads it. FRED's site refuses scripts now and then; ``--cache DIR`` reads
a download from DIR when it is there (``<ID>_<VINTAGE>.csv``), as the connector would have read it, and keeps the
others there, so a download refused to a script can be put there by hand, e.g.
``curl -o DIR/PCECC96_2026-12-11.csv "https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=PCECC96&vintage_date=2026-12-11"``.
"""

from __future__ import annotations

import argparse
import http.client
import time
import urllib.parse
from dataclasses import replace
from pathlib import Path

import pandas as pd

from pymetrix import Dataset
from pymetrix.ext import connectors
from pymetrix.metadata import DatasetMeta

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix" / "datasets" / "us_macro.parquet"
VINTAGE = "2026-12-11"  # ALFRED's vintage: the data as published by Friday 11 December 2026 (Z.1 for 2026Q3 included)
START, END = "1960Q1", "2026Q3"  # END: the last quarter of real consumption and household net worth by VINTAGE
QUARTERLY = ("PCECC96", "GDPC1", "GPDIC1", "TNWBSHNO", "GDPPOT")
MONTHLY = ("DSPIC96", "PCEPI", "TB3MS", "FEDFUNDS")  # averaged to quarters
TITLE = "United States, quarterly: consumption, income, wealth, interest rates, output (FRED)"
LICENSE = ("Source: U.S. Bureau of Economic Analysis (PCECC96, DSPIC96, GDPC1, GPDIC1, PCEPI), Board of Governors of the "
           "Federal Reserve System (TNWBSHNO, Financial Accounts Z.1; TB3MS and FEDFUNDS, H.15), Congressional Budget Office "
           "(GDPPOT), retrieved from FRED and ALFRED, Federal Reserve Bank of St. Louis, https://fred.stlouisfed.org. Works "
           "of the U.S. federal government, in the public domain (FRED: \"Public Domain: Citation Requested\"); cite the "
           "source agencies and FRED. Not endorsed by them.")


def _patient(fetch):
    """FRED's site drops a request now and then: try again, waiting longer each time."""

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
    """Serve ALFRED's downloads from ``cache`` (<ID>_<vintage>.csv) when there, and keep each new one there."""

    def get(url, *args):
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        path = cache / f"{query['id']}_{query['vintage_date']}.csv" if cache is not None and "vintage_date" in query else None
        if path is not None and path.exists():
            return path.read_bytes()
        body = fetch(url, *args)
        if path is not None:
            path.write_bytes(body)
        return body
    return get


def reads() -> tuple[str, str]:
    """The two addresses read (quarterly, monthly), as the demo's live build reads them."""
    return (f"fred://{','.join(QUARTERLY)}?vintage={VINTAGE}&start={START}",
            f"fred://{','.join(MONTHLY)}?vintage={VINTAGE}&start={pd.Period(START, 'Q').asfreq('M', 'start')}")


def build() -> Dataset:
    quarterly_address, monthly_address = reads()
    quarterly = Dataset.read(quarterly_address)
    monthly = Dataset.read(monthly_address).to_freq("Q", how="mean")
    frame = pd.concat([quarterly.frame, monthly.frame], axis=1).sort_index()
    frame = frame.loc[pd.Period(START, "Q"):pd.Period(END, "Q")]
    variables = {**quarterly.variables, **monthly.variables}
    data = Dataset.from_frame(frame, variables=variables)
    description = (f"As published by {VINTAGE} (ALFRED's vintage of that day), {START}-{END}, read by pymetrix's FRED "
                   f"connector: {quarterly_address}; and {monthly_address}, averaged to quarters (Dataset.to_freq('Q', "
                   "how='mean'), a quarter missing a month left missing). No values changed (scripts/make_us_macro.py). "
                   "The consumption demo's data; pymetrix.demo('consumption', live=True) reads the same addresses live.")
    extra = {"vintage": VINTAGE, "start": START, "end": END, "fred_ids": [*QUARTERLY, *MONTHLY],
             "reads": [quarterly_address, monthly_address], "monthly_to_quarterly": {sid.lower(): "mean" for sid in MONTHLY}}
    return replace(data, meta=DatasetMeta(title=TITLE, description=description, license=LICENSE, extra=extra,
                                          vintage=quarterly.meta.vintage))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", type=Path, default=None, help="keep and reuse FRED's downloads here (<ID>_<vintage>.csv)")
    cache = parser.parse_args().cache
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
    connectors._get = _cached(_patient(connectors._get), cache)
    data = build()
    missing = data.frame.isna().sum()
    if missing.any():
        raise SystemExit(f"missing values in {START}-{END}: {missing[missing > 0].to_dict()}")
    data.write(OUT)
    print(OUT.name, data.frame.shape, data.frame.index[0], data.frame.index[-1])


if __name__ == "__main__":
    main()
