"""fred:// through FRED's web service when there is an API key, and a clear message when FRED refuses the anonymous
graph download (fredgraph.csv: HTTP 403 Access Denied from its CDN). Recorded responses only: no network."""

import json
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix import connectors as C
from pymetrix.ext import connectors

FIXTURES = Path(__file__).parent / "fixtures" / "connectors"
KEY = "abcdef0123456789dummyfredkey0000"  # an obvious dummy: never a real key


def _route(url: str) -> str:
    """The fixture file answering ``url``: FRED's web service (by path, series and vintage) or its graph CSV."""
    parts = urllib.parse.urlsplit(url)
    query = dict(urllib.parse.parse_qsl(parts.query))
    if parts.netloc == "api.stlouisfed.org":
        assert query.get("api_key") == KEY and query.get("file_type") == "json"
        sid = query["series_id"].lower()
        if parts.path.endswith("/series/observations"):
            when = query.get("realtime_start")
            assert when == query.get("realtime_end")  # one day's data
            return f"fred_api_{sid}{'_' + when.replace('-', '') if when else ''}_observations.json"
        assert parts.path.endswith("/fred/series")
        return f"fred_api_{sid}_series.json"
    if "alfredgraph.csv" in url:
        return "alfred_gdpc1_20200130.csv"
    return f"fred_{query['id'].lower()}.csv"


@pytest.fixture()
def answers(monkeypatch):
    """Answer FRED's URLs from recorded responses; the URLs asked for are listed."""
    asked: list[str] = []

    def fake(url: str) -> bytes:
        asked.append(url)
        return (FIXTURES / _route(url)).read_bytes()

    monkeypatch.setattr(connectors, "_get", fake)
    monkeypatch.setattr(connectors, "_now", lambda: "2026-12-20T12:00:00")
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    C.set_api_key("fred", None)
    yield asked
    C.set_api_key("fred", None)


def _key(monkeypatch, how: str) -> None:
    if how == "session":
        C.set_api_key("fred", KEY)
    else:
        monkeypatch.setenv("FRED_API_KEY", KEY)


def _unclocked(vintage: object) -> object:
    """A dataset's vintage without the time it was retrieved, which two reads a second apart do not share."""
    return {k: v for k, v in vintage.items() if k != "retrieved"} if isinstance(vintage, dict) else vintage


def _same(a: Dataset, b: Dataset) -> None:
    """The two reads are the same dataset: the values, periods, names, sources, vintages and the dataset's metadata."""
    pd.testing.assert_frame_equal(a.frame, b.frame)
    assert a.names == b.names and a.kind == b.kind and a.meta.title == b.meta.title
    assert _unclocked(a.meta.vintage) == _unclocked(b.meta.vintage)  # when each was retrieved is the clock's
    for name in a.names:
        va, vb = a.variables[name], b.variables[name]
        # not retrieved (the clock's), nor adjustment: only the web service says whether a series is seasonally adjusted
        for field in ("label", "source", "source_key", "scale"):
            assert getattr(va, field) == getattr(vb, field), field
        assert (va.vintage and va.vintage.released) == (vb.vintage and vb.vintage.released)  # retrieved: the clock's


@pytest.mark.parametrize("how", ["session", "environment"])
@pytest.mark.parametrize("address", ["fred://GDPC1", "fred://UNRATE", "fred://DGS10", "fred://GDPC1?vintage=2020-01-30",
                                     "fred://GDPC1?start=1947Q3&end=1948Q2", "fred://GDPC1?vintage=2020-01-30&start=2019Q1"])
def test_the_web_service_and_the_download_give_the_same_dataset(answers, monkeypatch, address, how):
    by_csv = Dataset.read(address)
    assert all("stlouisfed.org/graph/" in u for u in answers)
    answers.clear()
    _key(monkeypatch, how)
    by_api = Dataset.read(address)
    assert answers and all(u.startswith("https://api.stlouisfed.org/fred/") for u in answers)  # the key is preferred
    _same(by_api, by_csv)


def test_the_web_service_adds_the_series_metadata(answers, monkeypatch):
    _key(monkeypatch, "session")
    gdp = Dataset.read("fred://GDPC1").variables["gdpc1"]
    assert gdp.description == "Real Gross Domestic Product" and gdp.units == "Billions of Chained 2017 Dollars"
    assert gdp.extra["fred"] == {"frequency": "Quarterly", "seasonal_adjustment": "Seasonally Adjusted Annual Rate",
                                 "last_updated": "2026-11-25 07:56:01-06", "observation_start": "1947-01-01",
                                 "observation_end": "2026-07-01"}
    assert gdp.vintage is None  # the latest data: as the download, no release date is claimed


def test_the_web_service_sets_the_seasonal_adjustment(answers, monkeypatch):
    """FRED's seasonal_adjustment_short sets the series' adjustment: SAAR and SA are adjusted, NSA is not."""
    _key(monkeypatch, "session")
    for address, name, expected in (("fred://GDPC1", "gdpc1", "sa"), ("fred://UNRATE", "unrate", "sa"),
                                    ("fred://DGS10", "dgs10", "nsa")):
        assert Dataset.read(address).variables[name].adjustment.value == expected, address


def test_missing_values_and_daily_dates(answers, monkeypatch):
    by_csv = Dataset.read("fred://DGS10")
    _key(monkeypatch, "session")
    by_api = Dataset.read("fred://DGS10")
    for data in (by_csv, by_api):
        assert data.frame.index.freqstr.startswith("D") and np.isnan(data["dgs10"].iloc[0])  # "." is missing
        assert data["dgs10"].iloc[1] == pytest.approx(3.95)


def test_a_vintage_is_one_days_real_time_period(answers, monkeypatch):
    _key(monkeypatch, "session")
    old = Dataset.read("fred://GDPC1", vintage="2020-01-30")
    observations = [u for u in answers if "/series/observations" in u][0]
    assert "realtime_start=2020-01-30" in observations and "realtime_end=2020-01-30" in observations
    assert old["gdpc1"][pd.Period("2019Q3", "Q")] == pytest.approx(19121.112) and str(old.frame.index[-1]) == "2019Q4"
    assert "ALFRED vintage as of 2020-01-30" in old.variables["gdpc1"].source
    assert old.meta.vintage == {"policy": "as_of", "date": "2020-01-30"}


def test_the_web_service_pages_through_long_series(answers, monkeypatch):
    _key(monkeypatch, "session")
    whole = json.loads((FIXTURES / "fred_api_gdpc1_observations.json").read_text())
    rows = whole["observations"]

    def paged(url):
        answers.append(url)
        query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query))
        if url.split("?")[0].endswith("/series/observations"):
            offset = int(query["offset"])
            return json.dumps({**whole, "offset": offset, "observations": rows[offset:offset + 3]}).encode()
        return (FIXTURES / "fred_api_gdpc1_series.json").read_bytes()

    monkeypatch.setattr(connectors, "_get", paged)
    data = Dataset.read("fred://GDPC1")
    assert len(data.frame) == len(rows) == 8 and sum("offset=" in u for u in answers) == 3


def test_an_unknown_series_is_named(answers, monkeypatch):
    _key(monkeypatch, "session")

    def refuse(url):
        raise ConnectionError(f"HTTP 400 Bad Request: {(FIXTURES / 'fred_api_error_no_series.json').read_text().strip()} ({url})")

    monkeypatch.setattr(connectors, "_get", refuse)
    with pytest.raises(ValueError, match="FRED did not return NOPE: is the ID right") as info:
        Dataset.read("fred://NOPE")
    assert KEY not in str(info.value)


def _refused_403(url):
    raise ConnectionError(f"HTTP 403 Forbidden ({url})")


@pytest.mark.parametrize("answer", ["status", "page"])
@pytest.mark.parametrize("address", ["fred://GDPC1", "fred://GDPC1?vintage=2020-01-30"])
def test_without_a_key_a_refused_download_says_how_to_get_one(answers, monkeypatch, answer, address):
    """FRED's CDN answers fredgraph.csv with 403 Access Denied (or the same page where the CSV should be): the reader
    says so, and how to read the series instead, rather than a bare HTTP error."""
    page = (FIXTURES / "fred_403.html").read_bytes()
    monkeypatch.setattr(connectors, "_get", _refused_403 if answer == "status" else (lambda url: page))
    with pytest.raises(connectors.FredDownloadRefused) as info:
        Dataset.read(address)
    said = str(info.value)
    assert isinstance(info.value, ConnectionError)
    for words in ("FRED refused the anonymous download of GDPC1", "free key", "FRED_API_KEY", "Data → Get data…",
                  "this session only", "keychain"):
        assert words in said, words
    assert ("as of 2020-01-30" in said) == ("vintage" in address)


def test_other_download_errors_are_unchanged(answers, monkeypatch):
    def down(url):
        raise ConnectionError("could not reach fred.stlouisfed.org: timed out")

    monkeypatch.setattr(connectors, "_get", down)
    with pytest.raises(ConnectionError, match="could not reach") as info:
        Dataset.read("fred://GDPC1")
    assert not isinstance(info.value, connectors.FredDownloadRefused)


def test_the_key_is_never_kept_or_shown(answers, monkeypatch, tmp_path):
    """Not in the dataset (its metadata and provenance), the saved file, the session's script or history, nor an
    error, whatever FRED's answer echoes."""
    from pymetrix.commands import Session
    from pymetrix.commands.data_tools import LoadFromConnector

    monkeypatch.setenv("FRED_API_KEY", KEY)
    data = Dataset.read("fred://GDPC1?vintage=2020-01-30")
    assert KEY not in json.dumps({n: v.to_dict() for n, v in data.variables.items()}, default=str)
    assert KEY not in repr(data.meta) and KEY not in str(data.meta.extra)
    data.write(tmp_path / "gdp.parquet")
    assert KEY.encode() not in (tmp_path / "gdp.parquet").read_bytes()
    s = Session()
    s.run(LoadFromConnector("fred", "GDPC1", name="gdp"))
    assert KEY not in s.script() and KEY not in repr(s.history)

    def echo(url):  # an error whose message holds the request, key and all
        raise ConnectionError(f'HTTP 500 Internal Server Error: {{"error_message": "failed for {KEY}"}} ({url})')

    monkeypatch.setattr(connectors, "_get", echo)
    with pytest.raises(ConnectionError) as info:
        Dataset.read("fred://GDPC1")
    assert KEY not in str(info.value) and "GDPC1" in str(info.value)

    def bad_key(url):
        raise ConnectionError(f'HTTP 400 Bad Request: {{"error_code":400,"error_message":"Bad Request.  The value for '
                              f'variable api_key is not registered.  Read https://fred.stlouisfed.org/docs/api/api_key.html '
                              f'for more information."}} ({url})')

    monkeypatch.setattr(connectors, "_get", bad_key)
    with pytest.raises(ConnectionError, match="refused the API key") as info:
        Dataset.read("fred://GDPC1")
    assert KEY not in str(info.value)
