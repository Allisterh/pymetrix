"""ALFRED's answers kept on disk (read_vintages' cache): reused, refreshed or turned off, never holding the key, and
said in the provenance of what is made from a cached copy; several series read in one call, with a pause between
requests; listed, cleared (all, by series, by age) and kept under a size limit. From the recorded response: never the
network."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest

from pymetrix import connectors, vintages
from pymetrix.vintages import (
    clear_vintage_cache,
    configure_vintage_cache,
    read_vintages,
    revision_analysis,
    vintage_cache_dir,
    vintage_cache_info,
)

FIXTURES = Path(__file__).parent / "fixtures" / "connectors"
KEY = "cachekey0123456789abcdef01234567"


@pytest.fixture()
def alfred(monkeypatch, tmp_path):
    """ALFRED answered from the recorded response (for any series, echoing the key once); the URLs asked for; pauses."""
    from pymetrix.ext import connectors as ext

    asked: list[str] = []
    body = json.loads((FIXTURES / "alfred_gdpc1.json").read_text(encoding="utf-8"))
    body["notes"] = f"requested with api_key={KEY}"  # a provider that echoes the key: never kept

    def fake(url: str) -> bytes:
        asked.append(url)
        assert "api.stlouisfed.org/fred/series/observations?series_id=" in url
        return json.dumps(body).encode()

    slept: list[float] = []
    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setattr(vintages.time, "sleep", slept.append)
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    connectors.set_api_key("fred", KEY)
    yield asked, slept
    connectors.set_api_key("fred", None)
    connectors.configure_cache(enabled=True)
    configure_vintage_cache(max_mb=None)


def _files():
    folder = vintage_cache_dir()
    return sorted(folder.glob("*.json")) if folder.exists() else []


def test_a_cached_copy_is_used_and_said_to_be(alfred):
    asked, _ = alfred
    first = read_vintages("GDPC1")
    assert len(asked) == 1 and not first.cached and len(_files()) == 1
    assert vintage_cache_dir().parts[-3:] == ("home", "cache", "alfred")
    again = read_vintages("GDPC1")
    assert len(asked) == 1  # not asked again
    pd.testing.assert_frame_equal(again.values, first.values)
    assert again.retrieved == first.retrieved and f"fetched {first.retrieved}" in again.cached
    # the record of what is made from it: a cached copy, and when it was fetched
    prov = revision_analysis(again, releases=2).provenance
    assert f"fetched {first.retrieved}" in prov.spec["cached"]
    assert "cached" not in revision_analysis(first, releases=2).provenance.spec
    # never the key: not in the copy, its name or what it records of the request
    text = _files()[0].read_text(encoding="utf-8")
    assert KEY not in text and KEY not in _files()[0].name and "api_key" not in json.loads(text)["request"]
    assert KEY not in again.cached and KEY not in again.source


def test_refresh_and_turning_the_cache_off(alfred):
    asked, _ = alfred
    read_vintages("GDPC1")
    read_vintages("GDPC1", refresh=True)
    assert len(asked) == 2  # asked again, and the copy replaced
    for f in _files():
        f.unlink()
    table = read_vintages("GDPC1", cache=False)
    assert len(asked) == 3 and not _files() and not table.cached  # neither read nor written
    connectors.configure_cache(enabled=False)  # off for the session
    read_vintages("GDPC1")
    read_vintages("GDPC1")
    assert len(asked) == 5 and not _files()


def test_how_long_a_copy_is_used(alfred):
    asked, _ = alfred
    read_vintages("GDPC1")
    read_vintages("GDPC1", vintages=["2019-08-01", "2019-12-31"])  # vintages all past when fetched
    assert len(asked) == 2 and len(_files()) == 2

    def age(days):
        for f in _files():
            entry = json.loads(f.read_text(encoding="utf-8"))
            entry["fetched"] = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
            f.write_text(json.dumps(entry), encoding="utf-8")

    age(0.5)
    read_vintages("GDPC1")
    assert len(asked) == 2  # every vintage: kept for a day
    age(3)
    read_vintages("GDPC1", vintages=["2019-08-01", "2019-12-31"])
    assert len(asked) == 2  # past vintages do not change: kept for good
    read_vintages("GDPC1")
    assert len(asked) == 3  # a new vintage may have come out


def test_several_series_in_one_call(alfred):
    asked, slept = alfred
    tables = read_vintages(["GDPC1", "PAYEMS"], vintages=["2019-08-01", "2019-12-31"])
    assert list(tables) == ["gdpc1", "payems"] and all(t.values.shape[1] == 2 for t in tables.values())
    assert ["series_id=GDPC1" in asked[0], "series_id=PAYEMS" in asked[1]] == [True, True]
    assert slept == [vintages.PAUSE]  # a pause between the two requests
    again = read_vintages(["GDPC1", "PAYEMS"], vintages=["2019-08-01", "2019-12-31"])
    assert len(asked) == 2 and slept == [vintages.PAUSE] and all(t.cached for t in again.values())  # both cached: no pause
    with pytest.raises(ValueError, match="given twice"):
        read_vintages(["GDPC1", "gdpc1"])


def _age(path, days):
    entry = json.loads(path.read_text(encoding="utf-8"))
    entry["fetched"] = (datetime.now() - timedelta(days=days)).isoformat(timespec="seconds")
    path.write_text(json.dumps(entry), encoding="utf-8")


def test_listing_and_clearing_the_cache(alfred):
    asked, _ = alfred
    assert vintage_cache_info().empty and vintage_cache_info().attrs["bytes"] == 0
    read_vintages("GDPC1")
    read_vintages("GDPC1", vintages=["2019-08-01", "2019-12-31"])
    read_vintages("PAYEMS")
    info = vintage_cache_info()
    assert sorted(info["series"]) == ["GDPC1", "GDPC1", "PAYEMS"]
    window = info[info["realtime_start"] == "2019-08-01"].iloc[0]
    assert window["realtime_end"] == "2019-12-31" and window["final"] and window["observations"] > 0
    assert not info[info["realtime_start"] == vintages.EARLIEST]["final"].any()
    assert info.attrs["bytes"] == sum(Path(f).stat().st_size for f in info["file"]) > 0 and info.attrs["max_mb"] is None
    assert KEY not in info.to_string()
    # by age: one copy made old, the others kept
    old = Path(info[info["series"] == "PAYEMS"]["file"].iloc[0])
    _age(old, 40)
    assert clear_vintage_cache(older_than=30) == 1 and not old.exists() and len(_files()) == 2
    assert clear_vintage_cache(older_than="12h") == 0
    # by series, then all; an unreadable copy is listed and cleared too
    assert clear_vintage_cache(series="gdpc1") == 2 and not _files()
    read_vintages("GDPC1")
    (vintage_cache_dir() / "broken.json").write_text("{not json", encoding="utf-8")
    info = vintage_cache_info()
    assert len(info) == 2 and (info["series"] == "").sum() == 1
    assert clear_vintage_cache() == 2 and not _files()
    read_vintages("GDPC1")
    assert len(asked) == 5  # asked again once the copy went
    with pytest.raises(ValueError, match="must not be negative"):
        clear_vintage_cache(older_than=-1)


def test_a_size_limit_removes_the_oldest_copies(alfred):
    read_vintages("GDPC1")
    read_vintages("PAYEMS")
    read_vintages("INDPRO")
    info = vintage_cache_info()
    size = int(info["bytes"].max())
    files = {row.series: Path(row.file) for row in info.itertuples()}
    _age(files["GDPC1"], 0.3)
    _age(files["PAYEMS"], 0.2)
    # room for two copies: the one fetched longest ago goes
    settings = configure_vintage_cache(max_mb=2.5 * size / 1024 / 1024)
    assert settings["max_mb"] == pytest.approx(2.5 * size / 1024 / 1024) and settings["bytes"] <= 2.5 * size
    assert not files["GDPC1"].exists() and files["PAYEMS"].exists() and files["INDPRO"].exists()
    # a new copy is kept, the oldest of the others going to make room
    read_vintages("GDPC1")
    assert sorted(vintage_cache_info()["series"]) == ["GDPC1", "INDPRO"]
    assert vintage_cache_info().attrs["max_mb"] == pytest.approx(2.5 * size / 1024 / 1024)
    # a limit smaller than one copy keeps the one just written
    configure_vintage_cache(max_mb=1e-6)
    read_vintages("PAYEMS")
    assert list(vintage_cache_info()["series"]) == ["PAYEMS"]
    assert configure_vintage_cache(max_mb=None)["max_mb"] is None
    with pytest.raises(ValueError, match="positive"):
        configure_vintage_cache(max_mb=0)


# -- the copy a project keeps of a vintage read ------------------------------------------------------------------------

def test_a_projects_copy_of_vintages_reads_back_exactly():
    """A table, or tables by series (a list of ALFRED series), keeps every value (missing ones too), the periods'
    frequency, the vintage dates and what is said of where they came from."""
    import numpy as np
    import pandas as pd

    from pymetrix.commands.project import _vintage_json, _vintage_object
    from pymetrix.vintages import VintageTable

    a = VintageTable("gdp", pd.DataFrame({"2020-01-31": [1.0, 0.1 + 0.2, np.nan], "2020-04-30": [1.1, 2.1, 3.0]},
                                         index=pd.PeriodIndex(["2019Q2", "2019Q3", "2019Q4"], freq="Q")),
                     source="alfred", retrieved="2026-12-26T10:00:00Z", units="Billions", license="public domain")
    b = VintageTable("ip", pd.DataFrame({"2020-02-14": [99.5, 100.25]}, index=pd.PeriodIndex(["2019-12", "2020-01"], freq="M")))
    for obj in (a, {"gdpc1": a, "indpro": b}):
        back = _vintage_object(_vintage_json(obj))
        pairs = [(obj, back)] if isinstance(obj, VintageTable) else [(obj[k], back[k]) for k in obj]
        assert isinstance(obj, VintageTable) or list(back) == list(obj)
        for x, y in pairs:
            pd.testing.assert_frame_equal(x.values, y.values, check_exact=True)
            assert (x.variable, x.source, x.retrieved, x.units, x.license) == (y.variable, y.source, y.retrieved, y.units, y.license)
    assert _vintage_json(pd.DataFrame()) is None and _vintage_json({}) is None


def test_an_exported_script_reads_each_vintage_read_as_read(tmp_path):
    """A list of series (tables by series) is written a file per series; a name read twice with different vintages
    gets a numbered copy for each read, so each step reads its own."""
    import numpy as np
    import pandas as pd

    from pymetrix.calls import Call
    from pymetrix.commands.script_export import _bundle_vintages
    from pymetrix.commands.session import CommandRecord
    from pymetrix.vintages import VintageTable

    def table(x: float) -> VintageTable:
        return VintageTable("gdp", pd.DataFrame({"2020-01-31": [x, np.nan]}, index=pd.PeriodIndex(["2019Q3", "2019Q4"], freq="Q")),
                            source="alfred")

    def step(name: str, obj: object, series: object = "GDPC1") -> CommandRecord:
        call = Call(function="pymetrix:read_vintages", arguments={"series": series}, output=name)
        return CommandRecord(call, f"{name} = read_vintages({series!r})", ok=True, outputs=(name,), loaded=obj)

    records = [step("both", {"gdpc1": table(1.0), "indpro": table(2.0)}, ["GDPC1", "INDPRO"]),
               step("g", table(1.0)), step("g", table(1.5)), step("h", None)]
    code = {id(r): r.code for r in records}
    inputs: dict = {}
    _bundle_vintages(records, tmp_path, code, inputs)
    assert code[id(records[0])] == ("both = {'gdpc1': VintageTable.read('inputs/vintages/both-gdpc1.json'), "
                                    "'indpro': VintageTable.read('inputs/vintages/both-indpro.json')}  # the vintages as read from GDPC1, INDPRO")
    assert code[id(records[1])].startswith("g = VintageTable.read('inputs/vintages/g-1.json')")
    assert code[id(records[2])].startswith("g = VintageTable.read('inputs/vintages/g-2.json')")
    assert code[id(records[3])] == "h = read_vintages('GDPC1')"  # nothing kept: read as before
    assert VintageTable.read(tmp_path / "inputs/vintages/g-2.json").values.iloc[0, 0] == 1.5
    assert sorted(inputs) == ["inputs/vintages/both-gdpc1.json", "inputs/vintages/both-indpro.json",
                              "inputs/vintages/g-1.json", "inputs/vintages/g-2.json"]
