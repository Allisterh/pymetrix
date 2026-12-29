"""The weekly live provider checks (checks/live, .github/workflows/live-providers.yml), tested offline: their running,
recording, assertions and summary table with fake results and fake responses, a few checks against recorded responses,
and that every bundled connector, SDMX provider and catalogue has a check, in a group the workflow runs. Nothing here
touches the network; the checks themselves run only in that workflow."""

import importlib.util
import io
import json
import re
import sys
import urllib.error
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset
from pymetrix.metadata import Variable

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "checks" / "live"
WORKFLOW = ROOT / ".github" / "workflows" / "live-providers.yml"
FIXTURES = Path(__file__).parent / "fixtures" / "connectors"

if str(LIVE) not in sys.path:
    sys.path.insert(0, str(LIVE))
import livecheck as lc


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


providers = _load("pymetrix_live_providers", LIVE / "providers.py")
run_cli = _load("pymetrix_live_run", LIVE / "run.py")


def _ok():
    return "fine"


def _fails():
    lc.expect(False, "the frequency changed")


def _breaks():
    raise KeyError("OBS_VALUE")


def _result(status, provider="ECB", check="read", message="", group="ecb"):
    return lc.Result(group, provider, check, status, message)


# -- running a check ------------------------------------------------------------------------------------------------------


def test_a_check_is_ok_failed_or_skipped(monkeypatch):
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    assert lc.run_check(lc.Check("g", "P", "fine", _ok)).status == lc.OK
    bad = lc.run_check(lc.Check("g", "P", "changed", _fails))
    assert bad.status == lc.FAILED and bad.message == "the frequency changed"  # its own message, no type name
    broken = lc.run_check(lc.Check("g", "P", "broken", _breaks))
    assert broken.status == lc.FAILED and broken.message == "KeyError: 'OBS_VALUE'"  # any error in the reader fails it
    keyed = lc.run_check(lc.Check("g", "FRED", "search", _ok, needs=("FRED_API_KEY",)))
    assert keyed.status == lc.SKIPPED and "FRED_API_KEY is not set" in keyed.message  # skipped, not failed
    monkeypatch.setenv("FRED_API_KEY", "abcdef0123456789")
    assert lc.run_check(lc.Check("g", "FRED", "search", _ok, needs=("FRED_API_KEY",))).status == lc.OK


def test_a_check_can_skip_itself():
    def later():
        raise lc.CheckSkipped("the provider is down for maintenance this week")

    result = lc.run_check(lc.Check("g", "P", "skips", later))
    assert result.status == lc.SKIPPED and "maintenance" in result.message


def test_a_transient_error_is_tried_once_more_after_a_pause_and_an_assertion_never():
    calls, pauses = [], []

    def flaky():
        calls.append(1)
        if len(calls) == 1:
            raise ConnectionError("could not reach data-api.ecb.europa.eu: timed out")
        return "fine"

    result = lc.run_check(lc.Check("g", "ECB", "flaky", flaky), sleep=pauses.append, pause=30)
    assert result.status == lc.OK and len(calls) == 2 and pauses == [30] and "after 1 retry" in result.message
    down = lc.run_check(lc.Check("g", "ECB", "down", lambda: (_ for _ in ()).throw(ConnectionError("HTTP 503"))),
                        sleep=pauses.append)
    assert down.status == lc.FAILED and "HTTP 503" in down.message and "after 1 retry" in down.message
    pauses.clear()
    calls.clear()

    def wrong():
        calls.append(1)
        lc.expect(False, "no dimension FREQ")

    assert lc.run_check(lc.Check("g", "ECB", "wrong", wrong), sleep=pauses.append).status == lc.FAILED
    assert calls == [1] and pauses == []


def test_a_group_runs_its_checks_in_order_with_a_pause_between():
    checks = [lc.Check("a", "P", "one", _ok), lc.Check("b", "Q", "other", _ok), lc.Check("a", "P", "two", _fails)]
    pauses = []
    results = lc.run_group(checks, "a", sleep=pauses.append, between=1.5)
    assert [r.check for r in results] == ["one", "two"] and pauses == [1.5]
    assert lc.failed(results) and not lc.failed(results[:1])
    assert lc.groups(checks) == ["a", "b"]
    with pytest.raises(ValueError, match="no checks in group 'c'; groups: a, b"):
        lc.run_group(checks, "c")


def test_secrets_never_reach_a_message_or_a_recorded_response(monkeypatch):
    monkeypatch.setenv("FRED_API_KEY", "s3cr3tkey0123456789")

    def leaks():
        raise ValueError("Bad Request (https://api.stlouisfed.org/fred/series?series_id=X&api_key=s3cr3tkey0123456789)")

    result = lc.run_check(lc.Check("fred", "FRED", "leaks", leaks))
    assert "s3cr3tkey" not in result.message and "api_key=***" in result.message
    assert lc.redact("the key s3cr3tkey0123456789 echoed") == "the key *** echoed"
    rec = lc.Recorder()
    rec.record("https://api.stlouisfed.org/fred/series?api_key=s3cr3tkey0123456789&file_type=json", 400,
               b'{"error_message": "s3cr3tkey0123456789 is not registered"}')
    assert "s3cr3tkey" not in json.dumps(rec.responses)


# -- recording the responses ----------------------------------------------------------------------------------------------


def test_the_recorder_keeps_the_first_kb_of_each_response_and_of_an_http_error():
    def read_limited(response, url, limit=None):
        return response.body

    def open_web(request, timeout=60):
        if "missing" in request.full_url:
            raise urllib.error.HTTPError(request.full_url, 404, "Not Found", {}, io.BytesIO(b"NoRecordsFound" * 10))
        return SimpleNamespace(status=200, body=b"x" * 5000)

    module = SimpleNamespace(read_limited=read_limited, open_web=open_web)
    rec = lc.Recorder()
    with rec.patched(module):
        request = SimpleNamespace(full_url="https://example.org/data")
        response = module.open_web(request)
        assert module.read_limited(response, request.full_url) == b"x" * 5000  # the answer itself unchanged
        with pytest.raises(urllib.error.HTTPError) as caught:
            module.open_web(SimpleNamespace(full_url="https://example.org/missing"))
        assert caught.value.read() == b"NoRecordsFound" * 10  # the reader still gets the whole error body
    assert module.read_limited is read_limited and module.open_web is open_web  # put back
    assert [(r["url"], r["status"], r["bytes"], len(r["head"])) for r in rec.responses] == [
        ("https://example.org/data", 200, 5000, 1024), ("https://example.org/missing", 404, 140, 140)]


def test_the_recorder_wraps_pymetrix_s_own_transport(monkeypatch):
    """The names patched are the ones the connectors look up when they fetch: a reader's request is recorded."""
    from pymetrix.ext import connectors

    class Answer:
        status = 200
        headers: dict = {}  # noqa: RUF012  (a fake response's, never changed)

        def __init__(self):
            self._body = io.BytesIO((FIXTURES / "ecb_exr.csv").read_bytes())

        def read(self, n=-1):
            return self._body.read(n)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(connectors, "open_web", lambda request, timeout=60: Answer())
    rec = lc.Recorder()
    with rec.patched():
        data = Dataset.read("sdmx://ECB/EXR/M.USD+GBP.EUR.SP00.A?startPeriod=2024-01&endPeriod=2024-03")
    assert sorted(data.names) == ["gbp", "usd"]
    assert len(rec.responses) == 1 and rec.responses[0]["url"].startswith("https://data-api.ecb.europa.eu/service/data/EXR/")
    assert rec.responses[0]["head"].startswith("KEY,") or "OBS_VALUE" in rec.responses[0]["head"]


def test_a_failed_check_keeps_its_responses_and_they_are_written_for_the_artifact(tmp_path):
    rec = lc.Recorder()

    def fetches_then_fails():
        rec.record("https://stats.bis.org/api/v1/data/WS_CBPOL/M.US", 200, b"<html>moved</html>")
        lc.expect(False, "expected a time series, got none")

    ok = lc.run_check(lc.Check("bis", "BIS", "fine", lambda: rec.record("u", 200, b"x") or "fine"), rec)
    bad = lc.run_check(lc.Check("bis", "BIS", "read WS_CBPOL", fetches_then_fails), rec)
    quiet = lc.run_check(lc.Check("bis", "BIS", "no answer", _breaks), rec)
    assert ok.responses == [] and len(bad.responses) == 1 and quiet.responses == []  # kept for failures only
    written = lc.write_responses([ok, bad, quiet], tmp_path / "responses")
    assert sorted(p.name for p in written) == ["bis-bis-no-answer.txt", "bis-bis-read-ws-cbpol-1.txt"]
    text = (tmp_path / "responses" / "bis-bis-read-ws-cbpol-1.txt").read_text(encoding="utf-8")
    assert "URL: https://stats.bis.org/api/v1/data/WS_CBPOL/M.US" in text and "Status: 200" in text and "<html>moved</html>" in text
    assert "(no response was received)" in (tmp_path / "responses" / "bis-bis-no-answer.txt").read_text(encoding="utf-8")


# -- the results and the summary table ------------------------------------------------------------------------------------


def test_results_round_trip_through_their_files(tmp_path):
    results = [_result(lc.OK, message="6 periods"), _result(lc.FAILED, provider="IMF", group="imf", message="HTTP 500")]
    results[1].responses = [{"url": "u", "status": 500, "bytes": 3, "head": "err"}]
    lc.write_results(results[:1], tmp_path / "r" / "ecb.json")
    lc.write_results(results[1:], tmp_path / "r" / "imf.json")
    back = lc.read_results(sorted((tmp_path / "r").glob("*.json")))
    assert [r.to_json() for r in back] == [r.to_json() for r in results]


def test_the_summary_table_lists_failures_first_with_counts():
    results = [_result(lc.OK, "ECB", "read EXR", "6 periods"), _result(lc.SKIPPED, "FRED", "search", "FRED_API_KEY is not set", "fred"),
               _result(lc.FAILED, "OECD", "read DF_CLI", "HTTP 404 | Not Found\nsee the log", "oecd")]
    table = lc.summary_table(results)
    lines = table.splitlines()
    assert lines[0] == "## Live provider checks" and "1 ok, 1 failed, 1 skipped" in table
    assert lines[4] == "| Provider | Check | Result | Message |"
    rows = [line for line in lines[6:] if line]
    assert [r.split(" | ")[0] for r in rows] == ["| OECD", "| FRED", "| ECB"]  # failed, skipped, ok
    assert "HTTP 404 \\| Not Found see the log" in rows[0] and "❌ failed" in rows[0]  # a pipe escaped, one line
    assert all(row.count(" | ") == 3 for row in rows)
    assert "⏭️ skipped" in rows[1] and "✅ ok" in rows[2]
    assert "No checks ran." in lc.summary_table([])
    long = lc.summary_table([_result(lc.FAILED, message="x" * 2000)])
    assert "x" * (lc.MESSAGE_CHARS - 1) + "…" in long and "x" * lc.MESSAGE_CHARS not in long


def test_the_summary_goes_to_the_step_summary_and_names_groups_without_results(tmp_path, monkeypatch, capsys):
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    lc.write_results([_result(lc.OK, group="ecb")], tmp_path / "ecb.json")
    assert run_cli.main(["summary", str(tmp_path / "ecb.json")]) == 0
    assert "| ECB | read | ✅ ok |" in summary.read_text(encoding="utf-8")
    assert run_cli.main(["summary", "--all-groups", "--fail", str(tmp_path / "ecb.json")]) == 1  # the other groups left none
    out = capsys.readouterr().out
    assert "| oecd | the group's checks | ❌ failed | no results" in out and "| ecb | the group's checks" not in out
    missing = lc.missing_groups([_result(lc.OK, group="ecb")], ["ecb", "imf"])
    assert [(r.group, r.status) for r in missing] == [("imf", lc.FAILED)]


# -- the assertions -------------------------------------------------------------------------------------------------------


def _series(values, freq="M", start="2024-01", name="usd", **meta):
    index = pd.period_range(start, periods=len(values), freq=freq)
    frame = pd.DataFrame({name: values}, index=index)
    var = Variable(name, label=meta.get("label", "US dollar/Euro"), source=meta.get("source", "ECB SDMX"), units=meta.get("units", "USD"))
    return Dataset.from_frame(frame, variables={name: var})


def test_expect_series_checks_shape_frequency_range_and_metadata():
    data = _series([1.08, 1.09, 1.08, 1.07, 1.08, 1.07])
    msg = lc.expect_series(data, freq="M", low=0.8, high=1.5, min_obs=6, names=["usd"], fields=("label", "source", "units"))
    assert msg.startswith("usd: 6 periods (2024-01 to 2024-06), M")
    with pytest.raises(lc.CheckFailed, match="frequency M, expected Q"):
        lc.expect_series(data, freq="Q", low=0.8, high=1.5)
    with pytest.raises(lc.CheckFailed, match=r"usd: 1 value\(s\) outside \[0.8, 1.5\], e.g. 108.0"):
        lc.expect_series(_series([1.08, 1.09, 108.0]), freq="M", low=0.8, high=1.5)  # a scale that changed
    with pytest.raises(lc.CheckFailed, match="usd: 2 values, expected at least 6"):
        lc.expect_series(_series([1.08, np.nan, 1.07]), freq="M", low=0.8, high=1.5, min_obs=6)
    with pytest.raises(lc.CheckFailed, match=r"series \['usd'\], expected \['usd', 'gbp'\]"):
        lc.expect_series(data, freq="M", low=0, high=2, names=["usd", "gbp"])
    with pytest.raises(lc.CheckFailed, match="usd: empty metadata units"):
        lc.expect_series(_series([1.0, 1.1], units=""), freq="M", low=0, high=2, fields=("label", "units"))
    with pytest.raises(lc.CheckFailed, match="the last period is 2024-06, expected later than 2024-06"):
        lc.expect_series(data, freq="M", low=0, high=2, last_after="2024-06")
    annual = _series([3.0, 2.5], freq="Y", start="2020")
    assert "2 periods (2020 to 2021)" in lc.expect_series(annual, freq="A", low=0, high=10)  # "A" and "Y" are one frequency


def test_expect_panel_expect_found_and_expect_dimensions():
    frame = pd.DataFrame({"country": ["JPN", "JPN", "USA", "USA"], "time": pd.PeriodIndex(["2019", "2020"] * 2, freq="Y"),
                          "gdp": [5.1e12, 5.0e12, 2.1e13, 2.1e13]})
    panel = Dataset.from_frame(frame, time="time", entity="country", variables={"gdp": Variable("gdp", label="GDP", source="World Bank")})
    assert lc.expect_panel(panel, entities=["USA", "JPN"], freq="Y", low=1e12, high=1e14) == "gdp: 2 entities, 4 rows"
    with pytest.raises(lc.CheckFailed, match=r"missing \['FRA'\]"):
        lc.expect_panel(panel, entities=["FRA"], freq="Y", low=0, high=1e14)
    with pytest.raises(lc.CheckFailed, match="expected a panel, got time_series"):
        lc.expect_panel(_series([1.0]), entities=[], freq="M", low=0, high=2)

    items = [SimpleNamespace(code=f"ECB/F{i}") for i in range(10)] + [SimpleNamespace(code="ECB/EXR")]
    assert lc.expect_found(items, "ecb/exr", "the search").code == "ECB/EXR"
    with pytest.raises(lc.CheckFailed, match=r"the search: ECB/BSI not among 11 found \(ECB/F0, .*ECB/F7, …\)"):
        lc.expect_found(items, "ECB/BSI", "the search")

    dims = [SimpleNamespace(id="FREQ", codes=(("M", "Monthly"),)), SimpleNamespace(id="CURRENCY", codes=(("USD", "US dollar"),)),
            SimpleNamespace(id="EXR_TYPE", codes=())]
    assert lc.expect_dimensions(dims, ["freq", "CURRENCY"]) == "3 dimensions (FREQ, CURRENCY, EXR_TYPE)"
    with pytest.raises(lc.CheckFailed, match="no dimension GEO"):
        lc.expect_dimensions(dims, ["GEO"])
    with pytest.raises(lc.CheckFailed, match="no codes for EXR_TYPE"):
        lc.expect_dimensions(dims, ["EXR_TYPE"])
    with pytest.raises(lc.CheckFailed, match="3 dimensions, expected at least 4"):
        lc.expect_dimensions(dims, [], min_count=4)


def test_expect_values_refuses_what_is_not_a_number():
    assert lc.expect_values(["1.5", 2, np.nan], 0, 3) == [1.5, 2.0]
    with pytest.raises(lc.CheckFailed, match="'n/a' is not a number"):
        lc.expect_values([1.0, "n/a"], 0, 3)


# -- the checks themselves, against recorded responses (the network replaced) ------------------------------------------


@pytest.fixture()
def recorded(monkeypatch):
    from pymetrix.ext import connectors

    asked = []
    routes = {"alfredgraph.csv?id=GDPC1&vintage_date=2020-01-30": "alfred_gdpc1_20200130.csv",
              "fredgraph.csv?id=GDPC1": "fred_gdpc1.csv"}

    def fake(url, headers=None):
        asked.append(url)
        for pattern, name in routes.items():
            if pattern in url:
                return (FIXTURES / name).read_bytes()
        raise ConnectionError(f"unexpected URL {url}")

    monkeypatch.setattr(connectors, "_get", fake)
    return asked


def test_the_alfred_check_passes_on_the_vintage_as_recorded(recorded):
    result = lc.run_check(lc.Check("fred", "ALFRED", "vintage", providers.alfred_vintage), retries=0)
    assert result.status == lc.OK, result.message
    assert "2019Q3 = 19121.112" in result.message and len(recorded) == 1


def test_a_check_fails_with_a_message_saying_what_changed(recorded):
    """The recorded FRED download stops in 1948: read for 2015 to 2019 it has no quarters, which the check says."""
    result = lc.run_check(lc.Check("fred", "FRED", "read", providers.fred_read), retries=0)
    assert result.status == lc.FAILED and result.message == "0 quarters from 2015Q1 to 2019Q4, expected 20"


def test_the_philly_catalogue_check_needs_no_network(recorded):
    result = lc.run_check(lc.Check("philly", "Philadelphia Fed", "catalogue", providers.philly_catalogue), retries=0)
    assert result.status == lc.OK and recorded == []


def test_the_emerging_checks_read_through_pymetrix_s_transport_and_say_what_is_missing(recorded, monkeypatch):
    """bcb://, bcrp:// and hkma:// download through connectors._get (the transport the checks record): the HKMA check
    against the recorded week of HIBOR says it found too few days for January, not a crash."""
    from pymetrix.ext import connectors

    emerging = FIXTURES / "emerging"

    def fake(url, headers=None):
        recorded.append(url)
        if "hk-interbank-ir-daily" in url:
            return (emerging / "hkma_hibor.json").read_bytes()
        if "efbn-yield-daily" in url:
            return (emerging / "hkma_efbn.json").read_bytes()
        raise ConnectionError(f"unexpected URL {url}")

    monkeypatch.setattr(connectors, "_get", fake)
    result = lc.run_check(lc.Check("emerging", "HKMA", "read", providers.hkma_read), retries=0)
    assert result.status == lc.FAILED and "hibor_overnight" in result.message, result.message
    assert len(recorded) == 2 and all("api.hkma.gov.hk" in u for u in recorded)


def test_the_caches_are_off_while_the_checks_run(tmp_path, monkeypatch):
    from pymetrix import connectors

    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "before"))
    before = connectors.configure_cache()["enabled"]
    with lc.offline_cache(tmp_path / "home"):
        settings = connectors.configure_cache()
        assert settings["enabled"] is False and settings["folder"].startswith(str(tmp_path / "home"))
    assert connectors.configure_cache()["enabled"] == before


# -- every connector checked, in a group the workflow runs ----------------------------------------------------------------


def test_every_bundled_connector_sdmx_provider_and_catalogue_has_a_check():
    from pymetrix import catalogues
    from pymetrix.ext import connectors
    from pymetrix.io import registry

    groups = lc.groups(providers.CHECKS)
    bundled = {s for s, fn in registry._READERS.items() if getattr(fn, "__module__", "").startswith("pymetrix.ext")}
    assert bundled == set(providers.COVERS["schemes"]), "a bundled connector without a live check (checks/live/providers.py)"
    shipped = {s for s, c in catalogues.catalogues().items() if type(c).__module__.startswith("pymetrix.ext")}
    assert shipped == set(providers.COVERS["catalogues"]), "a bundled catalogue without a live check"
    assert set(providers.COVERS["schemes"].values()) | set(providers.COVERS["catalogues"].values()) <= set(groups)
    checked = {c.provider for c in providers.SDMX_CHECKS}
    assert checked == set(connectors.sdmx_providers()), "an SDMX provider without a live check"
    for provider in checked:  # a read, a search of its dataflows and a structure
        names = [c.name for c in providers.SDMX_CHECKS if c.provider == provider]
        assert [n.split()[0] for n in names] == ["read", "search", "structure"], provider
    assert all(c.needs == ("FRED_API_KEY",) for c in providers.CHECKS if c.needs)
    assert len({(c.provider, c.name) for c in providers.CHECKS}) == len(providers.CHECKS)  # each named once


def test_the_workflow_runs_every_group_weekly_and_by_hand():
    text = WORKFLOW.read_text(encoding="utf-8")
    matrix = re.search(r"^\s+group: \[([^\]]*)\]", text, re.MULTILINE)
    assert matrix, "the workflow's matrix of groups"
    assert [g.strip() for g in matrix.group(1).split(",")] == lc.groups(providers.CHECKS)
    cron = re.search(r'cron: "(\d+) (\d+) \* \* (\d)"', text)
    assert cron and cron.group(1) != "0" and "workflow_dispatch:" in text  # weekly, not on the hour
    assert "fail-fast: false" in text and "continue-on-error: false" in text
    assert "secrets.FRED_API_KEY" in text and "GITHUB_STEP_SUMMARY" not in text.split("jobs:")[0]
    assert "live-responses-" in text and "if: failure()" in text
    # no key or address of a person in it
    assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[a-z]{2,}", text)
    assert not re.search(r"\b[0-9a-f]{32}\b", text)  # a FRED key is 32 hex characters


def test_the_live_checks_are_not_collected_by_the_normal_test_run():
    import tomllib

    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["tool"]["pytest"]["ini_options"]
    assert not any(p.startswith("checks") for p in config["testpaths"])
    assert not list(LIVE.glob("test_*.py")) and not list(LIVE.glob("*_test.py")) and not (LIVE / "conftest.py").exists()


# -- the BIS sweep (checks/live/bis_sweep.py) ----------------------------------------------------------------------------

_AVAILABLE = """<?xml version="1.0" encoding="UTF-8"?>
<mes:Structure xmlns:mes="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/message"
               xmlns:str="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/structure"
               xmlns:com="http://www.sdmx.org/resources/sdmxml/schemas/v2_1/common">
  <mes:Structures><str:Constraints><str:ContentConstraint id="CC" agencyID="BIS" type="Actual">
    <str:CubeRegion include="true"><com:KeyValue id="{dim}">{values}</com:KeyValue></str:CubeRegion>
  </str:ContentConstraint></str:Constraints></mes:Structures>
</mes:Structure>"""


def _available(dim, codes):
    return _AVAILABLE.format(dim=dim, values="".join(f"<com:Value>{c}</com:Value>" for c in codes)).encode()


def test_the_bis_sweep_reads_the_codes_an_availability_answer_gives():
    import bis_sweep

    assert bis_sweep.available_codes(_available("REF_AREA", ["CH", "US", "GB"]), "REF_AREA") == ["CH", "US", "GB"]
    assert bis_sweep.available_codes(_available("REF_AREA", ["CH"]), "FREQ") == []


def test_the_bis_sweep_finds_a_key_one_dimension_at_a_time_preferring_monthly_and_the_united_states():
    import bis_sweep

    asked = []
    answers = {"FREQ": ["A", "M", "Q"], "REF_AREA": ["CH", "US"], "UNIT": ["PCT", "IDX"]}

    def get(url):
        asked.append(url)
        dim = url.rsplit("/", 1)[1].split("?")[0]
        return _available(dim, answers[dim])

    assert bis_sweep.find_key("WS_X", ["FREQ", "REF_AREA", "UNIT"], get) == "M.US.IDX"  # UNIT: the first, sorted
    assert [u.split("/api/v1/")[1] for u in asked] == [
        "availableconstraint/WS_X/../all/FREQ?mode=available",
        "availableconstraint/WS_X/M../all/REF_AREA?mode=available",
        "availableconstraint/WS_X/M.US./all/UNIT?mode=available",
    ]
    assert bis_sweep.find_key("WS_ONE", ["FREQ"], get) == "M"
    assert asked[-1].split("/api/v1/")[1] == "availableconstraint/WS_ONE/all/all/FREQ?mode=available"
    with pytest.raises(lc.CheckFailed, match="no available codes for FREQ"):
        bis_sweep.find_key("WS_X", ["FREQ"], lambda url: _available("FREQ", []))


def test_the_bis_sweep_reports_each_dataflow_and_the_step_it_stopped_at():
    import bis_sweep

    def dims(flow):
        if flow == "WS_BAD_STRUCTURE":
            raise RuntimeError("no structure")
        return ["FREQ", "REF_AREA"]

    def key(flow, ids):
        if flow == "WS_NO_DATA":
            raise lc.CheckFailed("no available codes for FREQ given nothing chosen")
        return "M.US"

    def read(flow, series):
        if flow == "WS_BAD_READ":
            raise ValueError("not a number")
        return "3 periods to 2026-11"

    steps = {"dims": dims, "key": key, "read": read}
    good = bis_sweep.sweep_flow("WS_CBPOL", "Policy rates", **steps)
    assert good.ok and good.message == "M.US: 3 periods to 2026-11"
    assert [bis_sweep.sweep_flow(f, "", **steps).step for f in ("WS_BAD_STRUCTURE", "WS_NO_DATA", "WS_BAD_READ")] == \
        ["structure", "key", "read"]

    assert bis_sweep.sweep(lambda: [("WS_CBPOL", "Policy rates")], **steps).startswith("all 1 BIS dataflows")
    flows = [("WS_CBPOL", ""), ("WS_NO_DATA", ""), ("WS_BAD_READ", "")]
    with pytest.raises(lc.CheckFailed, match=r"2 of 3 BIS dataflows failed: WS_NO_DATA \(key: .*WS_BAD_READ \(read: ValueError"):
        bis_sweep.sweep(lambda: flows, **steps)
    with pytest.raises(lc.CheckFailed, match="listed no dataflows"):
        bis_sweep.sweep(lambda: [], **steps)


def test_the_bis_sweep_lists_the_dataflows_through_pymetrix():
    import bis_sweep

    listing = b"""<?xml version="1.0"?><mes:Structure xmlns:mes="m" xmlns:str="s" xmlns:com="c"><mes:Structures>
      <str:Dataflows>
        <str:Dataflow id="WS_CBPOL" agencyID="BIS" version="1.0"><com:Name>Policy rates</com:Name></str:Dataflow>
        <str:Dataflow id="WS_LBS_D_PUB" agencyID="BIS" version="1.0"><com:Name>Locational banking</com:Name></str:Dataflow>
      </str:Dataflows></mes:Structures></mes:Structure>"""
    asked = []
    flows = bis_sweep.list_flows(lambda url: asked.append(url) or listing)
    assert flows == [("WS_CBPOL", "Policy rates"), ("WS_LBS_D_PUB", "Locational banking")]
    assert asked == ["https://stats.bis.org/api/v1/dataflow/BIS"]
