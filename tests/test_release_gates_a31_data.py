"""Release gates for 0.1.0a31's data paths, each run three ways, which must agree (tests/_three_ways.py): (a) in the
desktop app (the step's generated dialog accepted, or Data → Get data… driven as a user would), (b) as the session's
Python script run in a fresh namespace and (c) as the project saved and reopened.

FRED with a key: fred:// read through FRED's web service (recorded answers, tests/fixtures/connectors; the dummy key of
tests/test_fred_api_route.py), from File → Load from connector… and from Get data with the key typed in its box. The
key is nowhere: not in the data's metadata or provenance, the script, the dialog's code, the saved project's bytes,
the cache, the log or an error. Without a key, FRED's refusal (HTTP 403) is FredDownloadRefused, whose message says
how to get and give a key, in the dialog's error box and in the script alike; a project read with a key reopens
without one, with the data as read.

DBnomics: Get data's search within a dataset (choosing a dataset in the tree points Source at it, and a search then
finds its series), the series found read and replayed (recorded answers, tests/fixtures/connectors/dbnomics).

SDMX output (pymetrix-official-stats[sdmx], through pysdmx): a price index compiled in the plugin's dialogs and written
as SDMX-CSV and SDMX-ML from the Code window. Writing SDMX has no dialog (it is an API, ``pymetrix_official_stats.sdmx``):
the app path is the Code window's step, which the script and the reopened project replay.

Run them with ``pytest -m release_gate`` (docs/releasing.md, "Release gates").
"""

from __future__ import annotations

import json
import logging
import os
import sys
import urllib.parse
import zipfile
from pathlib import Path

import pytest

from _three_ways import agree, floats, qt_app, reopen, run_script, three_ways, through_dialog
from pymetrix import catalogues as K
from pymetrix import connectors as C
from pymetrix.commands import LoadFromConnector, Session
from pymetrix.commands.project import save_project
from pymetrix.commands.session import READ_NOT_KEPT
from pymetrix.ext import connectors as ext

pytestmark = pytest.mark.release_gate

FIX = Path(__file__).parent / "fixtures" / "connectors"
DBN = FIX / "dbnomics"
KEY = "abcdef0123456789dummyfredkey0000"  # tests/test_fred_api_route.py's obvious dummy: never a real key
NOW = "2026-12-20T12:00:00"


# -- recorded answers ---------------------------------------------------------------------------------------------------

def _fred_file(url: str) -> Path | None:
    """FRED's answer to ``url`` (as tests/test_fred_api_route.py routes it), or None for another host."""
    parts = urllib.parse.urlsplit(url)
    query = dict(urllib.parse.parse_qsl(parts.query))
    if parts.netloc == "api.stlouisfed.org":
        assert query.get("api_key") == KEY and query.get("file_type") == "json", "the web service is asked with the key"
        sid = query["series_id"].lower()
        if parts.path.endswith("/series/observations"):
            when = query.get("realtime_start")
            assert when == query.get("realtime_end")
            return FIX / f"fred_api_{sid}{'_' + when.replace('-', '') if when else ''}_observations.json"
        if parts.path.endswith("/fred/series"):
            return FIX / f"fred_api_{sid}_series.json"
        return None
    if "fredgraph.csv" in url:
        return FIX / f"fred_{query['id'].lower()}.csv"
    return None


def _dbnomics_series(query: dict) -> bytes:
    recorded = json.loads((DBN / "series_observations.json").read_text(encoding="utf-8"))
    wanted = query["series_ids"].split(",")
    docs = [d for d in recorded["series"]["docs"] if f"{d['provider_code']}/{d['dataset_code']}/{d['series_code']}" in wanted]
    recorded["series"].update(docs=docs, num_found=len(docs))
    recorded["errors"] = None
    return json.dumps(recorded).encode()


def _dbnomics_file(url: str) -> Path | bytes | None:
    parts = urllib.parse.urlsplit(url)
    if parts.netloc != "api.db.nomics.world":
        return None
    path, query = parts.path.removeprefix("/v22"), dict(urllib.parse.parse_qsl(parts.query))
    if path == "/series" and "series_ids" in query:
        return _dbnomics_series(query)
    if path == "/series/IMF/CPI":
        return DBN / ("series_imf_cpi_search.json" if query.get("q") else "series_imf_cpi_fj.json")
    files = {"/providers": "providers.json", "/providers/IMF": "provider_imf.json", "/providers/ECB": "provider_ecb.json",
             "/datasets/IMF/CPI": "dataset_imf_cpi.json", "/search": "search.json"}
    return DBN / files[path] if path in files else None


@pytest.fixture()
def net(monkeypatch, tmp_path):
    """Every request answered from a recorded response (and listed), with no FRED key, no keychain, a fresh cache
    (PYMETRIX_HOME) and a fixed clock; ``refuse`` makes FRED's anonymous download answer HTTP 403 Forbidden."""
    home = tmp_path / "home"
    monkeypatch.setenv("PYMETRIX_HOME", str(home))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", None)
    C.set_api_key("fred", None)
    asked: list[str] = []
    state = {"refuse": False}

    def fake(url: str) -> bytes:
        asked.append(url)
        if state["refuse"] and "fredgraph.csv" in url:
            raise ConnectionError(f"HTTP 403 Forbidden ({url})")
        answer = _fred_file(url) or _dbnomics_file(url)
        if answer is None:
            raise AssertionError(f"unexpected URL {url}")
        return answer if isinstance(answer, bytes) else answer.read_bytes()

    monkeypatch.setattr(ext, "_get", fake)
    monkeypatch.setattr(ext, "_now", lambda: NOW)
    K.clear_cache()
    yield {"asked": asked, "state": state, "home": home}
    C.set_api_key("fred", None)
    K.clear_cache()


@pytest.fixture()
def first_source():
    """Get data opens on the first source, whatever an earlier test chose last."""
    qt_app()
    from pymetrix.ui.get_data_qt import SOURCE_KEY, _settings

    _settings().remove(SOURCE_KEY)
    yield
    _settings().remove(SOURCE_KEY)


# -- what each path must agree on -----------------------------------------------------------------------------------------

def _unclocked(value):
    """``value`` without when it was read (``retrieved``, at any depth: the clock's)."""
    if isinstance(value, dict):
        return {k: _unclocked(v) for k, v in value.items() if k != "retrieved"}
    if isinstance(value, list):
        return [_unclocked(v) for v in value]
    return value


def _variable(v) -> dict:
    """A series' labels, units and provenance, without when it was read."""
    return _unclocked(json.loads(json.dumps(v.to_dict(), default=str)))


def _meta(meta) -> dict:
    return {"title": meta.title, "description": meta.description, "license": meta.license,
            "vintage": _unclocked(meta.vintage), "extra": _unclocked(json.loads(json.dumps(meta.extra or {}, default=str))),
            "sample": str(meta.sample)}


def datasets_summary(names):
    def view(objects) -> dict:
        out = {}
        for name in names:
            d = objects[name]
            out[name] = {"periods": [str(p) for p in d.frame.index], "freq": d.frame.index.freqstr, "kind": d.kind,
                         "names": list(d.names), **{c: floats(d.frame[c]) for c in d.names},
                         "variables": {n: _variable(v) for n, v in d.variables.items()}, "meta": _meta(d.meta)}
        return out
    return view


def _project_text(project: Path) -> bytes:
    """Every byte the saved project holds (its members' too, when it is an archive)."""
    raw = project.read_bytes()
    if zipfile.is_zipfile(project):
        with zipfile.ZipFile(project) as z:
            raw += b"".join(z.read(n) for n in z.namelist())
    return raw


def _no_key_anywhere(result: dict, net: dict, logged: str, *more: str) -> None:
    """The key is in nothing pymetrix keeps or shows."""
    session, opened = result["session"], result["opened"]
    places = {"script": result["script"], "history": repr(session.history), "log": logged,
              "project": _project_text(result["project"]).decode("latin-1"), **{f"more {i}": m for i, m in enumerate(more)}}
    for which in (session, opened):
        for name, obj in which.objects.items():
            if hasattr(obj, "variables"):
                places[f"{name} metadata"] = json.dumps({n: v.to_dict() for n, v in obj.variables.items()}, default=str)
                places[f"{name} meta"] = repr(obj.meta) + str(obj.meta.extra)
    for record in session.history:
        places[f"step {record.command!r} provenance"] = json.dumps(getattr(record, "call", None) and record.call.to_dict(), default=str) \
            if hasattr(getattr(record, "call", None), "to_dict") else repr(getattr(record, "call", ""))
    if net["home"].exists():
        for f in net["home"].rglob("*"):
            if f.is_file():
                places[f"cache {f.name}"] = f.read_bytes().decode("latin-1")
    leaked = [where for where, text in places.items() if KEY in text]
    assert not leaked, f"the key is in: {leaked}"


# == FRED with a key ====================================================================================================

FRED_STEPS = [LoadFromConnector("fred", "GDPC1", name="gdp"),
              LoadFromConnector("fred", "GDPC1", vintage="2020-01-30", name="gdp_2020"),
              LoadFromConnector("fred", "UNRATE", name="u"),
              LoadFromConnector("fred", "GDPC1", start="1947Q3", end="1948Q2", name="span", names="GDPC1=y")]


def test_fred_with_a_key_three_ways(net, tmp_path, caplog):
    pytest.importorskip("PySide6.QtWidgets")  # Get data's window is part of the journey
    caplog.set_level(logging.DEBUG)
    C.set_api_key("fred", KEY)  # as Get data's key box keeps it: for the session
    view = datasets_summary([s.name for s in FRED_STEPS])
    result = three_ways(tmp_path, FRED_STEPS, view)
    agree(result["a"], result["b"], "script")
    agree(result["a"], result["c"], "project")
    assert result["c warnings"] == []
    assert all(u.startswith("https://api.stlouisfed.org/fred/") for u in net["asked"])  # the key is preferred
    a = result["a"]
    gdp = a["gdp"]["variables"]["gdpc1"]
    assert gdp["description"] == "Real Gross Domestic Product" and gdp["units"] == "Billions of Chained 2017 Dollars"
    assert gdp["source"] == "FRED, Federal Reserve Bank of St. Louis: GDPC1" and gdp["source_key"] == "GDPC1"
    assert a["gdp"]["meta"]["vintage"] == {"policy": "latest"}
    assert a["gdp_2020"]["meta"]["vintage"] == {"policy": "as_of", "date": "2020-01-30"}
    assert "ALFRED vintage as of 2020-01-30" in a["gdp_2020"]["variables"]["gdpc1"]["source"]
    assert a["gdp_2020"]["periods"][-1] == "2019Q4"
    assert a["span"]["names"] == ["y"] and a["span"]["periods"] == ["1947Q3", "1947Q4", "1948Q1", "1948Q2"]
    assert a["u"]["freq"].startswith("M")
    assert "Dataset.read('fred://GDPC1', vintage='latest')" in result["script"]
    # the project keeps the data as read: reopening asks FRED nothing
    asked = len(net["asked"])
    C.set_api_key("fred", None)
    net["state"]["refuse"] = True
    opened, warned = reopen(result["project"])
    assert len(net["asked"]) == asked and warned == []
    agree(a, view(opened.objects), "reopened without a key")
    _no_key_anywhere(result, net, caplog.text)


def test_fred_through_get_data_with_the_key_typed(net, tmp_path, first_source, caplog):
    """Data → Get data…: the key typed in its box (kept for the session), GDPC1 found by its code and read; the step is
    the same Load from connector step, and its script and project agree."""
    caplog.set_level(logging.DEBUG)
    from pymetrix.ui.get_data_qt import get_data

    session = Session()
    g = get_data(session)
    try:
        g.wait()
        g.set_source("fred")
        g.wait()
        g.key.setText(KEY)
        g.key.editingFinished.emit()  # typed, then Tab
        g.wait()
        assert C.api_key("fred") == KEY and not g.remember.isChecked()
        g.add([K.Description("fred", "GDPC1", title="Real Gross Domestic Product", frequency="Quarterly")])
        g.name.setText("gdp")
        preview = g.preview.toPlainText()
        assert g.read() == ["gdp"] and g.last_error == ""
        assert session.history[-1].command == LoadFromConnector("fred", "GDPC1", name="gdp")
        texts = [preview, g.status.text(), g.details.toPlainText()]
    finally:
        g.dialog.close()
    view = datasets_summary(["gdp"])
    a = view(session.objects)
    script = session.script()
    agree(a, view(run_script(script)), "script")
    project = save_project(session, tmp_path / "fred.pymx")
    opened, warned = reopen(project)
    agree(a, view(opened.objects), "project")
    assert warned == []
    _no_key_anywhere({"session": session, "opened": opened, "script": script, "project": project}, net, caplog.text, *texts)


def test_the_key_is_not_in_an_error_or_its_box(net, monkeypatch, caplog):
    """An error whose text holds the request (key and all) is shown without the key, in code and in the dialog's box."""
    pytest.importorskip("PySide6.QtWidgets")
    caplog.set_level(logging.DEBUG)
    C.set_api_key("fred", KEY)

    def echo(url):
        raise ConnectionError(f'HTTP 500 Internal Server Error: {{"error_message": "failed for {KEY}"}} ({url})')

    monkeypatch.setattr(ext, "_get", echo)
    step = LoadFromConnector("fred", "GDPC1", name="gdp")
    with pytest.raises(ConnectionError) as info:
        run_script("from pymetrix import *\n" + step.to_code())
    assert KEY not in str(info.value) and "GDPC1" in str(info.value)
    session = Session()
    box = _dialog_error(session, step)
    shown = "\n".join([box.windowTitle(), box.text(), box.informativeText(), box.detailedText()])
    assert "GDPC1" in shown and KEY not in shown and KEY not in caplog.text
    assert KEY not in repr(session.history)  # nothing kept: no record holds the key


# == FRED without a key =================================================================================================

def _dialog_error(session, step):
    """The step's dialog accepted (OK): the error box it shows (built, not waited on)."""
    from PySide6 import QtWidgets

    from pymetrix.ui.qt import command_dialog

    qt_app()
    dialog = command_dialog(type(step), session, initial=step)
    try:
        assert dialog.code_text() == step.to_code()
        before = len(session.history)
        dialog.findChild(QtWidgets.QDialogButtonBox).accepted.emit()
        # a read that fails is not kept in History (it would only fail again), and its box says so
        assert len(session.history) == before, "a failed read is not kept"
        box = getattr(dialog, "last_error", None)
        assert box is not None, "no error box"
        assert READ_NOT_KEPT in box.informativeText()
        return box
    finally:
        dialog.close()


@pytest.mark.parametrize("vintage", ["", "2020-01-30"])
def test_fred_without_a_key_says_how_to_get_one_every_way(net, tmp_path, vintage, first_source):
    net["state"]["refuse"] = True
    step = LoadFromConnector("fred", "GDPC1", vintage=vintage, name="gdp")
    expected = ext.fred_refused_message("GDPC1", vintage or None)
    for words in ("FRED refused the anonymous download of GDPC1", "free key", "FRED_API_KEY", "Data → Get data…",
                  "this session only", "keychain"):
        assert words in expected, words
    # (a) the dialog: its error box says it, plainly, not a traceback
    box = _dialog_error(Session(), step)
    from pymetrix.ui.messages import titled

    title, text = titled("Load from connector: could not run", expected)  # on a Mac the title leads the text
    assert box.text() == text
    if sys.platform != "darwin":  # macOS's message boxes have no title (Qt ignores it there)
        assert box.windowTitle() == title
    assert "Traceback" not in box.detailedText()
    # Get data says the same
    from pymetrix.ui.get_data_qt import get_data

    g = get_data(Session())
    try:
        g.wait()
        g.add([K.Description("fred", "GDPC1", title="Real Gross Domestic Product", frequency="Quarterly")])
        assert g.read() == [] and g.last_error == ext.fred_refused_message("GDPC1")
    finally:
        g.dialog.close()
    # (b) the script
    with pytest.raises(ext.FredDownloadRefused) as info:
        run_script("from pymetrix import *\n" + step.to_code())
    assert str(info.value) == expected and isinstance(info.value, ConnectionError)
    # (c) a project read with a key reopens without one, with the data as read
    C.set_api_key("fred", KEY)
    net["state"]["refuse"] = False
    session = Session()
    session.run(step)
    view = datasets_summary(["gdp"])
    project = save_project(session, tmp_path / "keyed.pymx")
    C.set_api_key("fred", None)
    net["state"]["refuse"] = True
    opened, warned = reopen(project)
    assert warned == []
    agree(view(session.objects), view(opened.objects), "reopened without a key")
    assert KEY.encode() not in _project_text(project)


# == DBnomics: search within a dataset in Get data ======================================================================

def test_dbnomics_search_within_a_dataset_three_ways(net, tmp_path, first_source):
    from pymetrix.ui.get_data_qt import get_data

    session = Session()
    g = get_data(session)
    try:
        g.wait()
        g.set_source("dbnomics")
        g.wait()
        g.open_node("IMF")
        g.wait()
        g._tree_clicked(g.find_item("IMF/CPI"))  # a dataset chosen: Source points at it
        g.wait()
        assert g.chosen_facets() == {"source": "IMF/CPI"} and "within IMF/CPI" in g.status.text()
        net["asked"].clear()
        g.search("fiji all items")
        g.wait()
        assert any("/v22/series/IMF/CPI?" in u and "q=fiji" in u for u in net["asked"])  # within the dataset
        assert g.results and all(d.kind == "series" and d.code.startswith("IMF/CPI/") for d in g.results)
        codes = [d.code for d in g.results]
        row = codes.index("IMF/CPI/A.FJ.PCPI_IX") if "IMF/CPI/A.FJ.PCPI_IX" in codes else 0
        chosen = g.results[row]
        g.select_rows([row])
        g.wait()
        assert "via DBnomics" in g.details.toPlainText()
        g.add_selected()
        g.name.setText("cpi")
        assert g.read() == ["cpi"] and g.last_error == ""
        step = session.history[-1].command
        assert step.provider == "dbnomics" and step.codes == chosen.code
    finally:
        g.dialog.close()
    view = datasets_summary(["cpi"])
    a = view(session.objects)
    (name,) = a["cpi"]["names"]
    var = a["cpi"]["variables"][name]
    assert "via DBnomics" in var["source"] and var["source_key"] == chosen.code
    assert a["cpi"]["periods"] and any(v is not None for v in a["cpi"][name])
    script = session.script()
    assert f"Dataset.read('dbnomics://{chosen.code}'" in script
    agree(a, view(run_script(script)), "script")
    # the dialog's step, run again through its own (Load from connector) dialog, is the same step
    again = Session()
    through_dialog(again, step)
    agree(a, view(again.objects), "Load from connector dialog")
    project = save_project(session, tmp_path / "dbnomics.pymx")
    asked = len(net["asked"])
    opened, warned = reopen(project)
    assert warned == [] and len(net["asked"]) == asked  # the data as read: DBnomics is not asked again
    agree(a, view(opened.objects), "project")


# == SDMX output from pymetrix-official-stats ===========================================================================

SDMX_FIX = Path(__file__).resolve().parents[1] / "packages" / "pymetrix-official-stats" / "tests" / "fixtures" / "sdmx"

SDMX_CODE = """\
from pymetrix_official_stats.sdmx import read_structure, sdmx_frame, validate, write_sdmx
import datetime
dsd = read_structure({structure!r})
sdmx_cpi = sdmx_frame(cpi.to_frame()[["all", "01"]], dsd, code_dimension="COMMODITY", codes={{"all": "_T"}},
                      fixed={{"FREQ": "M", "GEO_PICT": "FJ", "INDICATOR": "IDX"}}, attributes={{"UNIT_MEASURE": "INDEX"}})
sdmx_report = validate(sdmx_frame(cpi.to_frame()[["all", "01", "07"]], dsd, code_dimension="COMMODITY",
                                  codes={{"all": "_T"}}, fixed={{"FREQ": "M", "GEO_PICT": "FJ", "INDICATOR": "IDX"}}), dsd)
write_sdmx(sdmx_cpi, dsd, {csv!r}, format="csv")
write_sdmx(sdmx_cpi, dsd, {ml!r}, format="ml", sender="FJ_BOS", id="CPI_TEST",
           prepared=datetime.datetime(2026, 12, 21, tzinfo=datetime.timezone.utc))
"""


def test_sdmx_output_of_a_compiled_index_three_ways(tmp_path):
    pytest.importorskip("pysdmx")
    pytest.importorskip("lxml")
    pytest.importorskip("pymetrix_official_stats.sdmx")
    from pymetrix.commands import LoadExample
    from pymetrix.commands.code import RunCode
    from pymetrix_official_stats.app import CompilePriceIndex, ReadClassification, ReadWeights

    out = tmp_path / "out"
    out.mkdir()
    csv, ml = out / "cpi.csv", out / "cpi.xml"
    code = SDMX_CODE.format(structure=str(SDMX_FIX / "spc_df_cpi_structure.xml"), csv=str(csv), ml=str(ml))
    dialog_steps = [LoadExample(dataset="cpi_classification_example", name="classification_table"),
                    LoadExample(dataset="cpi_weights_example", name="weights_table"),
                    LoadExample(dataset="cpi_quotes_example", name="quotes"),
                    ReadClassification(level_names="division, group, class", title="example COICOP"),
                    ReadWeights(weight_period="2023", source="simulated HBS 2023"),
                    CompilePriceIndex(aggregation="Young (the weight period's shares)", rules="CPI Manual 2020",
                                      seasonal="01.1.3", aggregates="07.1.2: regulated carry-forward")]

    def view(objects) -> dict:
        frame, report = objects["sdmx_cpi"], objects["sdmx_report"]
        written = {"csv": csv.read_text(encoding="utf-8"), "ml": ml.read_text(encoding="utf-8")}
        csv.unlink()
        ml.unlink()  # each path must write them again
        return {"columns": list(frame.columns), "rows": frame.astype(str).values.tolist(),
                "values": floats(frame["OBS_VALUE"].astype(float)), "issues": [str(i) for i in report.issues],
                "ok": bool(report.ok), "index": floats(objects["cpi"].to_frame()[["all", "01"]].to_numpy()), **written}

    session = Session()
    session.set_mode("manual")
    for step in dialog_steps:  # (a) the plugin's dialogs...
        through_dialog(session, step)
    session.run(RunCode(code, source="editor"))  # ...and the Code window
    assert session.history[-1].ok
    a = view(session.objects)
    script = session.script()
    b = view(run_script(script))
    project = save_project(session, tmp_path / "sdmx.pymx")
    opened, warned = reopen(project)
    c = view(opened.objects)
    agree(a, b, "script")
    agree(a, c, "project")
    assert warned == []
    assert a["columns"] == ["FREQ", "GEO_PICT", "INDICATOR", "COMMODITY", "TIME_PERIOD", "OBS_VALUE", "UNIT_MEASURE"]
    assert {r[3] for r in a["rows"]} == {"_T", "01"} and a["rows"][0][4] == "2024-12"
    assert not a["ok"] and any("07" in i for i in a["issues"])  # a code outside the code list is named
    assert a["csv"].splitlines()[0].startswith("DATAFLOW,") and "SPC:DF_CPI(3.2)" in a["csv"]
    assert "FJ_BOS" in a["ml"] and "CPI_TEST" in a["ml"]
    # the files read back as the values written
    from pysdmx.io import get_datasets

    csv.write_text(a["csv"], encoding="utf-8")
    back = get_datasets(csv, SDMX_FIX / "spc_df_cpi_structure.xml")[0].data
    assert sorted(back["OBS_VALUE"].astype(float).round(9)) == sorted(round(v, 9) for v in a["values"])
