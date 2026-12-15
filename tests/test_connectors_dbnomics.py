"""dbnomics://: DBnomics' v22 web service, read, searched and browsed from recorded responses (tests/fixtures/connectors/
dbnomics, the service's own JSON cut to a few series, datasets and values). The series request is answered as DBnomics
answers it: the recorded series asked for, and an error for each it does not have."""

import io
import json
import sys
import urllib.parse
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from pymetrix import Dataset
from pymetrix import connectors as C
from pymetrix.commands import LoadFromConnector, Session
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.ext import connectors as ext
from pymetrix.io import connectors as described

FIX = Path(__file__).parent / "fixtures" / "connectors" / "dbnomics"
FILES = {"/providers": "providers.json", "/providers/IMF": "provider_imf.json", "/providers/ECB": "provider_ecb.json",
         "/datasets/IMF/CPI": "dataset_imf_cpi.json", "/search": "search.json"}


def _series(query: dict[str, str]) -> bytes:
    recorded = json.loads((FIX / "series_observations.json").read_text(encoding="utf-8"))
    wanted = query["series_ids"].split(",")
    docs = [d for d in recorded["series"]["docs"] if f"{d['provider_code']}/{d['dataset_code']}/{d['series_code']}" in wanted]
    have = {f"{d['provider_code']}/{d['dataset_code']}/{d['series_code']}" for d in docs}
    recorded["series"].update(docs=docs, num_found=len(docs))
    recorded["errors"] = [dict(zip(("provider_code", "dataset_code", "series_code"), w.split("/", 2)), message="Could not load series")
                          for w in wanted if w not in have] or None
    return json.dumps(recorded).encode()


@pytest.fixture()
def net(monkeypatch, tmp_path):
    """Every request answered from a recorded response (and listed); a fresh cache."""
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    asked: list[str] = []

    def fake(url: str) -> bytes:
        asked.append(url)
        parts = urllib.parse.urlsplit(url)
        assert parts.netloc == "api.db.nomics.world" and parts.path.startswith("/v22/"), url
        path, query = parts.path.removeprefix("/v22"), dict(urllib.parse.parse_qsl(parts.query))
        if path == "/series" and "series_ids" in query:
            return _series(query)
        if path in FILES:
            return (FIX / FILES[path]).read_bytes()
        if path == "/series/IMF/CPI":
            return (FIX / ("series_imf_cpi_search.json" if query.get("q") else "series_imf_cpi_fj.json")).read_bytes()
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(ext, "_get", fake)
    return asked


def test_series_keep_the_original_providers_name_code_and_terms(net):
    data = Dataset.read("dbnomics://IMF/CPI/M.FJ.PCPI_IX,M.FJ.PCPI_PC_CP_A_PT")  # the second of the same dataset
    query = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(net[-1]).query))
    assert query["series_ids"] == "IMF/CPI/M.FJ.PCPI_IX,IMF/CPI/M.FJ.PCPI_PC_CP_A_PT" and query["observations"] == "1"
    assert data.names == ["m_fj_pcpi_ix", "m_fj_pcpi_pc_cp_a_pt"] and data.frame.index.freqstr.startswith("M")
    assert [str(p) for p in data.frame.index] == ["2025-01", "2025-02", "2025-03", "2025-04", "2025-05", "2025-06"]
    assert list(data["m_fj_pcpi_ix"]) == [127.3, 125.7, 126.5, 125.7, 126.1, 126.3]
    var = data.variables["m_fj_pcpi_ix"]
    assert var.label == "Monthly – Fiji – Consumer Price Index, All items"
    # the IMF's series, reached through DBnomics: not a DBnomics source
    assert var.source == "International Monetary Fund (IMF) / CPI via DBnomics: M.FJ.PCPI_IX"
    assert var.source_key == "IMF/CPI/M.FJ.PCPI_IX" and var.retrieved
    assert var.extra["provider"] == "IMF" and var.extra["provider_name"] == "International Monetary Fund"
    assert var.extra["dataset"] == "CPI" and var.extra["via"] == "DBnomics"
    assert var.extra["access"] == "https://api.db.nomics.world/v22/series/IMF/CPI/M.FJ.PCPI_IX?observations=1"
    assert var.extra["page"] == "https://db.nomics.world/IMF/CPI/M.FJ.PCPI_IX"
    assert var.extra["terms_of_use"] == "http://datahelp.imf.org/tos"
    assert var.vintage.released == date(2025, 8, 30)  # the dataset's last update, as DBnomics gives it
    assert data.meta.license.startswith("International Monetary Fund (IMF) terms of use: http://datahelp.imf.org/tos")
    assert data.meta.extra["access"] == net[-1]


def test_several_providers_one_frequency_and_periods_cut_here(net):
    data = Dataset.read("dbnomics://IMF/CPI/M.FJ.PCPI_IX,ECB/EXR/M.USD.EUR.SP00.A")
    ecb = data.variables["m_usd_eur_sp00_a"]
    assert ecb.source == "European Central Bank (ECB) / EXR via DBnomics: M.USD.EUR.SP00.A" and ecb.vintage is None  # no update date
    assert "International Monetary Fund (IMF) terms" in data.meta.license and "European Central Bank (ECB) terms" in data.meta.license
    assert np.isnan(data["m_usd_eur_sp00_a"].iloc[0]) and data["m_usd_eur_sp00_a"].iloc[-1] == pytest.approx(1.1063523809523812)
    quarterly = Dataset.read("dbnomics://IMF/IFS/Q.FJ.11____XDC?start=2010Q1&end=2010Q4")
    assert [str(p) for p in quarterly.frame.index] == ["2010Q1", "2010Q2", "2010Q3", "2010Q4"]  # 2009Q4 and 2011Q1 cut
    assert quarterly.variables["q_fj_11____xdc"].source.startswith("International Monetary Fund (IMF) / IFS via DBnomics")


def test_refusals_say_what_is_wrong(net):
    with pytest.raises(SpecificationError, match="different frequencies"):
        Dataset.read("dbnomics://IMF/CPI/M.FJ.PCPI_IX,A.FJ.PCPI_IX")
    with pytest.raises(SpecificationError, match="DBnomics has no series IMF/CPI/M.FJ.NOPE"):
        Dataset.read("dbnomics://IMF/CPI/M.FJ.NOPE")
    with pytest.raises(SpecificationError, match="PROVIDER/DATASET/SERIES"):
        Dataset.read("dbnomics://M.FJ.PCPI_IX")
    with pytest.raises(SpecificationError, match="give DBnomics series"):
        Dataset.read("dbnomics://")


def test_search_finds_datasets_then_a_datasets_series(net):
    conn = described()["dbnomics"]
    assert conn.search and "dataset" in conn.search_note and "dbnomics" in C.searchable()
    found = C.search("dbnomics", "fiji consumer prices")
    assert found[0].code == "IMF/IFS" and found[0].kind == "dataset" and "9 of its 193984 series match" in found[0].notes
    assert found[0].source == "International Monetary Fund (IMF) via DBnomics"
    assert [s.code for s in C.search("dbnomics", "fiji consumer prices", source="IMF")] == ["IMF/IFS", "IMF/WEO:2008-04"]  # the IMF's
    series = C.search("dbnomics", "fiji all items", source="IMF/CPI")
    assert "/v22/series/IMF/CPI?q=fiji+all+items" in net[-1]
    assert series[0].code == "IMF/CPI/A.FJ.PCPI_IX" and series[0].kind == "series" and series[0].frequency == "annual"
    assert series[0].address == "dbnomics://IMF/CPI/A.FJ.PCPI_IX" and series[0].source == "International Monetary Fund (IMF) / CPI via DBnomics"


def test_browse_providers_folders_datasets_dimensions_and_series(net):
    top = C.browse("dbnomics")
    assert [c.path for c in top.categories] == ["ECB", "Eurostat", "IMF", "WB"]
    imf = C.browse("dbnomics", "IMF").categories
    assert [(c.path, c.title) for c in imf][:2] == [("IMF/CPI", "Consumer Price Index (CPI)"), ("IMF/IFS", "International Financial Statistics (IFS)")]
    assert imf[2].path == "IMF/@2" and imf[2].title == "World Economic Outlook" and imf[2].notes == "3 datasets"  # a folder
    assert [c.path for c in C.browse("dbnomics", "IMF/@2").categories] == ["IMF/WEO:2024-10", "IMF/WEOAGG:2025-04", "IMF/WEO:2025-04"]
    assert [c.path for c in C.browse("dbnomics", "ECB/@1").categories] == ["ECB/BKN", "ECB/BSP"]
    cpi = C.browse("dbnomics", "IMF/CPI")
    assert [c.path for c in cpi.categories] == ["IMF/CPI/FREQ", "IMF/CPI/REF_AREA", "IMF/CPI/INDICATOR"]
    assert [c.path for c in C.browse("dbnomics", "IMF/CPI/REF_AREA").categories] == [
        "IMF/CPI/REF_AREA=FJ", "IMF/CPI/REF_AREA=TO", "IMF/CPI/REF_AREA=WS"]
    fiji = C.browse("dbnomics", "IMF/CPI/REF_AREA=FJ")
    assert json.loads(dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(net[-1]).query))["dimensions"]) == {"REF_AREA": ["FJ"]}
    assert [c.path for c in fiji.categories] == ["IMF/CPI/REF_AREA=FJ/FREQ", "IMF/CPI/REF_AREA=FJ/INDICATOR"]  # narrow further
    assert fiji.series[0].code == "IMF/CPI/A.FJ.PCPIA_IX" and fiji.series[0].frequency == "annual"  # from the FREQ code
    with pytest.raises(NotFoundError, match="no dimension 'NOPE'"):
        C.browse("dbnomics", "IMF/CPI/NOPE")
    with pytest.raises(NotFoundError, match="nothing at"):
        C.browse("dbnomics", "IMF/@9")


@pytest.fixture()
def qapp():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_the_browser_opens_a_dataset_searches_its_series_and_loads(net, qapp, monkeypatch):
    from pymetrix.ui.series_browser_qt import DBNOMICS_ALL, series_browser

    s = Session()
    b = series_browser(s)
    assert b.provider_key() == "fred"  # DBnomics, the aggregator, comes after the providers it gathers
    b.set_provider("dbnomics")
    assert b.source.isVisibleTo(b.dialog) and b.source.currentText() == DBNOMICS_ALL and b.source_value() == ""
    assert [b.tree.topLevelItem(i).text(0) for i in range(4)] == ["European Central Bank", "Eurostat", "International Monetary Fund", "World Bank"]
    found = b.search("fiji consumer prices")  # datasets
    assert found[0].kind == "table" and b.table.item(0, 1).text() == "IMF/IFS"  # a dataset: a table of series
    b.select_rows([0])
    assert "Double-click to list its series" in b.details.toPlainText()
    with pytest.raises(SpecificationError, match="select one or more series"):
        b.command()
    imf = b.tree.topLevelItem(2)
    b._open_item(imf)
    cpi = imf.child(0)
    b._open_item(cpi)  # a dataset: its series listed, and it becomes the Source
    assert b.source_value() == "IMF/CPI" and b.table.rowCount() == 3
    found = b.search("fiji all items")  # now in IMF/CPI's series
    assert [f.code for f in found][:1] == ["IMF/CPI/A.FJ.PCPI_IX"]
    b._show([*found, C.SeriesInfo("dbnomics", "IMF/CPI/M.FJ.PCPI_IX", frequency="monthly")])
    b.select_rows([0, 3])  # annual and monthly
    with pytest.raises(SpecificationError, match="annual and monthly"):
        b.command()
    b.select_rows([0])
    b.name.setText("cpi")
    assert b.command() == LoadFromConnector("dbnomics", "IMF/CPI/A.FJ.PCPI_IX", name="cpi")
    b.load()
    assert s["cpi"].variables["a_fj_pcpi_ix"].source == "International Monetary Fund (IMF) / CPI via DBnomics: A.FJ.PCPI_IX"
    assert "cpi = Dataset.read('dbnomics://IMF/CPI/A.FJ.PCPI_IX', vintage='latest')" in s.script()
    b.set_provider("dbnomics")
    assert b.source_value() == ""
    b._show([C.SeriesInfo("dbnomics", "IMF/CPI", title="Consumer Price Index (CPI)", kind="dataset")])  # as a search finds it
    b.choose_found(0)  # double-clicking a dataset found opens it
    assert b.source_value() == "IMF/CPI" and b.table.rowCount() == 3 and b.results[0].kind == "series"
    script = s.script()  # replays with no searcher, cache or browser
    monkeypatch.setattr(C, "_SEARCHERS", {})
    monkeypatch.setitem(sys.modules, "pymetrix.ui.series_browser_qt", None)
    C.clear_cache()
    ns: dict = {}
    exec(script, ns)
    assert ns["cpi"].frame.equals(s["cpi"].frame)


def test_a_providers_html_description_is_shown_as_text():
    from pymetrix.ext.dbnomics import _dataset_info

    found = _dataset_info({"provider_code": "OECD", "code": "DSD_REG_ECO@DF_ECO", "nb_series": 10, "nb_matching_series": 2,
                           "description": "<p style='x'>Regional GDP &amp; income.</p>\n  <p><strong>Source</strong>: WPTI</p>"})
    assert found.notes == "Regional GDP & income.\nSource : WPTI\n\n2 of its 10 series match" and found.code == "OECD/DSD_REG_ECO@DF_ECO"


def test_dbnomics_and_the_pacific_data_hub_send_the_connectors_user_agent(monkeypatch, tmp_path):
    """Both go through the connectors' one fetch, so they send its User-Agent (the shared policy)."""
    import urllib.request

    sent = []

    class Reply:
        def __init__(self, body: bytes) -> None:
            self.body = io.BytesIO(body)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, n: int = -1) -> bytes:
            return self.body.read(n)

    def urlopen(request, timeout=None):
        sent.append((request.full_url, request.get_header("User-agent")))
        if "db.nomics" in request.full_url:
            return Reply(_series({"series_ids": "IMF/CPI/M.FJ.PCPI_IX"}))
        return Reply((FIX.parent / "pdh_cpi.csv").read_bytes())

    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(urllib.request, "urlopen", urlopen)
    Dataset.read("dbnomics://IMF/CPI/M.FJ.PCPI_IX")
    Dataset.read("sdmx://SPC/DF_CPI/A.FJ.INF._T")
    assert [ua for _, ua in sent] == [ext.user_agent()] * 2 and ext.user_agent().endswith("(+https://pymetrix.org)")
