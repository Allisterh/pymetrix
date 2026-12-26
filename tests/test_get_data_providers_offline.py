"""Get data, provider by provider: each store the guide says has a catalogue browses, searches (with its facets, a page
at a time) and, for SDMX dataflows, gives its dimensions, as docs/guide.md says ("Get data: browsing every store").

Nothing here uses the network. Requests are answered from the recorded responses test_catalogues' ``net`` uses, plus
the Eurostat, IMF, Pacific Data Hub, Bundesbank, OECD, BIS, ABS, ILO and UN dataflows and structures under
tests/fixtures/connectors/search. The OECD, BIS, Eurostat, ABS, ILO and UN structures (and the OECD and BIS dataflow
lists) were recorded on 21 December 2026 and trimmed: English names only, no annotations, seven of the OECD's
dataflows, and code lists cut to a few codes each (codes the dataflow's constraints allow, so that the constraints
still narrow them, and the codes the recorded data fixtures' keys use).

FRED's search with each value of the Frequency facet (fred_search_<frequency>.json) and without it
(fred_search_unfiltered.json) was recorded through pymetrix on 21 December 2026, three series each, as FRED sent it (the
API key is in the request only). FRED accepts all six values and filters by the base frequency: a series' frequency can
carry a detail ("Daily, Close", "Weekly, Ending Saturday").
"""

from __future__ import annotations

import os

import pytest

from pymetrix import catalogues as K
from pymetrix import connectors as C
from pymetrix.commands import Session
from pymetrix.ext import connectors as ext
from test_catalogues import KEY, SEARCH, net  # noqa: F401 - requests answered from fixtures
from test_get_data_dialog import _dialog, _first_source  # noqa: F401 - each dialog opens on the first source

FRED_FREQUENCY_SEARCH = {  # the facet's value: the words searched for (each giving three series of it)
    "Daily": "treasury", "Weekly": "unemployment", "Monthly": "unemployment", "Quarterly": "unemployment",
    "Semiannual": "consumer price index", "Annual": "unemployment",
}
MORE = [  # (a pattern in the URL, the fixture), asked before test_catalogues' routes
    *((f"filter_value={value}&", SEARCH / f"fred_search_{value.lower()}.json") for value in FRED_FREQUENCY_SEARCH),
    ("fred/series/search?search_text=unemployment&limit=3&offset=0&order_by=search_rank&sort_order=desc&file_type=",
     SEARCH / "fred_search_unfiltered.json"),
    ("eurostat/api/dissemination/sdmx/2.1/dataflow/ESTAT/PRC_HICP_MANR/latest?references=descendants",
     SEARCH / "estat_hicp_structure.xml"),
    ("data.api.abs.gov.au/rest/dataflow/ABS/CPI/latest?references=all", SEARCH / "abs_cpi_structure.xml"),
    ("sdmx.ilo.org/rest/dataflow/ILO/DF_UNE_2EAP_SEX_AGE_RT/latest?references=all", SEARCH / "ilo_une_structure.xml"),
    ("data.un.org/ws/rest/dataflow/IAEG-SDGs/DF_SDG_GLH/latest?references=all", SEARCH / "unsd_sdg_glh_structure.xml"),
    ("eurostat/api/dissemination/sdmx/2.1/dataflow/ESTAT", SEARCH / "estat_dataflows.xml"),
    ("api.imf.org/external/sdmx/2.1/dataflow/IMF.STA/CPI/latest", SEARCH / "imf_cpi_structure.xml"),
    ("api.imf.org/external/sdmx/2.1/dataflow/IMF.RES/WEO/latest", SEARCH / "imf_weo_structure.xml"),
    ("api.imf.org/external/sdmx/2.1/codelist/SDMX/CL_FREQ/2.1", SEARCH / "sdmx_cl_freq.xml"),
    ("api.imf.org/external/sdmx/2.1/dataflow/all", SEARCH / "imf_dataflows.xml"),
    ("pacificdata.org/rest/dataflow/SPC/DF_CPI/latest?references=all", SEARCH / "pdh_cpi_structure.xml"),
    ("pacificdata.org/rest/dataflow/SPC", SEARCH / "pdh_dataflows.xml"),
    ("bundesbank.de/rest/metadata/dataflow/BBK/BBEX3", SEARCH / "bbk_bbex3_dataflow.xml"),
    ("bundesbank.de/rest/metadata/datastructure/BBK/BBK_ERX", SEARCH / "bbk_erx_structure.xml"),
    ("sdmx.oecd.org/public/rest/dataflow/OECD.SDD.STES/DSD_STES@DF_CLI/latest?references=all", SEARCH / "oecd_cli_structure.xml"),
    ("sdmx.oecd.org/public/rest/dataflow/all", SEARCH / "oecd_dataflows.xml"),
    ("stats.bis.org/api/v1/dataflow/BIS/WS_CBPOL/latest?references=all", SEARCH / "bis_cbpol_structure.xml"),
    ("stats.bis.org/api/v1/dataflow/BIS", SEARCH / "bis_dataflows.xml"),
]
REAL_GET = ext._get  # before ``net`` replaces it
SDMX_RECORDED = ["ECB", "ESTAT", "OECD", "IMF", "BIS", "SPC", "ABS", "BBK", "ILO", "UNSD"]


@pytest.fixture()
def recorded(net, monkeypatch):  # noqa: F811 - test_catalogues' fixture, extended
    """``net`` with the other SDMX providers' recorded dataflows and structures."""
    answer = ext._get

    def fake(url, *args, **kwargs):
        for pattern, path in MORE:
            if pattern in url:
                net.append(url)
                return path.read_bytes()
        return answer(url, *args, **kwargs)

    monkeypatch.setattr(ext, "_get", fake)
    return net


@pytest.fixture()
def qapp():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def _tables(cat, key):
    """Every table and series under a node, opening its folders."""
    out = []
    for node in cat.children(key):
        out += _tables(cat, node.key) if node.kind == "folder" else [node]
    return out


@pytest.mark.parametrize(("scheme", "questions"), [
    ("sdmx", {"children", "search", "facets", "describe", "dimensions", "key_address"}),
    ("fred", {"children", "search", "facets", "describe"}),
    ("worldbank", {"children", "search", "facets", "describe"}),
    ("dbnomics", {"children", "search", "facets", "describe", "dimensions"}),
    ("philly", {"children", "search", "facets", "describe"}),
])
def test_each_store_answers_the_questions_the_guide_names(scheme, questions):
    assert questions <= K.offers(K.catalogue(scheme))
    assert not {"statcan", "boc"} & set(K.catalogues())  # Statistics Canada and the Bank of Canada: none yet


def test_the_sdmx_providers_are_those_the_guide_lists():
    providers = K.catalogue("sdmx").providers()
    assert providers[:10] == ["ECB", "ESTAT", "OECD", "IMF", "BIS", "SPC", "ABS", "BBK", "ILO", "UNSD"]
    assert [v for v, _label, _n in K.catalogue("sdmx").facets()[0].values][:10] == providers[:10]


@pytest.mark.parametrize("provider", SDMX_RECORDED)
def test_an_sdmx_provider_browses_and_searches_its_dataflows(recorded, provider):
    sdmx = K.catalogue("sdmx")
    flows = _tables(sdmx, provider)
    assert flows and all(n.kind == "table" and n.code.startswith(f"{provider}/") for n in flows)
    page = sdmx.search(flows[0].label.split()[0], {"source": provider})
    assert page.items and all(d.kind == "table" for d in page.items)
    assert page.items[0].licence == sdmx.terms(provider) and page.items[0].source == provider
    d = sdmx.describe(flows[0].code)
    assert (d.kind, d.source, d.licence) == ("table", provider, sdmx.terms(provider)) and d.title


def test_a_provider_whose_categories_time_out_still_browses_its_dataflows(net, monkeypatch):  # noqa: F811
    """The OECD's category schemes can take minutes and then fail (HTTP 524 after about two). A read that times out
    is a failed request like any other (a ConnectionError, as ``_get`` gives for the rest), so the dataflows are
    grouped by name instead of being lost to the error."""
    import io

    class Answer(io.BytesIO):  # the dataflows as recorded; the categories time out while being read
        headers: dict = {}

        def __init__(self, url):
            super().__init__((SEARCH / "oecd_dataflows.xml").read_bytes())
            self.url = url

        def read(self, n=-1):
            if "/categoryscheme/" in self.url:
                raise TimeoutError("The read operation timed out")
            return super().read(n)

    monkeypatch.setattr(ext, "_get", REAL_GET)  # through the real request, refused nowhere: only open_web is replaced
    monkeypatch.setattr(ext, "open_web", lambda request, timeout=None: Answer(request.full_url))
    with pytest.raises(ConnectionError, match="did not answer within"):
        ext._get("https://sdmx.oecd.org/public/rest/categoryscheme/all/all/latest?references=parentsandsiblings")
    flows = _tables(K.catalogue("sdmx"), "OECD")
    assert len(flows) == 7 and all(n.code.startswith("OECD/OECD.") for n in flows)


def test_an_sdmx_search_comes_a_page_at_a_time(recorded):
    sdmx = K.catalogue("sdmx")
    first = sdmx.search("gdp", {"source": "ESTAT"}, size=2)
    second = sdmx.search("gdp", {"source": "ESTAT"}, page=1, size=2)
    assert len(first.items) == 2 and first.more and first.total is None
    assert second.page == 1 and second.items and not {d.code for d in first.items} & {d.code for d in second.items}


@pytest.mark.parametrize(("flow", "first"), [
    ("ECB/EXR", "FREQ"),
    ("IMF/IMF.STA,CPI", "COUNTRY"),
    ("IMF/IMF.RES,WEO", "COUNTRY"),
    ("SPC/DF_CPI", "FREQ"),
    ("BBK/BBEX3", "BBK_STD_FREQ"),
    ("OECD/OECD.SDD.STES,DSD_STES@DF_CLI", "REF_AREA"),
    ("BIS/WS_CBPOL", "FREQ"),
    ("ESTAT/PRC_HICP_MANR", "freq"),
    ("ABS/CPI", "MEASURE"),
    ("ILO/DF_UNE_2EAP_SEX_AGE_RT", "REF_AREA"),
    ("UNSD/IAEG-SDGs,DF_SDG_GLH", "FREQ"),
])
def test_an_sdmx_dataflow_gives_its_dimensions_and_builds_a_key(recorded, flow, first):
    sdmx = K.catalogue("sdmx")
    dims = sdmx.dimensions(flow)
    assert dims[0].id == first and any(d.codes for d in dims)
    choices = {d.id: [d.codes[0][0]] for d in dims if d.codes}
    code = sdmx.key_address(flow, choices)
    assert code.startswith(f"{flow}/") and len(code.split("/")[2].split(".")) == len(dims)
    series = sdmx.describe(code)
    assert series.address == f"sdmx://{code}" and series.licence == sdmx.terms(flow.split("/")[0])


@pytest.mark.parametrize(("flow", "choices", "key"), [  # the keys the recorded data fixtures are read with
    ("ESTAT/PRC_HICP_MANR", {"freq": ["M"], "unit": ["RCH_A"], "coicop": ["CP00"], "geo": ["EA"]}, "M.RCH_A.CP00.EA"),
    ("ABS/CPI", {"MEASURE": ["1"], "INDEX": ["10001"], "TSEST": ["10"], "REGION": ["50"], "FREQ": ["Q"]}, "1.10001.10.50.Q"),
    ("ILO/DF_UNE_2EAP_SEX_AGE_RT", {"REF_AREA": ["AUS", "NZL"], "FREQ": ["A"], "MEASURE": ["UNE_2EAP_RT"],
                                    "SEX": ["SEX_T"], "AGE": ["AGE_YTHADULT_YGE15"]},
     "AUS+NZL.A.UNE_2EAP_RT.SEX_T.AGE_YTHADULT_YGE15"),
    ("UNSD/IAEG-SDGs,DF_SDG_GLH", {"FREQ": ["A"], "REPORTING_TYPE": ["G"], "SERIES": ["SH_DYN_MORT"], "REF_AREA": ["242"],
                                   "SEX": ["_T"], "AGE": ["Y0T4"]}, "A.G.SH_DYN_MORT.242._T.Y0T4........."),
])
def test_a_dataflows_codes_build_the_key_its_data_is_read_with(recorded, flow, choices, key):
    sdmx = K.catalogue("sdmx")
    codes = {d.id: {c for c, _label in d.codes} for d in sdmx.dimensions(flow)}
    assert all(set(v) <= codes[k] for k, v in choices.items())
    assert sdmx.key_address(flow, choices) == f"{flow}/{key}"


def test_fred_browsing_and_metadata_need_the_key_as_search_does(net):  # noqa: F811
    fred = K.catalogue("fred")
    for method, arg in (("children", ""), ("describe", "UNRATE")):
        with pytest.raises(Exception, match="FRED's search needs an API key"):
            getattr(fred, method)(arg)
    assert net == []
    C.set_api_key("fred", KEY)
    assert [n.kind for n in fred.children("32447")] == ["series", "series"]
    assert [f.name for f in fred.facets()] == ["frequency"]


def _base(frequency):
    """A FRED frequency without its detail: "Weekly, Ending Saturday" is Weekly."""
    return frequency.partition(",")[0].strip()


def test_the_fred_frequency_facet_offers_the_values_fred_filters_by():
    from pymetrix.ext.catalogues import FRED_FREQUENCIES

    assert FRED_FREQUENCIES == tuple(FRED_FREQUENCY_SEARCH)
    (facet,) = K.catalogue("fred").facets()
    assert [v for v, _label, _n in facet.values] == list(FRED_FREQUENCY_SEARCH)


@pytest.mark.parametrize("frequency", list(FRED_FREQUENCY_SEARCH))
def test_a_fred_search_with_a_frequency_gives_only_series_of_it(recorded, frequency):
    C.set_api_key("fred", KEY)
    page = K.catalogue("fred").search(FRED_FREQUENCY_SEARCH[frequency], {"frequency": frequency}, size=3)
    assert "fred/series/search?" in recorded[-1]
    assert "filter_variable=frequency" in recorded[-1] and f"filter_value={frequency}&" in recorded[-1]
    assert len(page.items) == 3 and page.more and page.total > 3
    assert all(_base(d.frequency) == frequency for d in page.items), [d.frequency for d in page.items]


def test_a_fred_search_without_the_facet_mixes_frequencies(recorded):
    C.set_api_key("fred", KEY)
    page = K.catalogue("fred").search("unemployment", size=3)
    assert "filter_value" not in recorded[-1]
    assert len({_base(d.frequency) for d in page.items}) > 1  # what the facet narrows


@pytest.mark.parametrize("frequency", list(FRED_FREQUENCY_SEARCH))
def test_the_get_data_dialog_shows_only_series_of_the_fred_frequency_chosen(recorded, qapp, frequency):
    C.set_api_key("fred", KEY)
    try:
        g = _dialog(Session())
        g.set_source("fred")
        g.wait()
        g.set_facet("frequency", frequency)
        g.wait()
        g.search(FRED_FREQUENCY_SEARCH[frequency])
        g.wait()
        assert f"filter_value={frequency}&" in recorded[-1] and g.last_error == ""
        assert len(g.results) == 3 and all(_base(d.frequency) == frequency for d in g.results)
    finally:
        C.set_api_key("fred", None)


def test_the_world_bank_browses_topics_and_sources_and_pages_its_search(net):  # noqa: F811
    wb = K.catalogue("worldbank")
    assert all(n.kind == "series" for n in wb.children("topic/3"))
    assert "NY.GDP.MKTP.CD" in [n.code for n in wb.children("source/2")]
    first, second = wb.search("gdp", size=2), wb.search("gdp", page=1, size=2)
    assert first.more and not second.more and second.total == 4
    assert [d.code for d in first.items + second.items] == ["NY.GDP.MKTP.CD", "NY.GDP.PCAP.CD", "NY.GDP.PCAP.KD.ZG",
                                                            "BX.TRF.PWKR.DT.GD.ZS"]


def test_dbnomics_in_the_dialog_providers_datasets_dimensions_and_series(net, qapp):  # noqa: F811
    g = _dialog(Session())
    g.set_source("dbnomics")
    g.wait()
    box = g.facet_boxes["source"]
    assert [box.itemText(i) for i in range(box.count())] == ["All datasets"]
    assert "IMF" in [g.tree.topLevelItem(i).data(0, 0x0100) for i in range(g.tree.topLevelItemCount())]
    g.open_node("IMF")
    g.wait()
    g.open_node("IMF/CPI")  # a dataset: its dimensions, then its series
    g.wait()
    under = [(i.data(0, 0x0101), i.data(0, 0x0100)) for i in g.tree_items() if str(i.data(0, 0x0100)).startswith("IMF/CPI/")]
    assert ("folder", "IMF/CPI/REF_AREA") in under and any(kind == "series" for kind, _key in under)
    g.open_node("IMF/CPI/REF_AREA")
    g.wait()
    assert g.find_item("IMF/CPI/REF_AREA=FJ") is not None
    g.open_node("IMF/CPI/REF_AREA=FJ")  # a code of one dimension narrows the series listed
    g.wait()
    fj = g.find_item("IMF/CPI/REF_AREA=FJ")
    narrowed = [fj.child(j).data(0, 0x0102) for j in range(fj.childCount()) if fj.child(j).data(0, 0x0101) == "series"]
    assert narrowed and all(".FJ." in code for code in narrowed)
    g.search("consumer prices")
    g.wait()
    assert g.results and g.results[0].kind == "table"
    g._show([K.catalogue("dbnomics").describe("IMF/CPI")], None)  # the dataset whose series are recorded, as a result
    assert g.results[0].kind == "table"
    g._result_activated(0)  # double-clicking a dataset lists its series
    g.wait()
    assert g.results and all(d.kind == "series" and d.code.startswith("IMF/CPI/") for d in g.results)
    g.describe("IMF/CPI/M.FJ.PCPI_IX")
    g.wait()
    text = g.details.toPlainText()
    assert "via DBnomics" in text and "terms of use" in text and "2025-01 to 2025-06" in text


def test_dbnomics_searches_within_the_dataset_chosen(net, qapp):  # noqa: F811
    """Choosing a node of a DBnomics dataset (the dataset, a dimension, a code, a series) points Source at that dataset
    (DBnomicsCatalogue.source_of), so a search finds its series; a provider puts it back on every dataset; opening a
    dataset found does the same as choosing it in the tree."""
    g = _dialog(Session())
    g.set_source("dbnomics")
    g.wait()
    box = g.facet_boxes["source"]
    g.open_node("IMF")
    g.wait()
    g._tree_clicked(g.find_item("IMF/CPI"))
    g.wait()
    assert box.currentData() == "IMF/CPI" and g.chosen_facets() == {"source": "IMF/CPI"}
    assert [box.itemText(i) for i in range(box.count())] == ["All datasets", f"Series of {g.find_item('IMF/CPI').text(0)} (IMF/CPI)"]
    assert "within IMF/CPI" in g.status.text()
    net.clear()
    g.search("fiji consumer prices")
    g.wait()
    assert g.results and all(d.kind == "series" and d.code.startswith("IMF/CPI/") for d in g.results)
    assert any("/v22/series/IMF/CPI?" in u and "q=fiji" in u for u in net)  # DBnomics' search of one dataset's series
    g._tree_clicked(g.find_item("IMF"))  # a provider: every dataset again
    assert box.currentData() == "" and g.chosen_facets() == {}
    g.open_node("IMF/CPI")
    g.wait()
    g.open_node("IMF/CPI/REF_AREA")
    g.wait()
    g._tree_clicked(g.find_item("IMF/CPI/REF_AREA=FJ"))  # a code of a dimension is in the dataset too
    assert box.currentData() == "IMF/CPI" and box.count() == 2  # the dataset is listed once
    g.set_facet("source", "")
    g.search("consumer prices")
    g.wait()
    assert g.results and g.results[0].kind == "table"  # every dataset: datasets found
    g._show([K.catalogue("dbnomics").describe("IMF/CPI")], None)
    g._result_activated(0)  # opening a dataset found lists its series and searches within it next
    g.wait()
    assert box.currentData() == "IMF/CPI" and all(d.kind == "series" for d in g.results)


def test_source_of_names_the_dataset_a_node_is_in():
    db = K.catalogue("dbnomics")
    assert [db.source_of(k) for k in ("IMF", "IMF/@folder", "IMF/CPI", "IMF/CPI/REF_AREA", "IMF/CPI/REF_AREA=FJ",
                                      "IMF/CPI/M.FJ.PCPI_IX", "/IMF/CPI/")] == ["", "", *["IMF/CPI"] * 5]


def test_a_source_without_source_of_keeps_its_facet(net, qapp):  # noqa: F811
    g = _dialog(Session())
    g.set_source("worldbank")
    g.wait()
    assert g.search_within("2") == "" and g.chosen_facets() == {}


@pytest.mark.parametrize(("provider", "flow", "dims"), [
    ("IMF", "IMF/IMF.STA,CPI", ["COUNTRY", "INDEX_TYPE", "COICOP_1999", "TYPE_OF_TRANSFORMATION", "FREQUENCY"]),
    ("SPC", "SPC/DF_CPI", ["FREQ", "GEO_PICT", "INDICATOR", "COMMODITY"]),
    ("OECD", "OECD/OECD.SDD.STES,DSD_STES@DF_CLI", ["REF_AREA", "FREQ", "MEASURE", "UNIT_MEASURE", "ACTIVITY",
                                                   "ADJUSTMENT", "TRANSFORMATION", "TIME_HORIZ", "METHODOLOGY"]),
    ("BIS", "BIS/WS_CBPOL", ["FREQ", "REF_AREA"]),
    ("ESTAT", "ESTAT/PRC_HICP_MANR", ["freq", "unit", "coicop", "geo"]),
    ("ABS", "ABS/CPI", ["MEASURE", "INDEX", "TSEST", "REGION", "FREQ"]),
    ("ILO", "ILO/DF_UNE_2EAP_SEX_AGE_RT", ["REF_AREA", "FREQ", "MEASURE", "SEX", "AGE"]),
    ("UNSD", "UNSD/IAEG-SDGs,DF_SDG_GLH", ["FREQ", "REPORTING_TYPE", "SERIES", "REF_AREA", "SEX", "AGE", "URBANISATION",
                                          "INCOME_WEALTH_QUANTILE", "EDUCATION_LEV", "OCCUPATION", "CUST_BREAKDOWN",
                                          "COMPOSITE_BREAKDOWN", "DISABILITY_STATUS", "ACTIVITY", "PRODUCT"]),
])
def test_another_providers_dataflow_shows_its_dimensions_in_the_dialog(recorded, qapp, provider, flow, dims):
    g = _dialog(Session())
    g.set_facet("source", provider)
    g.wait()
    for item in list(g.tree_items()):  # open the folders the dataflows are in
        if item.data(0, 0x0101) == "folder":
            g.open_node(item.data(0, 0x0100))
            g.wait()
    g._tree_clicked(g.find_item(flow))
    g.wait()
    assert list(g.pickers) == dims and g.key_box.isVisibleTo(g.dialog) and g.last_error == ""
