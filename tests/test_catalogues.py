"""Catalogues (pymetrix.catalogues): the hook, the bundled connectors' catalogues, the cache and credentials.

Nothing here uses the network. Requests are answered from recorded responses: tests/fixtures/connectors and
tests/fixtures/connectors/search (as the Series browser's tests use them), tests/fixtures/connectors/dbnomics, and
tests/fixtures/connectors/catalogues, written by hand from the providers' documented formats (FRED's fred/series and
fred/series/vintagedates JSON, a second page of fred/series/search, and the World Bank's v2 /indicator/{code} JSON)
since the providers could not be reached when they were made.
"""

from __future__ import annotations

import json
import re
import sys
import types
import urllib.parse
from pathlib import Path

import pytest

from pymetrix import Dataset
from pymetrix import catalogues as K
from pymetrix import connectors as C
from pymetrix import plugins
from pymetrix.commands import LoadFromConnector, Session, save_project
from pymetrix.errors import NotFoundError, SpecificationError
from pymetrix.ext import connectors as ext

FIX = Path(__file__).parent / "fixtures" / "connectors"
SEARCH, DBN, CAT = FIX / "search", FIX / "dbnomics", FIX / "catalogues"
KEY = "abcdef0123456789abcdef0123456789"  # a FRED key's form: 32 lower-case hex characters (not a real key)


def _page(url: str) -> int:
    found = re.search(r"[?&]page=(\d+)", url)
    return int(found.group(1)) if found else 1


def _dbnomics_series(query: dict[str, str]) -> bytes:
    recorded = json.loads((DBN / "series_observations.json").read_text(encoding="utf-8"))
    wanted = query["series_ids"].split(",")
    docs = [d for d in recorded["series"]["docs"] if f"{d['provider_code']}/{d['dataset_code']}/{d['series_code']}" in wanted]
    recorded["series"].update(docs=docs, num_found=len(docs))
    return json.dumps(recorded).encode()


ROUTES = [  # (a pattern in the URL, the fixture): the first that matches answers
    ("fred/series/search", lambda url: CAT / "fred_series_search_page2.json" if "offset=2&" in url else SEARCH / "fred_series_search.json"),
    ("fred/series/vintagedates?series_id=UNRATE&", CAT / "fred_vintagedates_unrate.json"),
    ("fred/series?series_id=UNRATE&", CAT / "fred_series_unrate.json"),
    ("fred/series/observations?series_id=UNRATE&", FIX / "fred_api_unrate_observations.json"),  # fred:// with a key
    ("fred/series/observations?series_id=GDPC1&", FIX / "fred_api_gdpc1_observations.json"),
    ("fred/series?series_id=GDPC1&", FIX / "fred_api_gdpc1_series.json"),
    ("fred/category/children?category_id=0&", SEARCH / "fred_category_children_0.json"),
    ("fred/category/children?category_id=32447&", SEARCH / "fred_category_children_32447.json"),
    ("fred/category/series?category_id=32447&", SEARCH / "fred_category_series_32447.json"),
    ("fredgraph.csv?id=UNRATE", FIX / "fred_unrate.csv"),
    ("fredgraph.csv?id=GDPC1", FIX / "fred_gdpc1.csv"),
    ("worldbank.org/v2/sources?", SEARCH / "wb_sources.json"),
    ("worldbank.org/v2/source/2/indicator", lambda url: SEARCH / f"wb_source2_indicators_p{_page(url)}.json"),
    ("worldbank.org/v2/indicator/NY.GDP.MKTP.CD", CAT / "wb_indicator_ny_gdp_mktp_cd.json"),
    ("worldbank.org/v2/topic?", SEARCH / "wb_topics.json"),
    ("worldbank.org/v2/topic/3/indicator", SEARCH / "wb_topic3_indicators.json"),
    ("worldbank.org/v2/country?", SEARCH / "wb_countries.json"),
    ("ecb.europa.eu/service/dataflow/ECB/EXR/latest?references=all", SEARCH / "ecb_exr_structure.xml"),
    ("ecb.europa.eu/service/dataflow/ECB", SEARCH / "ecb_dataflows.xml"),
    ("data-api.ecb.europa.eu/service/data/", FIX / "ecb_exr.csv"),
    ("data.api.abs.gov.au/rest/dataflow/ABS", SEARCH / "abs_dataflows.xml"),
    ("api.statistiken.bundesbank.de/rest/metadata/dataflow/BBK", SEARCH / "bbk_dataflows.xml"),
    ("sdmx.ilo.org/rest/dataflow/ILO", SEARCH / "ilo_dataflows.xml"),
    ("data.un.org/ws/rest/dataflow/all", SEARCH / "unsd_dataflows.xml"),
    ("/categoryscheme/", SEARCH / "sdmx_no_flow.xml"),  # no categories: dataflows grouped by name
    ("api.db.nomics.world/v22/providers/IMF", DBN / "provider_imf.json"),
    ("api.db.nomics.world/v22/providers", DBN / "providers.json"),
    ("api.db.nomics.world/v22/datasets/IMF/CPI", DBN / "dataset_imf_cpi.json"),
    ("api.db.nomics.world/v22/search", DBN / "search.json"),
]


@pytest.fixture()
def net(monkeypatch, tmp_path):
    """Every request answered from a fixture (and listed); a fresh PYMETRIX_HOME (so a fresh cache); no FRED key; no keychain."""
    monkeypatch.setenv("PYMETRIX_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("FRED_API_KEY", raising=False)
    monkeypatch.setitem(sys.modules, "keyring", None)  # no keychain unless a test gives one
    C.set_api_key("fred", None)
    asked: list[str] = []

    def fake(url: str) -> bytes:
        asked.append(url)
        parts = urllib.parse.urlsplit(url)
        if parts.netloc == "api.db.nomics.world":
            query = dict(urllib.parse.parse_qsl(parts.query))
            if parts.path == "/v22/series" and "series_ids" in query:
                return _dbnomics_series(query)
            if parts.path == "/v22/series/IMF/CPI":
                return (DBN / ("series_imf_cpi_search.json" if query.get("q") else "series_imf_cpi_fj.json")).read_bytes()
        for pattern, answer in ROUTES:
            if pattern in url:
                return Path(answer(url) if callable(answer) else answer).read_bytes()
        raise AssertionError(f"unexpected URL {url}")

    monkeypatch.setattr(ext, "_get", fake)
    K.clear_cache()
    yield asked
    C.set_api_key("fred", None)
    K.clear_cache()


# -- the hook ------------------------------------------------------------------------------------------------------


class Toy(K.Catalogue):
    """A store of three series: a tree, a search, a facet and descriptions."""

    label = "Toy store"
    SERIES = {"A.Q": ("Alpha", "Q"), "B.Q": ("Beta", "Q"), "C.M": ("Gamma", "M")}

    def __init__(self) -> None:
        self.asked = 0

    def children(self, node=""):
        if not node:
            return [K.Node("all", "Everything")]
        return [K.Node(c, t, "series", c) for c, (t, _f) in self.SERIES.items()]

    def search(self, text, facets=None, page=0, size=K.PAGE_SIZE):
        self.asked += 1
        freq = (facets or {}).get("frequency", "")
        found = [self.describe(c) for c, (t, f) in self.SERIES.items() if text.lower() in t.lower() + c.lower() and (not freq or f == freq)]
        return K.page_of(found, page, size)

    def facets(self, chosen=None):
        return (K.Facet("frequency", "Frequency", (("Q", "Quarterly", 2), ("M", "Monthly", 1))),)

    def describe(self, code):
        title, freq = self.SERIES[code]
        return K.Description("toy", code, title=title, frequency=freq, units="index", source="Toy", licence="CC0")


class ToyPlain:
    """A catalogue that does not subclass Catalogue: a search alone."""

    def search(self, text, facets=None, page=0, size=K.PAGE_SIZE):
        return K.page_of([K.Description("plain", "X1", title="x one")], page, size)


@pytest.fixture()
def toy(monkeypatch):
    monkeypatch.setattr(K, "_CATALOGUES", dict(K._CATALOGUES))
    cat = Toy()
    K.register_catalogue("toy", cat)
    K.clear_cache("toy")
    return cat


def test_a_catalogue_offers_what_it_defines(toy):
    assert K.offers(toy) == {"children", "search", "facets", "describe"}
    assert K.offers(ToyPlain()) == {"search"}
    assert K.offers(K.catalogue("sdmx")) == {"children", "search", "facets", "describe", "dimensions", "key_address"}
    assert {"fred", "worldbank", "sdmx", "dbnomics", "philly", "toy"} <= set(K.catalogues())
    assert K.catalogue("toy://") is toy and toy.scheme == "toy"
    assert K.catalogue_plugin("toy").name == "pymetrix" and K.catalogue_plugin("sdmx").name == "pymetrix"
    with pytest.raises(NotFoundError, match="no catalogue for nosuch://"):
        K.catalogue("nosuch")
    with pytest.raises(SpecificationError, match="answers none of"):
        K.register_catalogue("empty", object())
    with pytest.raises(SpecificationError, match="URI scheme"):
        K.register_catalogue("not a scheme", toy)
    with pytest.raises(NotFoundError, match="has no dimensions"):
        toy.dimensions("A.Q")
    with pytest.raises(NotFoundError, match="does not offer dimensions"):
        K.call("toy", "dimensions", "A.Q")


def test_answers_are_remembered_for_the_session_and_forgotten_on_request(toy):
    first = K.call("toy", "search", "a", None, 0, 2)
    assert [d.code for d in first.items] == ["A.Q", "B.Q"] and first.total == 3 and first.more
    assert K.call("toy", "search", "a", None, 0, 2) is first and toy.asked == 1  # remembered
    assert K.call("toy", "search", "a", None, 1, 2).items[0].code == "C.M" and toy.asked == 2  # another page: asked
    assert K.call("toy", "search", "a", {"frequency": "M"}, 0, 2).items[0].code == "C.M"
    K.call("toy", "search", "a", None, 0, 2, refresh=True)
    assert toy.asked == 4  # asked again
    assert K.clear_cache("toy") >= 3
    K.call("toy", "search", "a", None, 0, 2)
    assert toy.asked == 5
    C.configure_cache(enabled=False)
    try:
        K.call("toy", "search", "a", None, 0, 2)
        K.call("toy", "search", "a", None, 0, 2)
        assert toy.asked == 7  # with the cache off, nothing is remembered either
    finally:
        C.configure_cache(enabled=True)


def test_answers_remembered_for_the_session_expire_with_the_disk_cache(toy, monkeypatch):
    """The session's memory keeps an answer as long as the disk cache keeps a search (24 hours), not for ever."""
    import time

    now = [1_000_000.0]
    monkeypatch.setattr(time, "time", lambda: now[0])  # a faked clock, for the memory and the disk cache alike
    first = K.call("toy", "search", "a", None, 0, 2)
    now[0] += 23 * 3600
    assert K.call("toy", "search", "a", None, 0, 2) is first and toy.asked == 1  # within the day: remembered
    now[0] += 2 * 3600
    again = K.call("toy", "search", "a", None, 0, 2)
    assert again is not first and toy.asked == 2  # a day old: asked again
    assert K.call("toy", "search", "a", None, 0, 2) is again and toy.asked == 2  # and remembered from then
    settings = C.configure_cache()
    C.configure_cache(search_ttl=60)
    try:
        now[0] += 61
        K.call("toy", "search", "a", None, 0, 2)
        assert toy.asked == 3  # a shorter lifetime set for the cache holds for the memory too
    finally:
        C.configure_cache(search_ttl=settings["search_ttl"])


def test_short_names_and_the_reads_recorded(toy):
    assert K.short_name("PCPI_LOC.M") == "pcpi_loc_m" and K.short_name("ECB/EXR/M.USD.EUR.SP00.A") == "m_usd_eur_sp00_a"
    assert K.short_name("1ABC") == "s_1abc" and toy.describe("A.Q").short_name == "a_q"
    a, b, c = (toy.describe(x) for x in ("A.Q", "B.Q", "C.M"))
    plans = K.read_calls([(a, "a_q"), (b, "beta"), (c, "c_m")], name="raw", vintage="2020-01-30")
    assert [(p.name, p.address, p.vintage, dict(p.names)) for p in plans] == [
        ("raw", "toy://A.Q,B.Q", "2020-01-30", {"B.Q": "beta"}), ("raw_2", "toy://C.M", "2020-01-30", {})]  # one frequency a read
    assert plans[0].code() == "raw = Dataset.read('toy://A.Q,B.Q', vintage='2020-01-30', names={'B.Q': 'beta'})"
    with pytest.raises(SpecificationError, match="both named beta"):
        K.read_calls([(a, "beta"), (b, "beta")])
    with pytest.raises(SpecificationError, match="not a valid series name"):
        K.read_calls([(a, "2x")])
    with pytest.raises(SpecificationError, match="choose one or more series"):
        K.read_calls([])


class _Dist:
    def __init__(self, name, version):
        self.name, self.version, self.metadata = name, version, {}


class _EP:
    def __init__(self, name, value, dist, obj):
        self.name, self.value, self.dist, self._obj = name, value, dist, obj

    def load(self):
        return self._obj


def test_a_plugin_registers_its_catalogue_through_its_io_entry_point_under_the_trust_rules(monkeypatch):
    module = types.ModuleType("pymetrix_toystore")
    module.PLUGIN = plugins.PluginInfo("pymetrix-toystore", "1.0", api="1.17")

    def register() -> None:
        from pymetrix.extension import register_catalogue, register_reader

        register_reader("toystore", lambda source, **kw: Dataset.from_frame(__import__("pandas").DataFrame({"x": [1.0]})))
        register_catalogue("toystore", Toy())

    module.register = register
    monkeypatch.setitem(sys.modules, "pymetrix_toystore", module)
    monkeypatch.setattr(K, "_CATALOGUES", dict(K._CATALOGUES))
    ep = _EP("toystore", "pymetrix_toystore:register", _Dist("pymetrix-toystore", "1.0"), register)
    monkeypatch.setattr(plugins, "_entry_points", lambda group: [ep] if group == "pymetrix.io" else [])
    monkeypatch.setattr(plugins, "_loaded", set(plugins._loaded) - {"io"})
    plugins.disable("pymetrix-toystore")
    try:
        assert "toystore" not in K.catalogues()  # a disabled plugin registers nothing
        monkeypatch.setattr(plugins, "_loaded", set(plugins._loaded) - {"io"})
        plugins.enable("pymetrix-toystore", "1.0")
        assert "toystore" in K.catalogues()
        assert K.catalogue_plugin("toystore").name == "pymetrix-toystore"
        assert K.catalogue("toystore").search("alpha").items[0].code == "A.Q"
    finally:
        plugins.enable("pymetrix-toystore", "")


# -- the bundled catalogues ---------------------------------------------------------------------------------------


def test_sdmx_providers_dataflows_dimensions_and_keys(net):
    sdmx = K.catalogue("sdmx")
    top = sdmx.children()
    assert {"ECB", "ESTAT", "OECD", "IMF", "BIS", "SPC", "ABS", "BBK", "ILO", "UNSD"} <= {n.key for n in top}
    assert all(n.kind == "folder" for n in top) and net == []  # the providers: nothing asked
    flows = sdmx.children("ECB")
    exr = next(n for n in flows if n.code == "ECB/EXR")
    assert (exr.kind, exr.label) == ("table", "Exchange Rates")
    with pytest.raises(SpecificationError, match="choose the SDMX provider"):
        sdmx.search("exchange")
    page = sdmx.search("exchange", {"source": "ECB"})
    assert [d.code for d in page.items] == ["ECB/EXR"] and page.items[0].kind == "table" and page.total == 1
    assert sdmx.facets()[0].name == "source" and ("ABS", "ABS", None) in sdmx.facets()[0].values
    dims = sdmx.dimensions("ECB/EXR")
    assert [d.id for d in dims] == ["FREQ", "CURRENCY", "CURRENCY_DENOM", "EXR_TYPE", "EXR_SUFFIX"]
    asked = len(net)
    code = sdmx.key_address("ECB/EXR", {"FREQ": ["M"], "CURRENCY": ["USD"], "CURRENCY_DENOM": ["EUR"], "EXR_TYPE": ["SP00"],
                                        "EXR_SUFFIX": ["A"]})
    assert code == "ECB/EXR/M.USD.EUR.SP00.A" and len(net) == asked  # the structure kept: a key built without asking
    series = sdmx.describe(code)
    assert (series.kind, series.frequency, series.address) == ("series", "Monthly", "sdmx://ECB/EXR/M.USD.EUR.SP00.A")
    assert "Currency: US dollar" in series.notes and series.licence
    assert sdmx.describe("ECB/EXR").kind == "table"
    assert sdmx.single(code) and not sdmx.single("ECB/EXR/M.USD+GBP.EUR.SP00.A") and not sdmx.single("ECB/EXR/M..EUR.SP00.A")


@pytest.mark.parametrize("provider", ["ABS", "BBK", "ILO", "UNSD"])
def test_sdmx_catalogue_lists_the_newer_providers_dataflows(net, provider):
    sdmx = K.catalogue("sdmx")
    flows = [n for n in sdmx.children(provider) if n.kind == "table"] or [
        n for f in sdmx.children(provider) if f.kind == "folder" for n in sdmx.children(f.key) if n.kind == "table"]
    assert flows and all(n.code.startswith(f"{provider}/") for n in flows)
    found = sdmx.search(flows[0].label.split()[0], {"source": provider})
    assert found.items and found.items[0].licence == sdmx.terms(provider)


def test_an_sdmx_provider_registered_later_is_offered_at_once(net):
    from pymetrix.ext.connector_search import SDMX_STRUCTURES

    assert "MYCB" not in [v for v, _label, _n in K.call("sdmx", "facets")[0].values]  # remembered for the session
    assert "MYCB" not in [n.key for n in K.call("sdmx", "children")]
    try:
        ext.register_sdmx_provider("MYCB", "https://data.mycb.org/rest/data/{flow}/{key}", structure_url="https://data.mycb.org/rest",
                                   agency="MYCB")
        assert "MYCB" in [v for v, _label, _n in K.call("sdmx", "facets")[0].values]  # Get data's Provider list
        assert "MYCB" in [n.key for n in K.call("sdmx", "children")]
    finally:
        ext._PROVIDERS.pop("MYCB", None)
        SDMX_STRUCTURES.pop("MYCB", None)
        K.clear_cache("sdmx")


def test_fred_needs_a_key_to_browse_and_describes_series_with_alfred_vintages(net):
    fred = K.catalogue("fred")
    assert fred.needs_key()
    with pytest.raises(SpecificationError, match="FRED's search needs an API key"):
        fred.search("unemployment")
    assert net == []
    C.set_api_key("fred", KEY)
    assert not fred.needs_key()
    page = fred.search("unemployment rate", size=2)
    assert [d.code for d in page.items][:2] == ["UNRATE", "UNRATENSA"] and page.total == 4 and page.more
    assert "limit=2" in net[-1] and "offset=0" in net[-1]
    second = fred.search("unemployment rate", page=1, size=2)
    assert "offset=2" in net[-1] and [d.code for d in second.items] == ["NROU"]
    fred.search("unemployment rate", {"frequency": "Monthly"}, size=2)
    assert "filter_variable=frequency" in net[-1] and "filter_value=Monthly" in net[-1]
    d = fred.describe("UNRATE")
    assert (d.title, d.units, d.frequency, d.start, d.end) == ("Unemployment Rate", "Percent", "Monthly", "1948-01-01", "2026-09-01")
    assert d.vintages == ("1960-03-15", "1960-04-15", "2026-09-05", "2026-10-03")  # ALFRED's
    assert "fred.stlouisfed.org/legal" in d.licence and d.last_updated.startswith("2026-10-03")
    assert dict(d.facts())["Vintages"] == "4, 1960-03-15 to 2026-10-03"
    top = fred.children()
    assert top[0].label == "Money, Banking, & Finance" and top[0].kind == "folder"
    rates = fred.children("32447")
    assert [(n.kind, n.code) for n in rates] == [("series", "UNRATE"), ("series", "UNRATENSA")]


def test_world_bank_sources_topics_search_and_an_indicator(net):
    wb = K.catalogue("worldbank")
    assert [n.key for n in wb.children()] == ["sources", "topics", "countries"]
    assert wb.options == ("countries", "Countries (none: all)", "country")  # countries are rows, not series
    assert [n.key for n in wb.children("countries")][0].startswith("country/")
    page = wb.search("gdp", size=2)
    assert [d.code for d in page.items] == ["NY.GDP.MKTP.CD", "NY.GDP.PCAP.CD"] and page.more
    d = wb.describe("NY.GDP.MKTP.CD")
    assert d.title == "GDP (current US$)" and "CC BY 4.0" in d.licence and d.source == "World Development Indicators"
    assert wb.facets()[0].values[0][0] == "2"


def test_dbnomics_providers_datasets_dimensions_and_series(net):
    db = K.catalogue("dbnomics")
    providers = db.children()
    assert providers and all(n.kind == "folder" for n in providers)
    imf = db.children("IMF")
    assert any(n.kind == "table" and n.code == "IMF/CPI" for n in imf) or any(n.kind == "folder" for n in imf)
    dims = db.dimensions("IMF/CPI")
    assert "REF_AREA" in [d.id for d in dims] and all(d.codes for d in dims)
    series = [n for n in db.children("IMF/CPI") if n.kind == "series"]
    assert series and series[0].code.startswith("IMF/CPI/")
    found = db.search("consumer prices")
    assert found.items and found.items[0].kind == "table"
    in_dataset = db.search("fiji", {"source": "IMF/CPI"})
    assert all(d.kind == "series" for d in in_dataset.items)
    d = db.describe("IMF/CPI/M.FJ.PCPI_IX")
    assert d.address == "dbnomics://IMF/CPI/M.FJ.PCPI_IX" and "DBnomics" in d.licence and d.frequency
    assert db.facets()[0].values[0] == ("", "All datasets", None)


def test_philly_lists_its_variables_without_the_network(net):
    ph = K.catalogue("philly")
    assert [n.key for n in ph.children()] == ["Q", "M"]
    assert "ROUTPUT" in [n.code for n in ph.children("Q")] and "RUC" in [n.code for n in ph.children("M")]
    assert [d.code for d in ph.search("unemployment").items] == ["RUC"]
    assert [d.code for d in ph.search("real", {"frequency": "Monthly"}).items] == []
    d = ph.describe("ROUTPUT")
    assert d.frequency == "Quarterly" and "Philadelphia" in d.licence and d.units.startswith("billions")
    assert ph.facets()[0].values == (("Quarterly", "Quarterly", 8), ("Monthly", "Monthly", 9))
    plans = K.read_calls([(d, "y"), (ph.describe("RUC"), "ruc")])
    assert [p.address for p in plans] == ["philly://ROUTPUT", "philly://RUC"] and net == []


def test_short_names_rename_as_read(net):
    data = Dataset.read("fred://GDPC1", names={"GDPC1": "y"})
    assert data.names == ["y"] and data.variables["y"].source_key == "GDPC1"
    assert Dataset.read("fred://UNRATE", names={"unrate": "u"}).names == ["u"]  # by the name the reader gives too
    fx = Dataset.read("sdmx://ECB/EXR/M.GBP+USD.EUR.SP00.A", names={"ECB/EXR/M.USD.EUR.SP00.A": "usd_eur"})
    assert "usd_eur" in fx.names
    with pytest.raises(NotFoundError, match="no series read is 'NOPE'"):
        Dataset.read("fred://GDPC1", names={"NOPE": "x"})
    cmd = LoadFromConnector("fred", "GDPC1", name="macro", names="GDPC1=y")
    assert cmd.validate(Session()) == [] and cmd.renames() == {"GDPC1": "y"}
    assert cmd.to_code() == "macro = Dataset.read('fred://GDPC1', vintage='latest', names={'GDPC1': 'y'})"
    s = Session()
    s.run(cmd)
    assert s["macro"].names == ["y"] and "names={'GDPC1': 'y'}" in s.script()
    assert LoadFromConnector("sdmx", "x", names="IMF.RES,WEO/A.B=a; ECB/EXR/M=m").renames() == {"IMF.RES,WEO/A.B": "a", "ECB/EXR/M": "m"}
    assert LoadFromConnector("fred", "GDPC1", names="GDPC1=2x").validate(Session())


# -- the cache and credentials ------------------------------------------------------------------------------------


def test_the_disk_cache_is_size_limited_and_clearable(net):
    K.catalogue("worldbank").search("gdp")
    K.catalogue("sdmx").children("ECB")
    assert C.cache_size() > 0 and C.cache_entries()
    settings = C.configure_cache(max_bytes=1)
    try:
        assert settings["max_bytes"] == 1 and C.cache_size() <= 1  # the oldest went
    finally:
        C.configure_cache(max_bytes=64 * 1024 * 1024)
    K.catalogue("worldbank").search("gdp")
    assert K.clear_cache() >= 1 and C.cache_entries() == []


class FakeKeyring(types.ModuleType):
    def __init__(self):
        super().__init__("keyring")
        self.kept: dict[tuple[str, str], str] = {}
        self.errors = types.SimpleNamespace(PasswordDeleteError=KeyError)

    def get_password(self, service, user):
        return self.kept.get((service, user))

    def set_password(self, service, user, key):
        self.kept[(service, user)] = key

    def delete_password(self, service, user):
        del self.kept[(service, user)]


def test_a_key_is_kept_only_in_the_keychain_never_in_the_cache_or_the_project(net, monkeypatch, tmp_path):
    with pytest.raises(SpecificationError, match="needs the keyring package"):
        C.remember_api_key("fred", KEY)  # no keychain: nothing kept
    assert C.api_key("fred") == ""
    keychain = FakeKeyring()
    monkeypatch.setitem(sys.modules, "keyring", keychain)
    C.remember_api_key("fred", KEY)
    assert keychain.kept == {(C.KEYCHAIN_SERVICE, "fred_api_key"): KEY} and C.key_remembered("fred")
    C.set_api_key("fred", None)  # a new session: the keychain's key is found
    assert C.api_key("fred") == KEY and not K.catalogue("fred").needs_key()
    K.catalogue("fred").search("unemployment rate")
    K.catalogue("fred").describe("UNRATE")
    assert any(f"api_key={KEY}" in url for url in net)  # sent to FRED...
    home = Path(C.cache_dir()).parent.parent
    for path in home.rglob("*"):  # ...and never written: not in the cache
        if path.is_file():
            assert KEY not in path.read_text(encoding="utf-8", errors="replace"), path
    assert all(KEY not in str(e) for e in C.cache_entries())
    s = Session()
    s.run(LoadFromConnector("fred", "UNRATE", name="u"))  # with a key: through FRED's web service
    assert any("fred/series/observations?series_id=UNRATE&" in url for url in net)
    assert KEY not in s.script() and KEY not in repr(s["u"].variables) and KEY not in repr(s["u"].meta)
    project = save_project(s, tmp_path / "p.pymetrix")
    assert KEY.encode() not in project.read_bytes()
    C.forget_api_key("fred")
    assert keychain.kept == {} and C.api_key("fred") == ""


def test_one_answer_larger_than_the_cache_does_not_empty_it(net):
    for i in range(3):
        C._cached_fetch("toy", f"https://example.org/small?i={i}", "search", refresh=False, transport=lambda url: b"x" * 100)
    kept = sorted(e["request"] for e in C.cache_entries())
    C.configure_cache(max_bytes=C.cache_size() + 1000)
    try:
        body = C._cached_fetch("toy", "https://example.org/large", "search", refresh=False, transport=lambda url: b"y" * 5000)
        assert body == b"y" * 5000  # read, but too large to keep: the others stay
        assert sorted(e["request"] for e in C.cache_entries()) == kept
    finally:
        C.configure_cache(max_bytes=64 * 1024 * 1024)


def test_one_renamed_series_whose_code_holds_a_comma():
    # an SDMX dataflow of another agency is AGENCY,ID (IMF/IMF.RES,WEO); one name alone is written with no semicolon
    cmd = LoadFromConnector("sdmx", "IMF/IMF.RES,WEO/A.USA.NGDP", name="weo", names="IMF/IMF.RES,WEO/A.USA.NGDP=ngdp")
    assert cmd.renames() == {"IMF/IMF.RES,WEO/A.USA.NGDP": "ngdp"}
    assert cmd.validate(Session()) == []
    assert LoadFromConnector("fred", "GDPC1,UNRATE", names="GDPC1=y, UNRATE=u").renames() == {"GDPC1": "y", "UNRATE": "u"}
