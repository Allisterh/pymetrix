"""Data → Get data… (pymetrix.ui.get_data_qt), driven offscreen: source, tree, search, facets, metadata, basket, Read.

Every request is answered from recorded responses (test_catalogues' ``net``); no network. Each catalogue call runs in a
worker thread; ``wait()`` processes the interface's events until the answers are in.
"""

from __future__ import annotations

import importlib.util
import os
import sys
import threading

import pytest

from pymetrix import Dataset
from pymetrix import catalogues as K
from pymetrix import connectors as C
from pymetrix.commands import LoadFromConnector, Session, save_project
from test_catalogues import KEY, FakeKeyring, Toy, net  # noqa: F401 - requests answered from fixtures


@pytest.fixture()
def qapp():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


@pytest.fixture(autouse=True)
def _first_source():
    """Each test's dialog opens on the first source, whatever source an earlier test's dialog chose last."""
    if importlib.util.find_spec("PySide6") is None:  # the no-extras jobs: no settings to clear
        yield
        return
    from pymetrix.ui.get_data_qt import SOURCE_KEY, _settings

    _settings().remove(SOURCE_KEY)
    yield
    _settings().remove(SOURCE_KEY)


def _dialog(session=None, **kw):
    from pymetrix.ui.get_data_qt import get_data

    g = get_data(session or Session(), **kw)
    g.wait()
    return g


def test_search_basket_and_read_record_an_ordinary_dataset_read(net, qapp):
    s = Session()
    read = []
    g = _dialog(s, on_read=read.extend)
    sources = [g.source.itemData(i) for i in range(g.source.count())]
    assert sources[:7] == ["sdmx", "fred", "worldbank", "philly", "rates", "emerging", "dbnomics"]
    asked = len(net)
    g.set_source("philly")
    g.wait()
    assert list(g.facet_boxes) == ["frequency"] and g.tree.topLevelItemCount() == 2 and len(net) == asked  # no network
    g.search("unemployment")
    assert g.busy()  # asked off the interface thread
    assert g.wait() and [d.code for d in g.results] == ["RUC"] and "1 of 1 found" in g.status.text()
    g.select_rows([0])
    g.wait()
    assert "Civilian unemployment rate" in g.details.toPlainText() and "Philadelphia" in g.details.toPlainText()
    g.add_selected()
    g.open_node("Q")
    g.wait()
    routput = g.find_item("ROUTPUT")
    assert routput is not None and routput.data(0, 0x0101) == "series"
    g._tree_activated(routput)  # a double-click: described, then added
    g.wait()
    assert [(d.code, n) for d, n in g.basket] == [("RUC", "ruc"), ("ROUTPUT", "routput")]
    g.set_short_name(1, "y")  # short names are made from the codes, and can be changed before reading
    g.name.setText("rt")
    assert g.preview.toPlainText() == ("rt = Dataset.read('philly://RUC', vintage='latest')\n"
                                       "rt_2 = Dataset.read('philly://ROUTPUT', vintage='latest', names={'ROUTPUT': 'y'})")
    assert g.commands() == [LoadFromConnector("philly", "RUC", name="rt"),
                            LoadFromConnector("philly", "ROUTPUT", name="rt_2", names="ROUTPUT=y")]


def test_sdmx_tree_key_builder_and_read_replays_without_the_dialog(net, qapp, monkeypatch):
    s = Session()
    g = _dialog(s)
    assert g.scheme() == "sdmx" and g.chosen_facets() == {"source": "ECB"}  # the tree is a provider's: the first at first
    g.set_facet("source", "ABS")
    g.wait()
    assert all(i.data(0, 0x0100).startswith("ABS") for i in g.tree_items())
    g.set_facet("source", "ECB")
    g.wait()
    labels = [i.text(0) for i in g.tree_items()]
    assert "Exchange Rates" in labels
    g._tree_clicked(g.find_item("ECB/EXR"))  # a dataflow: its dimensions become pickers
    g.wait()
    assert list(g.pickers) == ["FREQ", "CURRENCY", "CURRENCY_DENOM", "EXR_TYPE", "EXR_SUFFIX"] and g.key_box.isVisibleTo(g.dialog)
    for dim, codes in (("FREQ", ["M"]), ("CURRENCY", ["USD"]), ("CURRENCY_DENOM", ["EUR"]), ("EXR_TYPE", ["SP00"]), ("EXR_SUFFIX", ["A"])):
        g.choose(dim, codes)
    g.wait()
    assert g.key_preview.text() == "sdmx://ECB/EXR/M.USD.EUR.SP00.A"
    g.add_key()
    g.wait()
    assert [(d.code, n) for d, n in g.basket] == [("ECB/EXR/M.USD.EUR.SP00.A", "m_usd_eur_sp00_a")]
    g.set_short_name(0, "usd_eur")
    g.name.setText("fx")
    assert g.read() == ["fx"] and g.last_error == ""
    record = s.history[-1]
    assert record.call.function == "pymetrix:dataset.read" and record.call.output == "fx"
    expected = "fx = Dataset.read('sdmx://ECB/EXR/M.USD.EUR.SP00.A', vintage='latest', names={'ECB/EXR/M.USD.EUR.SP00.A': 'usd_eur'})"
    assert expected in s.script()
    assert "usd_eur" in s["fx"].names
    # the script replays with no catalogue, no cache and the dialog's module unimportable: an ordinary read
    monkeypatch.setattr(K, "_CATALOGUES", {})
    monkeypatch.setattr(C, "_SEARCHERS", {})
    monkeypatch.setitem(sys.modules, "pymetrix.ui.get_data_qt", None)
    K.clear_cache()
    ns: dict = {}
    exec(s.script(), ns)
    assert ns["fx"].names == s["fx"].names


def test_fred_key_paging_facets_and_metadata(net, qapp, monkeypatch):
    g = _dialog()
    asked = len(net)
    g.set_source("fred")
    g.wait()
    assert g.key.isVisibleTo(g.dialog) and g.key_label.text().replace("&", "") == "FRED API key"
    assert "API key" in g.tree.topLevelItem(0).text(0) and len(net) == asked  # nothing asked without a key
    g.key.setText(KEY)
    g.key.editingFinished.emit()
    g.wait()
    assert C.api_key("fred") == KEY and g.tree.topLevelItemCount() > 1
    g.search("unemployment rate")
    g.wait()
    assert len(g.results) == 4 and not g.more_button.isEnabled()
    g.set_facet("frequency", "Monthly")
    g.search()
    g.wait()
    assert "filter_value=Monthly" in net[-1]
    g.select_rows([0])
    g.wait()
    text = g.details.toPlainText()
    assert "Unemployment Rate" in text and "1960-03-15 to 2026-10-03" in text and "fred.stlouisfed.org/legal" in text
    g.add_selected()
    assert g.basket and g.commands()[0] == LoadFromConnector("fred", "UNRATE", name="data")
    keychain = FakeKeyring()
    monkeypatch.setitem(sys.modules, "keyring", keychain)
    g.remember.setChecked(True)  # kept in the system keychain, not in the session's project or the cache
    assert keychain.kept == {(C.KEYCHAIN_SERVICE, "fred_api_key"): KEY}


def test_paging_cancel_and_clear_cache(net, qapp, toy_store):
    g = _dialog()
    g.set_source("toy")
    g.wait()
    g.search("a")
    g.wait()
    assert [d.code for d in g.results] == ["A.Q", "B.Q", "C.M"] and not g.more_button.isEnabled()
    toy_store.page = 2
    g.clear_cache()
    g.search("a")
    g.wait()
    assert [d.code for d in g.results] == ["A.Q", "B.Q"] and g.more_button.isEnabled()
    g.more()
    g.wait()
    assert [d.code for d in g.results] == ["A.Q", "B.Q", "C.M"]
    toy_store.gate = threading.Event()  # a slow store: the dialog stays responsive and can stop waiting
    g.search("gamma")
    assert g.busy() and g.cancel_button.isEnabled()
    g.cancel()
    assert not g.busy() and g.status.text() == "cancelled"
    toy_store.gate.set()
    g.wait(1)
    assert [d.code for d in g.results] == ["A.Q", "B.Q", "C.M"]  # the late answer is thrown away
    assert g.clear_cache() >= 1


def test_the_data_menu_opens_get_data(net, qapp):
    from pymetrix.ui import qt as ui

    window = ui.main_window(Session())
    try:
        data_menu = window.command_menus["Data"]
        action = next(a for a in data_menu.actions() if a.text().replace("&", "") == "Get data…")
        action.trigger()
        g = window.get_data
        g.wait()
        assert g.dialog.isVisible() and g.dialog.windowTitle() == "Get data"
        g.dialog.close()
    finally:
        window.close()


def test_credentials_never_reach_the_project_or_the_cache(net, qapp, tmp_path, monkeypatch):
    keychain = FakeKeyring()
    monkeypatch.setitem(sys.modules, "keyring", keychain)
    s = Session()
    g = _dialog(s)
    g.set_source("fred")
    g.wait()
    g.remember.setChecked(True)
    g.key.setText(KEY)
    g.key.editingFinished.emit()
    g.wait()
    g.search("unemployment rate")
    g.wait()
    g.select_rows([0])
    g.wait()
    g.add_selected()
    assert g.read() == ["data"]
    assert KEY not in s.script()
    project = save_project(s, tmp_path / "with_fred.pymetrix")
    assert KEY.encode() not in project.read_bytes()
    for path in (tmp_path / "home").rglob("*"):
        if path.is_file():
            assert KEY not in path.read_text(encoding="utf-8", errors="replace"), path
    assert keychain.kept[(C.KEYCHAIN_SERVICE, "fred_api_key")] == KEY


class SlowToy(Toy):
    def __init__(self):
        super().__init__()
        self.page, self.gate = None, None

    def search(self, text, facets=None, page=0, size=K.PAGE_SIZE):
        if self.gate is not None:
            self.gate.wait(5)
        return super().search(text, facets, page, self.page or size)


@pytest.fixture()
def toy_store(monkeypatch):
    monkeypatch.setattr(K, "_CATALOGUES", dict(K._CATALOGUES))
    from pymetrix.io import registry

    monkeypatch.setattr(registry, "_READERS", {**registry._READERS, "toy": lambda source, **kw: Dataset.example("sample_macro")})
    cat = SlowToy()
    K.register_catalogue("toy", cat)
    return cat


def test_get_data_is_documented():
    from pymetrix.help import topic

    text = topic("get-data").text
    assert "Data → Get data" in text and "keychain" in text and "Dataset.read" in text




def test_more_results_continue_the_search_shown(net, qapp, toy_store):
    g = _dialog()
    g.set_source("toy")
    g.wait()
    toy_store.page = 1
    g.search("a")
    g.wait()
    assert [d.code for d in g.results] == ["A.Q"] and g.more_button.isEnabled()
    g.set_facet("frequency", "M")  # chosen after the search: for the next search, not this one's next page
    g.more()
    g.wait()
    assert [d.code for d in g.results] == ["A.Q", "B.Q"]
    g.query.setText("beta")  # typed, and searched for, but More pressed before the answer: still the search shown
    g.set_facet("frequency", "")
    toy_store.gate = threading.Event()
    g.search()
    assert not g.more_button.isEnabled()  # the page shown is no longer the one asked for
    g.more()  # nor from code: the search being asked is not replaced
    toy_store.gate.set()
    g.wait()
    assert [d.code for d in g.results] == ["B.Q"]


class Sourced(K.Catalogue):
    """A store browsed by Source (as SDMX is): each provider's folder holds a series; opening a folder can wait."""

    label = "Sourced"
    browse_by_source = True

    def __init__(self):
        self.gate = None

    def children(self, node=""):
        if "/" in node:
            if self.gate is not None:
                self.gate.wait(5)
            return [K.Node(node + "/s", "S", "series", node + "/s")]
        return [K.Node(f"{node}/f", "Folder")]

    def facets(self, chosen=None):
        return (K.Facet("source", "Source", (("P", "P", None), ("Q", "Q", None))),)


@pytest.fixture()
def sourced(monkeypatch):
    monkeypatch.setattr(K, "_CATALOGUES", dict(K._CATALOGUES))
    cat = Sourced()
    K.register_catalogue("srcd", cat)
    return cat


def test_a_folder_answered_after_the_tree_changed_is_dropped(net, qapp, sourced, monkeypatch):
    raised = []
    monkeypatch.setattr(sys, "excepthook", lambda *a: raised.append(a[1]))
    g = _dialog()
    g.set_source("srcd")
    g.wait()
    sourced.gate = threading.Event()
    g.open_node("P/f")
    g.set_facet("source", "Q")  # another provider: a new tree, the folder opened gone
    sourced.gate.set()
    g.wait()
    assert raised == [] and [i.data(0, 0x0100) for i in g.tree_items()] == ["Q/f"]


def test_a_folder_whose_opening_was_cancelled_can_be_opened_again(net, qapp, sourced):
    g = _dialog()
    g.set_source("srcd")
    g.wait()
    sourced.gate = threading.Event()
    g.open_node("P/f")
    g.cancel()
    sourced.gate.set()
    g.wait()
    sourced.gate = None
    g.find_item("P/f").setExpanded(False)
    g.open_node("P/f")
    g.wait()
    assert [i.data(0, 0x0100) for i in g.tree_items()] == ["P/f", "P/f/s"]


def _tab_stops(dialog, wanted):
    """The widgets of ``wanted`` in the order Tab reaches them, from the dialog's first."""
    order, w = [], dialog.nextInFocusChain()
    for _ in range(500):
        if any(w is x for x in wanted) and not any(w is x for x in order):
            order.append(w)
        w = w.nextInFocusChain()
    return order


def test_read_and_close_are_in_view_on_a_laptop_screen(net, qapp, monkeypatch):
    """At 1366 by 768 the dialog has room for everything: a word-wrapped note held its body at its preferred height,
    so it scrolled, with Read and Close below the edge."""
    from PySide6.QtCore import QRect

    from pymetrix.ui import fit

    monkeypatch.setattr(fit, "_available", lambda widget: QRect(0, 0, 1366, 768))
    g = _dialog()
    g.dialog.show()
    g.wait()
    for _ in range(3):
        qapp.processEvents()
    assert g.facet_boxes and g.note.text()  # the provider's facet row and its note are shown
    scroll = g.scroll.scroll
    body, viewport = g.scroll.body, scroll.viewport()
    assert body.minimumSizeHint().height() <= viewport.height()
    assert scroll.verticalScrollBar().maximum() == 0 and body.height() == viewport.height()
    for button in (g.read_button, g.close_button):
        bottom = button.mapTo(g.dialog, button.rect().bottomLeft()).y()
        assert button.isVisible() and bottom < g.dialog.height(), button.text()
    g.dialog.close()


def test_tab_reaches_the_facets_and_the_key_builder_in_reading_order(net, qapp):
    g = _dialog()
    g.dialog.show()
    g._tree_clicked(g.find_item("ECB/EXR"))
    g.wait()
    pickers, facets = list(g.pickers.values()), list(g.facet_boxes.values())
    assert pickers and facets
    close = next(b for b in g.dialog.findChildren(type(g.read_button)) if b.text().replace("&", "") == "Close")
    wanted = [g.query, g.refresh, *facets, g.tree, g.details, *pickers, g.key_preview, g.read_button, close]
    assert _tab_stops(g.dialog, wanted) == wanted  # not the facets and pickers after Close, where Qt put them
    g.dialog.close()


def test_remember_is_unticked_when_there_is_no_keychain(net, qapp):
    g = _dialog()
    g.set_source("fred")
    g.wait()
    g.key.setText(KEY)
    g.remember.setChecked(True)  # keyring is not installed (net): the key is kept for the session only
    g.wait()
    assert "keyring" in g.last_error and C.api_key("fred") == KEY
    assert not g.remember.isChecked()  # the box no longer says the key is in the keychain


def test_searching_fred_without_a_key_points_to_the_key_box(net, qapp):
    g = _dialog()
    g.set_source("fred")
    g.wait()
    asked = len(net)
    g.search("unemployment")
    assert not g.busy() and len(net) == asked
    assert "API key above" in g.last_error and "Series browser" not in g.last_error


def test_a_refused_fred_download_says_how_to_get_a_key(net, qapp, monkeypatch):
    """Without a key, FRED's CDN refusing the anonymous download (HTTP 403) shows the same message as fred:// does in
    code: get a free key, and give it in the key box or as FRED_API_KEY."""
    from pymetrix.ext import connectors as ext

    def refused(url):
        net.append(url)
        raise ConnectionError(f"HTTP 403 Forbidden ({url})")

    monkeypatch.setattr(ext, "_get", refused)
    s = Session()
    g = _dialog(s)
    g.add([K.Description("fred", "GDPC1", title="Real Gross Domestic Product", frequency="Quarterly")])
    assert g.read() == []
    assert g.last_error == ext.fred_refused_message("GDPC1") and "Data → Get data…" in g.last_error
    assert any("fredgraph.csv?id=GDPC1" in u for u in net)


def test_a_long_title_leaves_the_codes_in_view(net, qapp):
    g = _dialog()
    g.dialog.show()
    long = K.Description("toy", "LONG.Q", title="A very long title " * 20, kind="series")
    g._show([long], K.Page((long,), 0, 1, total=1))
    assert g.table.columnWidth(0) <= max(int(g.table.viewport().width() * 0.45), 160)
    assert g.table.item(0, 0).toolTip().startswith("A very long title")
    g.dialog.close()


def test_a_basket_with_a_step_that_cannot_run_reads_nothing(net, qapp):
    """Every step is checked before any is read: a vintage for a store that keeps none (the World Bank's) refuses the
    whole basket, rather than reading the Philadelphia Fed's series first and leaving a partial read."""
    s = Session()
    read = []
    g = _dialog(s, on_read=read.extend)
    g.add([K.Description("philly", "RUC", title="Civilian unemployment rate", frequency="Quarterly"),
           K.Description("worldbank", "NY.GDP.MKTP.CD", title="GDP (current US$)", frequency="Annual")])
    g.vintage.setText("2010-01-01")
    assert [c.provider for c in g.commands()] == ["philly", "worldbank"]
    assert g.read() == []
    assert "keeps no vintages" in g.last_error
    assert s.history == [] and "data" not in s.objects and read == []


def test_the_key_builder_asks_off_the_interface_thread_with_the_cache_off(net, qapp, monkeypatch):
    """With the cache off, the SDMX catalogue asks for the dataflow's structure each time a key is built: that runs in a
    worker thread, as every other catalogue call does, never on the interface thread."""
    g = _dialog()
    g._tree_clicked(g.find_item("ECB/EXR"))
    g.wait()
    cat = K.catalogue("sdmx")
    threads = []
    real = type(cat).key_address

    def key_address(self, code, choices):
        threads.append(threading.current_thread())
        return real(self, code, choices)

    monkeypatch.setattr(type(cat), "key_address", key_address)
    C.configure_cache(enabled=False)
    try:
        g.choose("FREQ", ["M"])
        g.wait()
        assert g.key_preview.text() == "sdmx://ECB/EXR/M...."
        g.add_key()
        g.wait()
    finally:
        C.configure_cache(enabled=True)
    assert [d.code for d, _ in g.basket] == ["ECB/EXR/M...."] and not g.last_error
    assert threads and threading.main_thread() not in threads


def test_the_dialog_opens_on_the_source_chosen_last(net, qapp):
    """As other dialogs remember their choices (QSettings("pymetrix", "desktop")), Get data reopens on its last source."""
    g = _dialog()
    assert g.scheme() == "sdmx"  # nothing chosen yet: the first
    g.set_source("philly")
    g.wait()
    g.dialog.reject()
    again = _dialog()
    assert again.scheme() == "philly"
    again.dialog.reject()


def test_the_rates_group_browses_searches_and_reads_each_series_by_its_own_connector(net, qapp, monkeypatch):
    """Rates and markets: one tree of several sources, each series kept with its own scheme (treasury://, nyfed://,
    boc://...), and read by its own connector."""
    import test_connectors_rates as R

    from pymetrix.ext import rates

    def fetch(url):
        for pattern, answer in R.ROUTES:
            if pattern in url:
                return answer(url) if callable(answer) else (R.FIX / answer).read_bytes()
        raise AssertionError(url)

    monkeypatch.setattr(rates, "_fetch", fetch)
    s = Session()
    g = _dialog(s)
    g.set_source("rates")
    g.wait()
    assert [g.tree.topLevelItem(i).data(0, 0x0100) for i in range(g.tree.topLevelItemCount())][:3] == ["treasury", "nyfed", "gsw"]
    g.open_node("treasury")
    g.wait()
    g.open_node("treasury/par")
    g.wait()
    g._tree_activated(g.find_item("treasury://par_10y"))  # a double-click: described, then added
    g.wait()
    g.open_node("boc")
    g.wait()
    g._tree_activated(g.find_item("boc://AVG.INTWO"))
    g.wait()
    g.search("secured overnight financing")
    g.wait()
    assert g.results[0].address == "nyfed://sofr"
    g.select_rows([0])
    g.wait()
    assert "newyorkfed.org" in g.details.toPlainText()
    g.add_selected()
    assert [(d.address, n) for d, n in g.basket] == [("treasury://par_10y", "par_10y"), ("boc://AVG.INTWO", "avg_intwo"),
                                                    ("nyfed://sofr", "sofr")]
    g.name.setText("r")
    assert g.preview.toPlainText().splitlines() == [
        "r = Dataset.read('treasury://par_10y', vintage='latest')",
        "r_2 = Dataset.read('boc://AVG.INTWO', vintage='latest', names={'AVG.INTWO': 'avg_intwo'})",  # Valet names it avg.intwo
        "r_3 = Dataset.read('nyfed://sofr', vintage='latest')"]
    g.basket_table.selectRow(1)  # Valet is not recorded here: the Bank of Canada's series leaves the basket
    g._remove_selected()
    assert g.read() == ["r", "r_2"] and g.last_error == ""
    assert s["r"].names == ["par_10y"] and s["r_2"].names == ["sofr"]
    assert "Dataset.read('nyfed://sofr', vintage='latest')" in s.script()


def test_the_emerging_markets_group_browses_searches_every_sgs_series_and_reads(net, qapp, monkeypatch):
    """Emerging markets: the Banco Central do Brasil, the BCRP and the HKMA in one tree, each series kept with its own
    scheme (bcb://, bcrp://, hkma://); Source set to the SGS searches every SGS series through its OData service."""
    import test_connectors_emerging as E

    from pymetrix.ext import emerging

    def fetch(url):
        for pattern, answer in E.ROUTES:
            if pattern in url:
                return answer(url)
        raise AssertionError(url)

    monkeypatch.setattr(emerging, "_fetch", fetch)
    s = Session()
    g = _dialog(s)
    g.set_source("emerging")
    g.wait()
    assert [g.tree.topLevelItem(i).data(0, 0x0100) for i in range(g.tree.topLevelItemCount())] == ["bcb", "bcrp", "hkma"]
    g.open_node("hkma")
    g.wait()
    g.open_node("hkma/hibor")
    g.wait()
    g._tree_activated(g.find_item("hkma://hibor_3m"))  # a double-click: described, then added
    g.wait()
    g.set_facet("source", "bcb")
    g.wait()
    g.search("selic meta")
    g.wait()
    assert g.results[0].address == "bcb://432"
    g.select_rows([0])
    g.wait()
    assert "ODbL" in g.details.toPlainText()
    g.add_selected()
    assert [(d.address, n) for d, n in g.basket] == [("hkma://hibor_3m", "hibor_3m"), ("bcb://432", "s_432")]
    g.name.setText("em")
    assert g.preview.toPlainText().splitlines() == ["em = Dataset.read('hkma://hibor_3m', vintage='latest')",
                                                    "em_2 = Dataset.read('bcb://432', vintage='latest')"]
    assert g.read() == ["em", "em_2"] and g.last_error == ""
    assert s["em"].names == ["hibor_3m"] and s["em_2"].names == ["s_432"]
    assert "non-commercial" in s["em"].meta.license


@pytest.mark.parametrize("entry", ["get_data_qt:get_data"])
def test_without_qt_the_dialogs_say_what_to_install(entry, monkeypatch):
    """Opened from a script without PySide6, Get data and the Series browser say to install pymetrix[qt], as the
    desktop app does, rather than raising a bare ModuleNotFoundError."""
    import importlib

    module, name = entry.split(":")
    opener = getattr(importlib.import_module(f"pymetrix.ui.{module}"), name)
    for mod in ("PySide6", "PySide6.QtWidgets", "PySide6.QtCore"):
        monkeypatch.setitem(sys.modules, mod, None)
    with pytest.raises(ImportError, match=r'pip install "pymetrix\[qt\]"'):
        opener(Session())


def test_access_keys_on_the_buttons_and_fields_each_once(net, qapp):
    from test_ui_access_keys import assert_dialog_keys

    g = _dialog()
    assert g.scheme() == "sdmx"
    g._tree_clicked(g.find_item("ECB/EXR"))  # a dataflow: its dimensions' pickers, beside the Source facet
    g.wait()
    assert g.pickers and g.facet_boxes
    keys = assert_dialog_keys(g.dialog, [g.source, g.key, g.name, g.vintage, *g.facet_boxes.values()],
                              made_later=g.pickers.values())
    assert {"r", "c", "e"} <= set(keys)  # Read, Close, Search
    g.dialog.reject()
