"""Data → Get data… took over what Browse series… (in File until 0.1.0a30) alone did: the World Bank's countries chosen as
the rows to read, and a dataflow's codes found by the words of their names. Every request is answered from recorded
responses (test_catalogues' ``net``); no network."""

from __future__ import annotations

import os

import pytest

from pymetrix.commands import LoadFromConnector, Session
from test_catalogues import net  # noqa: F401 - requests answered from fixtures
from test_get_data_dialog import _dialog, _first_source  # noqa: F401 - each dialog opens on the first source


@pytest.fixture()
def qapp():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return QtWidgets.QApplication.instance() or QtWidgets.QApplication([])


def test_the_world_banks_countries_are_rows_to_choose(net, qapp):
    g = _dialog(Session())
    assert not g.rows_box.isVisibleTo(g.dialog)  # SDMX: no rows to choose
    g.set_source("worldbank")
    g.wait()
    assert g.rows_box.isVisibleTo(g.dialog) and g.rows_box.title() == "Countries (none: all)" and g.rows.count() == 4
    assert "Countries" not in [g.tree.topLevelItem(i).text(0) for i in range(g.tree.topLevelItemCount())]
    g.add_code("NY.GDP.MKTP.CD")
    g.wait()
    g.name.setText("wb")
    assert g.commands() == [LoadFromConnector("worldbank", "NY.GDP.MKTP.CD", name="wb")]  # none chosen: every country
    g.choose_rows(["WSM", "TON"])
    assert g.preview.toPlainText() == "wb = Dataset.read('worldbank://NY.GDP.MKTP.CD?country=TON;WSM', vintage='latest')"
    assert g.commands() == [LoadFromConnector("worldbank", "NY.GDP.MKTP.CD", name="wb", options="country=TON;WSM")]
    g.rows_find.setText("samoa")  # the list is filtered; the countries chosen stay in view
    shown = [g.rows.item(i).data(0x0100) for i in range(g.rows.count()) if not g.rows.item(i).isHidden()]
    assert {"WSM", "TON"} <= set(shown) and len(shown) < 4
    g.set_source("fred")
    g.wait()
    assert not g.rows_box.isVisibleTo(g.dialog)
    g.set_source("worldbank")
    g.wait()
    assert sorted(i.data(0x0100) for i in g.rows.selectedItems()) == ["TON", "WSM"]  # kept for the source


def test_a_dataflows_codes_are_found_by_words(net, qapp):
    g = _dialog(Session())
    g._tree_clicked(g.find_item("ECB/EXR"))
    g.wait()
    found = g.find_codes("us dollar")
    assert ("CURRENCY", "USD", "US dollar") in found
    currency = g.pickers["CURRENCY"]
    shown = [currency.item(i).data(0x0100) for i in range(currency.count()) if not currency.item(i).isHidden()]
    assert "USD" in shown and len(shown) < currency.count()
    g.choose("CURRENCY", ["USD"])
    g.find_codes("")  # every code again
    assert all(not currency.item(i).isHidden() for i in range(currency.count()))
    assert [i.data(0x0100) for i in currency.selectedItems()] == ["USD"]
    g._tree_clicked(g.find_item("ECB/EXR"))
    g.wait()
    assert g.code_find.text() == ""  # a new table: the words are cleared
