"""Data → Get data…: find series in any registered catalogue (``pymetrix.catalogues``), collect them in a basket, read them.

One dialog for every store: the bundled connectors (SDMX providers, FRED and ALFRED, the World Bank, DBnomics, the
Philadelphia Fed's real-time data) and any plugin that registers a catalogue (TimeSeriesDesk). It holds:

- a source picker (the registered catalogues; it opens on the source chosen last, kept in the app's settings, key
  ``dialogs/get_data/source``) and, for a source that needs one, its API key;
- a tree to browse (for stores with one), a search box, and the source's facets; for a catalogue that says which
  dataset a node is in (``source_of``: DBnomics), choosing a node of a dataset, or opening a dataset found, points the
  Source facet at that dataset, so a search finds its series (``search_within``);
- a results table, a page at a time (More results asks for the next page);
- a metadata pane (``describe``), with a key builder for a table whose dimensions make series keys (SDMX), and a box
  that finds codes in it by the words of their names and descriptions (``find_codes``);
- for a store whose rows are chosen apart from its series (the World Bank's countries: the catalogue's ``options``),
  a list of them; none chosen reads every one (``choose_rows``);
- a basket of the series chosen, each with its short name (made from its code; edit it before reading);
- Read, which records an ordinary ``Dataset.read`` step for each address (``Load from connector``), shown first as code.

Every catalogue call runs off the interface thread, through ``catalogues.call`` (answers remembered for the session,
and providers' answers kept in the size-limited cache on disk). Cancel drops what is still being asked: the dialog
stops waiting, and the answer, when it comes, is thrown away. Clear cache forgets what was kept. A key typed here is
kept for the session, or in the operating system's keychain when Remember is ticked; never in the project or a script.
"""

from __future__ import annotations

import dataclasses
import html
import threading
from collections.abc import Callable
from itertools import pairwise
from typing import Any

from .. import catalogues as K
from ..errors import PyMetrixError, SpecificationError
from . import theme
from .metrics import set_margins

RESULT_COLUMNS = ("Title", "Code", "Units", "Frequency", "Last observation", "Updated")
BASKET_COLUMNS = ("Short name", "Code", "Title", "Source")
TITLE_SHARE = 0.45  # of the results table's width, at most, for its Title column: a long title (DBnomics') leaves the codes in view
KEY_ROLE, KIND_ROLE, CODE_ROLE, DONE_ROLE = 0x0100, 0x0101, 0x0102, 0x0103
ANY = "Any"
# Access keys: each button's and labelled field's, unique in the dialog; the facets' and a table's dimensions' labels
# take letters none of these use (pymetrix.forms.access_keys), as a command dialog's fields avoid its buttons' keys
KEYS = set("skmleanobyvdirc")
ORDER = ("sdmx", "fred", "worldbank", "philly", "rates", "emerging", "dbnomics")  # the bundled sources first, DBnomics (an aggregator) last of them
SOURCE_KEY = "dialogs/get_data/source"  # in QSettings("pymetrix", "desktop"): the source chosen last, which the dialog opens on


def _settings() -> Any:
    from PySide6.QtCore import QSettings

    return QSettings(QSettings.defaultFormat(), QSettings.Scope.UserScope, "pymetrix", "desktop")


def _message(exc: BaseException) -> str:
    return str(exc.args[0]) if isinstance(exc, KeyError) and exc.args else str(exc)


def _bridge() -> Any:
    """A QObject whose signal carries a worker thread's answer to the interface thread (a queued connection)."""
    from PySide6.QtCore import QObject, Signal

    class Bridge(QObject):
        done = Signal(int, object, object)  # (request, answer, error)

    return Bridge()


class GetData:
    """The dialog, wrapped so tests and scripts can drive it: ``set_source``, ``search``, ``wait``, ``add``,
    ``set_short_name``, ``plans``, ``read``."""

    def __init__(self, session: Any, parent: Any = None, on_read: Callable[[list[str]], None] | None = None) -> None:
        from PySide6 import QtWidgets
        from PySide6.QtCore import Qt

        from ..io import connectors
        from .fit import ActionRow, fit_to_screen, scrolled_page

        self.session, self.on_read = session, on_read
        self.catalogues = K.catalogues()
        self.connectors = connectors()
        self.basket: list[tuple[K.Description, str]] = []
        self.results: list[K.Description] = []
        self.page: K.Page | None = None
        self.query_text = ""
        self.query_facets: dict[str, str] = {}  # the facets of the search shown, whose next page More asks for
        self.described: K.Description | None = None
        self.table_code = ""  # the table whose dimensions the key builder shows
        self.dims: tuple[Any, ...] = ()
        self.pickers: dict[str, Any] = {}
        self.row_choices: dict[str, list[str]] = {}  # a scheme's rows chosen (the World Bank's countries), kept per scheme
        self.facet_boxes: dict[str, Any] = {}
        self.facet_keys: set[str] = set()  # the facets' labels' access keys, which the dimensions' labels leave free
        self.last_error = ""
        self._next = 0
        self._pending: dict[int, tuple[str, Callable[[Any], None]]] = {}
        self._bridge = _bridge()
        self._bridge.done.connect(self._finished, Qt.ConnectionType.QueuedConnection)

        self.dialog = d = QtWidgets.QDialog(parent)
        d.setWindowTitle("Get data")
        outer = QtWidgets.QVBoxLayout(d)
        outer.setContentsMargins(0, 0, 0, 0)
        self.scroll, body = scrolled_page()
        outer.addWidget(self.scroll)
        root = QtWidgets.QVBoxLayout(body)
        set_margins(root, "dialog_margin")

        top = QtWidgets.QHBoxLayout()
        source_label = QtWidgets.QLabel("&Source")
        top.addWidget(source_label)
        self.source = QtWidgets.QComboBox()
        source_label.setBuddy(self.source)
        for scheme, cat in sorted(self.catalogues.items(), key=lambda sc: (sc[0] not in ORDER, ORDER.index(sc[0]) if sc[0] in ORDER else 0, sc[0])):
            self.source.addItem(getattr(cat, "label", "") or scheme, scheme)
        try:
            last = self.source.findData(str(_settings().value(SOURCE_KEY, "") or ""))
        except Exception:  # noqa: BLE001 - unreadable settings: the first source
            last = -1
        if last >= 0:
            self.source.setCurrentIndex(last)
        top.addWidget(self.source, 1)
        self.clear_button = QtWidgets.QPushButton("C&lear cache")
        self.clear_button.setToolTip("forget the searches and lists kept (in memory and on disk); they are asked again")
        top.addWidget(self.clear_button)
        root.addLayout(top)

        keyrow = QtWidgets.QHBoxLayout()
        self.key_label = QtWidgets.QLabel("API &key")
        self.key = QtWidgets.QLineEdit()
        self.key_label.setBuddy(self.key)
        self.key.setEchoMode(QtWidgets.QLineEdit.EchoMode.Password)
        self.key.setPlaceholderText("kept for this session; tick Remember to keep it in the system keychain")
        self.remember = QtWidgets.QCheckBox("Re&member in the system keychain")
        self.remember.setToolTip("keep the key in the operating system's keychain (needs the keyring package); it is "
                                 "never saved in a project, a script or the cache")
        keyrow.addWidget(self.key_label)
        keyrow.addWidget(self.key, 1)
        keyrow.addWidget(self.remember)
        root.addLayout(keyrow)
        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        root.addWidget(self.note)

        search_row = QtWidgets.QHBoxLayout()
        self.query = QtWidgets.QLineEdit()
        self.query.setPlaceholderText("words in the title or code, e.g. unemployment rate")
        self.search_button = QtWidgets.QPushButton("S&earch")
        self.cancel_button = QtWidgets.QPushButton("Ca&ncel")
        self.cancel_button.setToolTip("stop waiting for what is being asked; its answer is thrown away")
        self.cancel_button.setEnabled(False)
        self.refresh = QtWidgets.QCheckBox("&Ask again (skip the cache)")
        search_row.addWidget(self.query, 1)
        search_row.addWidget(self.search_button)
        search_row.addWidget(self.cancel_button)
        search_row.addWidget(self.refresh)
        root.addLayout(search_row)
        self.facet_row = QtWidgets.QHBoxLayout()
        root.addLayout(self.facet_row)

        split = QtWidgets.QSplitter(Qt.Orientation.Horizontal)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Browse"])
        split.addWidget(self.tree)
        middle = QtWidgets.QWidget()
        middle_layout = QtWidgets.QVBoxLayout(middle)
        middle_layout.setContentsMargins(0, 0, 0, 0)
        self.table = QtWidgets.QTableWidget(0, len(RESULT_COLUMNS))
        self.table.setHorizontalHeaderLabels(list(RESULT_COLUMNS))
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setStretchLastSection(True)
        middle_layout.addWidget(self.table, 1)
        under = QtWidgets.QHBoxLayout()
        self.more_button = QtWidgets.QPushButton("M&ore results")
        self.more_button.setEnabled(False)
        self.add_button = QtWidgets.QPushButton("Add to &basket")
        self.add_button.setToolTip("add the series selected (or double-click one)")
        under.addWidget(self.more_button)
        under.addStretch(1)
        under.addWidget(self.add_button)
        middle_layout.addLayout(under)
        split.addWidget(middle)
        side = QtWidgets.QWidget()
        side_layout = QtWidgets.QVBoxLayout(side)
        side_layout.setContentsMargins(0, 0, 0, 0)
        self.details = QtWidgets.QTextBrowser()
        side_layout.addWidget(self.details, 1)
        self.key_box = QtWidgets.QGroupBox("Series key")
        key_layout = QtWidgets.QVBoxLayout(self.key_box)
        self.code_find = QtWidgets.QLineEdit()
        self.code_find.setPlaceholderText("find codes by words, e.g. united states")
        self.code_find.setToolTip("show only the codes whose code, name or description holds every word; codes chosen "
                                  "stay chosen (and in view)")
        self.code_find.setClearButtonEnabled(True)
        key_layout.addWidget(self.code_find)
        self.pick_area = QtWidgets.QScrollArea()
        self.pick_area.setWidgetResizable(True)
        self.pick_host = QtWidgets.QWidget()
        self.pick_layout = QtWidgets.QFormLayout(self.pick_host)
        self.pick_area.setWidget(self.pick_host)
        key_layout.addWidget(self.pick_area, 1)
        self.key_preview = QtWidgets.QLineEdit()
        self.key_preview.setReadOnly(True)
        key_layout.addWidget(self.key_preview)
        self.add_key_button = QtWidgets.QPushButton("Add ke&y to basket")
        key_layout.addWidget(self.add_key_button)
        self.key_box.setVisible(False)
        side_layout.addWidget(self.key_box, 1)
        self.rows_box = QtWidgets.QGroupBox("Rows")
        rows_layout = QtWidgets.QVBoxLayout(self.rows_box)
        self.rows_find = QtWidgets.QLineEdit()
        self.rows_find.setPlaceholderText("find by name or code")
        self.rows_find.setClearButtonEnabled(True)
        rows_layout.addWidget(self.rows_find)
        self.rows = QtWidgets.QListWidget()
        self.rows.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.MultiSelection)
        rows_layout.addWidget(self.rows, 1)
        self.rows_box.setVisible(False)
        side_layout.addWidget(self.rows_box, 1)
        split.addWidget(side)
        split.setSizes([260, 480, 320])
        root.addWidget(split, 1)

        basket_box = QtWidgets.QGroupBox("Basket: the series to read (edit a short name before reading)")
        basket_layout = QtWidgets.QVBoxLayout(basket_box)
        self.basket_table = QtWidgets.QTableWidget(0, len(BASKET_COLUMNS))
        self.basket_table.setHorizontalHeaderLabels(list(BASKET_COLUMNS))
        self.basket_table.horizontalHeader().setStretchLastSection(True)
        self.basket_table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
        basket_layout.addWidget(self.basket_table)
        basket_buttons = QtWidgets.QHBoxLayout()
        self.remove_button = QtWidgets.QPushButton("Remo&ve")
        basket_buttons.addWidget(self.remove_button)
        basket_buttons.addStretch(1)
        basket_layout.addLayout(basket_buttons)
        self.preview = QtWidgets.QPlainTextEdit()
        self.preview.setReadOnly(True)
        self.preview.setMaximumHeight(72)
        self.preview.setToolTip("the steps Read records: what a script would have")
        basket_layout.addWidget(self.preview)
        root.addWidget(basket_box)

        bottom = QtWidgets.QHBoxLayout()
        name_label = QtWidgets.QLabel("&Dataset")
        bottom.addWidget(name_label)
        self.name = QtWidgets.QLineEdit("data")
        name_label.setBuddy(self.name)
        self.name.setMaximumWidth(140)
        bottom.addWidget(self.name)
        vintage_label = QtWidgets.QLabel("V&intage")
        bottom.addWidget(vintage_label)
        self.vintage = QtWidgets.QLineEdit()
        vintage_label.setBuddy(self.vintage)
        self.vintage.setPlaceholderText("latest, or a date such as 2020-01-30")
        self.vintage.setMaximumWidth(200)
        bottom.addWidget(self.vintage)
        self.status = QtWidgets.QLabel()
        self.status.setWordWrap(True)
        bottom.addWidget(self.status, 1)
        self.buttons = ActionRow()
        self.read_button = QtWidgets.QPushButton("&Read")
        self.read_button.setToolTip("read the basket's series, recorded as Dataset.read steps")
        self.close_button = close = QtWidgets.QPushButton("&Close")
        self.buttons.addWidget(self.read_button)
        self.buttons.addWidget(close)
        bottom.addWidget(self.buttons)
        root.addLayout(bottom)
        fit_to_screen(d, 1180, 760)

        self.source.currentIndexChanged.connect(lambda *_: self._source_changed())
        self.key.editingFinished.connect(self._key_given)
        self.remember.toggled.connect(lambda *_: self._key_given())
        self.search_button.clicked.connect(lambda: self.search())
        self.query.returnPressed.connect(lambda: self.search())
        self.cancel_button.clicked.connect(self.cancel)
        self.more_button.clicked.connect(self.more)
        self.clear_button.clicked.connect(self.clear_cache)
        self.tree.itemExpanded.connect(self._expand)
        self.tree.itemClicked.connect(lambda item, _c: self._tree_clicked(item))
        self.tree.itemDoubleClicked.connect(lambda item, _c: self._tree_activated(item))
        self.table.itemSelectionChanged.connect(self._result_selected)
        self.table.itemActivated.connect(lambda item: self._result_activated(item.row()))
        self.add_button.clicked.connect(lambda: self.add_selected())
        self.add_key_button.clicked.connect(lambda: self.add_key())
        self.code_find.textChanged.connect(lambda text: self.find_codes(text))
        self.rows_find.textChanged.connect(lambda text: self._filter_rows(text))
        self.rows.itemSelectionChanged.connect(self._rows_chosen)
        self.remove_button.clicked.connect(self._remove_selected)
        self.basket_table.itemChanged.connect(self._short_name_edited)
        self.name.textChanged.connect(lambda *_: self._update_preview())
        self.vintage.textChanged.connect(lambda *_: self._update_preview())
        self.read_button.clicked.connect(lambda: self.read())
        close.clicked.connect(d.reject)
        d.finished.connect(lambda *_: self.cancel(quiet=True))
        self._source_changed()

    # -- running catalogue calls off the interface thread ------------------------------------------------------------

    def _ask(self, method: str, *args: Any, then: Callable[[Any], None], channel: str = "", **kwargs: Any) -> int:
        """Ask the current catalogue in a worker thread; ``then(answer)`` runs on the interface thread. A newer request
        on the same ``channel`` replaces an older one (whose answer is then dropped)."""
        scheme = self.scheme()
        self._next += 1
        request = self._next
        if channel:
            for r in [r for r, (c, _) in self._pending.items() if c == channel]:
                del self._pending[r]
        self._pending[request] = (channel or f"#{request}", then)
        self.cancel_button.setEnabled(True)
        refresh = self.refresh.isChecked()
        bridge = self._bridge

        def work() -> None:
            try:
                answer, error = K.call(scheme, method, *args, refresh=refresh, **kwargs), None
            except Exception as exc:  # noqa: BLE001 - shown in the dialog as a message
                answer, error = None, exc
            try:
                bridge.done.emit(request, answer, error)
            except RuntimeError:  # the dialog is gone
                pass

        threading.Thread(target=work, name=f"pymetrix-get-data-{method}", daemon=True).start()
        return request

    def _finished(self, request: int, answer: Any, error: Any) -> None:
        job = self._pending.pop(request, None)
        self.cancel_button.setEnabled(bool(self._pending))
        if job is None:  # cancelled, or replaced by a newer request
            return
        if error is not None:
            self._error(error)
            if job[0] == "facets":  # no facets: the tree can still be browsed
                self._fill_tree()
            return
        try:
            job[1](answer)
        except (PyMetrixError, ConnectionError) as exc:
            self._error(exc)

    def _drop(self, prefix: str) -> None:
        """Stop waiting for the requests on channels starting with ``prefix`` (their answers are for what is gone)."""
        for r in [r for r, (c, _) in self._pending.items() if c.startswith(prefix)]:
            del self._pending[r]
        self.cancel_button.setEnabled(bool(self._pending))

    def busy(self) -> bool:
        return bool(self._pending)

    def wait(self, timeout: float = 10.0) -> bool:
        """Process events until nothing is being asked (for tests and scripts); False if still waiting at ``timeout``."""
        import time

        from PySide6.QtWidgets import QApplication

        end = time.monotonic() + timeout
        while self._pending and time.monotonic() < end:
            QApplication.processEvents()
            time.sleep(0.005)
        QApplication.processEvents()
        return not self._pending

    def cancel(self, quiet: bool = False) -> None:
        """Stop waiting for everything asked: answers that come later are thrown away."""
        had = bool(self._pending)
        self._pending.clear()
        self.cancel_button.setEnabled(False)
        if had and not quiet:
            self._ok("cancelled")

    # -- state -------------------------------------------------------------------------------------------------------

    def scheme(self) -> str:
        return str(self.source.currentData() or "")

    def cat(self) -> Any:
        return self.catalogues[self.scheme()]

    def offers(self) -> frozenset[str]:
        return K.offers(self.cat())

    def set_source(self, scheme: str) -> None:
        index = self.source.findData(scheme)
        if index < 0:
            raise SpecificationError(f"no catalogue {scheme!r}; catalogues: {', '.join(self.catalogues)}")
        self.source.setCurrentIndex(index)

    def _error(self, exc: BaseException | str) -> None:
        from ..connectors import _redact_secrets

        self.last_error = _redact_secrets(exc if isinstance(exc, str) else _message(exc))
        self.status.setText(self.last_error)
        self.status.setStyleSheet(theme.css("error"))

    def _ok(self, text: str) -> None:
        self.last_error = ""
        self.status.setText(text)
        self.status.setStyleSheet("")

    def _source_changed(self) -> None:
        self.cancel(quiet=True)
        try:
            _settings().setValue(SOURCE_KEY, self.scheme())
        except Exception:  # noqa: BLE001 - a failure to write leaves the next dialog on the first source
            pass
        cat = self.cat()
        offers = self.offers()
        note = getattr(cat, "note", "")
        self.note.setText(note[:1].upper() + note[1:] + ("." if note and not note.endswith(".") else ""))
        keyed = bool(getattr(cat, "key_provider", ""))
        self.key_label.setText(f"{cat.key_provider.upper().replace('&', '&&')} API &key" if keyed else "API &key")
        for w in (self.key_label, self.key, self.remember):
            w.setVisible(keyed)
        self.key.clear()
        self.query.setEnabled("search" in offers)
        self.search_button.setEnabled("search" in offers)
        self.tree.setVisible("children" in offers)
        conn = self.connectors.get(self.scheme())
        self.vintage.setEnabled(bool(conn is not None and conn.vintage))
        self._show([], None)
        self._forget_table()
        self.details.clear()
        self._show_rows()
        self._clear_facets()
        if "facets" in offers:
            self._ask("facets", then=self._show_facets, channel="facets")
        else:
            self._fill_tree()

    def _tab_order(self) -> None:
        """Tab in the order the dialog reads: the facets after the search row, the key builder's pickers after the
        metadata (they are made later, so Qt would put them after Close)."""
        from PySide6.QtWidgets import QWidget

        chain = [self.source, self.clear_button, self.key, self.remember, self.query, self.search_button,
                 self.cancel_button, self.refresh, *self.facet_boxes.values(), self.tree, self.table, self.more_button,
                 self.add_button, self.details, self.code_find, *self.pickers.values(), self.key_preview, self.add_key_button,
                 self.rows_find, self.rows,
                 self.basket_table, self.remove_button, self.preview, self.name, self.vintage, self.read_button,
                 self.close_button]
        for first, second in pairwise(chain):
            QWidget.setTabOrder(first, second)

    # -- facets ------------------------------------------------------------------------------------------------------

    def _clear_facets(self) -> None:
        while self.facet_row.count():
            item = self.facet_row.takeAt(0)
            if item.widget() is not None:
                item.widget().deleteLater()
        self.facet_boxes = {}
        self.facet_keys = set()

    def _show_facets(self, facets: tuple[K.Facet, ...]) -> None:
        from PySide6 import QtWidgets

        from ..forms import access_key, access_keys

        self._clear_facets()
        for facet, text in zip(facets, access_keys([f.label for f in facets], taken=KEYS)):
            box = QtWidgets.QComboBox()
            if facet.name != "source" or not getattr(self.cat(), "browse_by_source", False):
                box.addItem(ANY, "")
            for value, label, count in facet.values:
                if value == "" and box.findData("") >= 0:
                    box.setItemText(box.findData(""), label)
                    continue
                box.addItem(f"{label} ({count})" if count is not None else label, value)
            box.currentIndexChanged.connect(lambda *_a, n=facet.name: self._facet_changed(n))
            label = QtWidgets.QLabel(text)
            label.setBuddy(box)
            self.facet_keys.add(access_key(text))
            self.facet_row.addWidget(label)
            self.facet_row.addWidget(box)
            self.facet_boxes[facet.name] = box
        self.facet_row.addStretch(1)
        self._tab_order()
        self._fill_tree()

    def chosen_facets(self) -> dict[str, str]:
        return {n: str(b.currentData()) for n, b in self.facet_boxes.items() if b.currentData()}

    def set_facet(self, name: str, value: str) -> None:
        box = self.facet_boxes.get(name)
        if box is None:
            raise SpecificationError(f"no facet {name!r}; facets: {', '.join(self.facet_boxes) or 'none'}")
        index = box.findData(value)
        if index < 0:
            raise SpecificationError(f"{name} has no value {value!r}")
        box.setCurrentIndex(index)

    def search_within(self, key: str, title: str = "") -> str:
        """Point the Source facet at the dataset ``key`` is in, for a catalogue that says which (``source_of``:
        DBnomics' ``IMF/CPI`` for ``IMF/CPI``, ``IMF/CPI/REF_AREA=FJ`` or ``IMF/CPI/M.FJ.PCPI_IX``), so that a search
        then finds that dataset's series; a node in no dataset (a provider or its folder) puts it back on every
        dataset. The dataset's entry joins the facet's list, named by its ``title`` where given. Returns the dataset,
        or "" when the search looks everywhere or the catalogue says nothing."""
        source_of = getattr(self.cat(), "source_of", None)
        box = self.facet_boxes.get("source")
        if source_of is None or box is None or getattr(self.cat(), "browse_by_source", False):
            return ""
        source = str(source_of(key) or "")
        index = box.findData(source)
        if index < 0:
            box.addItem(f"Series of {title} ({source})" if title and title != source else f"Series of {source}", source)
            index = box.count() - 1
        box.setCurrentIndex(index)
        if source:
            self._ok(f"searching within {source}: Source {box.itemText(0)!r} searches them all")
        return source

    def _facet_changed(self, name: str) -> None:
        if name == "source" and getattr(self.cat(), "browse_by_source", False):
            self._forget_table()
            self._fill_tree()

    # -- the tree ----------------------------------------------------------------------------------------------------

    def _tree_root(self) -> str:
        if getattr(self.cat(), "browse_by_source", False):
            return self.chosen_facets().get("source", "")
        return ""

    def _fill_tree(self) -> None:
        self._drop("tree:")  # folders being opened are in the tree about to go
        self.tree.clear()
        if "children" not in self.offers():
            return
        if self.cat().needs_key() if hasattr(self.cat(), "needs_key") else False:
            self._placeholder(f"Give a {self.cat().key_provider.upper()} API key above to browse and search.")
            return
        self._ask("children", self._tree_root(), then=self._fill_top, channel="tree")

    def _placeholder(self, text: str) -> None:
        from PySide6 import QtWidgets
        from PySide6.QtCore import Qt

        item = QtWidgets.QTreeWidgetItem([text])
        item.setToolTip(0, text)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        self.tree.addTopLevelItem(item)

    def _fill_top(self, nodes: list[K.Node]) -> None:
        self._drop("tree:")
        self.tree.clear()
        options = getattr(self.cat(), "options", None)  # rows to choose (the World Bank's countries), not series
        for node in nodes:
            if options is None or node.key != options[0]:
                self.tree.addTopLevelItem(self._item(node))

    def _item(self, node: K.Node) -> Any:
        from PySide6 import QtWidgets

        item = QtWidgets.QTreeWidgetItem([node.label or node.key])
        item.setData(0, KEY_ROLE, node.key)
        item.setData(0, KIND_ROLE, node.kind)
        item.setData(0, CODE_ROLE, node.code)
        item.setToolTip(0, "\n\n".join(p for p in (node.label, node.notes) if p))
        expandable = node.kind == "folder" or (node.kind == "table" and "key_address" not in self.offers())
        if expandable:
            item.setChildIndicatorPolicy(QtWidgets.QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)
        return item

    def tree_items(self) -> list[Any]:
        """Every item of the tree, at any depth, parents first."""
        out: list[Any] = []

        def walk(item: Any) -> None:
            out.append(item)
            for j in range(item.childCount()):
                walk(item.child(j))

        for i in range(self.tree.topLevelItemCount()):
            walk(self.tree.topLevelItem(i))
        return out

    def find_item(self, key: str) -> Any:
        return next((i for i in self.tree_items() if i.data(0, KEY_ROLE) == key), None)

    def open_node(self, key: str) -> None:
        """Open a node of the tree (as expanding it does) and wait for its children."""
        item = self.find_item(key)
        if item is None:
            raise SpecificationError(f"no node {key!r} in the tree")
        item.setExpanded(True)
        self._expand(item)

    def _expand(self, item: Any) -> None:
        if item.childCount() or item.data(0, DONE_ROLE) or not item.data(0, KEY_ROLE):
            return

        def fill(nodes: list[K.Node]) -> None:  # marked done only when answered: cancelled or failed, it is asked again
            if item.data(0, DONE_ROLE):
                return
            item.setData(0, DONE_ROLE, True)
            for node in nodes:
                item.addChild(self._item(node))
            series = [n for n in nodes if n.kind == "series"]
            if series:
                self._ok(f"{len(series)} series in {item.text(0)}")

        self._ask("children", item.data(0, KEY_ROLE), then=fill, channel=f"tree:{item.data(0, KEY_ROLE)}")

    def _tree_clicked(self, item: Any) -> None:
        kind, code = item.data(0, KIND_ROLE), item.data(0, CODE_ROLE)
        if item.data(0, KEY_ROLE):
            self.search_within(str(item.data(0, KEY_ROLE)), item.text(0) if kind == "table" else "")
        if kind == "series" and code:
            self.describe(code)
        elif kind == "table" and code:
            if "key_address" in self.offers():
                self.show_table(code)
            elif "describe" in self.offers():
                self.describe(code)

    def _tree_activated(self, item: Any) -> None:
        if item.data(0, KIND_ROLE) == "series" and item.data(0, CODE_ROLE):
            self.add_code(item.data(0, CODE_ROLE), item.text(0))

    # -- searching ---------------------------------------------------------------------------------------------------

    def search(self, text: str | None = None) -> None:
        """Search the source for ``text`` (else the search box's words), with the facets chosen; the first page."""
        if text is not None:
            self.query.setText(text)
        words = self.query.text().strip()
        if not words:
            self._error("type words to search for")
            return
        if "search" not in self.offers():
            self._error(f"{self.cat().label or self.scheme()} cannot be searched: browse it")
            return
        if self.cat().needs_key() if hasattr(self.cat(), "needs_key") else False:
            self._error(f"give a {self.cat().key_provider.upper()} API key above to search (reading FRED by code uses it too)")
            return
        facets = self.chosen_facets()
        self._ok("searching…")
        self.more_button.setEnabled(False)  # the page shown is not the search asked for

        def shown(p: K.Page) -> None:
            self._show(list(p.items), p)
            self.query_text, self.query_facets = words, facets

        self._ask("search", words, facets, 0, K.PAGE_SIZE, then=shown, channel="search")

    def more(self) -> None:
        """The next page of the search shown (its words and facets, whatever is chosen since)."""
        if self.page is None or not self.page.more or any(c == "search" for c, _ in self._pending.values()):
            return  # nothing more, or a search being asked: its first page comes next
        page = self.page.page + 1
        self._ask("search", self.query_text, self.query_facets, page, self.page.size,
                  then=lambda p: self._show(self.results + list(p.items), p), channel="search")

    def _show(self, found: list[K.Description], page: K.Page | None) -> None:
        from PySide6 import QtWidgets

        self.results, self.page = list(found), page
        self.table.clearContents()
        self.table.setRowCount(len(found))
        for row, d in enumerate(found):
            for col, value in enumerate((d.title, d.code, d.units, d.frequency, d.end, d.last_updated[:10])):
                cell = QtWidgets.QTableWidgetItem(value)
                cell.setToolTip(d.title or d.code)
                self.table.setItem(row, col, cell)
        self.table.resizeColumnsToContents()
        widest = max(int(self.table.viewport().width() * TITLE_SHARE), 160)
        if self.table.columnWidth(0) > widest:  # the full title is the cells' tooltip
            self.table.setColumnWidth(0, widest)
        self.more_button.setEnabled(bool(page is not None and page.more))
        if page is not None:
            total = f" of {page.total}" if page.total is not None else (" (more follow)" if page.more else "")
            self._ok(f"{len(found)}{total} found" + ("" if found else ": try other words or facets"))

    def select_rows(self, rows: list[int]) -> None:
        from PySide6.QtCore import QItemSelectionModel

        model = self.table.selectionModel()
        model.clearSelection()
        flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        for r in rows:
            model.select(self.table.model().index(r, 0), flags)

    def selected(self) -> list[K.Description]:
        rows = sorted({i.row() for i in self.table.selectionModel().selectedRows()})
        return [self.results[r] for r in rows if r < len(self.results)]

    def _result_selected(self) -> None:
        chosen = self.selected()
        if not chosen:
            return
        d = chosen[-1]
        self._show_description(d)  # at once, from the search; describe fills in the rest
        if d.kind == "table" and "key_address" in self.offers():
            self.show_table(d.code)
        elif "describe" in self.offers():
            self.describe(d.code)

    def _result_activated(self, row: int) -> None:
        if not 0 <= row < len(self.results):
            return
        d = self.results[row]
        if d.kind == "series":
            self.add([d])
        elif "key_address" not in self.offers() and "children" in self.offers():  # a dataset: list its series
            self.search_within(d.code, d.title)  # and search within it next
            self._ask("children", d.code, then=lambda nodes: self._list_children(d, nodes), channel="search")

    def _list_children(self, table: K.Description, nodes: list[K.Node]) -> None:
        series = [K.Description(self.scheme(), n.code, title=n.label, notes=n.notes) for n in nodes if n.kind == "series"]
        self._show(series, None)
        self._ok(f"{len(series)} series in {table.title or table.code}")

    # -- metadata ----------------------------------------------------------------------------------------------------

    def describe(self, code: str) -> None:
        self._ask("describe", code, then=self._show_description, channel="describe")

    def _show_description(self, d: K.Description) -> None:
        self.described = d
        rows = "".join(f"<tr><td><b>{html.escape(k)}</b></td><td>{html.escape(v)}</td></tr>" for k, v in d.facts())
        notes = "".join(f"<p>{html.escape(p)}</p>" for p in d.notes.split("\n") if p.strip())
        more = "<p>Double-click to add it to the basket.</p>" if d.kind == "series" else ""
        self.details.setHtml(f"<h3>{html.escape(d.title or d.code)}</h3><table>{rows}</table>{notes}{more}")

    # -- tables: the key builder -------------------------------------------------------------------------------------

    def _forget_table(self) -> None:
        self.table_code, self.dims = "", ()
        self.code_find.blockSignals(True)
        self.code_find.clear()
        self.code_find.blockSignals(False)
        while self.pick_layout.rowCount():
            self.pick_layout.removeRow(0)
        self.pickers = {}
        self.key_preview.clear()
        self.key_box.setVisible(False)

    def show_table(self, code: str) -> None:
        """Show a table's dimensions as pickers whose codes build a series key."""
        self.table_code = code
        self._ask("dimensions", code, then=lambda dims: self._show_dimensions(code, dims), channel="dimensions")

    def _show_dimensions(self, code: str, dims: tuple[Any, ...]) -> None:
        from PySide6 import QtWidgets

        from ..forms import access_keys

        self._forget_table()
        self.table_code, self.dims = code, tuple(dims)
        texts = access_keys([dim.id for dim in dims], taken=KEYS | self.facet_keys)
        for dim, text in zip(dims, texts):
            if dim.codes:
                picker = QtWidgets.QListWidget()
                picker.setSelectionMode(QtWidgets.QAbstractItemView.SelectionMode.MultiSelection)
                picker.setMaximumHeight(90)
                notes = dict(getattr(dim, "descriptions", ()) or ())
                for c, label in dim.codes:
                    item = QtWidgets.QListWidgetItem(f"{c}  {label}".rstrip())
                    item.setData(KEY_ROLE, c)
                    if notes.get(c):
                        item.setToolTip(f"{label}\n\n{notes[c]}" if label else notes[c])
                    picker.addItem(item)
                picker.itemSelectionChanged.connect(self._update_key)
            else:
                picker = QtWidgets.QLineEdit()
                picker.setPlaceholderText("codes, e.g. A+B (empty: any)")
                picker.textChanged.connect(self._update_key)
            picker.setToolTip((dim.name or dim.id) + (f"\n{dim.note}" if getattr(dim, "note", "") else ""))
            label = QtWidgets.QLabel(text)
            label.setBuddy(picker)
            self.pick_layout.addRow(label, picker)
            self.pickers[dim.id] = picker
        self.key_box.setTitle(f"Series key: {code}")
        self.key_box.setVisible(True)
        self._tab_order()
        self._update_key()
        self._ok(f"{code}: {len(dims)} dimensions; choose codes, then Add key to basket")

    def find_codes(self, text: str) -> list[tuple[str, str, str]]:
        """Show in each dimension only the codes whose code, name or description holds every word of ``text`` (all of
        them when it is empty); codes chosen stay chosen and in view. The codes found, as (dimension, code, name), an
        indicator dimension's first (as Browse series…, in File until 0.1.0a30, did)."""
        from PySide6 import QtWidgets

        if self.code_find.text() != text:
            self.code_find.blockSignals(True)
            self.code_find.setText(text)
            self.code_find.blockSignals(False)
        words = str(text).lower().split()
        found: list[tuple[str, str, str]] = []
        dims = sorted(self.dims, key=lambda d: "INDICATOR" not in d.id.upper())
        for dim in dims:
            picker = self.pickers.get(dim.id)
            if not isinstance(picker, QtWidgets.QListWidget):
                continue
            names = dict(dim.codes)
            for i in range(picker.count()):
                item = picker.item(i)
                code = item.data(KEY_ROLE)
                hit = all(w in f"{item.text()} {item.toolTip()}".lower() for w in words)
                item.setHidden(not hit and not item.isSelected())
                if hit and words:
                    found.append((dim.id, code, names.get(code, "")))
        if words and self.dims:
            self._ok(f"{len(found)} codes hold those words: choose them in their dimensions" if found
                     else "no code holds those words: try others")
        return found

    def choose(self, dimension: str, codes: list[str]) -> None:
        from PySide6 import QtWidgets

        picker = self.pickers.get(dimension)
        if picker is None:
            raise SpecificationError(f"no dimension {dimension!r}; dimensions: {', '.join(self.pickers)}")
        if isinstance(picker, QtWidgets.QLineEdit):
            picker.setText("+".join(codes))
            return
        for i in range(picker.count()):
            picker.item(i).setSelected(picker.item(i).data(KEY_ROLE) in codes)
        self._update_key()

    def choices(self) -> dict[str, list[str]]:
        from PySide6 import QtWidgets

        return {d: [c for c in p.text().replace(",", "+").split("+") if c.strip()] if isinstance(p, QtWidgets.QLineEdit)
                else [i.data(KEY_ROLE) for i in p.selectedItems()] for d, p in self.pickers.items()}

    def _update_key(self) -> None:
        """Show the code of the series the pickers choose: the key from the table's own structure, which the catalogue
        may have to ask for (with the cache off, every time), so off the interface thread like every catalogue call."""
        if not self.table_code:
            return
        scheme, table = self.scheme(), self.table_code

        def show(code: str) -> None:
            if self.table_code == table:
                self.key_preview.setText(f"{scheme}://{code}")

        self._ask("key_address", table, self.choices(), then=show, channel="key")

    def add_key(self) -> None:
        """Add the series the key builder chooses to the basket."""
        if not self.table_code:
            self._error("choose a table, then codes for its dimensions")
            return

        def describe(code: str) -> None:
            self._ask("describe", code, then=lambda d: self.add([d]), channel=f"add:{code}")

        self._ask("key_address", self.table_code, self.choices(), then=describe, channel="add-key")

    # -- rows chosen apart from the series: the World Bank's countries -------------------------------------------------

    def _show_rows(self) -> None:
        """The source's list of rows to choose (``options``: the node that lists them, the list's title and the
        address's option), asked for off the interface thread; hidden for a source without one."""
        from PySide6 import QtWidgets

        options = getattr(self.cat(), "options", None)
        self._drop("rows")
        self.rows.blockSignals(True)
        self.rows.clear()
        self.rows.blockSignals(False)
        self.rows_box.setVisible(options is not None)
        if options is None:
            return
        self.rows_box.setTitle(options[1])
        scheme = self.scheme()

        def fill(nodes: list[K.Node]) -> None:
            chosen = set(self.row_choices.get(scheme, []))
            self.rows.blockSignals(True)
            self.rows.clear()
            for node in nodes:
                code = node.key.partition("/")[2] or node.key
                item = QtWidgets.QListWidgetItem(f"{code}  {node.label}".rstrip())
                item.setData(KEY_ROLE, code)
                item.setToolTip(node.notes)
                self.rows.addItem(item)
                item.setSelected(code in chosen)
            self.rows.blockSignals(False)
            self._filter_rows(self.rows_find.text())

        self._ask("children", options[0], then=fill, channel="rows")

    def _filter_rows(self, text: str) -> None:
        words = str(text).lower().split()
        for i in range(self.rows.count()):
            item = self.rows.item(i)
            item.setHidden(not item.isSelected() and not all(w in item.text().lower() for w in words))

    def _rows_chosen(self) -> None:
        self.row_choices[self.scheme()] = [i.data(KEY_ROLE) for i in self.rows.selectedItems()]
        self._update_preview()

    def choose_rows(self, codes: list[str]) -> None:
        """Choose the rows read (the World Bank's countries, by code); none chosen reads every one."""
        if getattr(self.cat(), "options", None) is None:
            raise SpecificationError(f"{getattr(self.cat(), 'label', '') or self.scheme()} has no rows to choose")
        for i in range(self.rows.count()):
            self.rows.item(i).setSelected(self.rows.item(i).data(KEY_ROLE) in codes)
        self._rows_chosen()

    def _row_option(self, scheme: str) -> str:
        """The address's option for the rows chosen of ``scheme`` (``country=TON;WSM``), or ""."""
        options = getattr(self.catalogues.get(scheme), "options", None)
        chosen = self.row_choices.get(scheme) or []
        return f"{options[2]}={';'.join(sorted(chosen))}" if options is not None and chosen else ""

    # -- the basket --------------------------------------------------------------------------------------------------

    def add_selected(self) -> None:
        chosen = [d for d in self.selected() if d.kind == "series"]
        if not chosen:
            self._error("select one or more series in the list (a table: choose codes for its key)")
            return
        self.add(chosen)

    def add_code(self, code: str, title: str = "") -> None:
        """Add a series by its code (described first, where the catalogue can)."""
        if "describe" in self.offers():
            self._ask("describe", code, then=lambda d: self.add([d]), channel=f"add:{code}")
        else:
            self.add([K.Description(self.scheme(), code, title=title)])

    def add(self, items: list[K.Description], names: list[str] | None = None) -> None:
        """Put series in the basket, each with its short name (made from its code unless given)."""
        have = {d.address for d, _ in self.basket}
        added = 0
        for i, d in enumerate(items):
            if d.kind != "series" or d.address in have:
                continue
            self.basket.append((d, names[i] if names else d.short_name))
            have.add(d.address)
            added += 1
        self._fill_basket()
        if added:
            self._ok(f"{added} added to the basket ({len(self.basket)} in it)")

    def _fill_basket(self) -> None:
        from PySide6 import QtWidgets
        from PySide6.QtCore import Qt

        self.basket_table.blockSignals(True)
        try:
            self.basket_table.setRowCount(len(self.basket))
            for row, (d, short) in enumerate(self.basket):
                for col, value in enumerate((short, d.code, d.title, d.source)):
                    cell = QtWidgets.QTableWidgetItem(value)
                    if col:
                        cell.setFlags(cell.flags() & ~Qt.ItemFlag.ItemIsEditable)
                    self.basket_table.setItem(row, col, cell)
            self.basket_table.resizeColumnsToContents()
        finally:
            self.basket_table.blockSignals(False)
        self._update_preview()

    def set_short_name(self, row: int, name: str) -> None:
        """Change a basket series' short name (as editing its cell does)."""
        self.basket_table.item(row, 0).setText(name)

    def _short_name_edited(self, item: Any) -> None:
        if item.column() == 0 and 0 <= item.row() < len(self.basket):
            d, _ = self.basket[item.row()]
            self.basket[item.row()] = (d, item.text().strip())
            self._update_preview()

    def _remove_selected(self) -> None:
        rows = sorted({i.row() for i in self.basket_table.selectionModel().selectedRows()}, reverse=True)
        for r in rows:
            del self.basket[r]
        self._fill_basket()

    # -- reading -----------------------------------------------------------------------------------------------------

    def plans(self) -> list[K.ReadPlan]:
        """The reads the basket makes (a SpecificationError says what is missing)."""
        plans = K.read_calls(self.basket, self.name.text(), self.vintage.text().strip() or "latest",
                             catalogue_of=lambda s: self.catalogues[s])
        out = []
        for plan in plans:  # the rows chosen (countries) are an option of the address
            option = self._row_option(plan.address.partition("://")[0])
            out.append(dataclasses.replace(plan, address=f"{plan.address}{'&' if '?' in plan.address else '?'}{option}")
                       if option else plan)
        return out

    def _update_preview(self) -> None:
        if not self.basket:
            self.preview.setPlainText("")
            return
        try:
            self.preview.setPlainText("\n".join(p.code() for p in self.plans()))
        except PyMetrixError as exc:
            self.preview.setPlainText(f"# {_message(exc)}")

    def commands(self) -> list[Any]:
        """The Load from connector steps Read runs: each a ``Dataset.read`` call, as File → Load from connector… records."""
        from ..commands import LoadFromConnector

        out = []
        for plan in self.plans():
            scheme, _, rest = plan.address.partition("://")
            codes, _, options = rest.partition("?")
            out.append(LoadFromConnector(scheme, codes, name=plan.name, vintage="" if plan.vintage == "latest" else plan.vintage,
                                         options=options, names="; ".join(f"{k}={v}" for k, v in plan.names.items())))
        return out

    def read(self) -> list[str]:
        """Read the basket's series, each address a recorded ``Dataset.read`` step; the names of the datasets made."""
        made = []
        try:
            commands = self.commands()
            errors = [e for cmd in commands for e in cmd.validate(self.session)]  # every step checked before any is read
            if errors:
                raise SpecificationError("; ".join(dict.fromkeys(errors)))
            for cmd in commands:
                self.session.run(cmd)
                made.append(cmd.name)
        except (PyMetrixError, ConnectionError) as exc:
            self._error(exc)
            if made and self.on_read is not None:
                self.on_read(made)
            return made
        self._ok(f"read {', '.join(made)}")
        if self.on_read is not None:
            self.on_read(made)
        return made

    # -- keys and the cache ------------------------------------------------------------------------------------------

    def _key_given(self) -> None:
        from .. import connectors

        provider = getattr(self.cat(), "key_provider", "")
        text = self.key.text().strip()
        if not provider or not text:
            return
        try:
            if self.remember.isChecked():
                connectors.remember_api_key(provider, text)
                self._ok(f"the {provider.upper()} key is kept in the system keychain")
            else:
                connectors.set_api_key(provider, text)
                self._ok(f"the {provider.upper()} key is kept for this session")
        except PyMetrixError as exc:  # no keychain (keyring not installed): kept for the session, and the box says so
            connectors.set_api_key(provider, text)
            self.remember.blockSignals(True)
            self.remember.setChecked(False)
            self.remember.blockSignals(False)
            self._error(exc)
        self._fill_tree()

    def clear_cache(self) -> int:
        """Forget what the catalogues found (this session's answers and the cache on disk)."""
        gone = K.clear_cache()
        self._ok(f"cache cleared ({gone} kept answer{'s' if gone != 1 else ''} forgotten)")
        return gone


def get_data(session: Any, parent: Any = None, on_read: Callable[[list[str]], None] | None = None) -> GetData:
    """Data → Get data…: the dialog (``.dialog`` is the QDialog)."""
    _needs_qt()
    return GetData(session, parent, on_read=on_read)


def _needs_qt() -> None:
    """Say what to install when Qt is not there, as the desktop app does, rather than a bare ModuleNotFoundError."""
    try:
        import PySide6.QtWidgets  # noqa: F401
    except ImportError as exc:
        raise ImportError('the desktop UI needs PySide6: pip install "pymetrix[qt]"') from exc
