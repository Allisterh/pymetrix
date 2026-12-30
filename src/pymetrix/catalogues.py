"""Catalogues: finding a data store's series before reading them (Data → Get data…).

A reader reads an address (``Dataset.read("fred://GDPC1")``). A catalogue, registered beside it for the same scheme,
answers questions about what there is to read, so the *Get data* dialog can list it:

    from pymetrix import catalogues
    fred = catalogues.catalogue("fred")
    fred.search("unemployment rate").items        # a Page of Descriptions: code, title, units, frequency...
    fred.describe("UNRATE")                         # one series' metadata, before any data are read
    catalogues.catalogue("sdmx").children("ECB")    # a tree: folders, tables (SDMX dataflows) and series
    catalogues.catalogue("sdmx").dimensions("ECB/EXR")   # a table's dimensions and their codes, to build a key

A plugin registers one for its scheme beside its reader, through the same ``pymetrix.io`` entry point (so the same
trust rules apply: a plugin that is not enabled registers nothing):

    def register() -> None:
        register_reader("tsdesk", read_tsdesk)
        register_catalogue("tsdesk", TimeSeriesDeskCatalogue())

A catalogue answers up to five questions and offers only those its store supports (:func:`offers` says which). It
may subclass :class:`Catalogue`, whose methods it does not override say "not offered"; or it may be any object with
some of the methods.

==================  =====================================================================================
``children(node)``  what is under a node ("" is the top): folders, tables and series (:class:`Node`)
``search(text, facets=None, page=0, size=50)``  which series match, a page at a time (:class:`Page`)
``facets(chosen=None)``  what could narrow a search next (:class:`Facet`, values with counts where known)
``describe(code)``  one series' metadata (:class:`Description`): title, units, frequency, source line, licence or
                    terms, last updated, first and last period, vintages
``dimensions(code)``  a table's dimensions with their codes (``connectors.Dimension``), where the store has them
==================  =====================================================================================

What it finds is read as any address is (``Description.address``); the read is recorded as ``Dataset.read``, which
replays without the catalogue. Browsing itself is not a step.

**Caching.** :func:`call` remembers answers for the session (at most ``MEMORY_ENTRIES``), and catalogues of web
services keep their providers' answers in ``pymetrix.connectors``' cache on disk (size-limited; see
``connectors.configure_cache``). :func:`clear_cache` forgets both. Neither holds a credential: requests are kept
with keys taken out.

**Credentials.** A catalogue that needs a key (FRED's search) reads it with ``connectors.api_key``: given for the
session, in the environment, or remembered in the operating system's keychain (``connectors.remember_api_key``). A
key is never written to a project, a script, a log or the cache.

Saved requests (``DataRequest``) and data snapshots are the proposal's second phase (docs/design/plugins.md): not
here yet. The seam is :func:`read_calls`, which turns chosen series into the ``Dataset.read`` calls to record; a
saved request would keep the same codes and short names.
"""

from __future__ import annotations

import contextvars
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from .errors import NotFoundError, SpecificationError

__all__ = ["METHODS", "PAGE_SIZE", "Catalogue", "Description", "Facet", "Node", "Page", "ReadPlan", "call", "catalogue",
           "catalogue_plugin", "catalogues", "clear_cache", "offers", "page_of", "read_calls", "refreshing", "register_catalogue",
           "short_name"]

METHODS = ("children", "search", "facets", "describe", "dimensions")
PAGE_SIZE = 50
MEMORY_ENTRIES = 256  # answers remembered for the session, across catalogues; the oldest go first
# set while call(..., refresh=True) runs: a catalogue of a web service asks again rather than read the disk cache
refreshing: contextvars.ContextVar[bool] = contextvars.ContextVar("pymetrix_catalogue_refresh", default=False)


# -- what a catalogue answers with -------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Description:
    """A series (or a table) as its store describes it, before any data are read: what ``Dataset.read`` would bring.
    ``code`` is what goes after ``scheme://`` in the address. Fields the store does not give are empty."""

    scheme: str
    code: str
    title: str = ""
    units: str = ""
    frequency: str = ""
    source: str = ""
    licence: str = ""
    last_updated: str = ""
    start: str = ""
    end: str = ""
    seasonal_adjustment: str = ""
    notes: str = ""
    kind: str = "series"
    vintages: tuple[str, ...] = ()

    @property
    def address(self) -> str:
        return f"{self.scheme}://{self.code}"

    @property
    def short_name(self) -> str:
        """The series name made from the code (``PCPI_LOC.M`` → ``pcpi_loc_m``); it can be changed before reading."""
        return short_name(self.code)

    def facts(self) -> list[tuple[str, str]]:
        """(label, value) pairs for a metadata pane, the empty ones left out."""
        span = f"{self.start} to {self.end}" if self.start or self.end else ""
        rows = [("Code", self.code), ("Units", self.units), ("Frequency", self.frequency),
                ("Seasonal adjustment", self.seasonal_adjustment), ("Observations", span), ("Last updated", self.last_updated),
                ("Source", self.source), ("Licence or terms", self.licence),
                ("Vintages", f"{len(self.vintages)}, {self.vintages[0]} to {self.vintages[-1]}" if self.vintages else ""),
                ("Address", self.address if self.kind == "series" else "")]
        return [(k, v) for k, v in rows if v]


@dataclass(frozen=True)
class Node:
    """A place in a catalogue's tree. ``kind`` is "folder" (open it: ``children(key)``), "table" (a set of series with
    dimensions, such as an SDMX dataflow: ``dimensions(code)`` builds a key) or "series" (read it: ``code``). ``info``
    is the series' (or table's) description where the store gives it with the listing."""

    key: str
    label: str
    kind: str = "folder"
    code: str = ""
    notes: str = ""
    info: Description | None = None


@dataclass(frozen=True)
class Page:
    """One page of a search: ``items``, the page's number (from 0) and size, and the number found in all when the store
    says (``total``); ``more`` says whether another page may follow."""

    items: tuple[Description, ...] = ()
    page: int = 0
    size: int = PAGE_SIZE
    total: int | None = None

    @property
    def more(self) -> bool:
        if self.total is not None:
            return (self.page + 1) * self.size < self.total
        return len(self.items) >= self.size


@dataclass(frozen=True)
class Facet:
    """A way to narrow a search: its ``name`` (what ``search(facets={name: value})`` takes), a label, and its values as
    (value, label, count) triples, the count None where the store does not say."""

    name: str
    label: str
    values: tuple[tuple[str, str, int | None], ...] = ()


def page_of(items: Sequence[Description], page: int = 0, size: int = PAGE_SIZE, total: int | None = None) -> Page:
    """A page of a list found whole (``total``: the list's length unless given)."""
    page, size = max(0, int(page)), max(1, int(size))
    return Page(tuple(items[page * size:(page + 1) * size]), page, size, len(items) if total is None else total)


_IDENT = re.compile(r"\W+")


def short_name(code: str) -> str:
    """A series name made from a store's code: lower case, other characters as ``_``, never starting with a digit
    (``PCPI_LOC.M`` → ``pcpi_loc_m``, ``fred`` ``GDPC1`` → ``gdpc1``). For an address of several parts (an SDMX key
    ``ECB/EXR/M.USD.EUR.SP00.A``, a DBnomics ``IMF/CPI/M.FJ.PCPI_IX``) the last part. This is the name the bundled readers
    give a series read by its code."""
    last = str(code).rstrip("/").rsplit("/", 1)[-1]
    name = _IDENT.sub("_", last).strip("_").lower()
    return name if name and not name[0].isdigit() else f"s_{name}"


# -- the base class ----------------------------------------------------------------------------------------------------


class Catalogue:
    """A catalogue to subclass: override the methods the store supports. ``label`` names the store in the dialog's
    source picker; ``note`` says what it needs (an API key, say); ``key_provider`` names the provider whose API key it
    uses (``connectors.api_key``), if any."""

    scheme = ""
    label = ""
    note = ""
    key_provider = ""
    names_from_codes = True  # the reader names a series read by its code as short_name(code) does

    def single(self, code: str) -> bool:
        """Whether ``code`` is one series (rather than several, as an SDMX key with a wildcard is)."""
        return True

    def children(self, node: str = "") -> list[Node]:
        raise NotFoundError(f"{self.label or self.scheme} has no tree to browse: search it")

    def search(self, text: str, facets: Mapping[str, str] | None = None, page: int = 0, size: int = PAGE_SIZE) -> Page:
        raise NotFoundError(f"{self.label or self.scheme} cannot be searched: browse it")

    def facets(self, chosen: Mapping[str, str] | None = None) -> tuple[Facet, ...]:
        return ()

    def describe(self, code: str) -> Description:
        raise NotFoundError(f"{self.label or self.scheme} does not describe its series")

    def dimensions(self, code: str) -> tuple[Any, ...]:
        raise NotFoundError(f"{self.label or self.scheme} has no dimensions")

    def key_address(self, code: str, choices: Mapping[str, Sequence[str]]) -> str:
        """The code of the series a table's dimensions choose (``ECB/EXR`` and ``{"FREQ": ["M"]}`` →
        ``ECB/EXR/M....``); offered by catalogues whose tables have keys."""
        raise NotFoundError(f"{self.label or self.scheme} builds no keys")

    def addresses(self, items: Sequence[Description]) -> list[tuple[str, list[Description]]]:
        """How to read the series chosen: ``[(address, items read by it)]``. By default the codes of one frequency
        together (``fred://GDPC1,UNRATE``), one address for each frequency."""
        groups: dict[str, list[Description]] = {}
        for item in items:
            groups.setdefault(item.frequency, []).append(item)
        return [(f"{self.scheme}://{','.join(i.code for i in group)}", group) for group in groups.values()]

    def needs_key(self) -> bool:
        """Whether browsing needs an API key that is not given (``key_provider``'s)."""
        if not self.key_provider:
            return False
        from .connectors import api_key

        return not api_key(self.key_provider)


def offers(cat: Any) -> frozenset[str]:
    """The questions a catalogue answers (of ``METHODS``, plus ``key_address`` where it builds keys): those it defines
    itself rather than leaving to :class:`Catalogue`."""
    out = set()
    for name in (*METHODS, "key_address"):
        own = getattr(type(cat), name, None)
        if own is None or not callable(getattr(cat, name, None)):
            continue
        if isinstance(cat, Catalogue) and own is getattr(Catalogue, name):
            continue
        out.add(name)
    return frozenset(out)


# -- the registry ------------------------------------------------------------------------------------------------------

_CATALOGUES: dict[str, tuple[Any, Any]] = {}  # scheme -> (catalogue, the plugin that registered it)
_FORMER_SCHEMES = {"psets": "tsdesk"}  # a scheme's name before a rename: found by it, listed once


def register_catalogue(scheme: str, cat: Any) -> None:
    """Register ``cat`` as the catalogue of ``scheme`` (a reader's URI scheme), replacing any before it. Call it from
    the function a ``pymetrix.io`` entry point names, beside ``register_reader``."""
    from .plugins import current_plugin

    key = str(scheme).strip().lower()
    if not re.fullmatch(r"[a-z][a-z0-9+.-]*", key):
        raise SpecificationError(f"a catalogue's scheme is a URI scheme such as fred or tsdesk, not {scheme!r}")
    if not offers(cat):
        raise SpecificationError(f"the {key} catalogue answers none of {', '.join(METHODS)}")
    if not getattr(cat, "scheme", ""):
        try:
            cat.scheme = key
        except AttributeError:
            pass
    _CATALOGUES[key] = (cat, current_plugin())
    with _LOCK:
        for k in [k for k in _MEMO if k[0] == key]:
            del _MEMO[k]


def catalogues() -> dict[str, Any]:
    """Every registered catalogue by scheme (plugins' included), loading the ``pymetrix.io`` plugins first."""
    from . import plugins

    plugins.load("pymetrix.io")
    from .ext import connectors as _bundled  # noqa: F401  (the bundled readers and their catalogues)

    return {k: c for k, (c, _p) in sorted(_CATALOGUES.items())}


def catalogue(scheme: str) -> Any:
    """The catalogue of ``scheme``; NotFoundError names those there are."""
    found = catalogues()
    key = str(scheme).strip().lower().removesuffix("://")
    if key not in found:
        key = _FORMER_SCHEMES.get(key, key)
    if key not in found:
        raise NotFoundError(f"no catalogue for {key}://; catalogues: {', '.join(found) or 'none'}")
    return found[key]


def catalogue_plugin(scheme: str) -> Any:
    """The plugin (``PluginInfo``) that registered a scheme's catalogue."""
    catalogues()
    key = str(scheme).strip().lower()
    return _CATALOGUES[key if key in _CATALOGUES else _FORMER_SCHEMES.get(key, key)][1]


# -- answers remembered for the session ----------------------------------------------------------------------------

_MEMO: OrderedDict[tuple[Any, ...], tuple[float, Any]] = OrderedDict()  # key -> (when it was stored, the answer)
_LOCK = threading.Lock()


def _frozen(value: Any) -> Any:
    if isinstance(value, Mapping):
        return tuple(sorted((str(k), _frozen(v)) for k, v in value.items()))
    if isinstance(value, (list, tuple, set, frozenset)):
        return tuple(_frozen(v) for v in value)
    return value


def call(scheme: str, method: str, *args: Any, refresh: bool = False, **kwargs: Any) -> Any:
    """``catalogue(scheme).method(*args, **kwargs)``, its answer remembered for the session (the oldest forgotten
    beyond ``MEMORY_ENTRIES``) for as long as the disk cache keeps a search (``configure_cache``'s ``search_ttl``, 24
    hours at first; the shorter of its two lifetimes), so it never outlives what it was read from. ``refresh`` asks
    again. Safe to call from a worker thread."""
    if method not in (*METHODS, "key_address"):
        raise SpecificationError(f"a catalogue answers {', '.join(METHODS)}, not {method!r}")
    cat = catalogue(scheme)
    if method not in offers(cat):
        raise NotFoundError(f"the {scheme} catalogue does not offer {method}")
    from . import connectors

    settings = connectors.configure_cache()  # the memory mirrors the disk cache: off with it, and per cache folder
    key = (scheme.lower(), method, _frozen(args), _frozen(kwargs), settings["folder"])
    lifetime = min(settings["search_ttl"], settings["metadata_ttl"])
    with _LOCK:
        if not refresh and settings["enabled"] and key in _MEMO:
            stored, remembered = _MEMO[key]
            if time.time() - stored < lifetime:
                _MEMO.move_to_end(key)
                return remembered
            del _MEMO[key]  # as old as the disk cache's entries get: asked again
    token = refreshing.set(bool(refresh))
    try:
        answer = getattr(cat, method)(*args, **kwargs)
    finally:
        refreshing.reset(token)
    if not settings["enabled"]:
        return answer
    with _LOCK:
        _MEMO[key] = (time.time(), answer)
        while len(_MEMO) > MEMORY_ENTRIES:
            _MEMO.popitem(last=False)
    return answer


def clear_cache(scheme: str | None = None) -> int:
    """Forget what catalogues found: the answers remembered this session and those kept on disk (one scheme's, or
    all). Returns how many were forgotten."""
    from . import connectors

    return connectors.clear_cache(scheme)  # which forgets this session's answers too (_forget)


def _forget(scheme: str | None = None) -> int:
    """Forget the answers remembered this session, and what catalogues keep themselves (an SDMX provider's folders);
    ``connectors.clear_cache`` calls it, so clearing either cache clears both."""
    with _LOCK:
        gone = [k for k in _MEMO if scheme is None or k[0] == scheme.lower()]
        for k in gone:
            del _MEMO[k]
    for key, (cat, _plugin) in list(_CATALOGUES.items()):
        if (scheme is None or key == scheme.lower()) and callable(getattr(cat, "forget", None)):
            cat.forget()
    return len(gone)


# -- from chosen series to recorded reads ------------------------------------------------------------------------------


@dataclass(frozen=True)
class ReadPlan:
    """One ``Dataset.read`` to record: the dataset's ``name``, the ``address``, the ``vintage`` and the short names
    (``names``: a series' code → the name chosen, where the reader would name it otherwise)."""

    name: str
    address: str
    vintage: str = "latest"
    names: Mapping[str, str] = field(default_factory=dict)

    def code(self) -> str:
        """The line a script would have: ``data = Dataset.read("fred://GDPC1", vintage="latest")``."""
        names = f", names={dict(self.names)!r}" if self.names else ""
        return f"{self.name} = Dataset.read({self.address!r}, vintage={self.vintage!r}{names})"


def read_calls(chosen: Iterable[tuple[Description, str]], name: str = "data", vintage: str = "latest",
               catalogue_of: Callable[[str], Any] | None = None) -> list[ReadPlan]:
    """The reads that bring in the series chosen, as ``(description, short name)`` pairs: grouped as each scheme's
    catalogue says (``Catalogue.addresses``: one frequency at a time, say), the first dataset named ``name`` and the
    others ``name_2``, ``name_3``... A short name is written out (``names={code: name}``) where the reader would give
    another: changed from the one made from the code, or always for a store whose reader names series otherwise
    (``names_from_codes = False``: SDMX names them by the dimensions that vary). A code of several series (an SDMX key
    with ``+`` or an empty dimension: ``Catalogue.single``) keeps the reader's names.

    This is the seam for saved requests (phase 2): a ``DataRequest`` would keep the same pairs."""
    get = catalogue_of or catalogue
    pairs = list(chosen)
    if not pairs:
        raise SpecificationError("choose one or more series first")
    base = str(name).strip() or "data"
    if not base.isidentifier():
        raise SpecificationError(f"{base!r} is not a valid name for a dataset")
    seen: dict[str, str] = {}
    for d, short in pairs:
        short = str(short).strip()
        if not short.isidentifier():
            raise SpecificationError(f"{short!r} is not a valid series name (for {d.code})")
        if short in seen and seen[short] != d.address:
            raise SpecificationError(f"two series are both named {short}: change one of the names")
        seen[short] = d.address
    by_scheme: dict[str, list[tuple[Description, str]]] = {}
    for d, short in pairs:
        by_scheme.setdefault(d.scheme, []).append((d, short.strip()))
    plans = []
    for scheme, items in by_scheme.items():
        try:
            cat = get(scheme)
        except (NotFoundError, KeyError):  # a scheme with no catalogue of its own (boc://, listed by the rates group)
            cat = _Plain(scheme, by_code=scheme in _BY_CODE)  # unless its reader names series by short_name, written out
        names = {id(d): s for d, s in items}
        if hasattr(cat, "addresses"):
            groups = cat.addresses([d for d, _ in items])
        else:
            groups = Catalogue.addresses(_Plain(scheme), [d for d, _ in items])
        for address, group in groups:
            by_code = getattr(cat, "names_from_codes", True)
            single = getattr(cat, "single", lambda code: True)
            renamed = {d.code: names[id(d)] for d in group if single(d.code) and (names[id(d)] != d.short_name or not by_code)}
            n = len(plans)
            plans.append(ReadPlan(base if n == 0 else f"{base}_{n + 1}", address, vintage or "latest", renamed))
    return plans


# schemes with no catalogue of their own whose readers name a series as short_name(code) does (the rates group's)
_BY_CODE: set[str] = set()


class _Plain(Catalogue):
    def __init__(self, scheme: str, by_code: bool = True) -> None:
        self.scheme = scheme
        self.names_from_codes = by_code
