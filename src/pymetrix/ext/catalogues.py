"""The bundled connectors' catalogues (``pymetrix.catalogues``): SDMX, FRED and ALFRED, the World Bank, DBnomics and the
Philadelphia Fed's Real-Time Data Set.

Each is a thin layer over the searchers the Series browser has always used (``connector_search``, ``dbnomics``,
``browse_folders``, ``sdmx_structure``): the same requests, through the same cache (``pymetrix.connectors``), answered
as the catalogue hook's :class:`~pymetrix.catalogues.Node`, :class:`~pymetrix.catalogues.Description` and
:class:`~pymetrix.catalogues.Page`. philly:// needs no network to browse: its variables are listed in ``philly``.

Paging: FRED pages on its server (``offset``); the others are found whole (and kept in the cache) and cut into pages.
"""

from __future__ import annotations

import json
import urllib.parse
from collections.abc import Mapping, Sequence
from typing import Any

from .. import connectors as api
from ..catalogues import PAGE_SIZE, Catalogue, Description, Facet, Node, Page, page_of, refreshing, register_catalogue
from ..connectors import Category, SeriesInfo
from ..errors import NotFoundError, SpecificationError

__all__ = ["DBnomicsCatalogue", "FredCatalogue", "PhillyCatalogue", "SdmxCatalogue", "WorldBankCatalogue"]


def _fetch(scheme: str) -> tuple[Any, Any]:
    """(the scheme's searcher, a fetch through the cache)."""
    searcher = api._searcher(scheme)
    return searcher, api._fetcher(scheme, searcher, refreshing.get())


def _describe(s: SeriesInfo, licence: str = "", vintages: Sequence[str] = ()) -> Description:
    kind = "series" if s.kind == "series" else "table"
    return Description(s.provider, s.code, title=s.title, units=s.units, frequency=s.frequency, source=s.source, licence=licence,
                       last_updated=s.last_updated, start=s.start, end=s.end, seasonal_adjustment=s.seasonal_adjustment,
                       notes=s.notes, kind=kind, vintages=tuple(vintages))


def _node(c: Category) -> Node:
    return Node(c.path, c.title or c.path, "folder", "", c.notes)


def _series_node(s: SeriesInfo, licence: str = "") -> Node:
    return Node(s.code, s.title or s.code, "series" if s.kind == "series" else "table", s.code, s.notes, _describe(s, licence))


def _paged(find: Any, page: int, size: int, licence: str = "") -> Page:
    """A page of a list a searcher finds whole: asks for one more than the page's end, to know whether more follow."""
    page, size = max(0, int(page)), max(1, int(size))
    found = find((page + 1) * size + 1)
    items = tuple(_describe(s, licence) for s in found[page * size:(page + 1) * size])
    total = len(found) if len(found) <= (page + 1) * size else None
    return Page(items, page, size, total)


# -- SDMX ----------------------------------------------------------------------------------------------------------------


class SdmxCatalogue(Catalogue):
    """SDMX providers (ECB, Eurostat, the OECD, the IMF, the BIS, the Pacific Data Hub, the ABS, the Bundesbank, the ILO,
    the UN Statistics Division, and any registered with ``structure_url=``): providers → their dataflows in folders
    (their own categories, else by family or ID prefix) → a dataflow's dimensions, whose codes build a series key."""

    scheme = "sdmx"
    label = "SDMX: central banks and statistics offices"
    note = "choose a provider (Source), then a dataflow and codes for its dimensions"
    browse_by_source = True  # the tree is the chosen provider's
    names_from_codes = False  # the reader names series by the dimensions that vary (usd, gbp), not by the whole key

    def __init__(self) -> None:
        self._trees: dict[str, Any] = {}
        self._structures: dict[str, Any] = {}

    def forget(self) -> None:
        self._trees.clear()
        self._structures.clear()

    @staticmethod
    def providers() -> list[str]:
        from .connector_search import SDMX_STRUCTURES

        return list(SDMX_STRUCTURES)

    @staticmethod
    def terms(provider: str) -> str:
        from .connectors import SDMX_TERMS

        return SDMX_TERMS.get(provider.upper(), f"{provider.upper()}'s own terms of use (see its web site)")

    @staticmethod
    def _kept(key: str) -> tuple[str, str]:
        """What a tree or structure is kept under: the cache's folder too, so another cache (another PYMETRIX_HOME) is
        another set."""
        return str(api.cache_dir()), key

    def _tree(self, provider: str) -> Any:
        from .connector_search import dataflow_tree

        provider = self._kept(provider.upper())  # type: ignore[assignment]
        if refreshing.get() or not api.configure_cache()["enabled"] or provider not in self._trees:
            searcher, fetch = _fetch("sdmx")
            flows = {s.code: s for s in searcher.dataflows(provider[1], fetch)}
            tree = dataflow_tree(provider[1], [(c, s.title or c) for c, s in flows.items()], refresh=refreshing.get())
            self._trees[provider] = (tree, flows)
        return self._trees[provider]

    def grouping(self, provider: str) -> tuple[str, str, str]:
        """How a provider's dataflows are grouped (``browse_folders``): "categories", "names", "prefixes" or "flat", the
        note saying so, and why a better grouping was not used."""
        tree, _flows = self._tree(provider)
        return tree.grouping, tree.note, tree.why

    def children(self, node: str = "") -> list[Node]:
        from .browse_folders import Folder

        node = str(node).strip().strip("/")
        if not node:
            from .connector_search import SDMX_STRUCTURES

            return [Node(p, p, "folder", "", base) for p, (base, _a, _r) in SDMX_STRUCTURES.items()]
        provider, _, where = node.partition("/")
        if where and not where.startswith("@"):
            raise SpecificationError(f"{node} is a dataflow: its dimensions are in dimensions({node!r})")
        tree, flows = self._tree(provider)
        folder = tree.root
        try:
            for step in (int(s) for s in where[1:].split(".") if s):
                folder = folder.folders[step]
        except (ValueError, IndexError):
            raise NotFoundError(f"nothing at {node!r}") from None
        out, i = [], 0
        for child in folder.children:
            if isinstance(child, Folder):
                place = f"{where[1:]}.{i}" if where[1:] else str(i)
                count = len(child.codes())
                out.append(Node(f"{provider.upper()}/@{place}", child.title, "folder", "",
                                f"{count} dataflow{'s' if count != 1 else ''}" + (f". {child.notes}" if child.notes else "")))
                i += 1
            else:
                found = flows.get(child.code)
                out.append(Node(child.code, child.label or child.name, "table", child.code, (found.notes if found else "") or child.name,
                                _describe(found, self.terms(provider)) if found else None))
        return out

    def search(self, text: str, facets: Mapping[str, str] | None = None, page: int = 0, size: int = PAGE_SIZE) -> Page:
        source = str((facets or {}).get("source", "")).strip()
        if not source:
            raise SpecificationError(f"choose the SDMX provider to search (Source): {', '.join(self.providers())}")
        searcher, fetch = _fetch("sdmx")
        return _paged(lambda limit: searcher.search(text, fetch=fetch, limit=limit, source=source), page, size, self.terms(source))

    def facets(self, chosen: Mapping[str, str] | None = None) -> tuple[Facet, ...]:
        return (Facet("source", "Provider", tuple((p, p, None) for p in self.providers())),)

    def structure(self, code: str) -> Any:
        """A dataflow's data structure (``connectors.Structure``): its dimensions and codes, title and notes."""
        flow = "/".join(str(code).strip().strip("/").split("/")[:2])
        kept = self._kept(flow.upper())
        if refreshing.get() or not api.configure_cache()["enabled"] or kept not in self._structures:  # a key is built without asking again
            searcher, fetch = _fetch("sdmx")
            self._structures[kept] = searcher.structure(flow, fetch=fetch)
        return self._structures[kept]

    def dimensions(self, code: str) -> tuple[Any, ...]:
        return self.structure(code).dimensions

    def key_address(self, code: str, choices: Mapping[str, Sequence[str]]) -> str:
        s = self.structure(code)
        return f"{s.provider}/{s.flow}/{s.key({k: list(v) for k, v in choices.items()})}"

    def describe(self, code: str) -> Description:
        parts = str(code).strip().strip("/").split("/")
        if len(parts) < 2:
            raise SpecificationError(f"give PROVIDER/FLOW or PROVIDER/FLOW/KEY, not {code!r}")
        provider = parts[0].upper()
        if len(parts) == 2:
            searcher, fetch = _fetch("sdmx")
            flow = next((s for s in searcher.dataflows(provider, fetch) if s.code.upper() == f"{provider}/{parts[1]}".upper()), None)
            if flow is None:
                raise NotFoundError(f"{provider} has no dataflow {parts[1]!r}")
            return _describe(flow, self.terms(provider))
        s = self.structure(code)
        key = parts[2].split(".")
        named, freq = [], ""
        for dim, value in zip(s.dimensions, key, strict=False):
            labels = dict(dim.codes)
            chosen = [labels.get(v, v) for v in value.split("+") if v]
            if dim.id.upper() == "FREQ" and len(chosen) == 1:
                freq = chosen[0]
            named.append(f"{dim.name or dim.id}: {', '.join(chosen) if chosen else 'any'}")
        return Description("sdmx", f"{provider}/{s.flow}/{parts[2]}", title=f"{s.title or s.flow}: {parts[2]}", frequency=freq,
                           source=provider, licence=self.terms(provider), notes="\n".join([s.notes, *named]).strip())

    def addresses(self, items: Sequence[Description]) -> list[tuple[str, list[Description]]]:
        return [(item.address, [item]) for item in items]  # an address reads one dataflow

    def single(self, code: str) -> bool:
        parts = str(code).strip("/").split("/")
        return len(parts) == 3 and "+" not in parts[2] and all(parts[2].split("."))


# -- FRED and ALFRED -------------------------------------------------------------------------------------------------

FRED_TERMS = ("FRED terms of use (fred.stlouisfed.org/legal); some series are copyrighted by their sources, as the "
              "series' notes say. Cite: Federal Reserve Bank of St. Louis, FRED")
FRED_FREQUENCIES = ("Daily", "Weekly", "Monthly", "Quarterly", "Semiannual", "Annual")


class FredCatalogue(Catalogue):
    """FRED (and ALFRED's vintages): categories to browse, a search with a frequency facet, a series' metadata and the
    dates of its vintages. FRED's web service needs an API key; reading a series (``fred://GDPC1``) uses it too when there is one."""

    scheme = "fred"
    label = "FRED and ALFRED (Federal Reserve Bank of St. Louis)"
    note = ("browsing and searching need a FRED API key (free); reading by code uses it too (FRED refuses its public "
            "download to programs)")
    key_provider = "fred"

    def children(self, node: str = "") -> list[Node]:
        searcher, fetch = _fetch("fred")
        listing = searcher.browse(str(node).strip().strip("/"), fetch=fetch)
        return [_node(c) for c in listing.categories] + [_series_node(s, FRED_TERMS) for s in listing.series]

    def search(self, text: str, facets: Mapping[str, str] | None = None, page: int = 0, size: int = PAGE_SIZE) -> Page:
        from .connector_search import _fred_series

        searcher, fetch = _fetch("fred")
        page, size = max(0, int(page)), min(max(1, int(size)), 1000)
        params: dict[str, Any] = {"search_text": text, "limit": size, "offset": page * size, "order_by": "search_rank",
                                  "sort_order": "desc"}
        freq = str((facets or {}).get("frequency", "")).strip()
        if freq:
            params.update(filter_variable="frequency", filter_value=freq)
        payload = searcher._get(fetch, "series/search", "search", **params)
        items = tuple(_describe(_fred_series(s), FRED_TERMS) for s in payload.get("seriess", []))
        total = payload.get("count")
        return Page(items, page, size, int(total) if isinstance(total, int) else None)

    def facets(self, chosen: Mapping[str, str] | None = None) -> tuple[Facet, ...]:
        return (Facet("frequency", "Frequency", tuple((f, f, None) for f in FRED_FREQUENCIES)),)

    def describe(self, code: str) -> Description:
        from .connector_search import _fred_series

        searcher, fetch = _fetch("fred")
        sid = str(code).strip().upper()
        found = searcher._get(fetch, "series", "metadata", series_id=sid).get("seriess", [])
        if not found:
            raise NotFoundError(f"FRED has no series {sid}")
        try:
            dates = searcher._get(fetch, "series/vintagedates", "metadata", series_id=sid, limit=10000).get("vintage_dates", [])
        except (SpecificationError, NotFoundError, ConnectionError, ValueError):
            dates = []  # ALFRED keeps no vintages of it: described all the same
        return _describe(_fred_series(found[0]), FRED_TERMS, [str(d) for d in dates])


# -- the World Bank --------------------------------------------------------------------------------------------------

WB_TERMS = "Creative Commons Attribution 4.0 International (CC BY 4.0), unless the indicator's source says otherwise; cite The World Bank"


class WorldBankCatalogue(Catalogue):
    """The World Bank's indicators: sources and topics to browse (a long list in folders by code prefix), a search of a
    source's indicators (the World Development Indicators by default), and an indicator's metadata. Its countries
    (``children("countries")``) choose the panel's rows rather than series: ``options`` says so."""

    scheme = "worldbank"
    label = "World Bank indicators"
    note = "the World Development Indicators by default (Source: all for every indicator); read for every country unless chosen"
    options = ("countries", "Countries (none: all)", "country")  # a list to choose rows from: children(node), the address's option

    def children(self, node: str = "") -> list[Node]:
        searcher, fetch = _fetch("worldbank")
        node = str(node).strip().strip("/")
        listing = searcher.browse(node, fetch=fetch)
        return [_node(c) for c in listing.categories] + [_series_node(s, WB_TERMS) for s in listing.series]

    def search(self, text: str, facets: Mapping[str, str] | None = None, page: int = 0, size: int = PAGE_SIZE) -> Page:
        searcher, fetch = _fetch("worldbank")
        source = str((facets or {}).get("source", "")).strip()
        return _paged(lambda limit: searcher.search(text, fetch=fetch, limit=limit, source=source), page, size, WB_TERMS)

    def facets(self, chosen: Mapping[str, str] | None = None) -> tuple[Facet, ...]:
        return (Facet("source", "Source", (("2", "World Development Indicators", None), ("all", "All indicators (large)", None))),)

    def describe(self, code: str) -> Description:
        from .connector_search import WB_API

        searcher, fetch = _fetch("worldbank")
        found = searcher._indicators(fetch, f"{WB_API}/indicator/{urllib.parse.quote(str(code).strip())}?format=json")
        if not found:
            raise NotFoundError(f"the World Bank has no indicator {code!r}")
        return _describe(found[0], WB_TERMS)


# -- DBnomics --------------------------------------------------------------------------------------------------------


class DBnomicsCatalogue(Catalogue):
    """DBnomics: providers → their folders and datasets → a dataset's dimensions and series. A search with no Source
    finds datasets (tables: open one to list its series); with Source ``IMF/CPI``, that dataset's series."""

    scheme = "dbnomics"
    label = "DBnomics (the IMF, ECB, Eurostat, OECD and many more)"
    note = "datasets of every provider, or the series of one dataset (Source: IMF/CPI)"

    def children(self, node: str = "") -> list[Node]:
        searcher, fetch = _fetch("dbnomics")
        listing = searcher.browse(str(node).strip().strip("/"), fetch=fetch)
        out = []
        for c in listing.categories:
            parts = c.path.split("/")
            dataset = len(parts) == 2 and not parts[1].startswith("@")
            out.append(Node(c.path, c.title or c.path, "table" if dataset else "folder", c.path if dataset else "", c.notes))
        return out + [_series_node(s) for s in listing.series]

    def search(self, text: str, facets: Mapping[str, str] | None = None, page: int = 0, size: int = PAGE_SIZE) -> Page:
        searcher, fetch = _fetch("dbnomics")
        source = str((facets or {}).get("source", "")).strip()
        return _paged(lambda limit: searcher.search(text, fetch=fetch, limit=min(limit, 1000), source=source), page, size)

    def facets(self, chosen: Mapping[str, str] | None = None) -> tuple[Facet, ...]:
        # every provider's datasets; search(text, {"source": "IMF/CPI"}) searches one dataset's series. Get data adds a
        # dataset to this facet when one of its nodes is chosen, or a dataset found is opened (source_of)
        return (Facet("source", "Source", (("", "All datasets", None),)),)

    @staticmethod
    def source_of(key: str) -> str:
        """The dataset a node is in (``IMF/CPI`` for ``IMF/CPI/REF_AREA=FJ``), where searching then looks; "" for a
        provider or one of its folders."""
        parts = str(key).strip("/").split("/")
        return "/".join(parts[:2]) if len(parts) >= 2 and not parts[1].startswith("@") else ""

    def dimensions(self, code: str) -> tuple[Any, ...]:
        searcher, fetch = _fetch("dbnomics")
        pid, _, did = str(code).strip().strip("/").partition("/")
        did = did.split("/")[0]
        dataset = searcher._dataset(fetch, pid, did)
        labels = dataset.get("dimensions_labels") or {}
        values = dataset.get("dimensions_values_labels") or {}
        order = list(dataset.get("dimensions_codes_order") or values)
        return tuple(api.Dimension(d, str(labels.get(d, d)), tuple((str(c), str(n)) for c, n in (values.get(d) or {}).items()))
                     for d in order)

    def describe(self, code: str) -> Description:
        from .dbnomics import API, _dataset_info, _series_info, _terms

        searcher, fetch = _fetch("dbnomics")
        parts = str(code).strip().strip("/").split("/", 2)
        if len(parts) == 2:
            return _describe(_dataset_info(searcher._dataset(fetch, *parts)))
        if len(parts) != 3:
            raise SpecificationError(f"give PROVIDER/DATASET/SERIES, e.g. IMF/CPI/M.FJ.PCPI_IX, not {code!r}")
        url = f"{API}/series?" + urllib.parse.urlencode({"series_ids": "/".join(parts), "observations": "0", "metadata": "true"},
                                                        safe="/,")
        payload = json.loads(fetch(url, "metadata"))
        docs = payload.get("series", {}).get("docs", [])
        if not docs:
            raise NotFoundError(f"DBnomics has no series {'/'.join(parts)}")
        dataset = (payload.get("datasets") or {}).get(f"{parts[0]}/{parts[1]}") or {}
        provider = (payload.get("providers") or {}).get(parts[0]) or {}
        found = _series_info(docs[0], dataset, str(provider.get("name") or ""))
        return _describe(found, _terms(provider, parts[0]) + " (through DBnomics, db.nomics.world)")

    def addresses(self, items: Sequence[Description]) -> list[tuple[str, list[Description]]]:
        return [(a, g) for a, g in Catalogue.addresses(self, [i for i in items if i.kind == "series"])]


# -- the Philadelphia Fed's Real-Time Data Set ------------------------------------------------------------------------


class PhillyCatalogue(Catalogue):
    """The RTDSM's variables (``philly.VARIABLES``), listed without asking the network: by the data's frequency, searched
    by words, described with their units and the Bank's terms. Each is read on its own, a vintage at a time."""

    scheme = "philly"
    label = "Philadelphia Fed Real-Time Data Set for Macroeconomists"
    note = "every vintage of each variable; Vintage reads the data as published then"
    _FREQUENCIES = {"Q": "Quarterly", "M": "Monthly"}

    def _all(self) -> list[Description]:
        from .philly import SOURCE, TERMS, VARIABLES

        return [Description("philly", code, title=label, units=units, frequency=self._FREQUENCIES.get(freq, freq),
                            seasonal_adjustment="Seasonally adjusted" if adj.name == "SA" else "", source=SOURCE, licence=TERMS,
                            notes="Every vintage since 1965 (quarterly vintages; monthly ones for monthly variables).")
                for code, (label, units, adj, freq) in VARIABLES.items()]

    def children(self, node: str = "") -> list[Node]:
        node = str(node).strip().strip("/")
        if not node:
            return [Node(f, f"{label} variables", "folder") for f, label in self._FREQUENCIES.items()]
        if node not in self._FREQUENCIES:
            raise NotFoundError(f"nothing at {node!r}: browse Q or M")
        return [Node(d.code, d.title, "series", d.code, d.units) for d in self._all() if d.frequency == self._FREQUENCIES[node]]

    def search(self, text: str, facets: Mapping[str, str] | None = None, page: int = 0, size: int = PAGE_SIZE) -> Page:
        freq = str((facets or {}).get("frequency", "")).strip()
        found = [d for d in self._all() if not freq or d.frequency == freq]
        return page_of(api.rank(found, text, lambda d: (f"{d.title} {d.code}", d.units), len(found)), page, size)

    def facets(self, chosen: Mapping[str, str] | None = None) -> tuple[Facet, ...]:
        found = self._all()
        return (Facet("frequency", "Frequency", tuple((f, f, sum(d.frequency == f for d in found)) for f in self._FREQUENCIES.values())),)

    def describe(self, code: str) -> Description:
        found = {d.code: d for d in self._all()}
        key = str(code).strip().upper().split("?")[0]
        if key not in found:
            raise NotFoundError(f"the RTDSM has no variable {code!r}; e.g. {', '.join(list(found)[:6])}")
        return found[key]

    def addresses(self, items: Sequence[Description]) -> list[tuple[str, list[Description]]]:
        return [(item.address, [item]) for item in items]  # a workbook per variable


register_catalogue("sdmx", SdmxCatalogue())
register_catalogue("fred", FredCatalogue())
register_catalogue("worldbank", WorldBankCatalogue())
register_catalogue("dbnomics", DBnomicsCatalogue())
register_catalogue("philly", PhillyCatalogue())
