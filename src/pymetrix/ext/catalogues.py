"""The bundled connectors' catalogues (``pymetrix.catalogues``): SDMX, FRED and ALFRED, the World Bank, DBnomics and the
Philadelphia Fed's Real-Time Data Set, and the "Rates and markets" group (``rates``: the U.S. Treasury, the New York
Fed, the Federal Reserve Board's GSW curves, the OFR, Japan's Ministry of Finance and the Bank of Japan, with ready-made
ECB and Bank of Canada series), and the "Emerging markets" group (``emerging``: the Banco Central do Brasil, the Banco
Central de Reserva del Perú and the Hong Kong Monetary Authority).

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

__all__ = ["DBnomicsCatalogue", "EmergingCatalogue", "FredCatalogue", "PhillyCatalogue", "RatesCatalogue", "SdmxCatalogue",
           "WorldBankCatalogue"]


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


# -- Rates and markets: a group of sources, each read by its own scheme ---------------------------------------------------


class RatesCatalogue(Catalogue):
    """Rates and markets: official, free sources of interest rates, yield curves and money-market data, in one tree.
    Each series keeps its own scheme (``treasury://``, ``nyfed://``, ``gsw://``, ``ofr://``, ``mof://``, ``boj://``, and
    ``sdmx://ECB/...`` and ``boc://`` for the ready-made ECB and Bank of Canada entries): a node's ``code`` is the whole
    address, and ``describe`` takes one. Most of the tree is pymetrix's own list (no request); the OFR's Short-term
    Funding Monitor and the Bank of Japan's databases are listed by their APIs, and searched with Source set to them."""

    scheme = "rates"
    label = "Rates and markets (U.S. Treasury, New York Fed, Federal Reserve, OFR, Japan, ECB, Bank of Canada)"
    note = "official rates, curves and money-market data; no key. Source: all searches pymetrix's list; OFR or Bank of Japan searches their APIs"
    SOURCES = {"treasury": "U.S. Treasury (yield curves, bills, debt, auctions)", "nyfed": "Federal Reserve Bank of New York (reference rates, operations, SOMA)",
               "gsw": "Federal Reserve Board: Gürkaynak-Sack-Wright yield curves", "ofr": "Office of Financial Research (FSI, Short-term Funding Monitor)",
               "mof": "Japan Ministry of Finance (JGB yields)", "boj": "Bank of Japan (Time-Series Data Search)",
               "ecb": "European Central Bank (through SDMX)", "boc": "Bank of Canada (through Valet)"}
    _TREASURY = {"par": "Par yield curve", "real": "Real yield curve", "bill": "Bill rates", "lt": "Long-term rates", "debt": "Debt to the Penny",
                 "avg_rate": "Average interest rates", "auction": "Auction results"}
    _NYFED = {"rates": "Reference rates", "detail": "Percentiles and volumes", "sofrai": "SOFR averages and index",
              "operations": "Repo and reverse repo operations", "soma": "SOMA holdings"}
    _GSW = {"SVENY": "Nominal zero-coupon yields", "SVENPY": "Nominal par yields", "SVENF": "Nominal instantaneous forwards",
            "SVEN1F": "Nominal one-year forwards", "PARAM": "Nominal curve parameters", "TIPSY": "TIPS zero-coupon yields",
            "TIPSPY": "TIPS par yields", "TIPSF": "TIPS forwards", "BKEVEN": "Inflation compensation, zero-coupon",
            "BKEVENPY": "Inflation compensation, par", "BKEVENF": "Inflation compensation, forwards"}

    def __init__(self) -> None:
        self._kept: dict[Any, Any] = {}

    def forget(self) -> None:
        self._kept.clear()

    # -- the list pymetrix keeps ---------------------------------------------------------------------------------------

    @staticmethod
    def _terms(scheme: str) -> str:
        from . import rates

        return {"treasury": rates.TREASURY_TERMS, "nyfed": rates.NYFED_TERMS, "gsw": rates.GSW_TERMS, "ofr": rates.OFR_TERMS,
                "mof": rates.MOF_TERMS, "boj": rates.BOJ_TERMS, "boc": "Bank of Canada terms of use (www.bankofcanada.ca/terms)",
                "sdmx": SdmxCatalogue.terms("ECB")}[scheme]

    def _listed(self) -> list[tuple[str, Description]]:
        """(folder, description) of every series pymetrix lists itself."""
        from . import rates

        out: list[tuple[str, Description]] = []

        def add(folder: str, scheme: str, code: str, title: str, units: str, freq: str, source: str, notes: str = "") -> None:
            out.append((folder, Description(scheme, code, title=title, units=units, frequency=freq, source=source,
                                            licence=self._terms(scheme), notes=notes)))

        for code, (title, units, freq) in rates.treasury_codes().items():
            group = next(g for g in ("avg_rate", "auction", "debt", "real", "par", "bill", "lt") if code.startswith(g))
            group = "real" if code == "real_lt_average" else group
            fiscal = group in ("avg_rate", "auction", "debt")
            add(f"treasury/{group}", "treasury", code, title, units, freq,
                "U.S. Treasury, Fiscal Data" if fiscal else "U.S. Treasury, daily interest rate statistics",
                "One value on each auction's date." if group == "auction" else "")
        for code, (title, units, freq) in rates.nyfed_codes().items():
            group = ("soma" if code.startswith("soma") else "operations" if code in rates.NYFED_RP else "sofrai"
                     if code in rates.NYFED_SOFRAI else "rates" if code in rates.NYFED_RATES or code in rates.NYFED_TARGET else "detail")
            add(f"nyfed/{group}", "nyfed", code, title, units, freq, "Federal Reserve Bank of New York, Markets Data API")
        for code, (title, units, freq) in rates.gsw_codes().items():
            group = "PARAM" if code.startswith(("BETA", "TAU")) else "TIPSF" if code.startswith(("TIPS1F", "TIPS5F")) else next(
                g for g in sorted(self._GSW, key=len, reverse=True) if code.startswith(g))
            add(f"gsw/{group}", "gsw", code, title, units, freq, "Board of Governors of the Federal Reserve System",
                "A staff research product, not an official statistical release.")
        for code, (title, units, freq) in rates.fsi_codes().items():
            add("ofr/fsi", "ofr", code, title, units, freq, "Office of Financial Research, Financial Stress Index")
        for code, (title, units, freq) in rates.mof_codes().items():
            add("mof", "mof", code, title, units, freq, "Ministry of Finance, Japan")
        for key, title, units, freq in rates.ECB_ENTRIES:
            add("ecb", "sdmx", key, title, units, freq, "European Central Bank, Data Portal (read by sdmx://)")
        for code, title, units, freq in rates.BOC_ENTRIES:
            add("boc", "boc", code, title, units, freq, "Bank of Canada, Valet (read by boc://)")
        return out

    # -- what the APIs list --------------------------------------------------------------------------------------------

    def _fetcher(self) -> Any:
        from types import SimpleNamespace

        from . import rates

        return api._fetcher("rates", SimpleNamespace(transport=lambda url: rates._fetch(url)), refreshing.get())

    def _answer(self, key: Any, url: str, kind: str = "metadata") -> Any:
        kept = (str(api.cache_dir()), key)
        if refreshing.get() or not api.configure_cache()["enabled"] or kept not in self._kept:
            self._kept[kept] = json.loads(self._fetcher()(url, kind))
        return self._kept[kept]

    def _ofr_series(self, dataset: str) -> list[Description]:
        from . import rates

        found = self._answer(("ofr", dataset), f"{rates.OFR_API}/metadata/mnemonics?dataset={urllib.parse.quote(dataset)}&output=by_dataset")
        release = rates.OFR_DATASETS.get(dataset, dataset)
        return [Description("ofr", str(r.get("mnemonic", "")), title=str(r.get("series_name") or r.get("mnemonic", "")),
                            source=f"Office of Financial Research, Short-term Funding Monitor ({release})", licence=self._terms("ofr"))
                for r in found if isinstance(r, dict) and r.get("mnemonic")]

    def _boj_series(self, db: str) -> list[Description]:
        from . import rates

        db = db.upper()
        found = self._answer(("boj", db), f"{rates.BOJ}/getMetadata?format=json&lang=en&db={urllib.parse.quote(db)}")
        if int(found.get("STATUS", 0) or 0) != 200:
            raise NotFoundError(f"the Bank of Japan has no database {db}: {found.get('MESSAGE', '')}")
        out, heading = [], ""
        for r in found.get("RESULTSET") or []:
            if not r.get("SERIES_CODE"):
                heading = str(r.get("NAME_OF_TIME_SERIES") or "")
                continue
            span = (str(r.get("START_OF_THE_TIME_SERIES") or ""), str(r.get("END_OF_THE_TIME_SERIES") or ""))
            day = lambda s: f"{s[:4]}-{s[4:6]}-{s[6:8]}" if len(s) == 8 else s  # noqa: E731
            out.append(Description("boj", f"{db}'{r['SERIES_CODE']}", title=str(r.get("NAME_OF_TIME_SERIES") or ""),
                                   units=str(r.get("UNIT") or ""), frequency=str(r.get("FREQUENCY") or "").title(),
                                   source=f"Bank of Japan, Time-Series Data Search, {db} ({rates.BOJ_DATABASES.get(db, db)})",
                                   licence=self._terms("boj"), last_updated=day(str(r.get("LAST_UPDATE") or "")),
                                   start=day(span[0]), end=day(span[1]), notes="\n".join(p for p in (heading, str(r.get("NOTES") or "")) if p)))
        return out

    # -- the catalogue's answers ---------------------------------------------------------------------------------------

    @staticmethod
    def _series(d: Description) -> Node:
        return Node(d.address, d.title or d.code, "series", d.address, d.notes or d.units, d)

    def children(self, node: str = "") -> list[Node]:
        from . import rates

        node = str(node).strip().strip("/")
        listed = self._listed()
        if not node:
            return [Node(k, v, "folder") for k, v in self.SOURCES.items()]
        groups = {"treasury": self._TREASURY, "nyfed": self._NYFED, "gsw": self._GSW}
        if node in groups:
            return [Node(f"{node}/{k}", v, "folder") for k, v in groups[node].items()]
        if node == "ofr":
            return [Node("ofr/fsi", "Financial Stress Index", "folder")] + \
                   [Node(f"ofr/{k}", f"Short-term Funding Monitor: {v}", "folder") for k, v in rates.OFR_DATASETS.items()]
        if node.startswith("ofr/") and node != "ofr/fsi":
            return [self._series(d) for d in self._ofr_series(node[4:])]
        if node == "boj":
            return [Node(f"boj/{k}", f"{k}: {v}", "folder") for k, v in rates.BOJ_DATABASES.items()]
        if node.startswith("boj/"):
            return [self._series(d) for d in self._boj_series(node[4:])]
        found = [self._series(d) for folder, d in listed if folder == node]
        if not found:
            raise NotFoundError(f"nothing at {node!r}: browse {', '.join(self.SOURCES)}")
        return found

    def search(self, text: str, facets: Mapping[str, str] | None = None, page: int = 0, size: int = PAGE_SIZE) -> Page:
        from . import rates

        source = str((facets or {}).get("source", "")).strip().lower()
        if source == "ofr":
            items = [d for folder, d in self._listed() if folder.startswith("ofr")] + \
                    [d for k in rates.OFR_DATASETS for d in self._ofr_series(k)]
        elif source == "boj":
            items = [d for k in rates.BOJ_DATABASES for d in self._boj_series(k)]
        else:
            items = [d for folder, d in self._listed() if not source or folder.split("/")[0] == source]
        found = api.rank(items, text, lambda d: (f"{d.title} {d.code}", f"{d.units} {d.source} {d.notes}"), len(items))
        return page_of(found, page, size)

    def facets(self, chosen: Mapping[str, str] | None = None) -> tuple[Facet, ...]:
        return (Facet("source", "Source", (("", "All (pymetrix's list)", None),
                                           *((k, v, None) for k, v in self.SOURCES.items()))),)

    def describe(self, code: str) -> Description:
        from . import rates

        text = str(code).strip()
        scheme, sep, rest = text.partition("://")
        if not sep:
            raise SpecificationError(f"give a whole address to describe, e.g. treasury://par_10y or sdmx://ECB/EST/..., not {code!r}")
        scheme, rest = scheme.lower(), rest.strip("/")
        for _folder, d in self._listed():
            if d.scheme == scheme and d.code.lower() == rest.lower():
                return d
        if scheme == "ofr":
            meta = self._answer(("ofr-query", rest.upper()), f"{rates.OFR_API}/metadata/query?mnemonic={urllib.parse.quote(rest.upper())}")
            if not isinstance(meta, dict) or "description" not in meta:
                raise NotFoundError(f"the OFR has no series {rest!r}")
            desc, sched, unit = meta.get("description") or {}, meta.get("schedule") or {}, meta.get("unit") or {}
            release = (meta.get("release") or {}).get("long_name") or ""
            rights = str((meta.get("rights") or {}).get("description") or "")
            return Description("ofr", rest.upper(), title=str(desc.get("name") or rest), units=str(unit.get("name") or ""),
                               frequency=str(sched.get("observation_frequency") or ""), start=str(sched.get("start_date") or ""),
                               last_updated=str(sched.get("last_update") or ""), seasonal_adjustment=str(sched.get("seasonal_adjustment") or ""),
                               source=f"Office of Financial Research, Short-term Funding Monitor ({release})",
                               licence="; ".join(p for p in (self._terms("ofr"), rights) if p),
                               notes=str(desc.get("description") or ""))
        if scheme == "boj":
            db, series = rates._boj_code(rest)
            found = next((d for d in self._boj_series(db) if d.code.upper() == f"{db}'{series}"), None)
            if found is None:
                raise NotFoundError(f"the Bank of Japan's {db} has no series {series}")
            return found
        raise NotFoundError(f"the Rates and markets group lists no {text}")

    def single(self, code: str) -> bool:
        return True


# -- Emerging markets: central banks' own services, each read by its own scheme -------------------------------------------


def _folded(text: str) -> str:
    """Lower case without accents (``Índice`` → ``indice``), for searching titles in Portuguese and Spanish."""
    import unicodedata

    return "".join(c for c in unicodedata.normalize("NFKD", str(text)) if not unicodedata.combining(c)).lower()


class EmergingCatalogue(Catalogue):
    """Emerging markets: the Banco Central do Brasil (``bcb://``, the SGS), the Banco Central de Reserva del Perú
    (``bcrp://``, BCRPData) and the Hong Kong Monetary Authority (``hkma://``), in one tree. Each series keeps its own
    scheme: a node's ``code`` is the whole address, and ``describe`` takes one. The tree is pymetrix's own list of each
    bank's main series (no request); Source set to the SGS or BCRPData searches all their series (the SGS's OData
    service; BCRPData's metadata file, 7 MB, kept in the cache)."""

    scheme = "emerging"
    label = "Emerging markets (Banco Central do Brasil, BCRP Peru, Hong Kong Monetary Authority)"
    note = ("central banks' own series; no key. Source: all searches pymetrix's list; Brazil's SGS or Peru's BCRPData searches "
            "every series they have")
    SOURCES = {"bcb": "Banco Central do Brasil (SGS)", "bcrp": "Banco Central de Reserva del Perú (BCRPData)",
               "hkma": "Hong Kong Monetary Authority"}
    _HKMA = {"hibor": "HIBOR fixings and HONIA", "efbn": "Exchange Fund Bills and Notes yields", "mb": "Monetary Base",
             "rates": "Base Rate and Liquidity Adjustment Window", "fx": "Exchange rates"}
    _FREQ = {"D": "Daily", "W": "Weekly", "M": "Monthly", "Q": "Quarterly", "2Q": "Semiannual", "Y": "Annual"}

    def __init__(self) -> None:
        self._kept: dict[Any, Any] = {}

    def forget(self) -> None:
        self._kept.clear()

    @staticmethod
    def _terms(scheme: str) -> str:
        from . import emerging

        return {"bcb": emerging.BCB_TERMS, "bcrp": emerging.BCRP_TERMS, "hkma": emerging.HKMA_TERMS}[scheme]

    def _listed(self) -> list[tuple[str, Description]]:
        """(folder, description) of every series pymetrix lists itself."""
        from . import emerging

        out: list[tuple[str, Description]] = []
        for code, title, units, freq in emerging.BCB_ENTRIES:
            out.append(("bcb", Description("bcb", code, title=title, units=units, frequency=freq, licence=self._terms("bcb"),
                                           source=f"Banco Central do Brasil, SGS, series {code}")))
        for code, title, units, freq in emerging.BCRP_ENTRIES:
            out.append(("bcrp", Description("bcrp", code, title=title, units=units, frequency=freq, licence=self._terms("bcrp"),
                                            source=f"Banco Central de Reserva del Perú, BCRPData, {code}")))
        for code, (table, field, title, units) in emerging.hkma_codes().items():
            folder = "hibor" if table == "honia" else table
            _path, _segment, what, note = emerging.HKMA_TABLES[table]
            out.append((f"hkma/{folder}", Description("hkma", code, title=title, units=units, frequency="Daily",
                                                      licence=self._terms("hkma"), notes=note,
                                                      source=f"Hong Kong Monetary Authority, Monthly Statistical Bulletin: {what}")))
        return out

    # -- what the services list ----------------------------------------------------------------------------------------

    def _fetcher(self) -> Any:
        from types import SimpleNamespace

        from . import emerging

        return api._fetcher("emerging", SimpleNamespace(transport=lambda url: emerging._fetch_again(url)), refreshing.get())

    def _answer(self, key: Any, url: str, parse: Any = json.loads) -> Any:
        kept = (str(api.cache_dir()), key)
        if refreshing.get() or not api.configure_cache()["enabled"] or kept not in self._kept:
            self._kept[kept] = parse(self._fetcher()(url, "metadata"))
        return self._kept[kept]

    def _bcb_description(self, r: Mapping[str, Any], units: str = "") -> Description:
        from . import emerging

        code = str(r.get("Codigo", ""))
        freq = emerging.BCB_FREQUENCIES.get(str(r.get("Periodicidade") or "").strip().lower(), "")
        state = str(r.get("Situacao") or "")
        return Description("bcb", code, title=str(r.get("Nome") or code), units=units, frequency=self._FREQ.get(freq, ""),
                           end=str(r.get("DataUltimoValor") or ""), source=f"Banco Central do Brasil, SGS, series {code}",
                           licence=self._terms("bcb"), notes=f"SGS: {state.lower()}" if state else "")

    def _bcb_search(self, text: str) -> list[Description]:
        from . import emerging

        words = [w for w in str(text).lower().split() if w]  # as typed: the service compares accents too
        if not words:
            return []
        if all(w.isdigit() for w in words):
            found = self._answer(("bcb-codes", tuple(words)), f"{emerging.BCB_ODATA}/Series?"
                                 + emerging._query({"$filter": f"Codigo in ({','.join(str(int(w)) for w in words)})", "$format": "json"}))
        else:  # the service takes one contains(): the longest word there, the others here
            word = max((w for w in words if not w.isdigit()), key=len).replace("'", "''")
            found = self._answer(("bcb-search", word), f"{emerging.BCB_ODATA}/Series?"
                                 + emerging._query({"$filter": f"contains(tolower(Nome),'{word}')", "$format": "json"}))
        items = [self._bcb_description(r) for r in (found.get("value") or []) if isinstance(r, dict)]
        if all(w.isdigit() for w in words):
            return items
        return api.rank(items, _folded(" ".join(words)), lambda d: (_folded(f"{d.title} {d.code}"), _folded(d.notes)), len(items))

    def _bcrp_all(self) -> list[Description]:
        from . import emerging

        rows = self._answer("bcrp-metadata", emerging.BCRP_META,
                            lambda raw: emerging.bcrp_metadata(raw.decode("latin-1")))
        out = []
        for r in rows:
            code = r.get("Código de serie", "")
            group, name = r.get("Grupo de serie", ""), r.get("Nombre de serie", "")
            title = f"{group} - {name}" if group and name else group or name or code
            freq = {"D": "Daily", "M": "Monthly", "Q": "Quarterly", "A": "Annual"}.get(code[-1:], r.get("Frecuencia", ""))
            out.append(Description("bcrp", code, title=title, units=r.get("Unidad de medida", "") or emerging._units(title),
                                   frequency=freq, start=r.get("Fecha de inicio", ""), end=r.get("Fecha de fin", ""),
                                   last_updated=r.get("Fecha de actualización", ""), licence=self._terms("bcrp"),
                                   source=f"Banco Central de Reserva del Perú, BCRPData, {code} ({r.get('Fuente', '')})".replace(" ()", ""),
                                   notes=" / ".join(p for p in (r.get("Categoría de serie", ""), r.get("Descripción de la serie", ""))
                                                    if p and not p.startswith("http"))))
        return out

    # -- the catalogue's answers ---------------------------------------------------------------------------------------

    @staticmethod
    def _series(d: Description) -> Node:
        return Node(d.address, d.title or d.code, "series", d.address, d.notes or d.units, d)

    def children(self, node: str = "") -> list[Node]:
        node = str(node).strip().strip("/")
        if not node:
            return [Node(k, v, "folder") for k, v in self.SOURCES.items()]
        if node == "hkma":
            return [Node(f"hkma/{k}", v, "folder") for k, v in self._HKMA.items()]
        found = [self._series(d) for folder, d in self._listed() if folder == node]
        if not found:
            raise NotFoundError(f"nothing at {node!r}: browse {', '.join(self.SOURCES)}")
        return found

    def search(self, text: str, facets: Mapping[str, str] | None = None, page: int = 0, size: int = PAGE_SIZE) -> Page:
        source = str((facets or {}).get("source", "")).strip().lower()
        if source == "bcb":
            listed = [d for folder, d in self._listed() if folder == "bcb"]
            found = api.rank(listed, _folded(text), lambda d: (_folded(f"{d.title} {d.code}"), _folded(d.notes)), len(listed))
            seen = {d.code for d in found}
            found += [d for d in self._bcb_search(text) if d.code not in seen]
        elif source == "bcrp":
            items = self._bcrp_all()
            found = api.rank(items, _folded(text), lambda d: (_folded(f"{d.title} {d.code}"), _folded(f"{d.notes} {d.source}")),
                             len(items))
        else:
            items = [d for folder, d in self._listed() if not source or folder.split("/")[0] == source]
            found = api.rank(items, _folded(text), lambda d: (_folded(f"{d.title} {d.code}"), _folded(f"{d.units} {d.source} {d.notes}")),
                             len(items))
        return page_of(found, page, size)

    def facets(self, chosen: Mapping[str, str] | None = None) -> tuple[Facet, ...]:
        return (Facet("source", "Source", (("", "All (pymetrix's list)", None),
                                           ("bcb", "Banco Central do Brasil: every SGS series (its OData service)", None),
                                           ("bcrp", "Banco Central de Reserva del Perú: every BCRPData series (its metadata file)", None),
                                           ("hkma", "Hong Kong Monetary Authority", None))),)

    def describe(self, code: str) -> Description:
        from . import emerging

        text = str(code).strip()
        scheme, sep, rest = text.partition("://")
        if not sep:
            raise SpecificationError(f"give a whole address to describe, e.g. bcb://432 or hkma://hibor_3m, not {code!r}")
        scheme, rest = scheme.lower(), rest.strip("/")
        for _folder, d in self._listed():
            if d.scheme == scheme and d.code.lower() == rest.lower():
                return d
        if scheme == "bcb":
            number = emerging._bcb_code(rest)
            found = emerging.bcb_series([number])
            if number not in found:
                raise NotFoundError(f"the Banco Central do Brasil's SGS has no series {number}")
            return self._bcb_description(found[number], emerging.bcb_units([number]).get(number, ""))
        if scheme == "bcrp":
            wanted = emerging._bcrp_code(rest)
            match = next((d for d in self._bcrp_all() if d.code == wanted), None)
            if match is None:
                raise NotFoundError(f"BCRPData's metadata lists no series {wanted}")
            return match
        raise NotFoundError(f"the Emerging markets group lists no {text}")

    def single(self, code: str) -> bool:
        return True


register_catalogue("sdmx", SdmxCatalogue())
register_catalogue("fred", FredCatalogue())
register_catalogue("worldbank", WorldBankCatalogue())
register_catalogue("dbnomics", DBnomicsCatalogue())
register_catalogue("philly", PhillyCatalogue())
register_catalogue("rates", RatesCatalogue())
register_catalogue("emerging", EmergingCatalogue())
