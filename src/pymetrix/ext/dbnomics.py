"""DBnomics (dbnomics://): series of many providers (the IMF, the ECB, Eurostat, the OECD, national statistics offices
and central banks) through one public web service, api.db.nomics.world (version 22), with no key.

    Dataset.read("dbnomics://IMF/CPI/M.FJ.PCPI_IX,M.FJ.PCPI_PC_CP_A_PT")   # PROVIDER/DATASET/SERIES; then series of it
    Dataset.read("dbnomics://IMF/IFS/Q.FJ.11____XDC,ECB/EXR/M.USD.EUR.SP00.A?start=2010Q1")  # one frequency a read
    connectors.search("dbnomics", "consumer prices")                  # datasets, of every provider
    connectors.search("dbnomics", "fiji all items", source="IMF/CPI") # series of a dataset
    connectors.browse("dbnomics", "IMF/CPI/REF_AREA=FJ")              # providers, datasets, then a dataset's series

DBnomics is an aggregator, not a source: each series is the original provider's, so it is described as theirs. Its
``source`` names the provider and its code first ("International Monetary Fund (IMF) / CPI via DBnomics: M.FJ.PCPI_IX"),
its ``source_key`` is PROVIDER/DATASET/SERIES, and ``extra`` keeps the provider's code and name, the dataset's, the
provider's terms of use as DBnomics gives them, and the access path: the DBnomics address the values came from. The
dataset's ``meta.license`` is the providers' terms of use (DBnomics passes each provider's through; it adds none of its
own). The vintage is the date DBnomics gives for the dataset's last update (``updated_at``), when it gives one.

A series is read by its periods' first days at DBnomics' frequency (annual, quarterly, monthly, weekly or daily; others,
such as bi-annual, are refused). Its unit is the label of a UNIT (or UNIT_MEASURE) dimension, and its scale a UNIT_MULT
dimension or attribute, where the dataset has them. ``start`` and ``end`` (periods) keep the periods between them: DBnomics
gives the whole history, cut here.
"""

from __future__ import annotations

import html
import json
import re
import urllib.parse
from collections.abc import Mapping
from datetime import date, datetime
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..connectors import Category, Fetch, Listing, SeriesInfo, register_searcher
from ..errors import NotFoundError, SpecificationError
from ..io.registry import Connector, register_reader
from ..metadata import Variable, Vintage
from . import connectors as _conn

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["API", "WEB", "DBnomicsSearch", "read_dbnomics", "series_url"]

API = "https://api.db.nomics.world/v22"
WEB = "https://db.nomics.world"
_FREQ = {"annual": "Y", "quarterly": "Q", "monthly": "M", "weekly": "W", "daily": "D"}
_FREQ_CODES = {"A": "annual", "Y": "annual", "Q": "quarterly", "M": "monthly", "W": "weekly", "D": "daily", "B": "daily"}
_UNIT_DIMENSIONS = ("UNIT", "UNIT_MEASURE")
_MULT = ("UNIT_MULT",)
SERIES_LIMIT = 1000  # DBnomics' largest page


def _json(url: str) -> Any:
    body = _conn._get(url)  # looked up when called: tests replace it, and the connectors' User-Agent applies
    try:
        payload = json.loads(body)
    except json.JSONDecodeError:
        raise ConnectionError(f"DBnomics did not answer with JSON ({url})") from None
    if isinstance(payload, dict) and payload.get("message") and not any(k in payload for k in ("series", "results", "datasets")):
        raise SpecificationError(f"DBnomics: {payload['message']}")
    return payload


def _ids(path: str) -> list[tuple[str, str, str]]:
    """``IMF/CPI/A,B,ECB/EXR/C`` as (provider, dataset, series) triples: a code with no ``/`` is of the dataset before it."""
    out: list[tuple[str, str, str]] = []
    for item in (i.strip() for i in path.split(",")):
        if not item:
            continue
        parts = item.split("/", 2)
        if len(parts) == 3 and all(parts):
            out.append((parts[0], parts[1], parts[2]))
        elif len(parts) == 1 and out:
            out.append((out[-1][0], out[-1][1], item))
        else:
            raise SpecificationError(f"{item!r} is not a DBnomics series: write PROVIDER/DATASET/SERIES, e.g. "
                                     "dbnomics://IMF/CPI/M.FJ.PCPI_IX (later series of the same dataset by their code alone)")
    if not out:
        raise SpecificationError("give DBnomics series, e.g. dbnomics://IMF/CPI/M.FJ.PCPI_IX")
    return out


def _quote(text: str) -> str:
    return urllib.parse.quote(text, safe="")


def series_url(provider: str, dataset: str, series: str) -> str:
    """The DBnomics address of one series' values (the access path a variable records)."""
    return f"{API}/series/{_quote(provider)}/{_quote(dataset)}/{_quote(series)}?observations=1"


def _attribute(names: tuple[str, ...], *levels: Mapping[str, Any]) -> str:
    for level in levels:
        upper = {str(k).upper(): v for k, v in level.items()}
        for name in names:
            if str(upper.get(name) or "").strip():
                return str(upper[name]).strip()
    return ""


def _terms(provider: Mapping[str, Any], code: str) -> str:
    where = str(provider.get("terms_of_use") or "").strip()
    name = str(provider.get("name") or code)
    return f"{name} ({code}) terms of use: {where}" if where else f"{name} ({code}): DBnomics gives no terms of use; see the provider's site"


def _released(dataset: Mapping[str, Any]) -> date | None:
    stamp = str(dataset.get("updated_at") or "")[:10]
    try:
        return date.fromisoformat(stamp) if stamp else None
    except ValueError:
        return None


def read_dbnomics(source: str, **kw: Any) -> Dataset:
    """``dbnomics://PROVIDER/DATASET/SERIES[,SERIES or PROVIDER/DATASET/SERIES...]?start=...&end=...``: DBnomics series of
    one frequency, each named by its series code (lower case) and described as the original provider's (see the module)."""
    from ..data import Dataset
    from ..metadata import DatasetMeta

    path, query = _conn._parse_uri(source, "dbnomics")
    ids = _ids(path)
    url = f"{API}/series?" + urllib.parse.urlencode({"series_ids": ",".join("/".join(i) for i in ids), "observations": "1",
                                                     "metadata": "true", "limit": str(SERIES_LIMIT)}, safe="/,")
    payload = _json(url)
    errors = payload.get("errors") or []
    if errors:
        e = errors[0]
        missing = "/".join(str(e.get(k, "")) for k in ("provider_code", "dataset_code", "series_code"))
        raise SpecificationError(f"DBnomics has no series {missing}: {e.get('message', 'is the code right?')}")
    docs = {(d["provider_code"], d["dataset_code"], d["series_code"]): d for d in payload.get("series", {}).get("docs", [])}
    providers = payload.get("providers") or {}
    datasets = payload.get("datasets") or {}
    columns: dict[str, pd.Series] = {}
    variables: dict[str, Variable] = {}
    named: dict[str, str] = {}
    freqs: set[str] = set()
    terms: dict[str, str] = {}
    for pid, did, sid in ids:
        doc = docs.get((pid, did, sid))
        if doc is None:
            raise SpecificationError(f"DBnomics did not return {pid}/{did}/{sid}: is the code right?")
        key = f"{pid}/{did}/{sid}"
        frequency = str(doc.get("@frequency") or "")
        freq = _FREQ.get(frequency)
        if freq is None:
            raise SpecificationError(f"{key} is {frequency or 'of no stated frequency'} at DBnomics; pymetrix reads annual, "
                                     "quarterly, monthly, weekly and daily series")
        freqs.add(freq)
        days = doc.get("period_start_day") or doc.get("period") or []
        index = pd.PeriodIndex(pd.to_datetime(days), freq=freq) if days else pd.PeriodIndex([], freq=freq)
        values = [float(v) if isinstance(v, (int, float)) else np.nan for v in doc.get("value") or []]
        name = _conn._ident(sid)
        if name in named:
            raise SpecificationError(f"two series would both be named {name!r}: {named[name]} and {key}; read them separately")
        named[name] = key
        series = pd.Series(values, index=index)
        columns[name] = series[~series.index.duplicated(keep="last")]
        provider = providers.get(pid) or {}
        dataset = datasets.get(f"{pid}/{did}") or {}
        dims = doc.get("dimensions") or {}
        attrs = dict(doc.get("observations_attributes") or [])
        unit_dim = next((d for d in dims if d.upper() in _UNIT_DIMENSIONS), "")
        units = ""
        if unit_dim:
            units = (dataset.get("dimensions_values_labels") or {}).get(unit_dim, {}).get(dims[unit_dim], "") or dims[unit_dim]
        mult = _attribute(_MULT, dims, attrs)
        try:
            scale = int(float(mult)) if mult else 0
        except ValueError:
            scale = 0
        provider_name = str(provider.get("name") or doc.get("provider_name") or pid)
        terms[pid] = _terms(provider, pid)
        released = _released(dataset)
        extra = {"provider": pid, "provider_name": provider_name, "dataset": did,
                 "dataset_name": str(doc.get("dataset_name") or dataset.get("name") or did), "series": sid,
                 "via": "DBnomics", "access": series_url(pid, did, sid), "page": f"{WEB}/{pid}/{did}/{sid}"}
        if provider.get("terms_of_use"):
            extra["terms_of_use"] = str(provider["terms_of_use"])
        if mult and not scale and mult not in ("0", "0.0"):
            extra["notes"] = [f"unit multiplier {mult!r} is not a power of ten; the values are as DBnomics gives them"]
        variables[name] = Variable(name, label=str(doc.get("series_name") or sid), units=str(units), scale=scale,
                                   source=f"{provider_name} ({pid}) / {did} via DBnomics: {sid}", source_key=key,
                                   vintage=Vintage(released, retrieved=datetime.now()) if released else None,
                                   retrieved=datetime.now().isoformat(timespec="seconds"), extra=extra)
    if len(freqs) > 1:
        raise SpecificationError(f"the series have different frequencies ({', '.join(sorted(freqs))}); read them separately")
    frame = pd.DataFrame(columns).sort_index()
    frame.index.name = "time"
    licence = "; ".join(terms[p] for p in dict.fromkeys(i[0] for i in ids)) + " (through DBnomics, db.nomics.world)"
    meta = DatasetMeta(title=f"DBnomics: {', '.join('/'.join(i) for i in ids)}", license=licence,
                       extra={"retrieved": datetime.now().isoformat(timespec="seconds"), "access": url})
    data = Dataset.from_frame(frame, variables=variables, meta=meta)
    start, end = query.get("start") or kw.get("start"), query.get("end") or kw.get("end")
    return data.select(span=(start or None, end or None)) if start or end else data


# ---------------------------------------------------------------------------------------------------------------------
# searching and browsing


def _series_info(doc: Mapping[str, Any], dataset: Mapping[str, Any] | None = None, provider_name: str = "") -> SeriesInfo:
    pid, did = str(doc.get("provider_code", "")), str(doc.get("dataset_code", ""))
    days = doc.get("period") or []
    dims = doc.get("dimensions") or {}
    units = ""
    unit_dim = next((d for d in dims if d.upper() in _UNIT_DIMENSIONS), "")
    if unit_dim and dataset:
        units = (dataset.get("dimensions_values_labels") or {}).get(unit_dim, {}).get(dims[unit_dim], "") or dims[unit_dim]
    name = provider_name or str((dataset or {}).get("provider_name") or pid)
    freq_code = next((str(v) for k, v in dims.items() if k.upper() == "FREQ"), "")  # a listing without values has no @frequency
    return SeriesInfo("dbnomics", f"{pid}/{did}/{doc.get('series_code', '')}", title=str(doc.get("series_name") or ""),
                      frequency=str(doc.get("@frequency") or _FREQ_CODES.get(freq_code.upper(), "")), units=str(units), start=str(days[0]) if days else "",
                      end=str(days[-1]) if days else "", last_updated=str(doc.get("indexed_at") or "")[:10],
                      source=f"{name} ({pid}) / {did} via DBnomics")


def _plain(text: Any) -> str:
    """A provider's description as plain text: some (the OECD's) are HTML."""
    text = re.sub(r"(?i)<br\s*/?>|</p>|</li>", "\n", str(text or ""))
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    return "\n".join(" ".join(line.split()) for line in text.splitlines() if line.strip())


def _dataset_info(doc: Mapping[str, Any]) -> SeriesInfo:
    pid = str(doc.get("provider_code", ""))
    matching = doc.get("nb_matching_series")
    notes = "\n\n".join(p for p in (_plain(doc.get("description")),
                                    f"{matching} of its {doc.get('nb_series', '?')} series match" if matching is not None else
                                    f"{doc.get('nb_series', '?')} series" if doc.get("nb_series") is not None else "") if p)
    return SeriesInfo("dbnomics", f"{pid}/{doc.get('code', '')}", title=str(doc.get("name") or ""), notes=notes,
                      last_updated=str(doc.get("updated_at") or "")[:10],
                      source=f"{doc.get('provider_name') or pid} ({pid}) via DBnomics", kind="dataset")


def _folders(nodes: list[Mapping[str, Any]], provider: str, where: str) -> Listing:
    """A provider's category tree at ``where`` (``@0.2``: the third node under the first): its folders and datasets."""
    out = []
    for i, node in enumerate(nodes):
        if node.get("children"):
            place = f"{where}.{i}" if where else str(i)
            count = _count(node)
            out.append(Category("dbnomics", f"{provider}/@{place}", str(node.get("name") or node.get("code") or ""),
                                f"{count} dataset{'s' if count != 1 else ''}"))
        elif node.get("code"):
            out.append(Category("dbnomics", f"{provider}/{node['code']}", str(node.get("name") or node["code"]),
                                f"dataset {node['code']}"))
    return Listing(tuple(out))


def _count(node: Mapping[str, Any]) -> int:
    return sum(_count(c) if c.get("children") else 1 for c in node.get("children") or [])


class DBnomicsSearch:
    """Searching and browsing DBnomics: providers → their category folders and datasets → a dataset's dimensions and
    series (a path ``IMF/CPI/REF_AREA=FJ`` narrows a dataset's series to Fiji's; ``IMF/CPI/INDICATOR`` lists a dimension's
    codes). A search with no source finds datasets; with ``source=IMF`` the IMF's datasets; with ``source=IMF/CPI`` the
    series of that dataset."""

    @staticmethod
    def transport(url: str) -> bytes:
        return _conn._get(url)

    def _get(self, fetch: Fetch, url: str, kind: str = "metadata") -> Any:
        try:
            payload = json.loads(fetch(url, kind))
        except json.JSONDecodeError:
            raise ConnectionError(f"DBnomics did not answer with JSON ({url})") from None
        if isinstance(payload, dict) and payload.get("message") and not any(k in payload for k in ("series", "results", "datasets")):
            raise NotFoundError(f"DBnomics: {payload['message']}")
        return payload

    def search(self, text: str, *, fetch: Fetch, limit: int, source: str = "") -> list[SeriesInfo]:
        source = source.strip().strip("/")
        if "/" in source:  # a dataset's series, by DBnomics' own search (its relevance order)
            pid, _, did = source.partition("/")
            payload = self._get(fetch, f"{API}/series/{_quote(pid)}/{_quote(did)}?" +
                                urllib.parse.urlencode({"q": text, "limit": min(limit, SERIES_LIMIT), "observations": "0"}), "search")
            dataset = payload.get("dataset") or {}
            return [_series_info(d, dataset) for d in payload.get("series", {}).get("docs", [])][:limit]
        size = min(max(limit, 100 if source else limit), SERIES_LIMIT)  # a provider's: filtered here, so ask for more
        payload = self._get(fetch, f"{API}/search?" + urllib.parse.urlencode({"q": text, "limit": size}), "search")
        docs = payload.get("results", {}).get("docs", [])
        if source:
            docs = [d for d in docs if str(d.get("provider_code", "")).upper() == source.upper()]
        return [_dataset_info(d) for d in docs][:limit]

    def _providers(self, fetch: Fetch) -> list[Mapping[str, Any]]:
        return list(self._get(fetch, f"{API}/providers").get("providers", {}).get("docs", []))

    def _dataset(self, fetch: Fetch, pid: str, did: str) -> Mapping[str, Any]:
        docs = self._get(fetch, f"{API}/datasets/{_quote(pid)}/{_quote(did)}").get("datasets", {}).get("docs", [])
        if not docs:
            raise NotFoundError(f"DBnomics has no dataset {pid}/{did}")
        return docs[0]

    def browse(self, path: str, *, fetch: Fetch) -> Listing:
        if not path:
            return Listing(tuple(Category("dbnomics", str(p["code"]), str(p.get("name") or p["code"]),
                                          ", ".join(x for x in (str(p.get("region") or ""), str(p.get("website") or "")) if x))
                                 for p in self._providers(fetch)))
        parts = path.split("/")
        pid = parts[0]
        if len(parts) == 1 or parts[1].startswith("@"):  # a provider, or one of its folders
            tree = self._get(fetch, f"{API}/providers/{_quote(pid)}").get("category_tree") or []
            where = parts[1][1:] if len(parts) > 1 else ""
            nodes: list[Mapping[str, Any]] = tree
            try:
                for step in (int(s) for s in where.split(".") if s):
                    nodes = nodes[step].get("children") or []
            except (ValueError, IndexError):
                raise NotFoundError(f"nothing at {path!r} on DBnomics") from None
            return _folders(nodes, pid, where)
        did, rest = parts[1], [p for p in parts[2:] if p]
        filters = [p for p in rest if "=" in p]
        open_dim = rest[-1] if rest and "=" not in rest[-1] else ""
        dataset = self._dataset(fetch, pid, did)
        labels = dataset.get("dimensions_labels") or {}
        values = dataset.get("dimensions_values_labels") or {}
        order = list(dataset.get("dimensions_codes_order") or values)
        here = "/".join([pid, did, *filters])
        if open_dim:  # a dimension: its codes, each a place narrowing the series
            if open_dim not in values:
                raise NotFoundError(f"{pid}/{did} has no dimension {open_dim!r}; dimensions: {', '.join(order)}")
            return Listing(tuple(Category("dbnomics", f"{here}/{open_dim}={code}", f"{name} ({code})" if name and name != code else code,
                                          f"{labels.get(open_dim, open_dim)}: {code}") for code, name in values[open_dim].items()))
        chosen: dict[str, list[str]] = {}
        for f in filters:
            dim, _, code = f.partition("=")
            chosen.setdefault(dim, []).append(code)
        dims = tuple(Category("dbnomics", f"{here}/{d}", labels.get(d, d), f"choose a code of {d} to narrow the series")
                     for d in order if d not in chosen and len(values.get(d) or {}) > 1)
        params = {"limit": str(SERIES_LIMIT), "observations": "0"}
        if chosen:
            params["dimensions"] = json.dumps(chosen, separators=(",", ":"))
        payload = self._get(fetch, f"{API}/series/{_quote(pid)}/{_quote(did)}?" + urllib.parse.urlencode(params))
        provider_name = str(dataset.get("provider_name") or pid)
        series = tuple(_series_info(d, payload.get("dataset") or dataset, provider_name) for d in payload.get("series", {}).get("docs", []))
        return Listing(dims, series)


register_reader("dbnomics", read_dbnomics, Connector("DBnomics (the IMF, ECB, Eurostat, OECD and many more)",
                                                     "PROVIDER/DATASET/SERIES, e.g. IMF/CPI/M.FJ.PCPI_IX", "start", "end",
                                                     search=True, search_note="datasets of every provider, or the series of one "
                                                     "dataset (Source: IMF/CPI); browse providers, datasets and their dimensions"))
register_searcher("dbnomics", DBnomicsSearch())
