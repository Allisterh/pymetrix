"""Finding series on data services: search, browse and build SDMX keys, with what was found kept on disk for a while.

    from pymetrix import connectors
    connectors.search("worldbank", "gdp per capita")           # World Development Indicators (source=2) by default
    connectors.search("sdmx", "exchange rates", source="ECB")   # the provider's dataflows
    connectors.search("fred", "unemployment rate")             # needs a FRED API key: FRED_API_KEY or set_api_key
    connectors.browse("fred", "32991")                         # a category: its subcategories and its series
    connectors.browse("worldbank", "topic/3")                  # sources, topics and countries
    s = connectors.structure("sdmx", "ECB/EXR")                # a dataflow's dimensions and their codes
    s.address(FREQ="M", CURRENCY=["USD", "GBP"])               # "sdmx://ECB/EXR/M.USD+GBP..."
    Dataset.read(results[0].address)                           # what was found, read as any address is

Every connector that can be searched says so in its description (``pymetrix.io.connectors()[scheme].search``) and
answers with the same :class:`SeriesInfo` (code, title, frequency, units, first and last period, last update, notes
where the provider gives them), so the bundled catalogues (``pymetrix.ext.catalogues``, which Data → Get data… shows)
treat every provider the same way.

Searches and metadata (category lists, indicator lists, dataflows, data structures) are kept in
``~/.pymetrix/cache/connectors`` (or under ``$PYMETRIX_HOME``) for a time to live (a day for searches, a week for
metadata), so browsing is quick and does not ask the provider twice; ``refresh=True`` asks again. Requests are kept
by their address with any credential (an API key) taken out, and only the provider's answer is kept: a key is never
written to disk. Searching is a lookup, not a step of the analysis, so it is not recorded; the data read with what
was found are recorded as ``Dataset.read(address)``, which needs neither the browser nor the cache to replay.

Plugins add search for their own store in one way: a catalogue, ``register_catalogue`` (``pymetrix.catalogues``, also in
``pymetrix.extension``), which Data → Get data… lists with the bundled ones. :func:`register_searcher` is the plumbing
the bundled catalogues are built on; since Browse series… left the File menu (0.1.0a30) nothing in the app shows a searcher
registered alone.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .errors import NotFoundError, SpecificationError

__all__ = ["KEYCHAIN_SERVICE", "Category", "Dimension", "Listing", "Searcher", "SeriesInfo", "Structure", "api_key", "browse",
           "cache_dir", "cache_entries", "cache_size", "clear_cache", "configure_cache", "forget_api_key", "rank", "redact",
           "key_remembered", "register_searcher", "remember_api_key", "searchable", "search", "set_api_key", "structure", "to_frame"]

# -- what a search finds ------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SeriesInfo:
    """A series (or, for SDMX, a dataflow: ``kind="dataflow"``) as a provider describes it. ``code`` is what goes after
    ``provider://`` in the address; fields the provider does not give are empty."""

    provider: str
    code: str
    title: str = ""
    frequency: str = ""
    units: str = ""
    start: str = ""
    end: str = ""
    last_updated: str = ""
    notes: str = ""
    seasonal_adjustment: str = ""
    source: str = ""
    kind: str = "series"

    @property
    def address(self) -> str:
        """The address ``Dataset.read`` takes for this series (for a dataflow, every series of it: ``.../all``)."""
        return f"{self.provider}://{self.code}" + ("/all" if self.kind == "dataflow" else "")


@dataclass(frozen=True)
class Category:
    """A place to browse into: ``browse(provider, path)``. A ``leaf`` has nothing under it (a World Bank country, an
    SDMX dataflow: see :func:`structure`)."""

    provider: str
    path: str
    title: str
    notes: str = ""
    leaf: bool = False


@dataclass(frozen=True)
class Listing:
    """What is in a place: the places under it and the series in it."""

    categories: tuple[Category, ...] = ()
    series: tuple[SeriesInfo, ...] = ()


@dataclass(frozen=True)
class Dimension:
    """One position of an SDMX series key, with its codes as (code, name) pairs, the codes' longer
    ``descriptions`` where the provider gives them, and a ``note`` when its codes could not all be found (why;
    codes can still be typed)."""

    id: str
    name: str = ""
    codes: tuple[tuple[str, str], ...] = ()
    descriptions: tuple[tuple[str, str], ...] = ()
    note: str = ""


@dataclass(frozen=True)
class Structure:
    """An SDMX dataflow's data structure: the dimensions of its series keys, in order. ``key(FREQ="M",
    CURRENCY=["USD", "GBP"])`` writes the key (``M.USD+GBP...``: a dimension not chosen is any code)."""

    provider: str
    flow: str
    title: str = ""
    dimensions: tuple[Dimension, ...] = ()
    notes: str = ""

    def dimension(self, name: str) -> Dimension:
        for d in self.dimensions:
            if d.id == name:
                return d
        raise NotFoundError(f"no dimension {name!r} in {self.flow}; dimensions: {', '.join(d.id for d in self.dimensions)}")

    def key(self, choices: Mapping[str, str | Iterable[str]] | None = None, **more: str | Iterable[str]) -> str:
        """The series key for the codes chosen per dimension (several joined by ``+``; none means any code)."""
        chosen = {**(choices or {}), **more}
        for name in chosen:
            self.dimension(name)
        parts = []
        for d in self.dimensions:
            value = chosen.get(d.id) or ()
            codes = [value] if isinstance(value, str) else list(value)
            codes = [c for c in codes if c]
            known = {c for c, _ in d.codes}
            bad = [c for c in codes if known and c not in known]
            if bad:
                raise SpecificationError(f"{d.id} has no code {bad[0]!r}; e.g. {', '.join(sorted(known)[:6])}")
            parts.append("+".join(codes))
        return ".".join(parts)

    def address(self, choices: Mapping[str, str | Iterable[str]] | None = None, **more: str | Iterable[str]) -> str:
        """The ``sdmx://PROVIDER/FLOW/KEY`` address of the series chosen."""
        return f"sdmx://{self.provider}/{self.flow}/{self.key(choices, **more)}"


# -- searchers ---------------------------------------------------------------------------------------------------------

Fetch = Callable[[str, str], bytes]  # (url, "search" or "metadata") -> the provider's answer, through the cache


class Searcher(Protocol):
    """What a connector's searcher provides. ``fetch(url, kind)`` gets a URL through the cache (``kind`` is "search"
    or "metadata", which sets the time to live); ``secrets`` lists query parameters never kept (``api_key``)."""

    def search(self, text: str, *, fetch: Fetch, limit: int, source: str) -> list[SeriesInfo]: ...

    def browse(self, path: str, *, fetch: Fetch) -> Listing: ...


_SEARCHERS: dict[str, Any] = {}
_KEYS: dict[str, str] = {}  # API keys given in this session (never written anywhere)


def register_searcher(scheme: str, searcher: Any) -> None:
    """Make ``scheme`` searchable by ``search`` and ``browse`` here (a plugin's store reaches Data → Get data… by
    ``register_catalogue`` instead): ``searcher`` has ``search(text, *, fetch, limit, source)`` and ``browse(path, *,
    fetch)`` (and, optionally, ``structure(code, *, fetch)``, ``transport(url)`` to fetch a URL, and ``secrets``, the
    query parameters that carry credentials). Its connector's description should say ``search=True``."""
    _SEARCHERS[scheme.lower()] = searcher


def _searcher(provider: str) -> Any:
    from .io import connectors

    connectors()  # loads the plugins (and the bundled connectors)
    key = provider.strip().lower()
    if key not in _SEARCHERS:
        searchable_ = ", ".join(sorted(_SEARCHERS)) or "none"
        raise NotFoundError(f"the {key} connector cannot be searched; searchable: {searchable_}")
    return _SEARCHERS[key]


def searchable() -> list[str]:
    """The schemes that can be searched and browsed."""
    from .io import connectors

    connectors()
    return sorted(_SEARCHERS)


def set_api_key(provider: str, key: str | None) -> None:
    """Give a provider's API key for this session (FRED's search needs one). It is kept in memory only: never saved,
    never in the cache, never in a script. ``FRED_API_KEY`` in the environment does the same for every session."""
    if key:
        _KEYS[provider.lower()] = key.strip()
    else:
        _KEYS.pop(provider.lower(), None)


def api_key(provider: str) -> str:
    """The API key for ``provider``: given with :func:`set_api_key`, ``<PROVIDER>_API_KEY`` in the environment, or
    remembered in the operating system's keychain (:func:`remember_api_key`); "" when there is none."""
    found = _KEYS.get(provider.lower()) or os.environ.get(f"{provider.upper()}_API_KEY", "").strip()
    if not found:
        found = _keychain_get(provider)
        if found:
            _KEYS[provider.lower()] = found  # in memory only, so the keychain is asked once a session
    return found


# The keychain (Windows Credential Manager, macOS Keychain, the Secret Service on Linux) through the ``keyring`` package,
# an optional dependency. The only place pymetrix keeps a credential beyond a session: never a project, a script, a
# log or the cache.
KEYCHAIN_SERVICE = "pymetrix"


def _keychain_user(provider: str) -> str:
    return f"{provider.strip().lower()}_api_key"


def _keyring() -> Any:
    try:
        import keyring
    except ImportError:
        return None
    return keyring


def _keychain_get(provider: str) -> str:
    keyring = _keyring()
    if keyring is None:
        return ""
    try:
        return (keyring.get_password(KEYCHAIN_SERVICE, _keychain_user(provider)) or "").strip()
    except Exception:  # noqa: BLE001 - no keychain backend, or a locked one: as if none were kept
        return ""


def remember_api_key(provider: str, key: str) -> None:
    """Keep a provider's API key in the operating system's keychain (and use it this session), so later sessions find
    it without its being typed again. Needs the ``keyring`` package (``pip install keyring``); without it, nothing is
    kept and a SpecificationError says so. The key is never written anywhere else."""
    key = str(key or "").strip()
    if not key:
        raise SpecificationError("give the key to remember")
    keyring = _keyring()
    if keyring is None:
        raise SpecificationError("remembering a key needs the keyring package (pip install keyring), which keeps it in "
                                 "the operating system's keychain; without it the key is kept for this session only")
    try:
        keyring.set_password(KEYCHAIN_SERVICE, _keychain_user(provider), key)
    except Exception as exc:  # noqa: BLE001 - the backend's own error, without the key
        raise SpecificationError(_redact_secrets(f"the keychain did not keep the key: {exc}", values=(key,))) from None
    set_api_key(provider, key)


def forget_api_key(provider: str) -> None:
    """Forget a provider's API key: this session's, and the one kept in the keychain (if any)."""
    set_api_key(provider, None)
    keyring = _keyring()
    if keyring is None:
        return
    try:
        keyring.delete_password(KEYCHAIN_SERVICE, _keychain_user(provider))
    except Exception:  # noqa: BLE001 - none was kept
        pass


def key_remembered(provider: str) -> bool:
    """Whether the keychain holds a key for ``provider``."""
    return bool(_keychain_get(provider))


# -- the cache ---------------------------------------------------------------------------------------------------------

_TTL = {"search": 24 * 3600.0, "metadata": 7 * 24 * 3600.0}
_ENABLED = {"on": True}
_LIMIT = {"bytes": 64 * 1024 * 1024}  # the cache's size on disk; the oldest entries go when it is larger
SECRETS = ("api_key", "apikey", "token", "access_token", "subscription-key", "key_id", "password")


def configure_cache(*, search_ttl: float | None = None, metadata_ttl: float | None = None, enabled: bool | None = None,
                    max_bytes: int | None = None) -> dict[str, Any]:
    """Change how long searches and metadata are kept (seconds), how large the cache may grow on disk (``max_bytes``,
    64 MiB at first: the oldest entries go beyond it), or turn the cache off; returns the settings."""
    if max_bytes is not None:
        if int(max_bytes) < 0:
            raise SpecificationError("max_bytes is 0 or more")
        _LIMIT["bytes"] = int(max_bytes)
        _prune()
    if search_ttl is not None:
        _TTL["search"] = float(search_ttl)
    if metadata_ttl is not None:
        _TTL["metadata"] = float(metadata_ttl)
    if enabled is not None:
        _ENABLED["on"] = bool(enabled)
    return {"search_ttl": _TTL["search"], "metadata_ttl": _TTL["metadata"], "enabled": _ENABLED["on"], "folder": str(cache_dir()),
            "max_bytes": _LIMIT["bytes"]}


def cache_size() -> int:
    """The bytes the cache takes on disk."""
    folder = cache_dir()
    total = 0
    for path in folder.glob("*.json") if folder.exists() else ():
        try:
            total += path.stat().st_size
        except OSError:
            pass
    return total


def _prune() -> None:
    """Remove the oldest entries until the cache is within its size."""
    folder = cache_dir()
    if not folder.exists():
        return
    entries = []
    for path in folder.glob("*.json"):
        try:
            st = path.stat()
        except OSError:
            continue
        entries.append((st.st_mtime, st.st_size, path))
    total = sum(size for _, size, _ in entries)
    for _, size, path in sorted(entries, key=lambda e: e[0]):
        if total <= _LIMIT["bytes"]:
            break
        try:
            path.unlink()
            total -= size
        except OSError:
            pass


def cache_dir() -> Path:
    """Where searches and metadata are kept: ``cache/connectors`` in ``~/.pymetrix`` (or ``$PYMETRIX_HOME``)."""
    base = os.environ.get("PYMETRIX_HOME") or os.path.join(Path.home(), ".pymetrix")
    return Path(base) / "cache" / "connectors"


def redact(url: str, secrets: Iterable[str] = ()) -> str:
    """The URL with every credential parameter taken out (what the cache keeps and errors show)."""
    names = {s.lower() for s in (*SECRETS, *secrets)}
    parts = urllib.parse.urlsplit(url)
    query = [(k, v) for k, v in urllib.parse.parse_qsl(parts.query, keep_blank_values=True) if k.lower() not in names]
    return urllib.parse.urlunsplit(parts._replace(query=urllib.parse.urlencode(query)))


_CREDENTIAL_ENV = re.compile(r"(API_?KEY|TOKEN|SECRET|PASSWORD)$", re.IGNORECASE)


def _known_secrets(values: Iterable[str] = ()) -> list[str]:
    """Credential values to hide wherever they turn up: those given, the API keys given this session, and the values of
    environment variables named like a credential (``FRED_API_KEY``, ``..._TOKEN``); longest first."""
    found = {str(v).strip() for v in (*values, *_KEYS.values()) if v and len(str(v).strip()) > 3}
    found |= {v.strip() for k, v in os.environ.items() if _CREDENTIAL_ENV.search(k) and len(v.strip()) >= 8}
    return sorted(found, key=len, reverse=True)


def _redact_secrets(text: str, secrets: Iterable[str] = (), values: Iterable[str] = ()) -> str:
    """``text`` (an error message, a warning, a log or a report) with every credential replaced by ``***``: query
    parameters and keyword arguments named like one (``api_key=...``, ``"token": "..."``), Authorization header values
    and bearer tokens, and the values themselves wherever they stand (see ``_known_secrets``). The one redaction used
    by the connectors' errors, their cache and problem reports."""
    if not text:
        return text
    names = "|".join(re.escape(n) for n in sorted({*SECRETS, *secrets}, key=len, reverse=True))
    text = re.sub(rf"(?i)((?<![A-Za-z0-9_])(?:{names})\s*=\s*)(['\"]?)(?!None\b|\*\*\*)[^&\s)'\",;]+\2", r"\1\2***\2", text)
    text = re.sub(rf"(?i)(['\"](?:{names})['\"]\s*:\s*)(['\"])(?!\*\*\*)[^'\"]+\2", r"\1\2***\2", text)
    text = re.sub(r"(?i)(authorization['\"]?\s*[:=]\s*['\"]?)(?:(bearer|token|basic|key)\s+)?(?!\*\*\*)[^\s'\",;]+",
                  lambda m: m.group(1) + (f"{m.group(2)} " if m.group(2) else "") + "***", text)
    text = re.sub(r"(?i)\b(bearer)\s+(?!\*\*\*)[A-Za-z0-9._~+/=-]{8,}", r"\1 ***", text)
    for value in _known_secrets(values):
        text = text.replace(value, "***")
    return text


def _entry_path(provider: str, request: str) -> Path:
    digest = hashlib.sha256(request.encode("utf-8")).hexdigest()[:40]
    return cache_dir() / f"{re.sub(r'[^a-z0-9]+', '_', provider.lower())}-{digest}.json"


def _url_secrets(url: str, secrets: Iterable[str] = ()) -> list[str]:
    """The values of the URL's credential parameters."""
    names = {n.lower() for n in (*SECRETS, *secrets)}
    return [v for k, v in urllib.parse.parse_qsl(urllib.parse.urlsplit(url).query) if k.lower() in names]


def _same_kind(exc: ConnectionError, message: str) -> ConnectionError:
    """An error of ``exc``'s own type (``DownloadTooLarge``, say) with another message; a plain ``ConnectionError``
    where that type cannot be made from a message alone."""
    try:
        made = type(exc)(message)
    except Exception:  # noqa: BLE001 - a constructor that wants more than a message
        return ConnectionError(message)
    return made if isinstance(made, ConnectionError) else ConnectionError(message)


def _cached_fetch(provider: str, url: str, kind: str, *, refresh: bool, transport: Callable[[str], bytes],
                  secrets: Iterable[str] = ()) -> bytes:
    secrets = tuple(secrets)
    request = redact(url, secrets)
    path = _entry_path(provider, request)
    ttl = _TTL.get(kind, _TTL["metadata"])
    if _ENABLED["on"] and not refresh and path.exists():
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
            if entry.get("request") == request and time.time() - float(entry["stored"]) < ttl:
                return entry["body"].encode("utf-8")
        except (OSError, ValueError, KeyError, TypeError):
            pass  # unreadable: ask again
    try:
        body = transport(url)
    except ConnectionError as exc:  # its message may hold the URL: never with the key
        raise _same_kind(exc, _redact_secrets(str(exc), secrets, _url_secrets(url, secrets))) from None
    if _ENABLED["on"]:
        text = body.decode("utf-8", "replace")
        for value in _known_secrets(_url_secrets(url, secrets)):  # an answer that echoes the key
            text = text.replace(value, "***")
        entry = {"provider": provider, "kind": kind, "request": request, "stored": time.time(),
                 "stored_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "ttl": ttl, "body": text}
        stored = json.dumps(entry)
        try:
            if len(stored.encode("utf-8")) > _LIMIT["bytes"]:  # larger than the whole cache: not kept (keeping it would
                path.unlink(missing_ok=True)  # push out every other entry, and then itself); nor an older answer to it
                return body
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(stored, encoding="utf-8")
            os.replace(tmp, path)
            _prune()
        except OSError:
            pass  # a cache that cannot be written is only slower
    return body


def cache_entries(provider: str | None = None) -> list[dict[str, Any]]:
    """What is kept: each request (without credentials), its provider, kind, when it was stored and whether it has
    expired."""
    out = []
    folder = cache_dir()
    for path in sorted(folder.glob("*.json")) if folder.exists() else ():
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if provider and entry.get("provider") != provider.lower():
            continue
        age = time.time() - float(entry.get("stored", 0))
        out.append({"provider": entry.get("provider"), "kind": entry.get("kind"), "request": entry.get("request"),
                    "stored_at": entry.get("stored_at"), "expired": age >= _TTL.get(entry.get("kind", ""), _TTL["metadata"]),
                    "file": str(path)})
    return out


def clear_cache(provider: str | None = None) -> int:
    """Forget what is kept (one provider's, or all), on disk and the catalogues' answers remembered this session
    (``pymetrix.catalogues``); returns how many entries went."""
    from . import catalogues

    gone = catalogues._forget(provider)
    for entry in cache_entries(provider):
        try:
            Path(entry["file"]).unlink()
            gone += 1
        except OSError:
            pass
    return gone


def _fetcher(provider: str, searcher: Any, refresh: bool) -> Fetch:
    def default_transport(url: str) -> bytes:
        from .ext import connectors as ext

        return ext._get(url)

    transport = getattr(searcher, "transport", None) or default_transport
    secrets = tuple(getattr(searcher, "secrets", ()))

    def fetch(url: str, kind: str = "metadata") -> bytes:
        from .models.source_files import refuse_outside_read

        refuse_outside_read(provider)  # opening a project that is not trusted: the provider is not asked
        return _cached_fetch(provider, url, kind, refresh=refresh, transport=transport, secrets=secrets)

    return fetch


# -- the API -----------------------------------------------------------------------------------------------------------


def search(provider: str, text: str, *, limit: int = 50, source: str = "", refresh: bool = False) -> list[SeriesInfo]:
    """Series (or, for SDMX, dataflows) whose title or code match ``text``, best first, at most ``limit``.

    ``source`` narrows where to look: the SDMX provider (ECB, ESTAT, OECD, IMF, BIS or one registered), the World
    Bank source ("2", the World Development Indicators, by default; "all" for every indicator). ``refresh`` asks the
    provider again rather than using what was kept."""
    if not str(text).strip():
        raise SpecificationError("give words to search for, e.g. unemployment rate")
    if int(limit) < 1:
        raise SpecificationError("limit is at least 1")
    key = provider.strip().lower()
    searcher = _searcher(key)
    return list(searcher.search(str(text).strip(), fetch=_fetcher(key, searcher, refresh), limit=int(limit), source=source))


def browse(provider: str, path: str = "", *, refresh: bool = False) -> Listing:
    """What is at ``path`` ("" for the top): the places under it and the series in it. FRED: category IDs; World
    Bank: ``sources``, ``source/2``, ``topics``, ``topic/3``, ``countries``; SDMX: a provider, then its dataflows."""
    key = provider.strip().lower()
    searcher = _searcher(key)
    return searcher.browse(str(path).strip().strip("/"), fetch=_fetcher(key, searcher, refresh))


def structure(provider: str, code: str, *, refresh: bool = False) -> Structure:
    """The dimensions (and their codes) of a dataflow, for writing series keys: ``structure("sdmx", "ECB/EXR")``."""
    key = provider.strip().lower()
    searcher = _searcher(key)
    if not hasattr(searcher, "structure"):
        raise NotFoundError(f"the {key} connector has no data structures (its codes are whole series IDs)")
    return searcher.structure(str(code).strip().strip("/"), fetch=_fetcher(key, searcher, refresh))


def to_frame(found: Iterable[SeriesInfo]) -> Any:
    """Search results as a table (one row per series), for a quick look or a notebook."""
    import pandas as pd

    rows = [{"code": s.code, "title": s.title, "frequency": s.frequency, "units": s.units, "start": s.start, "end": s.end,
             "last_updated": s.last_updated, "address": s.address} for s in found]
    return pd.DataFrame(rows, columns=["code", "title", "frequency", "units", "start", "end", "last_updated", "address"])


def _words(text: str) -> list[str]:
    return [w for w in re.split(r"\W+", text.lower()) if w]


def rank(items: Iterable[Any], text: str, fields: Callable[[Any], tuple[str, str]], limit: int) -> list[Any]:
    """Items whose (title and code, notes) hold every word of ``text``: those matching in the title or code first, then
    in the notes; the provider's order within each. For searchers that filter a list locally (World Bank, SDMX)."""
    words = _words(text)
    first, second = [], []
    for item in items:
        head, notes = fields(item)
        head_l = head.lower()
        if all(w in head_l for w in words):
            first.append(item)
        elif all(w in head_l or w in notes.lower() for w in words):
            second.append(item)
    return (first + second)[:limit]

