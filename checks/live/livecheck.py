"""The live provider checks' machinery: what a check is, how one is run and recorded, the assertions the checks make,
and the summary table the workflow writes (.github/workflows/live-providers.yml, docs/releasing.md).

Nothing here touches the network on import or in its own logic: the checks in ``providers.py`` do, through pymetrix's
public API, and only when ``run.py`` runs them (the weekly workflow). tests/test_live_checks.py tests this module with
fake results and fake responses, offline, in the normal suite. This folder is outside pytest's ``testpaths`` on
purpose: the normal test run never collects it.
"""

from __future__ import annotations

import io
import json
import math
import os
import re
import time
import urllib.error
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

OK, FAILED, SKIPPED = "ok", "failed", "skipped"
HEAD_BYTES = 1024  # how much of each response is kept for diagnosis
MESSAGE_CHARS = 400  # a result's message, cut to this in the table
# errors worth one more try after a pause (a provider busy for a moment); an assertion that fails is never retried
TRANSIENT = (ConnectionError, TimeoutError, OSError)
SECRET_VARIABLES = ("FRED_API_KEY",)


class CheckFailed(AssertionError):
    """A provider answered, but not as pymetrix expects: the shape, frequency, values or metadata changed."""


class CheckSkipped(Exception):
    """A check that cannot run here (a key that is not set): reported as skipped, never as failed."""


@dataclass(frozen=True)
class Check:
    """One live check: ``run()`` makes a request or two through pymetrix's public API and returns a short message on
    success; it raises ``CheckFailed`` (or any error) when the provider's answer is not as expected. ``needs`` names
    environment variables (a repository secret) without which the check is skipped."""

    group: str  # the workflow's matrix entry that runs it (one provider, or a few that belong together)
    provider: str
    name: str
    run: Callable[[], str]
    needs: tuple[str, ...] = ()


@dataclass
class Result:
    group: str
    provider: str
    check: str
    status: str
    message: str = ""
    seconds: float = 0.0
    responses: list[dict[str, Any]] = field(default_factory=list)  # url, status, head (text), for a failed check

    def to_json(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> Result:
        return cls(**{k: data[k] for k in ("group", "provider", "check", "status")},
                   message=str(data.get("message", "")), seconds=float(data.get("seconds", 0.0)),
                   responses=list(data.get("responses", [])))


# -- secrets ------------------------------------------------------------------------------------------------------------


def secret_values(names: Iterable[str] = SECRET_VARIABLES) -> list[str]:
    return [v for v in (os.environ.get(n, "") for n in names) if len(v) >= 4]


def redact(text: str, values: Iterable[str] | None = None) -> str:
    """``text`` with any secret's value, and any ``api_key=...``-like query parameter, replaced by ***."""
    out = str(text)
    for value in sorted(secret_values() if values is None else values, key=len, reverse=True):
        if value:
            out = out.replace(value, "***")
    return re.sub(r"(?i)\b(api_key|apikey|token|access_token|key)=[^&\s'\"]+", r"\1=***", out)


# -- recording the responses --------------------------------------------------------------------------------------------


class Recorder:
    """Keeps the first ``HEAD_BYTES`` of every response a check's requests get (and an HTTP error's status and body), so
    a failed check can be diagnosed from the workflow's artifact. ``record`` is called by the patched transport."""

    def __init__(self, head: int = HEAD_BYTES) -> None:
        self.head = head
        self.responses: list[dict[str, Any]] = []

    def record(self, url: str, status: int | str, body: bytes) -> None:
        text = body[: self.head].decode("utf-8", "replace")
        self.responses.append({"url": redact(url), "status": status, "bytes": len(body), "head": redact(text)})

    def clear(self) -> None:
        self.responses = []

    @contextmanager
    def patched(self, module: Any = None):
        """Wrap pymetrix's one web transport (``pymetrix.ext.connectors.open_web`` and ``read_limited``, which every
        bundled connector uses) to record what comes back; the requests themselves are unchanged."""
        if module is None:
            from pymetrix.ext import connectors as module
        original_read, original_open = module.read_limited, module.open_web
        recorder = self

        def read_limited(response: Any, url: str, limit: int | None = None) -> bytes:
            body = original_read(response, url, limit)
            recorder.record(url, getattr(response, "status", 200), body)
            return body

        def open_web(request: Any, *args: Any, **kwargs: Any) -> Any:
            try:
                return original_open(request, *args, **kwargs)
            except urllib.error.HTTPError as exc:
                body = exc.read() or b""
                recorder.record(request.full_url, exc.code, body)
                raise urllib.error.HTTPError(exc.url, exc.code, exc.msg, exc.hdrs, io.BytesIO(body)) from None

        module.read_limited, module.open_web = read_limited, open_web
        try:
            yield self
        finally:
            module.read_limited, module.open_web = original_read, original_open


# -- running ------------------------------------------------------------------------------------------------------------


def _message(exc: BaseException) -> str:
    text = str(exc) or type(exc).__name__
    text = text if isinstance(exc, CheckFailed) else f"{type(exc).__name__}: {text}"
    return redact(" ".join(text.split()))


def run_check(check: Check, recorder: Recorder | None = None, *, retries: int = 1, pause: float = 30.0,
              sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic) -> Result:
    """Run one check: ok with its message, skipped when a variable it needs is not set (or it says so), failed with the
    error's message otherwise. A transient error (a connection refused or timed out) is tried again after ``pause``."""
    missing = [n for n in check.needs if not os.environ.get(n)]
    if missing:
        return Result(check.group, check.provider, check.name, SKIPPED,
                      f"{', '.join(missing)} is not set (a repository secret); skipped")
    started = clock()
    attempt = 0
    while True:
        if recorder is not None:
            recorder.clear()
        try:
            message = check.run() or ""
            status = OK
        except CheckSkipped as exc:
            status, message = SKIPPED, _message(exc)
        except CheckFailed as exc:
            status, message = FAILED, _message(exc)
        except TRANSIENT as exc:
            if attempt < retries:
                attempt += 1
                sleep(pause)
                continue
            status, message = FAILED, _message(exc)
        except Exception as exc:  # noqa: BLE001  (a provider's change can surface as any error in the reader)
            status, message = FAILED, _message(exc)
        break
    if attempt:
        message = f"{message} (after {attempt} retr{'y' if attempt == 1 else 'ies'})"
    kept = list(recorder.responses) if recorder is not None and status == FAILED else []
    return Result(check.group, check.provider, check.name, status, message, round(clock() - started, 2), kept)


def run_group(checks: Sequence[Check], group: str, *, recorder: Recorder | None = None, between: float = 1.0,
              sleep: Callable[[float], None] = time.sleep, **kw: Any) -> list[Result]:
    """Every check of ``group``, in order, with a short pause between them (politeness)."""
    chosen = [c for c in checks if c.group == group]
    if not chosen:
        raise ValueError(f"no checks in group {group!r}; groups: {', '.join(groups(checks))}")
    out = []
    for i, check in enumerate(chosen):
        if i and between > 0:
            sleep(between)
        out.append(run_check(check, recorder, sleep=sleep, **kw))
    return out


def groups(checks: Iterable[Check]) -> list[str]:
    seen: dict[str, None] = {}
    for c in checks:
        seen.setdefault(c.group, None)
    return list(seen)


# -- results on disk and the summary ------------------------------------------------------------------------------------


def write_results(results: Sequence[Result], path: str | os.PathLike[str]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([r.to_json() for r in results], indent=1), encoding="utf-8")
    return path


def read_results(paths: Iterable[str | os.PathLike[str]]) -> list[Result]:
    out: list[Result] = []
    for p in paths:
        out += [Result.from_json(d) for d in json.loads(Path(p).read_text(encoding="utf-8"))]
    return out


def write_responses(results: Sequence[Result], folder: str | os.PathLike[str]) -> list[Path]:
    """Each failed check's recorded responses as text files (URL, status, size, then the response's first KB)."""
    folder = Path(folder)
    written = []
    for r in results:
        if r.status != FAILED:
            continue
        folder.mkdir(parents=True, exist_ok=True)
        stem = re.sub(r"[^A-Za-z0-9]+", "-", f"{r.group}-{r.provider}-{r.check}").strip("-").lower()
        if not r.responses:
            path = folder / f"{stem}.txt"
            path.write_text(f"{r.provider}: {r.check}\n{r.message}\n(no response was received)\n", encoding="utf-8")
            written.append(path)
        for i, resp in enumerate(r.responses, 1):
            path = folder / f"{stem}-{i}.txt"
            path.write_text(f"URL: {resp.get('url', '')}\nStatus: {resp.get('status', '')}\nBytes: {resp.get('bytes', '')}\n"
                            f"Check: {r.provider}: {r.check}\nMessage: {r.message}\n\n{resp.get('head', '')}\n", encoding="utf-8")
            written.append(path)
    return written


def _cell(text: Any, limit: int = MESSAGE_CHARS) -> str:
    text = " ".join(str(text).split())
    if len(text) > limit:
        text = text[: limit - 1] + "…"
    return text.replace("|", "\\|")


_MARK = {OK: "✅ ok", FAILED: "❌ failed", SKIPPED: "⏭️ skipped"}


def summary_table(results: Sequence[Result], title: str = "Live provider checks") -> str:
    """A Markdown table of the results (provider, check, ok/failed/skipped, message), failures first, with a count."""
    counts = {s: sum(r.status == s for r in results) for s in (OK, FAILED, SKIPPED)}
    order = {FAILED: 0, SKIPPED: 1, OK: 2}
    rows = sorted(results, key=lambda r: (order.get(r.status, 3), r.group, r.provider, r.check))
    lines = [f"## {title}", "",
             f"{counts[OK]} ok, {counts[FAILED]} failed, {counts[SKIPPED]} skipped", ""]
    if not results:
        return "\n".join(lines + ["No checks ran.", ""])
    lines += ["| Provider | Check | Result | Message |", "| --- | --- | --- | --- |"]
    for r in rows:
        lines.append(f"| {_cell(r.provider, 80)} | {_cell(r.check, 120)} | {_MARK.get(r.status, _cell(r.status))} | {_cell(r.message)} |")
    return "\n".join(lines) + "\n"


def write_summary(results: Sequence[Result], path: str | os.PathLike[str] | None = None, **kw: Any) -> str:
    """Append the table to ``path`` (default: $GITHUB_STEP_SUMMARY, when set) and return it."""
    table = summary_table(results, **kw)
    path = path or os.environ.get("GITHUB_STEP_SUMMARY")
    if path:
        with open(path, "a", encoding="utf-8") as f:
            f.write(table + "\n")
    return table


def missing_groups(results: Iterable[Result], expected: Iterable[str]) -> list[Result]:
    """A failed result for each expected group with no results at all (its job stopped before writing them: the
    install failed, or it timed out), so the table shows it."""
    seen = {r.group for r in results}
    return [Result(g, g, "the group's checks", FAILED, "no results: the job stopped before its checks finished (see its log)")
            for g in expected if g not in seen]


def failed(results: Iterable[Result]) -> bool:
    return any(r.status == FAILED for r in results)


# -- the assertions the checks make -------------------------------------------------------------------------------------


def expect(condition: Any, message: str) -> None:
    if not condition:
        raise CheckFailed(message)


def _freq_name(index: Any) -> str:
    freq = getattr(index, "freqstr", None) or ""
    return str(freq)


def expect_frequency(index: Any, freq: str, what: str = "the series") -> None:
    """``freq`` is the start of the period index's frequency: "Y" (also "A"), "Q", "M", "W", "D" (also "B")."""
    got = _freq_name(index).upper()
    wanted = {"Y": ("Y", "A"), "A": ("Y", "A"), "D": ("D", "B")}.get(freq.upper(), (freq.upper(),))
    expect(got.startswith(wanted), f"{what}: frequency {got or 'none'}, expected {freq}")


def expect_values(values: Iterable[Any], low: float, high: float, *, min_count: int = 1, what: str = "the series") -> list[float]:
    """At least ``min_count`` values that are numbers, every one of them between ``low`` and ``high``."""
    found = []
    for v in values:
        try:
            x = float(v)
        except (TypeError, ValueError):
            raise CheckFailed(f"{what}: {v!r} is not a number") from None
        if not math.isnan(x):
            found.append(x)
    expect(len(found) >= min_count, f"{what}: {len(found)} values, expected at least {min_count}")
    outside = [x for x in found if not low <= x <= high]
    expect(not outside, f"{what}: {len(outside)} value(s) outside [{low:g}, {high:g}], e.g. {outside[0] if outside else ''!r}")
    return found


def expect_fields(obj: Any, fields: Iterable[str], what: str) -> None:
    """Each attribute in ``fields`` is present and not empty."""
    empty = [f for f in fields if not str(getattr(obj, f, "") or "").strip()]
    expect(not empty, f"{what}: empty metadata {', '.join(empty)}")


def expect_series(data: Any, *, freq: str, low: float, high: float, min_obs: int = 1, names: Sequence[str] | None = None,
                  fields: Sequence[str] = ("label", "source"), last_after: str | None = None) -> str:
    """A time-series Dataset: the names expected (when given), the frequency, at least ``min_obs`` values per series all
    in [low, high], the variables' metadata fields filled, and (``last_after``) data later than that period."""
    expect(getattr(data, "kind", None) == "time_series", f"expected a time series, got {getattr(data, 'kind', type(data).__name__)}")
    got = list(data.names)
    if names is not None:
        expect(sorted(got) == sorted(names), f"series {got}, expected {list(names)}")
    expect(got, "no series")
    index = data.frame.index
    expect_frequency(index, freq)
    for name in got:
        expect_values(data.frame[name], low, high, min_count=min_obs, what=name)
        expect_fields(data.variables[name], fields, name)
    if last_after is not None:
        last = data.frame.dropna(how="all").index.max()
        expect(str(last) > last_after, f"the last period is {last}, expected later than {last_after}")
    return f"{', '.join(got)}: {len(index)} periods ({index.min()} to {index.max()}), {_freq_name(index)}"


def expect_panel(data: Any, *, entities: Sequence[str], freq: str, low: float, high: float, min_obs: int = 1,
                 fields: Sequence[str] = ("label", "source")) -> str:
    """A panel Dataset with (at least) these entities, the time index's frequency, and values in [low, high]."""
    expect(getattr(data, "kind", None) == "panel", f"expected a panel, got {getattr(data, 'kind', type(data).__name__)}")
    index = data.frame.index
    found = {str(e) for e in index.get_level_values(0).unique()}
    missing = [e for e in entities if e not in found]
    expect(not missing, f"entities {sorted(found)}: missing {missing}")
    expect_frequency(index.get_level_values(-1), freq)
    for name in data.names:
        expect_values(data.frame[name], low, high, min_count=min_obs, what=name)
        expect_fields(data.variables[name], fields, name)
    return f"{', '.join(data.names)}: {len(found)} entities, {len(index)} rows"


def expect_found(items: Iterable[Any], code: str, what: str, *, attr: str = "code") -> Any:
    """The item whose ``code`` is ``code`` (case-insensitive) among ``items`` (a search's or a browse's)."""
    items = list(items)
    for item in items:
        if str(getattr(item, attr, "")).upper() == code.upper():
            return item
    shown = ", ".join(str(getattr(i, attr, "")) for i in items[:8])
    raise CheckFailed(f"{what}: {code} not among {len(items)} found ({shown}{', …' if len(items) > 8 else ''})")


def expect_dimensions(dimensions: Sequence[Any], required: Iterable[str], *, min_count: int = 1, what: str = "the structure") -> str:
    """A structure's dimensions: at least ``min_count``, including ``required`` (case-insensitive), each of those with
    codes to choose from."""
    ids = {str(getattr(d, "id", "")).upper(): d for d in dimensions}
    expect(len(ids) >= min_count, f"{what}: {len(ids)} dimensions, expected at least {min_count}")
    missing = [r for r in required if r.upper() not in ids]
    expect(not missing, f"{what}: no dimension {', '.join(missing)} (has {', '.join(ids) or 'none'})")
    codeless = [r for r in required if not getattr(ids[r.upper()], "codes", ())]
    expect(not codeless, f"{what}: no codes for {', '.join(codeless)}")
    return f"{len(ids)} dimensions ({', '.join(ids)})"


@contextmanager
def offline_cache(folder: str | os.PathLike[str] | None = None):
    """pymetrix's caches off, and its home (where any cache would be) in ``folder``: every check asks the provider."""
    from pymetrix import connectors

    if folder is not None:
        os.environ["PYMETRIX_HOME"] = str(folder)
    before = connectors.configure_cache()["enabled"]
    connectors.configure_cache(enabled=False)
    try:
        yield
    finally:
        connectors.configure_cache(enabled=before)
