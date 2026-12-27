"""Usage summary: a local count of which commands and dialogs were used, kept on this computer only.

    import pymetrix

    pymetrix.count_usage(True)      # count in this Python process (the app counts unless switched off)
    pymetrix.usage_summary()        # the counts, as a dict
    pymetrix.clear_usage()          # forget them

**Nothing is sent anywhere.** The counts are kept in ``usage.json`` in the pymetrix folder (``~/.pymetrix``, or
``$PYMETRIX_HOME``) and leave the computer only if a reviewer ticks **Usage summary** in a problem report
(``pymetrix.report_problem(include={"usage", ...})``) and emails that report themselves.

What is counted, per command or dialog (its stable ID, e.g. ``pymetrix:fit_equation``, or a recorded call's,
e.g. ``pymetrix:equation.fit``; plugins' too): how often it ran, succeeded, failed (by the error's **type** only,
e.g. ``SpecificationError``) and was cancelled, and its total and longest time in seconds. Also: the sessions started
and the interface (``app``, ``python``), the pymetrix versions seen, the first and last day used (dates only), the
plugins loaded (names and versions), the data frequencies used (``Q``, ``M``...), the kinds of window opened
(``Dataset``, ``FittedEquation``...), and how often steps were undone and projects opened and saved.

What is **never** recorded: names of series, datasets, objects, columns or files, values, formulas or equations,
paths, messages, or anything typed.

Counting is on in the desktop app unless switched off (Help → Usage summary…, **Count usage**, kept with the app's
preferences) and off in Python, scripts, notebooks and tests unless ``count_usage(True)`` is called. The environment
variable ``PYMETRIX_USAGE`` sets the default: ``0`` keeps it off in the app too, ``1`` turns it on in Python.
Counts are gathered in memory and written at most every ``FLUSH_SECONDS`` and when Python exits, atomically,
merged with what other pymetrix windows wrote meanwhile. Counting never stops the work: a problem with the file
switches it off for the rest of the run.

None of these functions is a step of a session: they are not recorded.
"""

from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path
from typing import Any

from ._version import __version__
from ._maturity import maturity

__all__ = ["clear_usage", "count_usage", "counting", "usage_file", "usage_summary"]

SCHEMA = "pymetrix-usage"
SCHEMA_VERSION = 1
FILE_NAME = "usage.json"
ENV = "PYMETRIX_USAGE"
FLUSH_SECONDS = 30.0  # pending counts are written at most this often (and at exit)
OBSERVER = "usage"  # its name in the "observers" registry
_ID = re.compile(r"^[A-Za-z0-9_.\-]{1,80}:[A-Za-z0-9_.\-]{1,120}$")  # a registered ID: never free text
_TYPE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,79}$")  # an exception's class name
_ERROR_PREFIX = re.compile(r"^([A-Za-z_][A-Za-z0-9_]{0,79}(?:Error|Exception|Warning|Interrupt|Exit))\b")
_FREQ = re.compile(r"^[A-Z]{1,4}$")

_lock = threading.RLock()
_enabled: bool | None = None  # None: not decided in this process (the default applies)
_broken = False  # the file could not be read or written: counting stopped for this run
_pending: dict[str, Any] = {}
_last_flush = 0.0
_at_exit = False
_session_noted = False


# --- where and whether -----------------------------------------------------------------------------------------------

def usage_file() -> Path:
    """The file the counts are kept in: ``usage.json`` in ``~/.pymetrix`` (or ``$PYMETRIX_HOME``)."""
    base = os.environ.get("PYMETRIX_HOME") or os.path.join(Path.home(), ".pymetrix")
    return Path(base) / FILE_NAME


def _env_default() -> bool | None:
    value = os.environ.get(ENV, "").strip().lower()
    if value in ("0", "off", "false", "no"):
        return False
    if value in ("1", "on", "true", "yes"):
        return True
    return None


def counting() -> bool:
    """Whether usage is being counted in this process."""
    return bool(_enabled) and not _broken


@maturity("beta")
def count_usage(on: bool = True, *, interface: str = "python") -> bool:
    """Count usage in this process (``on``), or stop (``False``, what is pending is written first); returns whether
    it was counting before. ``interface`` names who counts (the app passes ``"app"``). The desktop app's own setting
    is **Help → Usage summary… → Count usage**. Not a step of the session."""
    global _enabled, _at_exit, _session_noted
    before = counting()
    with _lock:
        if not on:
            if before:
                flush()
            _enabled = False
            _observe(False)
            return before
        _enabled = True
        _observe(True)
        if not _at_exit:
            import atexit

            atexit.register(_flush_at_exit)
            _at_exit = True
        if not _session_noted:
            _session_noted = True
            _add(["sessions"], 1)
            _add(["interfaces", _clean_word(interface) or "python"], 1)
            _add(["versions", __version__], 1)
            _touch_day()
            _note_plugins()
    return before


def start_app(enabled: bool = True) -> bool:
    """The desktop app at start: count unless its setting (``enabled``) or ``PYMETRIX_USAGE=0`` says not."""
    if not enabled or _env_default() is False:
        return False
    try:
        count_usage(True, interface="app")
    except Exception:  # noqa: BLE001 - counting must never stop the app starting
        _disable()
        return False
    return counting()


def start_from_environment() -> None:
    """``PYMETRIX_USAGE=1``: count in Python from the import of pymetrix."""
    if _env_default() is True and _enabled is None:
        try:
            count_usage(True)
        except Exception:  # noqa: BLE001
            _disable()


def _disable() -> None:
    global _broken
    _broken = True
    try:
        _observe(False)
    except Exception:  # noqa: BLE001
        pass


# --- the observer ----------------------------------------------------------------------------------------------------

def _observe(on: bool) -> None:
    from .commands.events import SessionObserver
    from .plugins import CORE, register, registry

    reg = registry("observers")
    present = [k for k, e in reg._entries.items() if getattr(e.obj, "handle", None) is _handle]
    if on and not present:
        register("observers", SessionObserver(OBSERVER, _handle, records=False), name=OBSERVER, plugin=CORE)
    elif not on:
        for key in present:
            del reg._entries[key]


def _handle(event: Any) -> None:
    """A session event (``pymetrix.commands.events``): counted, never raising into the work."""
    if not counting():
        return
    try:
        _count(event)
        if time.monotonic() - _last_flush >= FLUSH_SECONDS:
            flush()
    except Exception:  # noqa: BLE001 - counting must never stop the work it counts
        _disable()


def _count(event: Any) -> None:
    kind = event.kind
    if kind in ("undone", "opened", "saving", "removed"):
        _add(["events", {"saving": "saved"}.get(kind, kind)], 1)
        return
    if getattr(event, "during", "work") != "work":  # recalculation and a project's replay: not the user's own steps
        return
    _touch_day()
    if kind == "cancelled":
        key = _command_key_of_class((getattr(event, "detail", None) or {}).get("command", ""))
        _add(["commands", key, "count"], 1)
        _add(["commands", key, "cancelled"], 1)
        return
    if kind not in ("step", "failed"):
        return
    if (getattr(event, "detail", None) or {}).get("deferred"):  # added without running (Compute runs it later)
        return
    session = event.session
    for record in event.records:
        key = _command_key(record)
        seconds = round(float(getattr(record, "seconds", 0.0) or 0.0), 3)
        _add(["commands", key, "count"], 1)
        if record.ok:
            _add(["commands", key, "ok"], 1)
        else:
            _add(["commands", key, "failed"], 1)
            _add(["commands", key, "errors", _error_type(record)], 1)
        _add(["commands", key, "seconds"], seconds)
        _max(["commands", key, "max_seconds"], seconds)
        for freq in _frequencies(session, getattr(record, "reads", {}) or {}):
            _add(["frequencies", freq], 1)


def note_view(kind: str) -> None:
    """A window opened on an object of ``kind`` (its type's name, e.g. ``FittedEquation``): the app tells this."""
    if not counting():
        return
    try:
        word = _clean_word(kind)
        if word:
            _add(["views", word], 1)
    except Exception:  # noqa: BLE001
        _disable()


def _command_key(record: Any) -> str:
    command = getattr(record, "command", None)
    if type(command).__name__ == "Call":
        function = getattr(command, "function", "")
        from .calls import API_CALLS

        return function if isinstance(function, str) and _ID.match(function) and function in API_CALLS else "other"
    cid = getattr(type(command), "command_id", "") or ""
    if isinstance(cid, str) and _ID.match(cid):
        return cid
    return _command_key_of_class(type(command).__name__)


def _command_key_of_class(name: str) -> str:
    from .commands.registry import COMMANDS

    info = COMMANDS.get(name) if isinstance(name, str) else None
    cid = getattr(info, "id", "") if info is not None else ""
    if not cid and info is not None:
        cid = getattr(info.cls, "command_id", "")
    return cid if isinstance(cid, str) and _ID.match(cid) else "other"


def _error_type(record: Any) -> str:
    """The failure's exception type: the error being handled now (the session tells observers from its handler), or
    for typed code that recorded only its message, a type name the message starts with. Never the message."""
    exc = sys.exc_info()[1]
    if exc is not None:
        name = type(exc).__name__
        return name if _TYPE.match(name) else "Exception"
    match = _ERROR_PREFIX.match(str(getattr(record, "error", "") or ""))
    return match.group(1) if match else "Exception"


def _frequencies(session: Any, reads: Any) -> set[str]:
    out: set[str] = set()
    objects = getattr(session, "objects", {}) or {}
    for name in reads:
        obj = objects.get(name)
        axis = getattr(obj, "time_axis", None) if obj is not None and type(obj).__name__ == "Dataset" else None
        freq = str(getattr(axis, "freq", "") or "").split("-")[0].upper()
        if _FREQ.match(freq):
            out.add(freq)
    return out


def _clean_word(text: Any) -> str:
    text = str(text or "")
    return text if _TYPE.match(text) else ""


def _note_plugins() -> None:
    from . import plugins as _plugins

    for info in list(_plugins._PLUGINS.values()):  # those loaded so far: never loads more
        name, version = str(info.name), str(info.version)
        if re.match(r"^[A-Za-z0-9_.\-]{1,80}$", name):
            _set(["plugins", name, re.sub(r"[^A-Za-z0-9_.+\-]", "", version)[:40] or "?"], True)


# --- counts in memory ------------------------------------------------------------------------------------------------

def _node(path: list[str]) -> dict[str, Any]:
    node = _pending
    for part in path[:-1]:
        node = node.setdefault(part, {})
    return node


def _add(path: list[str], amount: float) -> None:
    with _lock:
        node = _node(path)
        node[path[-1]] = node.get(path[-1], 0) + amount


def _max(path: list[str], value: float) -> None:
    with _lock:
        node = _node(path)
        node[path[-1]] = max(node.get(path[-1], 0), value)


def _set(path: list[str], value: Any) -> None:
    with _lock:
        _node(path)[path[-1]] = value


def _touch_day() -> None:
    today = date.today().isoformat()
    with _lock:
        _pending["first_day"] = min(_pending.get("first_day", today), today)
        _pending["last_day"] = max(_pending.get("last_day", today), today)


# --- the file --------------------------------------------------------------------------------------------------------

def _empty() -> dict[str, Any]:
    return {"schema": SCHEMA, "schema_version": SCHEMA_VERSION, "first_day": None, "last_day": None, "sessions": 0,
            "interfaces": {}, "versions": {}, "plugins": {}, "commands": {}, "frequencies": {}, "views": {}, "events": {}}


def _read() -> dict[str, Any]:
    """The counts in the file; a missing file is none, an unreadable one is set aside (``usage.json.bad``)."""
    path = usage_file()
    if not path.exists():
        return _empty()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        data = None
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:  # unreadable, or not a usage file
        _set_aside(path)
        return _empty()
    out = _empty()
    out.update({k: v for k, v in data.items() if k in out})
    return out


def _set_aside(path: Path) -> None:
    try:
        os.replace(path, path.with_name(FILE_NAME + ".bad"))
    except OSError:
        pass


def _merge(into: dict[str, Any], delta: dict[str, Any]) -> dict[str, Any]:
    for key, value in delta.items():
        if key == "first_day":
            into[key] = min(d for d in (into.get(key), value) if d) if into.get(key) else value
        elif key == "last_day":
            into[key] = max(d for d in (into.get(key), value) if d) if into.get(key) else value
        elif key == "max_seconds":
            into[key] = max(float(into.get(key) or 0), float(value))
        elif isinstance(value, dict):
            node = into.get(key)
            into[key] = _merge(node if isinstance(node, dict) else {}, value)
        elif isinstance(value, bool):
            into[key] = value
        elif isinstance(value, (int, float)):
            total = (into.get(key) or 0) + value
            into[key] = round(total, 3) if isinstance(total, float) else total
        else:
            into[key] = value
    return into


def flush(*, wait: float | None = None, final: bool = False) -> bool:
    """Write the pending counts, merged with the file as it is now (another pymetrix may have written since).
    Returns whether anything was written; a failure switches counting off for this run, silently.

    Another pymetrix holding the file's lock for longer than ``wait`` seconds (``LOCK_SECONDS``): the counts stay
    pending for the next flush, rather than being written over that writer's (which lost one of the two). ``final``
    (at exit, when there is no next flush): write anyway after the wait."""
    global _last_flush, _pending
    from ._atomic import replacing

    with _lock:
        _last_flush = time.monotonic()
        if not _pending or _broken:
            return False
        try:
            _note_plugins()  # plugins load as they are needed: those loaded by now
        except Exception:  # noqa: BLE001
            pass
        delta, _pending = _pending, {}
        try:
            path = usage_file()
            path.parent.mkdir(parents=True, exist_ok=True)
            # another pymetrix writing now: its counts are merged, not lost
            with _file_lock(path, LOCK_SECONDS if wait is None else wait) as state:
                if state == "busy" and not final:
                    _pending = _merge(delta, _pending)  # its writer is still at it: written next time
                    return False
                try:
                    data = _merge(_read(), delta)
                except (TypeError, ValueError, AttributeError):  # a file of the right kind holding the wrong things
                    _set_aside(path)
                    data = _merge(_empty(), delta)
                with replacing(path) as tmp:
                    tmp.write_text(json.dumps(data, indent=1, sort_keys=True), encoding="utf-8")
            return True
        except Exception:  # noqa: BLE001 - a folder that cannot be written: counting stops, the work goes on
            _disable()
            return False


LOCK_SECONDS = 2.0  # how long a flush waits for another pymetrix's write; a lock older than STALE_LOCK was left by a crash
EXIT_LOCK_SECONDS = 10.0  # how long the flush at exit waits before writing anyway (there is no later flush)
STALE_LOCK = 30.0


@contextmanager
def _file_lock(path: Path, wait: float = LOCK_SECONDS) -> Iterator[str]:
    """Hold ``usage.json.lock`` while reading, merging and replacing the file. Yields "held"; "busy" when another
    pymetrix still held it after ``wait`` seconds (the caller keeps its counts for later, or writes anyway: the last
    writer wins, the file is replaced whole, never left half-written); "unlocked" when no lock can be made here (a
    folder that refuses it: the write goes ahead without one)."""
    lock = path.with_name(FILE_NAME + ".lock")
    state = "unlocked"
    deadline = time.monotonic() + wait
    while True:
        try:
            os.close(os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
            state = "held"
            break
        except OSError as exc:
            # FileExistsError: another pymetrix holds it; PermissionError: on Windows, a lock another pymetrix is
            # deleting refuses for a moment (tried again; refused throughout, it is a folder that refuses locks)
            if not isinstance(exc, (FileExistsError, PermissionError)):
                break
            try:
                if time.time() - lock.stat().st_mtime > STALE_LOCK:
                    lock.unlink(missing_ok=True)
                    continue
            except OSError:
                pass
            if time.monotonic() > deadline:
                state = "busy" if isinstance(exc, FileExistsError) else "unlocked"
                break
            time.sleep(0.01)
    try:
        yield state
    finally:
        if state == "held":
            try:
                lock.unlink(missing_ok=True)
            except OSError:
                pass


def _flush_at_exit() -> None:
    try:
        flush(wait=EXIT_LOCK_SECONDS, final=True)
    except Exception:  # noqa: BLE001
        pass


# --- for the user ----------------------------------------------------------------------------------------------------

@maturity("beta")
def usage_summary() -> dict[str, Any]:
    """The usage counts kept on this computer (``usage.json``), with what this process has not written yet, and
    ``counting``: whether this process counts. A dict of numbers, dates, versions and command IDs: never names of
    data, files or objects. Not a step of the session."""
    with _lock:
        pending = json.loads(json.dumps(_pending))
        try:
            data = _merge(_read(), pending)
        except Exception:  # noqa: BLE001 - a file that cannot be read: what this process counted
            data = _merge(_empty(), json.loads(json.dumps(_pending)))
    data["counting"] = counting()
    return data


@maturity("beta")
def clear_usage() -> None:
    """Forget the usage counts: the file is removed and nothing pending is kept. Counting goes on if it was on. Not a
    step of the session."""
    global _pending
    with _lock:
        _pending = {}
        path = usage_file()
        for p in (path, path.with_name(FILE_NAME + ".bad")):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass


def usage_rows(data: dict[str, Any] | None = None) -> list[tuple[str, int, int, int, int, str, float, float]]:
    """The commands' counts as rows, most used first: (ID, runs, succeeded, failed, cancelled, errors by type,
    total seconds, longest seconds)."""
    data = usage_summary() if data is None else data
    rows = []
    for key, c in (data.get("commands") or {}).items():
        errors = ", ".join(f"{k} {v}" for k, v in sorted((c.get("errors") or {}).items(), key=lambda kv: -kv[1]))
        rows.append((key, int(c.get("count", 0)), int(c.get("ok", 0)), int(c.get("failed", 0)), int(c.get("cancelled", 0)),
                     errors, round(float(c.get("seconds", 0.0)), 1), round(float(c.get("max_seconds", 0.0)), 1)))
    return sorted(rows, key=lambda r: (-r[1], r[0]))


def _reset_for_tests() -> None:
    """This process as if counting had never been decided (tests)."""
    global _enabled, _broken, _pending, _session_noted, _last_flush
    with _lock:
        _observe(False)
        _enabled, _broken, _pending, _session_noted, _last_flush = None, False, {}, False, 0.0
