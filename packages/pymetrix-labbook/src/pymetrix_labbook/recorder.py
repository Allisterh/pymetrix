"""Writing the lab book: a session observer that turns each session event into a chained entry.

The lab book of a session lives in ``session.attachments["labbook"]["labbook.jsonl"]``, so it is saved and reopened
with its project, and kept even when the project is opened without this plugin. Entries record what an auditor needs,
not the data: the step's code, the names and versions it read, and for what it wrote, the type, a fingerprint and the
number of observations. A fit's fingerprints (``checks``, scheme 2) also cover its covariance or standard errors and
the sample it actually used, with N; lab books recorded before kept the coefficients only (scheme 1).

What is recorded:

- ``start``: the lab book began; ``existing_steps`` counts the history it found (work done before it was installed);
- ``step`` and ``failed``: each step asked for, and each recalculation (``during``); steps replayed while opening a
  project are not recorded again, since they were recorded when first run;
- ``cancelled``, ``undone``, ``removed``: work that leaves no trace in the history;
- ``opened`` and ``saved``: the project file, with the history's length and fingerprint, the session's identifier
  (``session``) and its environment (``environment``: Python, platform, the numerical stack, pymetrix and its
  plugins, and a lock digest of every installed distribution; see ``pymetrix_labbook.environment``); an ``opened``
  entry is kept only when the project is saved;
- ``author``, ``handover``, ``environment`` and ``branches``: a declared author, an acknowledged handover, an
  environment run outside PyMetrix (the data's preparation) and sibling workfiles, written by
  ``pymetrix_labbook.environment``;
- ``brief``, ``brief_skipped`` and ``note``: written by ``pymetrix_labbook.brief`` (the project brief, its
  amendments, and notes), and ``plan`` by ``pymetrix_labbook.plan``, not by session events.

Each entry says who acted (``by``): the person at the machine (their account label), or an AI agent working through
pymetrix's MCP server. A name the author declared rather than the account label is marked ``"declared": true``.
"""

from __future__ import annotations

import hashlib
import weakref
from typing import Any

from .chain import Chain
from ._beta import positional

__all__ = ["FILE", "KEY", "SCHEME", "fingerprint", "fingerprint_parts", "lab_book", "observe", "saved_history_fingerprint"]

KEY = "labbook"  # the attachment's key
FILE = "labbook.jsonl"  # its file

_BOOKS: weakref.WeakKeyDictionary[Any, Chain] = weakref.WeakKeyDictionary()
# a "saved" entry not yet known to be a save: the session's book, and the lab book's bytes as handed to the save
_PENDING: weakref.WeakKeyDictionary[Any, bytes] = weakref.WeakKeyDictionary()


def _settle_save(session: Any, book: Chain) -> None:
    """Take back the "saved" entry of a save that did not happen. The entry is written when the project is about to be
    written ("saving"); if pymetrix then refuses the save (another session saved the file in between: its check under
    the save lock) or the write fails, it puts the session's attachments back as they were, so the lab book's bytes
    handed to the save are no longer there, and the entry, still the book's last, goes. A pymetrix that does not put
    them back leaves the entry, as before."""
    blob = _PENDING.pop(session, None)
    if blob is None:
        return
    if session.attachments.get(KEY, {}).get(FILE) is not blob and book.entries and book.entries[-1].get("event") == "saved":
        book.entries.pop()


SCHEME = 2  # the fingerprint scheme results are recorded with: 1, coefficients only; 2, with uncertainty and sample

# What a replay compares, by kind of object: the names ``verify`` gives each check in its manifest.
DATA_VALUES = "Data values"
COEFFICIENTS = "Fit coefficients"
UNCERTAINTY = "Covariance or standard errors"
SAMPLE = "Actual sample"
OUTPUTS = "Publication outputs"


def _rounded(values: Any) -> Any:
    """Values to 10 significant digits each (scheme 1's coefficients), or None if they are not numbers."""
    import numpy as np

    try:
        return np.array([float(f"{v:.10g}") for v in np.ravel(np.asarray(values, dtype=float))])
    except (TypeError, ValueError):
        return None


def _scaled(values: Any) -> Any:
    """Values to 10 significant digits of the largest of them, so entries that are zero but for rounding noise (a
    covariance's off-diagonal) hash the same on another machine; None if they are not numbers."""
    import numpy as np

    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        return None
    if array.size == 0:
        return array.ravel()
    finite = np.abs(array[np.isfinite(array)])
    scale = float(finite.max()) if finite.size and finite.max() > 0 else 1.0
    out = np.where(np.isfinite(array), np.round(array / scale * 1e10), array)
    return np.concatenate([[float(f"{scale:.10g}")], out.ravel() + 0.0])  # + 0.0: no negative zero


def _hash(*parts: Any) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.tobytes() if hasattr(part, "tobytes") else str(part).encode("utf-8"))
        digest.update(b"\x00")
    return digest.hexdigest()[:16]


def _uncertainty(obj: Any) -> str | None:
    """The fingerprint of a fit's covariance matrix, or of its standard errors where it has no covariance."""
    params = getattr(obj, "params", None)
    for label in ("cov", "se"):
        values = getattr(params, label, None)
        if values is None:
            continue
        values = getattr(values, "values", values)  # a DataFrame or Series
        scaled = _scaled(values)
        if scaled is not None:
            return _hash(label, scaled)
    return None


def _sample(obj: Any) -> str | None:
    """The fingerprint of the sample a fit actually used: its first and last period, the runs of rows used, the rows
    taken only for lags, and N."""
    provenance = getattr(obj, "provenance", None)
    nobs = getattr(provenance, "nobs", None)
    if not isinstance(nobs, int):
        return None
    import json

    rows = getattr(provenance, "rows", None)
    try:
        runs = json.dumps(rows, sort_keys=True, default=str)
    except (TypeError, ValueError):
        runs = str(rows)
    return _hash(nobs, getattr(provenance, "sample", None), runs, tuple(getattr(provenance, "presample", ()) or ()))


def fingerprint_parts(obj: Any) -> dict[str, str]:
    """What a replay of ``obj`` is checked against, by criterion: a dataset's values (``DATA_VALUES``); a fit's
    coefficients, its covariance or standard errors and the sample it used, with N (``COEFFICIENTS``, ``UNCERTAINTY``,
    ``SAMPLE``). Empty for objects it cannot fingerprint (charts, workbooks, tables, diagnostics)."""
    import pandas as pd

    digest = hashlib.sha256()
    frame = getattr(obj, "frame", None)
    if isinstance(frame, pd.DataFrame):  # a Dataset
        digest.update("|".join(map(str, frame.columns)).encode())
        digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
        return {DATA_VALUES: digest.hexdigest()[:16]}
    if isinstance(obj, (pd.DataFrame, pd.Series)):
        digest.update(pd.util.hash_pandas_object(obj, index=True).to_numpy().tobytes())
        return {DATA_VALUES: digest.hexdigest()[:16]}
    params = getattr(obj, "params", None)
    names, values = getattr(params, "names", None), getattr(params, "values", None)
    if names is None or values is None:
        return {}
    rounded = _rounded(values)
    if rounded is None:
        return {}
    digest.update("|".join(map(str, names)).encode())
    digest.update(rounded.tobytes())
    out = {COEFFICIENTS: digest.hexdigest()[:16]}
    for criterion, part in ((UNCERTAINTY, _uncertainty(obj)), (SAMPLE, _sample(obj))):
        if part:
            out[criterion] = part
    return out


@positional()
def fingerprint(obj: Any, scheme: int = SCHEME) -> str | None:
    """A short fingerprint of a dataset's values or a result's estimates, for checking a replay; None for objects it
    cannot fingerprint. Estimates are rounded to 10 significant digits, so a replay on another machine matches.

    ``scheme=2`` (the default): a fit's fingerprint covers its coefficients, its covariance matrix (or standard
    errors) and the sample it actually used, with N, so the same coefficients with other standard errors differ.
    ``scheme=1``: the coefficients only, as lab books recorded them before (pymetrix-labbook 0.1.0a1). A dataset's
    fingerprint is its values in both."""
    parts = fingerprint_parts(obj)
    if not parts:
        return None
    if DATA_VALUES in parts:
        return parts[DATA_VALUES]
    if scheme == 1 or len(parts) == 1:
        return parts[COEFFICIENTS]
    return _hash(*(f"{k}={v}" for k, v in sorted(parts.items())))


MAX_ESTIMATES = 30  # coefficients kept for a fit, for counting specifications and drawing their curve
MAX_RUNS = 50  # runs of consecutive periods kept for a fit's sample (its exact membership)


def _fit_summary(obj: Any) -> dict[str, Any]:
    """For a fitted model with a dependent variable: its outcome, sample and estimates (value and standard error, to
    8 significant digits). Results, not data: they let the lab book say how many specifications of an outcome were
    tried, and draw them (``pymetrix_labbook.tried``)."""
    outcome = getattr(obj, "dependent", None)
    params = getattr(obj, "params", None)
    names, values = getattr(params, "names", None), getattr(params, "values", None)
    if not isinstance(outcome, str) or names is None or values is None:
        return {}
    out: dict[str, Any] = {"outcome": outcome}
    provenance = getattr(obj, "provenance", None)
    sample = getattr(provenance, "sample", None)
    if isinstance(sample, tuple) and len(sample) == 2:
        out["sample"] = f"{sample[0]}-{sample[1]}"
    rows = getattr(provenance, "rows", None)
    if isinstance(rows, list) and 0 < len(rows) <= MAX_RUNS and all(isinstance(r, (list, tuple)) and len(r) == 2 for r in rows):
        out["rows"] = [[str(a), str(b)] for a, b in rows]  # the runs of periods used: the exact sample, compactly
    try:
        se = list(getattr(params, "se", None) if getattr(params, "se", None) is not None else [None] * len(values))
        out["estimates"] = {str(n): [float(f"{float(v):.8g}"), None if e is None else float(f"{float(e):.8g}")]
                            for n, v, e in list(zip(names, values, se))[:MAX_ESTIMATES]}
    except (TypeError, ValueError):
        pass
    return out


def _written(session: Any, record: Any) -> dict[str, Any]:
    out = {}
    for name, version in sorted(record.writes.items()):
        obj = session.objects.get(name) if session.versions.get(name) == version else None
        info: dict[str, Any] = {"version": version}
        if obj is not None:
            info["type"] = type(obj).__name__
            parts = fingerprint_parts(obj)
            if parts:  # "fingerprint" as lab books recorded it before (so they still verify), then the rest
                info["fingerprint"] = parts.get(DATA_VALUES) or parts[COEFFICIENTS]
                if COEFFICIENTS in parts:  # a fit: its uncertainty and sample too (scheme 2)
                    info["checks"] = {"scheme": SCHEME, **{k: v for k, v in parts.items() if k != COEFFICIENTS}}
            nobs = getattr(getattr(obj, "provenance", None), "nobs", None)
            if isinstance(nobs, int):
                info["nobs"] = nobs
            info.update(_fit_summary(obj))
        out[name] = info
    return out


def _step(session: Any, record: Any) -> dict[str, Any]:
    data: dict[str, Any] = {"code": record.code, "reads": dict(sorted(record.reads.items())), "writes": _written(session, record)}
    call = getattr(record, "call", None)
    if call is not None and getattr(call, "function", None):
        data["call"] = call.function
    if getattr(record, "typed", False):
        data["typed"] = True  # Python kept as code: replayed only when trusted
    if not record.ok and record.error:
        data["error"] = record.error
    if getattr(record, "proposed_by", ""):  # an assistant proposed it; the person ran it from its dialog (pymetrix API 1.9)
        data["proposed_by"] = record.proposed_by
    from .brief import current_objectives

    linked = current_objectives(session)
    if linked:
        data["objectives"] = list(linked)  # what the step addresses (brief.objective, or the app's ticks)
    return data


def _history_fingerprint(history: Any) -> str:
    return hashlib.sha256("\n".join(r.code for r in history).encode("utf-8")).hexdigest()[:16]


def saved_history_fingerprint(history: Any) -> str:
    """The fingerprint of the steps a project keeps when saved (failed steps are not saved), so the one recorded at a
    save can be compared with the project as reopened."""
    return _history_fingerprint([r for r in history if r.ok or r.skipped or r.pruned or r.deferred])


@positional()
def lab_book(session: Any, new: tuple[Any, ...] = (), opening: bool = False) -> Chain:
    """The lab book of a session: read from its project, or started now (a ``start`` entry). ``new``: the records of
    the event that starts it, which are not work done before it; ``opening``: it starts at a project's opening."""
    from pymetrix import __version__ as pymetrix_version

    from ._version import __version__

    from .environment import adopt_author, session_id

    book = _BOOKS.get(session)
    if book is not None:
        _settle_save(session, book)
        return book
    blob = session.attachments.get(KEY, {}).get(FILE)
    if blob is not None:
        book = Chain.from_bytes(blob)
    else:
        before = [r for r in session.history if not any(r is n for n in new)]
        book = Chain()
        data = {"labbook": __version__, "pymetrix": pymetrix_version, "existing_steps": len(before),
                "history_fingerprint": _history_fingerprint(before), "session": session_id(session)}
        if not opening:
            author = adopt_author(session)  # PYMETRIX_LABBOOK_AUTHOR, for a new project
            if author:
                data["author"] = author
        book.append("start", data)
    _BOOKS[session] = book
    return book


def _by(event: Any) -> dict[str, Any]:
    """Who acted, from the event (``SessionEvent.actor``, extension API 1.5). A person named otherwise than by the
    account label is marked declared (``environment.declared_by``)."""
    from .environment import declared_author, declared_by

    by = event.actor.as_dict()
    author = declared_author(event.session)
    if author and event.kind != "opened" and by.get("kind") == "person" and by.get("name") != author \
            and event.session.actor is not None and event.session.actor.name == author:
        by["name"] = author  # the event that started the lab book, before the session took on its declared author
    return declared_by(event.session, by)


def observe(event: Any) -> None:
    """The ``SessionObserver``'s handler: one entry for each event (none for steps replayed while opening)."""
    session = event.session
    if event.kind in ("step", "failed") and event.during == "opening":
        return
    book = lab_book(session, new=tuple(event.records) if event.kind in ("step", "failed") else (), opening=event.kind == "opened")
    when, by = event.time, _by(event)
    if event.kind in ("step", "failed"):
        from .plan import plan_label

        for record in event.records:
            data = _step(session, record)
            label = plan_label(book, record.code)  # planned or exploratory, once a plan is locked
            if label:
                data["plan"] = label
            book.append(event.kind, data, event.during, when, by)
    elif event.kind == "cancelled":
        book.append("cancelled", {"code": event.code, **dict(event.detail)}, event.during, when, by)
    elif event.kind in ("undone", "removed"):
        book.append(event.kind, {"codes": [r.code for r in event.records], **dict(event.detail)}, event.during, when, by)
    elif event.kind == "opened":
        from .environment import adopt_author, environment_for, session_id

        data = {"path": event.path, "steps": len(session.history),
                "history_fingerprint": _history_fingerprint(session.history), "session": session_id(session),
                "environment": environment_for(book)}
        author = adopt_author(session)  # open_project(path, author=...) or PYMETRIX_LABBOOK_AUTHOR
        if author:
            data["author"] = author
        book.append("opened", data, event.during, when, by)
    elif event.kind == "saving":
        from .environment import environment_for, session_id

        book.append("saved", {"path": event.path, "as_copy": bool(event.detail.get("as_copy")), "steps": len(session.history),
                              "history_fingerprint": saved_history_fingerprint(session.history),
                              "session": session_id(session), "environment": environment_for(book)},
                    event.during, when, by)
        blob = book.to_bytes()
        session.attachments[KEY] = {FILE: blob}
        _PENDING[session] = blob  # settled when the book is next read: kept if the save went ahead
