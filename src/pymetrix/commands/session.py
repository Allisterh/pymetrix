"""Session: UI-owned workspace state. The core never sees it."""

from __future__ import annotations

import functools
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from ..errors import NotFoundError, SpecificationError
from .registry import Command, FieldSpec

__all__ = ["CommandError", "CommandRecord", "Session"]

SCRIPT_HEADER = "from pymetrix import *\n"
SAVED_COPY = "Using the saved copy"  # how a reopened project's notice of a changed source file begins (commands.project)
USES_FROZEN = ", whose inputs have changed"  # how a caution on a result made from a frozen one ends (Session.cautions)


from ..errors import CommandError  # noqa: E402,F401 (defined in pymetrix.errors; imported from here too)


_MISSING = object()


def _named_objects(cmd: Command, session: Session) -> set[str]:
    """The workspace objects a dialog command names in its fields (e.g. data="data", fit="fit"); its ``name``
    field is where the result goes, not an input. Settings (choices, numbers, periods, series and the like, see
    ``_SETTING_KINDS``) are not reads even when their text equals an object's name: a heatmap's ``order="group"``
    beside a dataset ``group`` does not depend on the dataset."""
    names: set[str] = set()
    for f in _read_fields(type(cmd)):
        value = getattr(cmd, f, None)
        if isinstance(value, str):
            names |= {part.strip() for part in value.split(",") if part.strip() in session.objects}
    return names


# Widget kinds whose value is a setting, never a workspace object. Every other kind (object, text, multiline,
# hidden, named, formula...) can name one, so it stays a read: a missed read would leave a result current when its
# input changed, a worse error than an extra one.
_SETTING_KINDS = frozenset({"choice", "number", "checkbox", "period", "series", "level", "column", "file", "savefile"})
_READ_FIELDS: dict[type, tuple[str, ...]] = {}


def _read_fields(cls: type) -> tuple[str, ...]:
    """The fields of a command class that may name workspace objects: all but ``name`` and those whose form widget
    is a setting (``_SETTING_KINDS``)."""
    if cls in _READ_FIELDS:
        return _READ_FIELDS[cls]
    from dataclasses import fields as dc_fields
    from dataclasses import is_dataclass
    from typing import Annotated, get_args, get_origin, get_type_hints

    from ..forms import Widget

    found: list[str] = []
    if is_dataclass(cls):
        try:
            hints = get_type_hints(cls, include_extras=True)
        except Exception:  # noqa: BLE001 - annotations that cannot be resolved: every field, as before
            hints = {}
        for f in dc_fields(cls):
            if f.name == "name":
                continue
            hint = hints.get(f.name)
            if get_origin(hint) is Annotated:
                widget = next((e for e in get_args(hint)[1:] if isinstance(e, Widget)), None)
                if widget is not None and widget.kind in _SETTING_KINDS:
                    continue
            found.append(f.name)
    _READ_FIELDS[cls] = tuple(found)
    return _READ_FIELDS[cls]


def _without_secrets(cmd: Command, code: str, error: str | None, recorder: Any) -> tuple[Command, str, str | None]:
    """Typed code as it is recorded: each credential it holds as text (``api_key="..."``, ``set_api_key("fred", "...")``,
    or given to a call that takes one) replaced, in the step, its Python and its error (see ``_api.scrub_code``)."""
    if type(cmd).__name__ != "RunCode":
        return cmd, code, error
    from .._api import scrub_code, secret_literals

    found = secret_literals(cmd.code, getattr(recorder, "secrets", ()))  # type: ignore[attr-defined]
    if not found:
        return cmd, code, error
    from ..connectors import _redact_secrets

    return (replace(cmd, code=scrub_code(cmd.code, found)), scrub_code(code, found),  # type: ignore[attr-defined]
            _redact_secrets(error, values=found) if error else error)


def _step_reads(cmd: Command, session: Session, versions: dict[str, int], call: Any = None) -> set[str]:
    """The workspace objects a step uses, told before it runs: those it says it reads (``reads``), else those its fields
    name, and, for a dialog built on an API call, every object its call refers to (a backtest's vintages given as
    ``2021Q4=vintage``, a component bridge's models), so staleness, recalculation and projects' dead ends see them."""
    reads = set(cmd.reads(session, versions)) if hasattr(cmd, "reads") else _named_objects(cmd, session)
    if type(cmd).__name__ not in ("Call", "RunCode"):
        if call is None:
            call = _dialog_call(cmd, session)
        refs = getattr(call, "refs", None)
        if refs is not None:
            reads |= refs() & set(versions)
    return reads


# calls on a dataset whose result covers every series it has (when not given series by name): a series added to the
# dataset changes what they would give
_WHOLE_DATASET_CALLS = frozenset(f"pymetrix:dataset.{m}" for m in (
    "validate", "as_of", "to_freq", "ragged_edge", "realign", "describe", "corr", "cov", "coverage", "fill_edge",
    "freeze", "balance"))


def _whole_datasets(cmd: Any, call: Any, reads: Any) -> frozenset[str]:
    """The datasets a step uses whole: a command saying so (``whole_dataset = True``), or a call such as
    ``data.validate()`` or ``data.to_freq("Q")`` on a dataset it reads, given no series by name."""
    from collections.abc import Mapping

    reads = set(reads)
    if getattr(cmd, "whole_dataset", False) and isinstance(getattr(cmd, "data", None), str):
        return frozenset({cmd.data} & reads)
    if type(call).__name__ != "Call" or call.function not in _WHOLE_DATASET_CALLS:
        return frozenset()
    receiver = call.receiver
    if not (isinstance(receiver, Mapping) and set(receiver) == {"$ref"}):
        return frozenset()
    for key in ("names", "stubs"):
        given = call.arguments.get(key)
        if isinstance(given, Mapping) and "$tuple" in given:
            given = given["$tuple"]
        if given:  # series named: a series added is not among them
            return frozenset()
    return frozenset({receiver["$ref"]} & reads)


def result_items(obj: Any) -> list[str]:
    """Series an object can contribute to a dataset (residuals, fitted values, columns...)."""
    from ..data import Dataset
    from ..estimation import FittedEquation

    if isinstance(obj, FittedEquation):
        items = [k for k in ("resid", "fitted") if getattr(obj, k) is not None]
        return items + [f"extra:{k}" for k in ("std_resid", "volatility", "structural_resid") if k in obj.extra]
    if isinstance(obj, Dataset):
        return [f"column:{c}" for c in obj.names]
    if type(obj).__name__ == "FittedStateSpace":  # smoothed (two-sided) and filtered (real-time) states
        states = [s for s in obj.model.states]
        return [f"smoothed:{s}" for s in states] + [f"filtered:{s}" for s in states]
    if hasattr(obj, "resid") and isinstance(getattr(obj, "resid"), Dataset):  # VARs and VECMs
        return [f"resid:{v}" for v in obj.resid.names]
    if type(obj).__name__ == "Partitions":  # financial conditions indices, one per group
        return [f"index:{g}" for g in obj.indices.columns]
    if type(obj).__name__ == "FittedPCA":  # the components
        return [f"scores:{c}" for c in obj.loadings.columns]
    if type(obj).__name__ == "FittedFactorModel":  # regression (Thomson) and Bartlett factor scores
        return [f"{how}:{c}" for how in ("regression", "bartlett") for c in obj.loadings.columns]
    if type(obj).__name__ == "OccBinPath" and getattr(obj, "start", None):  # a dated path: with and without the constraints
        return [f"path:{c}" for c in obj.dated().names]
    if type(obj).__name__ == "RollingFit":  # each coefficient's path and its standard errors, by the window's last period
        names = obj.params.names
        return [f"coef:{c}" for c in names] + [f"se:{c}" for c in names]
    return []


def result_series(obj: Any, item: str) -> Any:
    """The series named by ``item`` from ``result_items``."""
    kind, _, key = item.partition(":")
    if not key:
        return getattr(obj, item)
    if kind == "extra":
        return obj.extra[key]
    if kind == "column":
        return obj[key]
    if kind == "resid":
        return obj.resid[key]
    if kind in ("smoothed", "filtered"):
        return getattr(obj, kind)[key]
    if kind == "scores":
        return obj.scores[key]
    if kind == "index":
        return obj.indices[key]
    if kind in ("regression", "bartlett"):
        return obj.scores(kind)[key]
    if kind == "path":  # an OccBin path, dated
        return obj.dated()[key]
    if kind in ("coef", "se"):  # a rolling or recursive fit's: dated by each window's last period
        return (obj.params if kind == "coef" else obj.se)[key]
    raise NotFoundError(f"{item!r} is not available from this object")


def result_code(source: str, item: str) -> str:
    """Python for the series named by ``item``."""
    kind, _, key = item.partition(":")
    if not key:
        return f"{source}.{item}"
    return {"extra": f"{source}.extra[{key!r}]", "column": f"{source}[{key!r}]", "resid": f"{source}.resid[{key!r}]",
            "smoothed": f"{source}.smoothed[{key!r}]", "filtered": f"{source}.filtered[{key!r}]",
            "scores": f"{source}.scores[{key!r}]", "index": f"{source}.indices[{key!r}]", "regression": f"{source}.scores()[{key!r}]",
            "bartlett": f"{source}.scores('bartlett')[{key!r}]", "coef": f"{source}.params[{key!r}]",
            "se": f"{source}.se[{key!r}]", "path": f"{source}.dated()[{key!r}]"}[kind]


def standard_modules() -> dict[str, Any]:
    """Modules ready in the Immediate and Code windows, under their usual short names."""
    import numpy
    import pandas
    import scipy

    return {"np": numpy, "pd": pandas, "sp": scipy}


# a day recorded from typed code (``archive.latest()`` calls ``as_of`` with a date) is written datetime.datetime(...)
_IMPORTS = (("np", "import numpy as np"), ("pd", "import pandas as pd"), ("sp", "import scipy as sp"), ("datetime", "import datetime"),
            ("pymetrix", "import pymetrix"))  # pymetrix.nowcast.combine(...): where a result named nowcast would hide it


def _standard_imports(code: str) -> str:
    """Import lines for the module names a script uses (np., pd., sp., datetime., pymetrix.)."""
    import re

    return "".join(f"{line}\n" for name, line in _IMPORTS if re.search(rf"(?<![\w.]){name}\.", code))


def _plugin_imports(code: str) -> str:
    """``from package import Class`` for registered classes outside pymetrix's namespace that ``code`` uses, called
    (``Class(...)``) or through a class method (``Class.from_data(...)``, a plugin's recorded classmethod), and
    ``from package import function`` for a plugin's recorded functions."""
    import re

    import pymetrix

    from .._api import API_CALLS
    from ..plugins import GROUPS, registry

    # a class called (``Class(``), or a method called on the class itself (``Class.from_data(``; not ``data.select(``)
    used = set(re.findall(r"\b([A-Z]\w*)\(", code)) | set(re.findall(r"(?<![\w.])([A-Z]\w*)\.[A-Za-z_]\w*\(", code))
    # registered classes, and the classes of a plugin's recorded classmethods (``Class.from_data(...)``)
    classes = [entry.obj for group in GROUPS for entry in registry(group).entries()]
    for spec in API_CALLS.values():
        if spec.plugin != "pymetrix" and spec.kind == "classmethod" and spec.name in code:
            try:
                classes.append(spec.owner)
            except (ImportError, AttributeError):  # a class defined where it cannot be imported from
                pass
    lines = set()
    for cls in classes:
        name = getattr(cls, "__name__", "")
        core = pymetrix.__dict__.get(name)  # its own names only: a plugin's, found lazily (X13), still needs importing
        # a plugin's class named as one of pymetrix's own (finance's FactorModel result) does not displace it
        ours = isinstance(core, type) and core.__module__.split(".")[0] == "pymetrix"
        if isinstance(cls, type) and name in used and core is not cls and not ours:
            lines.add(f"from {cls.__module__} import {name}")
    # recorded functions that ``from pymetrix import *`` does not give: a plugin's (risk_contributions(...), found
    # lazily through pymetrix but not star-imported), or one of pymetrix's own kept in a module (normalise(...));
    # each is matched by the name the call writes (calls._function_name), so equal names written with their module
    # (pymetrix_finance.returns(...)) import the module instead
    from ..calls import _function_name, function_import

    for spec in API_CALLS.values():
        if spec.kind != "function" or spec.name not in code or (line := function_import(spec)) == "":
            continue
        if re.search(rf"(?<![\w.]){re.escape(_function_name(spec))}\(", code):
            lines.add(line)
    return "".join(f"{line}\n" for line in sorted(lines))


@dataclass(frozen=True)
class CommandRecord:
    """One step of the session: a dialog command or typed code, what it read and what it wrote.

    ``reads`` and ``writes`` map object names to their versions (see ``Session.versions``), so
    the session can tell when a result was computed from an object that has since changed.
    """

    command: Command
    code: str
    ok: bool
    error: str | None = None
    created: datetime = field(default_factory=datetime.now)
    reads: dict[str, int] = field(default_factory=dict)
    writes: dict[str, int] = field(default_factory=dict)
    series: dict[str, frozenset[str]] = field(default_factory=dict)  # dataset -> the series the step used, when known
    # datasets the step used whole (Check data, Data as of, Convert frequency): a series added to one changes its result
    schema: frozenset[str] = frozenset()
    skipped: bool = False  # kept from a project but not run (its typed code was not trusted); saved again
    seconds: float = 0.0  # how long the step took to run
    pruned: bool = False  # a dead end (nothing current depends on it): kept in the history, not run on opening
    deferred: bool = False  # an expensive step not computed yet (opened in Manual mode); Compute runs it
    outputs: tuple[str, ...] = ()  # the objects the step writes, as saved (for pruned and deferred steps)
    # results it used that were out of date, frozen with changed inputs, or not computed; and what the results it made
    # say about themselves ("name: Optimizer did not converge...": metadata.result_cautions, is_result_caution)
    cautions: tuple[str, ...] = ()
    call: Any = None  # the API call the step made (a pymetrix.calls.Call): a dialog's, or typed code recorded as one
    random_generator: str = field(default_factory=lambda: _current_generator())  # the bit generator its draws used (pymetrix.set_random_generator)
    proposed_by: str = ""  # who proposed the step the user then ran from its dialog (an AI assistant: "Claude"); see Session.proposing
    agent: str = ""  # the AI agent that took the step itself (through the MCP server: commands.events.acting), as it names itself
    note: str = ""  # a deferred step: why it may not compute where it stands (an object it uses is missing there)
    inputs: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)  # a deferred step: the objects it reads, as at its place
    # the model files the step read, by path, as the SHA-256 of their text (Session.source_texts has the text): a step
    # replays from the files as it read them, even when the same path was imported again after an edit
    sources: dict[str, str] = field(default_factory=dict)
    # a load step (Load data, Load from connector, ``Dataset.read``): the dataset as this step read it. Projects keep it
    # by step, so a result computed before the same name was loaded again replays on the data it used
    loaded: Any = field(default=None, compare=False, repr=False)
    # a deferred step that writes files outside the session (an export), kept unrun when its project was opened:
    # Compute leaves it; ``Session.run_held`` runs it, to the file it names or to one chosen then
    held: bool = False

    @property
    def typed(self) -> bool:
        """Code typed in the Immediate or Code window and kept as code (not recognised as API calls)."""
        return type(self.command).__name__ == "RunCode"

    @property
    def code_step(self) -> bool:
        """Typed code: kept as code, or recorded as an API call (a ``Call`` step), rather than a dialog."""
        return self.typed or type(self.command).__name__ == "Call"

    @property
    def replayable(self) -> bool:
        return self.ok and getattr(self.command, "replayable", True)


def _retry_key(record: CommandRecord) -> tuple[str, Any] | None:
    """What makes a later step a retry of a failed one: the same dialog (command id) on the same target, the object it
    makes (``name``) or, for a dialog that makes none, the object it works on (``source``, else ``data``). Typed
    code has none: an edited line is a different step."""
    if record.code_step:
        return None
    cmd = record.command
    for f in ("name", "source", "data"):
        value = getattr(cmd, f, None)
        if isinstance(value, str) and value:
            return (getattr(cmd, "command_id", "") or type(cmd).__name__, (f, value))
    return None


def _current_generator() -> str:
    from .._random import get_random_generator

    return get_random_generator()


_HIDDEN = {"In", "Out", "exit", "quit", "get_ipython", "open"}


# what of a series' metadata changes no number computed from it: its label or description, where it came from
_DISPLAY_ONLY = frozenset({"name", "label", "description", "source", "source_key", "retrieved", "external_ref", "symbol"})


def _digest(*parts: Any) -> int:
    """A 64-bit digest of bytes and text, in order."""
    import hashlib

    h = hashlib.sha256()
    for part in parts:
        h.update(part if isinstance(part, bytes) else str(part).encode())
        h.update(b"\x00")
    return int.from_bytes(h.digest()[:8], "big")


def _ordered_hash(obj: Any, index: bool) -> bytes:
    """Each row's hash (bound to its date or entity key when ``index``), in row order: two values swapped between
    rows give other bytes, where a sum of the row hashes would not change."""
    import pandas as pd

    return pd.util.hash_pandas_object(obj, index=index).to_numpy().tobytes()


def _result_metadata(variable: Any) -> str:
    """The parts of a series' metadata that can change what is computed from it (its release lag, whether it is a
    flow or a stock, its scale, prices, adjustment, recipe...), as text; not its label or description."""
    import json

    if variable is None:
        return ""
    try:
        info = variable.to_dict()
    except Exception:  # noqa: BLE001 - metadata that cannot be written out: compared as it prints
        return repr(variable)
    return json.dumps({k: v for k, v in info.items() if k not in _DISPLAY_ONLY}, sort_keys=True, default=str)


def series_fingerprint(obj: Any) -> dict[str, int] | None:
    """For a dataset, a hash of its rows, its active sample and each series, so a change can be told apart from an
    addition: adding residuals to ``data`` does not make a fit of ``c ~ y`` out of date, but setting a new sample
    does (estimates use the active sample unless they give their own).

    Each series' hash binds every value to its row (its date, or its entity and date), in row order, so swapping two
    values counts as a change; it also covers the metadata that can change results computed from the series (release
    lag, flow or stock, ...) and its observation flags, but not its label or description. The active sample's hash
    covers the rows it selects as well as its definition: a sample defined by a condition (``flag == 1``) changes when
    the series in the condition change which rows it selects."""
    from ..data import Dataset

    if not isinstance(obj, Dataset):
        return None
    import json

    import numpy as np

    frame = obj.frame
    out = {"(rows)": _digest(_ordered_hash(frame.index.to_frame(index=False), index=False))}
    sample = obj.meta.sample
    text = json.dumps(sample.to_dict() if hasattr(sample, "to_dict") else sample, sort_keys=True, default=str)
    rows = b""
    if sample is not None:
        try:
            rows = np.packbits(np.asarray(obj.sample_mask(), dtype=bool)).tobytes()  # the rows it selects now
        except Exception as exc:  # noqa: BLE001 - a sample that cannot be applied: its definition, and why
            rows = repr(exc).encode()
    out["(sample)"] = _digest(text, rows)
    flags, variables = obj.flags, obj.variables
    for name in frame.columns:
        flag = flags[name] if flags is not None and name in flags.columns else None
        out[str(name)] = _digest(_ordered_hash(frame[name], index=True), _result_metadata(variables.get(str(name))),
                                 _ordered_hash(flag.astype(str), index=True) if flag is not None else b"")
    return out


def is_workspace_value(name: str, value: Any) -> bool:
    """Whether a name in the code namespace is a workspace object (shown in the Objects panel):
    not private, not a module, function or class, not one of pymetrix's own names."""
    import types

    import pymetrix

    if name.startswith("_") or name in _HIDDEN:
        return False
    if isinstance(value, (types.ModuleType, types.FunctionType, types.BuiltinFunctionType, type)):
        return False
    return getattr(pymetrix, name, _MISSING) is not value


UNDO_STEPS = 20  # how many dialog steps Undo can take back


def written_files(cmd: Any) -> tuple[str, ...]:
    """The files (or folders) a step writes outside the session, as it stands (``Command.writes_files``): () for the
    steps that only compute. A step that may write but cannot say where counts as writing (its kind, as the name)."""
    if not getattr(cmd, "writes_files", False):
        return ()
    try:
        return tuple(cmd.written_files())
    except Exception:  # noqa: BLE001 - unknown: treated as writing
        return (type(cmd).__name__,)


HELD_NOTE = "not run on opening: it writes {files}; run it to export"  # a held step's note (CommandRecord.held)
WAIT_NOTE = "not run on opening: it waits for "  # a step that names a file (or folder) a held step writes
USES_NOTE = "; it uses {names}, not computed yet"  # a held step that uses results of steps waiting


def _named_paths(cmd: Any) -> set[str]:
    """Every text a step's fields hold, as a path (its call's encoded arguments too): the files it may read."""
    import os
    from collections.abc import Mapping
    from dataclasses import fields as dc_fields, is_dataclass

    out: set[str] = set()

    def walk(v: Any) -> None:
        if isinstance(v, str):
            if v.strip():
                out.add(os.path.normpath(v.strip()))
        elif isinstance(v, Mapping):
            for x in v.values():
                walk(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                walk(x)

    for f in dc_fields(cmd) if is_dataclass(cmd) else ():
        walk(getattr(cmd, f.name))
    return out


def _written_paths(cmd: Any) -> set[str]:
    import os

    return {os.path.normpath(f) for f in written_files(cmd)}


def _waits_for(history: list[CommandRecord], record: CommandRecord, before: int | None = None) -> list[int]:
    """The held steps (before position ``before``, default all) that write a file or folder ``record`` names: a forecast
    store a comparison reads, which held Save round steps write. The step waits for them."""
    named = _named_paths(record.command)
    end = len(history) if before is None else before
    return [j for j, r in enumerate(history[:end]) if r.held and r is not record and named & _written_paths(r.command)]


def _wait_note(history: list[CommandRecord], waits: list[int]) -> str:
    from ..wording import menu_label

    labels = [menu_label(m).rstrip(".… ") if (m := getattr(history[j].command, "menu", None)) else "Python" for j in waits]
    files = sorted({Path(f).name or f for j in waits for f in written_files(history[j].command)})
    many = len(waits) > 1
    return (f"{WAIT_NOTE}step{'s' if many else ''} {', '.join(str(j + 1) for j in waits)} ({', '.join(dict.fromkeys(labels))}), "
            f"which write{'' if many else 's'} {', '.join(files)}: run {'them' if many else 'it'} (Run export…), then Compute")


def _redirected(cmd: Any, old: set[str], new: str) -> Any:
    """``cmd`` with each text naming one of the paths ``old`` (normalized) replaced by ``new``; ``cmd`` when none does."""
    import os
    from collections.abc import Mapping
    from dataclasses import fields as dc_fields

    def swap(v: Any) -> Any:
        if isinstance(v, str):
            return new if v.strip() and os.path.normpath(v.strip()) in old else v
        if isinstance(v, Mapping):
            items = {k: swap(x) for k, x in v.items()}
            return dict(items) if any(items[k] is not v[k] for k in items) else v
        if isinstance(v, (list, tuple)):
            items = [swap(x) for x in v]
            return type(v)(items) if any(a is not b for a, b in zip(items, v)) else v
        return v

    changes = {f.name: s for f in dc_fields(cmd) if (s := swap(getattr(cmd, f.name))) is not getattr(cmd, f.name)}
    return replace(cmd, **changes) if changes else cmd


# the note added to the error of a read that failed: the app's error box shows it too (ui.dialog_checks.error_box)
READ_NOT_KEPT = "Nothing was added to History: a read that fails is not kept as a step. Correct it and read again."


def load_target(cmd: Any) -> str | None:
    """The dataset a step reads from a file or a data service (Load data, Load from connector, a recorded
    ``Dataset.read``), or from an example that is a snapshot of a data service's (``snapshot_example``), or None for
    any other step."""
    kind = type(cmd).__name__
    if kind in ("LoadData", "LoadFromConnector"):
        return getattr(cmd, "name", None)
    if kind == "LoadExample" and snapshot_example(getattr(cmd, "dataset", "")):
        return getattr(cmd, "name", None)
    if kind == "Call" and getattr(cmd, "function", "") == "pymetrix:dataset.read":
        return getattr(cmd, "output", None) or None
    if kind == "Call" and getattr(cmd, "function", "") == "pymetrix:dataset.example":
        name = (getattr(cmd, "arguments", None) or {}).get("name")
        return (getattr(cmd, "output", None) or None) if isinstance(name, str) and snapshot_example(name) else None
    return None


def vintage_target(cmd: Any) -> str | None:
    """The result a step that reads vintages from a real-time database makes (Vintages from ALFRED…, a recorded
    ``read_vintages``), or None for any other step: a project keeps a copy of what it read, as it does of a load's
    dataset, so opening does not read the database again."""
    kind = type(cmd).__name__
    if kind == "ReadVintages":
        return getattr(cmd, "name", None) or None
    if kind == "Call" and getattr(cmd, "function", "") == "pymetrix:read_vintages":
        return getattr(cmd, "output", None) or None
    return None


@functools.cache
def snapshot_example(name: str) -> bool:
    """Whether the example ``name`` is a snapshot of a data service's data (its meta says when it was retrieved), such
    as the IMF data of the capital inflows demo: a project keeps a copy of it, and a script exported with its inputs
    reads that copy, as for data read from a file, so a later pymetrix with a newer snapshot still opens the same data."""
    from ..datasets import load

    try:
        return "retrieved" in (load(name).meta.extra or {})
    except Exception:  # noqa: BLE001 - an unknown example (a plugin's, not installed) is not a snapshot
        return False


_FILE_STEPS = ("ImportDynare", "ImportIris", "ImportFRBUS", "ImportEViewsStateSpace", "ReleaseCalendarFromTable")
_FILE_CALLS = ("pymetrix:read_mod", "pymetrix:read_iris", "pymetrix:read_eviews_xml", "pymetrix:read_eviews_sspace",
               "pymetrix:release_calendar.from_table")


def model_target(cmd: Any) -> str | None:
    """The model a step reads from a model file (Import Dynare file, Import IRIS file, Import FRB/US XML file, Import
    EViews state-space object, a recorded ``read_mod``, ``read_iris``...), or the result of another step that reads a
    file a project keeps a copy of (Release calendar… from a table, Apply transformation codes from a FRED-MD file, a
    temporal disaggregation's aggregation file); None for any other step. File > Refresh data... reads them again."""
    kind = type(cmd).__name__
    if kind in _FILE_STEPS and getattr(cmd, "source", "a table") == "a table":  # Release calendar… reads a file from a table only
        return getattr(cmd, "name", None)
    if kind == "ApplyTransformCodes" and str(getattr(cmd, "file", "")).strip():
        return getattr(cmd, "name", None)
    if kind == "Disaggregate" and str(getattr(cmd, "aggregation_file", "")).strip():
        return getattr(cmd, "name", None)
    if kind == "Call" and getattr(cmd, "function", "") in _FILE_CALLS:
        return getattr(cmd, "output", None) or None
    return None


def _model_file_cautions(reads: Any, code: str) -> tuple[str, ...]:
    """A replayed step that read a model file kept by the project, which has changed on disk since: it used the copy;
    say so (a caution on the step, and a warning)."""
    if not reads.changed:
        return ()
    import warnings

    from ..models.source_files import ModelFileChanged

    out = tuple(f"{path} has changed since the project was saved: it was read from the project's copy, as saved. "
                "To use the file as it is now, refresh it: File > Refresh data..., or session.refresh(name)"
                for path in dict.fromkeys(reads.changed))
    for text in out:
        warnings.warn(ModelFileChanged(f"{code.strip().splitlines()[0] if code.strip() else 'a step'}: {text}"), stacklevel=4)
    return out


class Session:
    def __init__(self) -> None:
        self.objects: dict[str, Any] = {}
        self.history: list[CommandRecord] = []
        self.initial: dict[str, Any] = {}  # objects placed in the session directly, as first seen by a command
        self.loaded: dict[str, Any] = {}  # datasets as read by Load data and Load from connector steps (projects keep them)
        self.opened: dict[str, bytes] = {}  # saved results as read by Open result commands, by path: projects keep a copy
        # model files (Dynare .mod and its @#includes, IRIS .model) as read by import steps, by path: projects keep a
        # copy, and replaying a step reads the copy (pymetrix.models.source_files)
        self.sources: dict[str, str] = {}  # each model file's path: its text as last read
        self.source_texts: dict[str, str] = {}  # every version of the model files read, by the SHA-256 of its text
        self._step_sources: dict[str, str] | None = None  # replaying a step: the versions it read (path -> SHA-256)
        self._step_loads: dict[str, Any] = {}  # opening a project: the data load steps read, by SHA-256 (project.py)
        self._step_vintages: dict[str, Any] = {}  # opening a project: the vintages each vintage read read, by SHA-256
        self.made: set[str] = set()  # names whose current objects commands produced
        self.path: Any = None  # project file, once saved or opened
        # the SHA-256 of that file as this session opened or last saved it (None: not known, as for a new session): saving
        # over a file that has changed since is refused (commands.project, ProjectChangedOnDisk)
        self._revision: str | None = None
        self.demo: str | None = None  # the demo it was opened from (pymetrix.demo), for the title and Reload demo
        self.dirty = False
        self.courses: list[str] = []  # course-material folders saved with the project (see pymetrix.help)
        self.versions: dict[str, int] = {}  # name -> version, raised whenever the object is replaced
        self._ids: dict[str, int] = {}
        self._series: dict[int, dict[str, int]] = {}  # version -> series fingerprint, for datasets
        self._counter = 0
        self.mode = "manual"  # calculation: "manual" marks results out of date; "automatic" recomputes them at once
        self.current_cautions: list[str] = []  # while a step runs: the cautions about what it uses (reports print them)
        self.frozen: set[str] = set()  # results never recomputed until unfrozen
        self.working_sets: dict[str, str] = {}  # dataset -> patterns or a selection's name: the series the app offers
        self.report_outline: list[dict[str, Any]] = []  # the report being put together: results' tabs, headings, text
        self._recomputing = False
        self._refreshing = False  # File > Refresh data: the steps of one refresh run before anything is recalculated
        self.recalculation_stopped = False  # the last step stands, but Cancel stopped the recalculation after it
        self._undo: list[dict[str, Any]] = []  # the state before each of the last dialog steps (see ``undo``)
        self._redo: list[dict[str, Any]] = []  # the steps undone, last undone last, to run again (see ``redo``)
        self._redoing = False
        self.missing_plugins: dict[str, str] = {}  # when opened: plugins its steps need that are not here -> why
        self.removed_steps: dict[str, str] = {}  # when opened: steps or calls pymetrix has removed -> why, and what replaces them
        self.record_calls = True  # typed code made only of pymetrix API calls is recorded as those calls (pymetrix.calls)
        self._code_recording: Any = None  # while the Immediate window runs a cell (begin_code ... end_code)
        self.attachments: dict[str, dict[str, bytes]] = {}  # plugins' own files, saved in the project: key -> name -> bytes
        self.save_log: list[dict[str, Any]] = []  # each save of its project: when, by which pymetrix, with which recorders
        self._opening = False  # while a project's steps are replayed (see commands.events: "opening")
        # whether this user saved the project with its exports' files as they are (False: the desktop asks where to
        # write before it runs a held export, ``run_held``); a new session's are its own
        self.trusted_destinations = True
        self._untrusted_open = False  # opened from a project that is not trusted: its saves do not make it trusted
        self.actor: Any = None  # who is acting, when not the person at the machine (commands.events.acting)
        self._proposal: tuple[type, str] | None = None  # the dialog step being proposed, and by whom (``proposing``)
        import pymetrix

        # where typed code runs: pymetrix's names, NumPy, pandas and SciPy, the workspace objects, and the user's own functions
        self.namespace: dict[str, Any] = {k: getattr(pymetrix, k) for k in pymetrix.__all__}
        self.namespace.update(standard_modules())

    def attach_course(self, folder: Any) -> None:
        """Save a folder of course material (notes, notebooks, slides) with this session's project."""
        from pathlib import Path

        from ..help import load_course

        path = str(Path(folder).expanduser().resolve())
        load_course(path)
        if path not in self.courses:
            self.courses.append(path)
            self.dirty = True

    def detach_course(self, folder: Any) -> None:
        from pathlib import Path

        path = str(Path(folder).expanduser().resolve())
        if path in self.courses:
            self.courses.remove(path)
            self.dirty = True

    def __getitem__(self, name: str) -> Any:
        try:
            return self.objects[name]
        except KeyError:
            raise NotFoundError(f"no object named {name!r} in the session; have {sorted(self.objects)}") from None

    def of_type(self, type_names: str) -> list[str]:
        """Names of objects whose type (or a base type) is one of the comma-separated names."""
        wanted = {t.strip() for t in type_names.split(",")}
        if "Reportable" in wanted:  # anything with views of its own: what a report can add
            from ..views import reportable

            return sorted(n for n, o in self.objects.items() if reportable(o))
        return sorted(
            n for n, o in self.objects.items() if wanted & {c.__name__ for c in type(o).__mro__}
        )

    def choices(self, spec: FieldSpec, values: dict[str, Any], scoped: bool = True) -> list[str]:
        """Options for a session-dependent form field; ``values`` holds the form's current entries. An optional
        single choice (default empty) starts with a blank, so a dropdown does not quietly pick the first option.
        A dataset's series are those of its working set, if it has one, unless ``scoped=False``."""
        options = self._choices(spec, values)
        if scoped and spec.kind == "series":
            shown = self.working_set(values.get(spec.depends_on or "", ""))
            if shown is not None:
                keep = set(shown)
                options = [o for o in options if o in keep]
        if not spec.multiple and (spec.empty or (not spec.required and spec.default in ("", None))) and "" not in options:
            options = ["", *options]
        return options

    def _choices(self, spec: FieldSpec, values: dict[str, Any]) -> list[str]:
        if spec.kind == "object" and spec.source:
            return self.of_type(spec.source)
        if spec.kind == "test":
            from ..stats.base import all_tests, available_tests

            target = self.objects.get(values.get(spec.depends_on or "", ""))
            return available_tests(target) if target is not None else all_tests()
        if spec.kind == "series":
            from ..data import Dataset

            data = self.objects.get(values.get(spec.depends_on or "", ""))
            return list(data.names) if isinstance(data, Dataset) else []
        if spec.kind in ("level", "entity"):
            from ..data import Dataset

            data = self.objects.get(values.get(spec.depends_on or "", ""))
            if not isinstance(data, Dataset):
                return []
            if spec.kind == "level":
                return [a.name for a in data.axes] + [n for n in data.names if not pd_numeric(data, n)] + [n for n in data.names if pd_numeric(data, n)]
            if len(data.entity_axes) != 1:
                return []
            return [str(v) for v in data.frame.index.get_level_values(data.entity_axes[0].name).unique()]
        if spec.kind in ("method", "extension"):
            from ..plugins import registry

            labels = registry(spec.source or "methods").labels()
            return ([str(spec.default)] if spec.default and str(spec.default) not in labels else []) + labels
        if spec.kind == "column":
            from ..io import columns

            path = values.get(spec.depends_on or "", "")
            blank = [] if spec.multiple else [""]  # a list to tick (Load data's columns of a large file) has no blank
            return blank + columns(path) if path else blank
        if spec.kind == "dataset":
            from ..datasets import available

            return list(available())
        if spec.kind == "named":  # report templates (plugins' too), themes (those added at runtime too), data connectors
            from ..io import connectors
            from ..report import report_templates
            from ..themes import themes

            return list({"report_templates": report_templates, "themes": themes, "connectors": connectors}[spec.source or ""]())
        if spec.kind == "item":
            return result_items(self.objects.get(values.get(spec.depends_on or "", "")))
        if spec.kind == "round":  # the rounds saved in the store the folder field names
            from .forecasting import saved_rounds

            return [r["name"] for r in saved_rounds(str(values.get(spec.depends_on or "", "") or ""))]
        if spec.kind == "shock":  # a solution's or a template's shocks, in the model's order
            shocks = getattr(self.objects.get(values.get(spec.depends_on or "", "")), "shocks", None)
            return [str(s) for s in shocks] if isinstance(shocks, (tuple, list)) else []
        if spec.kind == "stylestep":  # a figure's recorded style calls: "0: line('gc', color='C3')"
            from ..views import figure_of

            try:
                figure = figure_of(self.objects[values.get(spec.depends_on or "", "")], values.get("tab") or "Graph")
            except Exception:
                return [""]
            return ["", *(f"{k}: {code}" for k, code in enumerate(figure.style_steps()))]
        if spec.kind == "axesmethod":  # the Axes methods fig.call records
            from ..figure_properties import axes_methods

            return axes_methods()
        if spec.kind == "figurepart":  # the series and the panels of a figure, for its property editor
            from ..views import figure_of

            try:
                figure = figure_of(self.objects[values.get(spec.depends_on or "", "")], values.get("tab") or "Graph")
            except Exception:
                return [""]
            series = self._choices(type(spec)(**{**spec.__dict__, "kind": "layer"}), values)
            panels = []
            for i, panel in enumerate(figure.panels):
                panels.append(f"panel {i}" + (f": {panel.title}" if panel.title else "") + " (axes)")
                if any(getattr(layer, "axis", "left") == "right" for layer in panel.layers):
                    panels.append(f"panel {i} right (axes)")
            return [*series, *panels]
        if spec.kind == "layer":  # the series a figure (or a result's figure) draws: "gdp (line)", "i (bars)"
            from ..figures import Band, Bars, Line
            from ..views import figure_of

            try:
                figure = figure_of(self.objects[values.get(spec.depends_on or "", "")], values.get("tab") or "Graph")
            except Exception:
                return [""]
            from ..figures import Ecdf, Estimates, Line3d

            kinds = {Line: "line", Bars: "bars", Band: "band", Estimates: "line", Ecdf: "line", Line3d: "line"}
            seen = {f"{layer.label} ({kinds[type(layer)]})": None for p in figure.panels for layer in p.drawn()
                    if type(layer) in kinds and getattr(layer, "label", "")}
            return ["", *seen]
        return [str(c) for c in spec.choices or ()]

    def options_form(self, spec: FieldSpec, values: dict[str, Any]) -> list[FieldSpec]:
        """Fields of an "options" sub-form: the settings of the extension chosen in field
        ``spec.depends_on`` (a test, method, variance, filter...), less those the main form sets itself."""
        from ..forms import settings_form
        from ..plugins import registry

        if spec.source == "figure-properties":  # matplotlib's properties of the figure part chosen
            from ..figure_properties import property_form
            from .figures import _part

            try:
                return property_form(_part(str(values.get(spec.depends_on or "", "")))[0])
            except ValueError:
                return []
        group = {"method": "methods", None: "tests", "": "tests"}.get(spec.source, spec.source)
        entry = registry(group).find(str(values.get(spec.depends_on or "", "")))  # type: ignore[arg-type]
        if entry is None:
            return []
        return settings_form(entry, set(spec.exclude))

    # -- running and recording ----------------------------------------------------------

    def _emit(self, kind: str, **fields: Any) -> None:
        """Tell the session observers (pymetrix.commands.events) what happened."""
        from .events import emit

        during = "opening" if self._opening else "recalculation" if self._recomputing else "work"
        emit(self, kind, during=during, **fields)

    def _snapshot(self) -> dict[str, int]:
        """Current versions, after noting any objects added or replaced outside commands."""
        for name, obj in self.objects.items():
            if self._ids.get(name) != id(obj):
                self._counter += 1
                self.versions[name], self._ids[name] = self._counter, id(obj)
                fingerprint = series_fingerprint(obj)
                if fingerprint is not None:
                    self._series[self._counter] = fingerprint
        for name in [n for n in self.versions if n not in self.objects]:
            del self.versions[name], self._ids[name]
        return dict(self.versions)

    def _result_cautions(self, names: Any) -> tuple[str, ...]:
        """What the named results say about themselves (``metadata.result_cautions``), as "name: ...": recorded on the
        step that made them, beside the cautions about what it used."""
        from ..metadata import result_cautions

        return tuple(f"{n}: {c}" for n in sorted(names) if n in self.objects for c in result_cautions(self.objects[n]))

    def cautions(self, names: Any) -> list[str]:
        """Warnings about the named results: out of date, frozen while their inputs changed, not computed, or computed
        from a frozen result whose inputs have changed (``frozen_inputs``)."""
        names = set(names)
        stale, frozen, pending = self.stale(), self.stale(frozen=True), self.pending()
        behind = self.frozen_inputs(names, frozen) if frozen else {}
        out = []
        for n in sorted(names):
            if n in pending:
                out.append(f"{n} is not computed yet")
            elif n in stale:
                out.append(f"{n} is out of date: {stale[n]}")
            elif n in frozen:
                out.append(f"{n} is frozen, and its inputs have changed since: {frozen[n]}")
            else:
                out += [self._uses_frozen(n, f) for f in behind.get(n, ())]
        return out

    def frozen_inputs(self, names: Any = None, changed: Any = None) -> dict[str, list[str]]:
        """The results (all, or those named) computed from a frozen result whose inputs have changed since
        (``stale(frozen=True)``), directly or through other results: name -> those frozen results. A frozen result
        is not recomputed, so whatever is computed from it is up to date with it but not with what it was made from;
        another frozen result on the way is taken as it is."""
        changed = set(self.stale(frozen=True) if changed is None else changed)
        if not changed:
            return {}
        wanted = self.objects if names is None else [n for n in names if n in self.objects]
        out = {}
        for name in wanted:
            if found := self._frozen_behind(self._chain_reads(name), (), changed):
                out[name] = found
        return out

    def _frozen_behind(self, reads: Any, writes: Any, changed: set[str]) -> list[str]:
        """The frozen results with changed inputs among ``reads`` (less ``writes``: the same step's) and behind them,
        back through their inputs but not through another frozen result."""
        out: list[str] = []
        seen: set[str] = set()
        queue = [n for n in reads if n not in writes]
        while queue:
            name = queue.pop(0)
            if name in seen:
                continue
            seen.add(name)
            if name in changed:
                out.append(name)
            elif name not in self.frozen:
                queue += list(self._chain_reads(name))
        return out

    def _frozen_cautions(self, writes: Any, reads: Any) -> tuple[str, ...]:
        """The cautions on the results a step wrote (``writes``) from what it read (``reads``), where that is, or was
        computed from, a frozen result whose inputs have changed."""
        if not self.frozen or not writes:
            return ()
        changed = set(self.stale(frozen=True))
        found = self._frozen_behind(reads, writes, changed) if changed else []
        return tuple(self._uses_frozen(n, f) for n in sorted(writes) if n in self.objects for f in found)

    def _uses_frozen(self, name: str, frozen: str) -> str:
        """The caution on ``name``, computed from the frozen result ``frozen`` whose inputs have changed:
        "Forecast fa uses frozen fit a, whose inputs have changed"."""
        noun = _noun(self.objects.get(name))
        words = (noun.capitalize(), name, "uses frozen", _noun(self.objects.get(frozen)), frozen)  # names keep their case
        return " ".join(w for w in words if w) + USES_FROZEN

    def source_cautions(self, names: Any) -> list[str]:
        """The "Using the saved copy" notices of the steps the named results were made from, back through their inputs
        (each version as the step that made it read it): a reopened project's load of a file that has changed since,
        said again wherever those results are reported."""
        out: list[str] = []
        current = self._snapshot()
        queue = [(n, current.get(n)) for n in names]
        seen: set[tuple[str, Any]] = set()
        while queue:
            name, version = queue.pop(0)
            if (name, version) in seen or version is None:
                continue
            seen.add((name, version))
            record = next((r for r in reversed(self.history) if r.ok and r.writes.get(name) == version), None)
            if record is None:
                continue
            out += [c for c in record.cautions if c.startswith(SAVED_COPY)]
            queue += list(record.reads.items())
        return list(dict.fromkeys(out))

    @contextmanager
    def proposing(self, command_cls: type, by: str) -> Iterator[None]:
        """Mark the next ``command_cls`` step run inside the block as proposed by ``by`` (``CommandRecord.proposed_by``):
        an assistant's proposal, opened in its dialog for the user to run (extension API 1.9). Saved with the project,
        shown in History and noted in the script."""
        by = " ".join(str(by).split())[:60]
        if not by:
            raise SpecificationError("proposing: say who proposed the step")
        before = self._proposal
        self._proposal = (command_cls, by)
        try:
            yield
        finally:
            self._proposal = before

    def _record(self, cmd: Command, code: str, ok: bool, error: str | None, before: dict[str, int], reads: set[str],
                seconds: float = 0.0, cautions: tuple[str, ...] = (), call: Any = None, kept: bool = True) -> CommandRecord:
        """Record a step that ran in the history (``kept`` False: only tell observers, as for a failed read)."""
        after = self._snapshot()
        writes = {n: v for n, v in after.items() if before.get(n) != v}
        if ok:  # what the results it made say about themselves (an optimiser that did not converge...), and those made
            # from a frozen result whose inputs have changed (said also when the step is a recalculation)
            made = (*self._result_cautions(writes), *self._frozen_cautions(writes, reads))
            cautions = tuple(dict.fromkeys((*cautions, *made)))
        series: dict[str, frozenset[str]] = {}
        if type(cmd).__name__ != "RunCode":  # dialog steps know which series they use; typed code does not
            from .builtin import series_used

            used = series_used(cmd, self)
            if used is not None and getattr(cmd, "data", None) in reads:
                series[cmd.data] = used  # type: ignore[attr-defined]
        if call is None or not ok:
            call = cmd if type(cmd).__name__ == "Call" else (_dialog_call(cmd, self) if ok else None)
        proposed_by = ""
        if self._proposal is not None and isinstance(cmd, self._proposal[0]) and not self._recomputing:
            proposed_by = self._proposal[1]  # the proposed step itself, not a recalculation after it
            self._proposal = None
        actor = getattr(self, "actor", None)
        agent = ""
        if actor is not None and getattr(actor, "kind", "") == "agent" and not self._recomputing:
            agent = " ".join(str(getattr(actor, "name", "") or "an AI agent").split())[:60]
        record = CommandRecord(cmd, code, ok, error, reads={n: before[n] for n in reads if n in before}, writes=writes, series=series,
                               schema=_whole_datasets(cmd, call, reads), seconds=seconds, outputs=tuple(sorted(writes)),
                               cautions=cautions, call=call, proposed_by=proposed_by, agent=agent)
        if kept:
            self.history.append(record)
        if ok:
            self.made |= set(writes)
            self.dirty = True
            _note_call(self, call)
        self._emit("step" if ok else "failed", records=(record,))
        return record

    def _pinned_sources(self) -> dict[str, str]:
        """The model files a replayed step reads: the versions it read when it ran, where recorded, else each path's
        last version (projects saved before versions were kept by step)."""
        from ..models.source_files import source_key

        # keyed as source_key does, so a copy saved on another system (or by an earlier release) is found
        pins = {source_key(path): text for path, text in self.sources.items()}
        for path, sha in (self._step_sources or {}).items():
            if sha in self.source_texts:
                pins[source_key(path)] = self.source_texts[sha]
        return pins

    def source_exists(self, path: str) -> bool:
        """Whether a file a step reads is there: on disk, or (while a project's steps are replayed, or recomputed) kept
        by the project (``models.source_files``)."""
        from pathlib import Path

        from ..models.source_files import outside_reads_refused, refuse_outside_read, source_key

        if self._opening and outside_reads_refused():  # a project that is not trusted: its own copies, not the disk
            if source_key(path) in self._pinned_sources():
                return True
            refuse_outside_read(Path(source_key(path)))
        if Path(path).is_file():
            return True
        return (self._opening or self._recomputing) and source_key(path) in self._pinned_sources()

    def _kept_sources(self, files: dict[str, str]) -> dict[str, str]:
        """Keep the texts of the model files a step read, once each by content, and say which it read (path -> hash)."""
        from ..models.source_files import digest

        read = {}
        for path, text in files.items():
            sha = digest(text)
            self.source_texts.setdefault(sha, text)
            read[path] = sha
        return read

    def _remember_initial(self) -> None:
        for name, obj in self.objects.items():
            if name not in self.made and name not in self.initial:
                self.initial[name] = obj

    def _form_dataset(self, values: dict[str, Any]) -> Any:
        """The dataset a form works on: its ``data`` field, else the first dataset it names."""
        from ..data import Dataset

        names = [values.get("data")] + [v for v in values.values() if isinstance(v, str)]
        for name in names:
            obj = self.objects.get(name) if isinstance(name, str) else None
            if isinstance(obj, Dataset) and obj.time_axis is not None:
                return obj
        return None

    def period_choices(self, values: dict[str, Any]) -> list[str]:
        """The periods of the dataset a form works on, for period fields: what their spinners step through."""
        import pandas as pd

        data = self._form_dataset(values)
        if data is None:
            return []
        periods = pd.PeriodIndex(data.frame.index.get_level_values(data.time_axis.name)).unique().sort_values()
        return [str(p) for p in periods]

    def sample_bounds(self, values: dict[str, Any]) -> tuple[str, str] | None:
        """The first and last periods of the active sample of the dataset a form works on (None without one):
        what empty start and end fields stand for."""
        import pandas as pd

        data = self._form_dataset(values)
        if data is None or data.meta.sample is None:
            return None
        periods = pd.PeriodIndex(data.frame.index.get_level_values(data.time_axis.name))[data.sample_mask()]
        return (str(periods.min()), str(periods.max())) if len(periods) else None

    def run(self, cmd: Command) -> Any:
        """Run a command and record it as a step (with the automatic recalculation after it, in Automatic mode). A
        dialog step can be undone (``undo``); typed code cannot, since it may change objects in place."""
        if self._opening and written_files(cmd):  # opening a project never writes files outside it (run_held does)
            raise SpecificationError(f"not run while a project opens: {type(cmd).__name__} writes "
                                     f"{', '.join(Path(p).name for p in written_files(cmd))}")
        if self._recomputing:
            return self._run(cmd)
        if type(cmd).__name__ == "RunCode":  # typed code may change objects in place: always a new start
            if not self._redoing:
                self._redo.clear()
            self._undo.clear()
            return self._run(cmd)
        state = self._undo_state()
        with self._keeping_redo():
            result = self._run(cmd)
        self._undo.append({"state": state, "after": self._snapshot(), "step": self.history[len(state["history"])],
                           "frozen": set(self.frozen)})
        del self._undo[:-UNDO_STEPS]
        return result

    @contextmanager
    def _keeping_redo(self) -> Iterator[None]:
        """Run a dialog step, then clear what can be redone only if the step committed (recorded a successful step):
        a step that failed or was cancelled has been rolled back (``_run``) and changed nothing, so the step undone
        can still be redone. A failed step's record stays in the history (for diagnosis; never saved or replayed), and
        the redo follows it rather than being lost."""
        if self._redoing:
            yield
            return
        entry = self._redo[-1] if self._redo and self.redo_blocked() is None else None
        steps = len(self.history)
        try:
            yield
        except BaseException:
            added = self.history[steps:]
            if any(r.ok for r in added):  # it committed and failed after (in the recalculation): a new step
                self._redo.clear()
            elif entry is not None and self._redo and self._redo[-1] is entry and len(entry["history"]) == steps \
                    and all(a is b for a, b in zip(self.history, entry["history"])) \
                    and self._snapshot() == entry["after"] and self.frozen == entry["frozen"]:
                entry["history"] = list(self.history)  # nothing changed, failed records added: the redo follows them
            else:
                self._redo.clear()
            raise
        self._redo.clear()  # a new step: what was undone can no longer be redone

    def add(self, cmd: Command, deferred: bool = False, outputs: Any = None) -> Any:
        """Add a step to the session. ``deferred=False`` (the default) runs it now, exactly as ``run`` does, and returns
        its result. ``deferred=True`` records it without running it, as Manual mode defers a slow step when a project
        is opened: the step is pending (``pending()``) until ``compute()`` (the app's Compute) runs it in its place;
        History lists it as not computed, the script marks it, and a saved project keeps it deferred. It returns None.

        ``outputs`` names the objects the step will make, when they cannot be told from it: a call's ``output``
        (a dialog's call too) or a dialog's ``name`` otherwise; for typed code, the names it assigns. A deferred step
        is checked as far as it can be without running it (its code, its span, and the objects it uses, unless it
        uses results of other pending steps), and can be undone. What it uses is told from the command (the objects
        its fields name, its call's refs, the names typed code reads) and recorded as its ``reads``, as they are now:
        the steps that make them are not dead ends, and ``compute`` runs it against them as they are here, even when
        a later step makes one of them again."""
        if not deferred:
            if outputs is not None:
                raise SpecificationError("outputs is for a deferred step: a step run now records what it makes")
            return self.run(cmd)
        made = _deferred_outputs(cmd, self, outputs)
        call = cmd if type(cmd).__name__ == "Call" else _dialog_call(cmd, self)
        code = call.to_code() if call is not None else cmd.to_code()
        _check_code(cmd, code)
        record = _deferred(self, CommandRecord(cmd, code, ok=False, outputs=made, call=call))
        errors = span_errors(cmd) + ([record.note] if record.note else [])  # the note: what it uses must exist now
        if errors:
            raise CommandError("; ".join(errors))
        if not self._redoing:
            self._redo.clear()
        state = self._undo_state()
        self.history.append(record)
        self.dirty = True
        self._undo.append({"state": state, "after": self._snapshot(), "step": record, "frozen": set(self.frozen)})
        del self._undo[:-UNDO_STEPS]
        self._emit("step", records=(record,), detail={"deferred": True})
        return None

    def _undo_state(self) -> dict[str, Any]:
        return {"objects": dict(self.objects), "history": list(self.history), "versions": dict(self.versions),
                "ids": dict(self._ids), "made": set(self.made), "loaded": dict(self.loaded), "opened": dict(self.opened),
                "sources": dict(self.sources), "source_texts": dict(self.source_texts), "initial": dict(self.initial), "frozen": set(self.frozen)}

    def _restore_state(self, state: dict[str, Any]) -> None:
        """Put back the objects, history and what goes with them as ``_undo_state`` kept them."""
        self.objects.clear()
        self.objects.update(state["objects"])
        self.history[:] = state["history"]
        self.versions, self._ids = dict(state["versions"]), dict(state["ids"])
        self.made, self.frozen = set(state["made"]), set(state["frozen"])
        self.loaded, self.opened, self.initial = dict(state["loaded"]), dict(state["opened"]), dict(state["initial"])
        self.sources = dict(state.get("sources", self.sources))
        self.source_texts = dict(state.get("source_texts", self.source_texts))

    def undo_blocked(self) -> str | None:
        """Why the last step cannot be undone, or None if it can."""
        if not self._undo:
            return "there is no step to undo (typed code, and opening a project, start afresh)"
        entry = self._undo[-1]
        if self._snapshot() != entry["after"]:
            return "objects have changed since the last step (in typed code or by hand), so it cannot be undone"
        if self.frozen != entry["frozen"]:
            return "results were frozen or unfrozen since the last step, so it cannot be undone"
        kept = entry["state"]["history"]
        n = len(kept)
        if len(self.history) <= n or self.history[n] is not entry["step"] or any(a is not b for a, b in zip(self.history, kept)):
            return "the history has changed since the last step (cleaned up, or steps removed), so it cannot be undone"
        return None

    def undo_changes(self) -> set[str]:
        """The objects Undo would remove or replace (empty if it cannot undo)."""
        if self.undo_blocked() is not None:
            return set()
        before = self._undo[-1]["state"]["objects"]
        return {n for n, v in self.objects.items() if before.get(n, _MISSING) is not v}

    def undo_label(self) -> str:
        """The step Undo would take back, as its code's first line ("" if none)."""
        if self.undo_blocked() is not None:
            return ""
        step = self.history[len(self._undo[-1]["state"]["history"])]
        line = step.code.strip().splitlines()[0] if step.code.strip() else type(step.command).__name__
        return line if len(line) <= 60 else line[:57] + "…"

    def undo(self) -> CommandRecord:
        """Take back the last dialog step: the objects as they were before it, and its record (with the recalculation
        after it) out of the history. Only while the objects are as the step left them; the last 20 steps."""
        reason = self.undo_blocked()
        if reason is not None:
            raise CommandError(reason)
        state = self._undo.pop()["state"]
        undone = self.history[len(state["history"])]
        removed = tuple(self.history[len(state["history"]):])  # the step, and the recalculation after it
        self._restore_state(state)
        self.dirty = True
        self.push()
        self._redo.append({"command": undone.command, "after": self._snapshot(), "frozen": set(self.frozen),
                           "history": list(self.history)})
        del self._redo[:-UNDO_STEPS]
        self._emit("undone", records=removed)
        return undone

    def redo_blocked(self) -> str | None:
        """Why the last step undone cannot be run again, or None if it can."""
        if not self._redo:
            return "there is no step to redo (a new step, typed code or opening a project start afresh)"
        entry = self._redo[-1]
        if self._snapshot() != entry["after"] or self.frozen != entry["frozen"]:
            return "objects have changed since the undo (in typed code or by hand), so the step cannot be redone"
        if len(self.history) != len(entry["history"]) or any(a is not b for a, b in zip(self.history, entry["history"])):
            return "the history has changed since the undo, so the step cannot be redone"
        return None

    def redo_label(self) -> str:
        """The step Redo would run again, as its code's first line ("" if none)."""
        if self.redo_blocked() is not None:
            return ""
        command = self._redo[-1]["command"]
        line = (_dialog_code(command, self) or "").strip().splitlines()
        text = line[0] if line else type(command).__name__
        return text if len(text) <= 60 else text[:57] + "…"

    def redo(self) -> CommandRecord:
        """Run the last step undone again, as it was recorded (with the recalculation after it): what Undo took back,
        in order, while the objects are as Undo left them. A new step clears what can be redone once it is recorded
        (a dialog step that fails or is cancelled changes nothing, and keeps it; typed code always clears it).
        Observers hear of it as a step, as of any step run."""
        reason = self.redo_blocked()
        if reason is not None:
            raise CommandError(reason)
        entry = self._redo.pop()
        steps = len(self.history)
        self._redoing = True
        try:
            self.run(entry["command"])
        except Exception:
            self._redo.append(entry)  # still there to redo, once whatever stopped it is fixed
            raise
        finally:
            self._redoing = False
        if self._redo:  # the step undone before this one now follows from where the redo left the session
            self._redo[-1].update(after=self._snapshot(), frozen=set(self.frozen), history=list(self.history))
        return self.history[steps]

    def _run(self, cmd: Command) -> Any:
        settle = getattr(cmd, "as_recorded", None)
        if settle is not None:  # fields fixed when the step first runs (a forecast round's creation time): replay keeps them;
            cmd = settle(self) if _takes_session(settle) else settle()  # or settled from the session (a report's cautions)
        errors = span_errors(cmd) + cmd.validate(self)
        if errors:
            raise CommandError("; ".join(errors))
        call = _dialog_call_before(cmd, self)  # a call built from the session: as it is before the step
        code = call.to_code() if call is not None else cmd.to_code()  # as _dialog_code
        _check_code(cmd, code)  # a step that cannot be written as Python is neither run nor recorded
        self._remember_initial()
        before = self._snapshot()
        reads = _step_reads(cmd, self, before, call)
        hidden = _shadowing(cmd, code, self.objects, reads)
        if hidden:  # pymetrix's own names are written pymetrix.nowcast.combine(...); Python's and NumPy's cannot be
            code = _qualify(code, [n for n in hidden if n in _pymetrix_names()])
            refused = [n for n in hidden if n not in _pymetrix_names()]
            if refused and not (self._opening or self._recomputing):  # replays run as saved
                raise CommandError("; ".join(
                    f"this step's Python uses {n} (imported by the session's script), and a result named {n} would hide it "
                    f"there, so the script would fail: name the result something else, e.g. {n}_1" for n in refused))
        from time import perf_counter

        cautions = tuple(self.cautions(reads)) if not self._recomputing else ()
        self.current_cautions = list(cautions)
        started = perf_counter()
        recorder = None
        from ..models.source_files import reading_model_files

        # replaying a recorded step (opening a project, a recalculation) reads model files from the copies kept;
        # a step run now reads the files themselves
        pinned = self._pinned_sources() if (self._opening or self._recomputing) else None
        from .. import progress

        running = progress.current()
        reported = running.reports if running is not None else 0
        typed = type(cmd).__name__ == "RunCode"
        # the session as it was: put back whole if the step does not finish (see _staged)
        staged = self._staged()
        try:
            with reading_model_files(pinned) as model_files:
                if self.record_calls and typed and getattr(cmd, "replayable", False):
                    from .._api import recording

                    with recording(self.namespace, source=cmd.source) as recorder:  # type: ignore[attr-defined]
                        result = cmd.run(self)
                else:
                    result = cmd.run(self)
            # what the step made is registered (versions, and a dataset's fingerprints: some 0.6 s for 240,000 x 64)
            # before the last check, not after it while it is published: a Cancel meanwhile still stops the step
            self._snapshot()
            self._last_check(running, reported, staged)
        except BaseException as exc:
            from ..progress import Cancelled

            if not typed:  # typed code keeps what it did before it failed, as Python does
                self._roll_back(staged)
            if not isinstance(exc, Exception):
                raise
            if not isinstance(exc, Cancelled):  # a cancelled step leaves no trace in the history: as if never run
                shown, shown_code, error = _without_secrets(cmd, code, str(exc), recorder)
                # a read from a file or a data service that fails (a connector refused, a file not there) made nothing
                # and would only fail again: it is not kept in the history, and the error says so
                kept = load_target(cmd) is None or self._opening or self._recomputing
                self._record(shown, shown_code, False, error, before, reads, perf_counter() - started, cautions, kept=kept)
                if not kept:
                    exc.add_note(READ_NOT_KEPT)
            else:  # but observers hear of it
                self._emit("cancelled", code=code, detail={"command": type(cmd).__name__})
            raise
        finally:
            self.current_cautions = []
        target = load_target(cmd)
        if target is not None and target in self.objects:
            self.loaded[target] = self.objects[target]
        self.sources.update(model_files.files)
        read = self._kept_sources(model_files.files)
        cautions += _model_file_cautions(model_files, code)
        self._note_reads([cmd])
        calls = self._typed_calls(cmd.code, recorder, result, before) if recorder is not None else None  # type: ignore[attr-defined]
        first = len(self.history)
        if calls:
            self._record_calls(calls, before, perf_counter() - started, cautions)
        else:
            cmd, code, _ = _without_secrets(cmd, code, None, recorder)
            self._record(cmd, code, True, None, before, reads, perf_counter() - started, cautions, call)
        if read:
            for i in range(first, len(self.history)):
                self.history[i] = replace(self.history[i], sources=dict(read))
        for i in range(first, len(self.history)):  # a load step keeps the dataset as it read it (projects save it by step)
            into = load_target(self.history[i].command) or vintage_target(self.history[i].command)  # and a vintage read its table
            if into is not None and into in self.objects:
                self.history[i] = replace(self.history[i], loaded=self.objects[into])
        self.push()
        if not self._recomputing:
            self.recalculation_stopped = False
        try:
            self._after_change()
        except Exception as exc:
            from ..progress import Cancelled

            if not isinstance(exc, Cancelled):
                raise
            self.recalculation_stopped = True  # the step is recorded; what depends on it stays out of date
        return result

    def _staged(self) -> dict[str, Any]:
        """What a step can change, as it is before the step runs: its objects, their versions and lineage (which objects
        commands made, the datasets and files read for the project), the frozen set and plugins' attachments. A step
        that does not finish (it fails, or is cancelled, inside or after its run) has all of it put back together
        (``_roll_back``), so the session, its saved project and its script still agree on the last step that did."""
        state = self._undo_state()
        del state["history"]  # a failed step keeps its (failed) record; a cancelled one never adds one
        state["attachments"] = {k: dict(v) for k, v in self.attachments.items()}
        return state

    def _roll_back(self, state: dict[str, Any]) -> None:
        """Put back what ``_staged`` kept, and the code namespace with it."""
        self._restore_state({**state, "history": self.history})
        self.attachments = {k: dict(v) for k, v in state["attachments"].items()}
        self.push()

    def _last_check(self, running: Any, reported: int, staged: dict[str, Any]) -> None:
        """The last check for Cancel, once the step has run and before its results are published (recorded in History,
        their versions raised, recalculation after them): a step that can be stopped (it reported progress) and was
        cancelled after its last report has its results taken back, the session as it was, and stops (``Cancelled``),
        as if Cancel had come a moment earlier. A step that never reports finishes and is recorded, as before; so is
        one that changed a dataset in place, which cannot be taken back.

        This is where a step's results are committed: a Cancel pressed before it always wins. So the work of putting
        them in place is done before it (``_run`` registers the new objects first), and only recording the step, which
        cannot be taken back once observers have heard of it, comes after; a Cancel then is too late, and the step is
        recorded (the task says so: ``Task.committed``)."""
        from ..progress import Cancelled

        if running is None or running.reports <= reported:
            return
        with running.lock:  # Cancel pressed from here on is too late, and is said to be (``Task.cancel``)
            if not running.cancelled:
                running.committed = True
                return
        for name, obj in staged["objects"].items():  # a dataset changed in place (same object, other series): it cannot be undone
            version = staged["versions"].get(name)
            if self.objects.get(name) is obj and version in self._series and series_fingerprint(obj) != self._series[version]:
                return
        self._roll_back(staged)
        raise Cancelled("cancelled")

    def _load_step(self, name: str) -> CommandRecord | None:
        """The step that last read ``name`` from its source (Load data, Load from connector or ``Dataset.read``; a
        model's file: Import Dynare file, Import IRIS file, ``read_mod``, ``read_iris``; or a real-time database's
        vintages: Vintages from ALFRED…, ``read_vintages``)."""
        return next((r for r in reversed(self.history) if r.ok and not r.pruned
                     and name in (load_target(r.command), model_target(r.command), vintage_target(r.command))), None)

    def refreshable(self) -> list[str]:
        """The datasets and models File → Refresh data… can read again: those a load step read from a file or a data
        service, those an import step read from a model file, and the vintages a step read from a real-time database."""
        models = {t(r.command) for r in self.history if r.ok and not r.pruned for t in (model_target, vintage_target)} - {None}
        return sorted(n for n in set(self.loaded) | models if n in self.objects and self._load_step(n) is not None)

    def refresh(self, *names: str) -> list[CommandRecord]:
        """Read datasets again from their sources (all those ``refreshable`` lists, or the ones named): File → Refresh
        data…. A project keeps the data as it was read, so opening it gives the same numbers whatever the source holds
        by then; refreshing takes the source's current data (a load pinned to a vintage reads that vintage again).
        The same goes for a model imported from a file (a Dynare ``.mod`` and the files it includes, an IRIS
        ``.model``): the project keeps the files as read, and refreshing the model reads them as they are now; and for
        vintages read from a real-time database (``read_vintages``): refreshing reads the database again, taking the
        vintages published since (ALFRED's answer kept on disk is used if it is less than a day old).

        Each load step runs again, recorded as a new step, and so do the later steps that changed the dataset in place
        (series generated or added to it), all in the order they first ran: a series added from another dataset that is
        refreshed too is added as refreshed. What was computed from the dataset is then out of date, and so is a
        dataset not refreshed that a step changed in place with what was (``_chain``): Automatic mode recomputes them,
        Manual mode marks them. Typed code that changed the dataset is not run again: the refresh is
        refused, naming the step, so the change can be made again by hand after refreshing. Returns the steps run."""
        wanted = list(names) or self.refreshable()
        plans: list[tuple[CommandRecord, list[CommandRecord]]] = []
        for name in wanted:
            step = self._load_step(name)
            if step is None or name not in self.objects:
                raise SpecificationError(f"{name} was not read from a file or a data service, so it cannot be refreshed"
                                         + (f" (refreshable: {', '.join(self.refreshable())})" if self.refreshable() else ""))
            later = [r for r in self.history[self.history.index(step) + 1:]
                     if r.ok and not r.pruned and name in r.writes and name in r.reads]
            typed = [r for r in later if type(r.command).__name__ == "RunCode"]
            if typed:
                raise SpecificationError(f"{name} was changed by typed code after it was read ({typed[0].code.strip().splitlines()[0]!r}), "
                                         "which refreshing would not run again: refresh it in code, or make the change again after "
                                         "refreshing")
            plans.append((step, later))
        # the loads and the steps after them run again in the order they first ran, whichever dataset each is for: a
        # dataset that takes series from another (Add series from another dataset) takes them refreshed, whichever was
        # read first; a step that changed two of them runs once
        replay = sorted({id(r): r for step, later in plans for r in (step, *later)}.values(), key=self.history.index)
        start = len(self.history)
        # the reload and the steps that change the dataset in place are one refresh: what depends on the dataset is
        # recalculated once the revised dataset is whole again (its generated series back), not in between; if a step
        # fails, the workspace keeps the dataset as it was before the refresh, and the failure stays in the history.
        # A failed refresh is taken back whole, as the person sees it too: Undo and Redo as they were (the steps it
        # ran would have pushed the oldest Undo step out of a full list, and cleared Redo), and unsaved only if it was
        state, dirty = self._undo_state(), self.dirty
        undo, redo = list(self._undo), [dict(entry) for entry in self._redo]
        redoable = self.redo_blocked() is None
        self._refreshing = True
        try:
            for r in replay:
                self.run(r.command)
        except BaseException:
            failed = [r for r in self.history[start:] if not r.ok]
            self._restore_state(state)
            self.history += failed
            self._undo[:], self._redo[:] = undo, redo
            if redoable and self._redo:  # nothing changed, failed records added: the redo follows them (_keeping_redo)
                self._redo[-1]["history"] = list(self.history)
            self.dirty = dirty  # the failed records are not saved with the project: nothing to save
            self.push()
            raise
        finally:
            self._refreshing = False
        steps = self.history[start:]
        try:
            self._after_change()
        except Exception as exc:
            from ..progress import Cancelled

            if not isinstance(exc, Cancelled):
                raise
            self.recalculation_stopped = True
        return steps

    def _typed_calls(self, code: str, recorder: Any, result: Any, before: dict[str, int]) -> list[Any] | None:
        """The API calls typed code consists of (see ``pymetrix.calls.as_calls``), if it can be replayed as them: each
        result kept under a name used once, and each object a call uses existing before it."""
        from ..calls import as_calls

        calls = as_calls(code, recorder, self.namespace, result)
        if not calls:
            return None
        outputs = [c.output for c in calls if c.output]
        if len(outputs) != len(set(outputs)) or any(o not in self.objects for o in outputs):
            return None
        known = set(before)
        for c in calls:
            if not c.refs() <= known:
                return None
            known |= {c.output} if c.output else set()
        return calls

    def _note_reads(self, commands: list[Any]) -> None:
        """Data read by a typed ``Dataset.read`` call is kept like Load data's: projects save the data as read, so
        reopening one uses the same data, whatever the source holds by then (its vintage request says when)."""
        for c in commands:
            if type(c).__name__ == "Call" and c.function == "pymetrix:dataset.read" and c.output in self.objects:
                self.loaded[c.output] = self.objects[c.output]

    def _record_calls(self, calls: list[Any], before: dict[str, int], seconds: float, cautions: tuple[str, ...]) -> None:
        """Record typed code as the API calls it made, one step each."""
        self._note_reads(calls)
        after = self._snapshot()
        local = dict(before)
        start = len(self.history)
        for c in calls:
            writes = {c.output: after[c.output]} if c.output in after else {}
            reads = {n: local[n] for n in c.refs() if n in local}
            record = CommandRecord(c, c.to_code(), True, reads=reads, writes=writes, schema=_whole_datasets(c, c, set(reads)),
                                   seconds=seconds / len(calls), outputs=tuple(writes),
                                   cautions=(*cautions, *self._result_cautions(writes)), call=c)
            self.history.append(record)
            local.update(writes)
            self.made |= set(writes)
            _note_call(self, c)
        self.dirty = True
        self._emit("step", records=tuple(self.history[start:]))

    def restore(self, cmd: Command, objects: dict[str, Any], seconds: float = 0.0) -> CommandRecord:
        """Record a step whose results are already known (from a project's results cache) without running it."""
        self._remember_initial()
        before = self._snapshot()
        reads = _step_reads(cmd, self, before)
        self.objects.update(objects)
        # the code from the session (as when it ran): a dialog whose call depends on what it names (a nowcast backtest,
        # taken as nb.as_backtest()) writes it from the objects, not from the step alone
        record = self._record(cmd, _dialog_code(cmd, self), True, None, before, reads, seconds)
        self.push()
        return record

    # -- calculation: automatic or manual, frozen results, dead ends and deferred steps ----------

    def set_mode(self, mode: str) -> None:
        """``"automatic"``: out-of-date results are recomputed after every step, in dependency order (frozen ones
        excepted); ``"manual"``: they are marked out of date until ``recompute()`` (the app's Recalculate)."""
        if mode not in ("automatic", "manual"):
            raise SpecificationError("the calculation mode is 'automatic' or 'manual'")
        self.mode = mode
        self.dirty = True
        self._after_change()

    def freeze(self, *names: str) -> None:
        """Keep these results as they are: never recomputed, even when their inputs change, until unfrozen."""
        unknown = [n for n in names if n not in self.objects]
        if unknown:
            raise NotFoundError(f"no objects named {unknown}")
        self.frozen |= set(names)
        self.dirty = True

    # -- the report outline: figures, tables and results collected from every workspace ------------------

    def add_to_report(self, source: str, tab: str | None = None, caption: str = "") -> dict[str, Any]:
        """Put a result in the report outline: one of its tabs (a figure or a table), or, without ``tab``, its
        summary and graph (``views.report_defaults``: a forecast round's paths and graph with its judgement and
        conditions). Collecting is not a step: exporting the outline is (the Report panel's Export…)."""
        from ..views import titles

        if source not in self.objects:
            raise NotFoundError(f"no object named {source!r}")
        if tab is not None and tab not in titles(self.objects[source]):
            raise NotFoundError(f"{source} has no tab {tab!r}; its tabs are {', '.join(titles(self.objects[source]))}")
        item = {"kind": "item", "source": source, "tab": tab, "caption": caption}
        self.report_outline.append(item)
        self.dirty = True
        return item

    def add_report_heading(self, text: str, level: int = 2) -> None:
        if level not in (1, 2, 3):
            raise SpecificationError("a heading's level is 1, 2 or 3")
        self.report_outline.append({"kind": "heading", "text": str(text), "level": int(level)})
        self.dirty = True

    def add_report_text(self, text: str) -> None:
        self.report_outline.append({"kind": "text", "text": str(text)})
        self.dirty = True

    def move_report_item(self, index: int, to: int) -> None:
        item = self.report_outline.pop(index)
        self.report_outline.insert(max(0, min(to, len(self.report_outline))), item)
        self.dirty = True

    def remove_report_item(self, index: int) -> None:
        self.report_outline.pop(index)
        self.dirty = True

    # -- working sets: the series of a large dataset the app's lists show ---------------------------------

    def set_working_set(self, dataset: str, spec: str | None) -> list[str]:
        """Show only some of a dataset's series in the app: in every dialog's series lists, the spreadsheet and the
        dataset's window. ``spec`` is patterns (``"gdp_*, cpi*, u"``) or the name of a selection; None or "" shows
        every series again. A view, not a step: commands still record the series they use by name, so scripts run
        the same. Returns the series it shows."""
        if not spec or not str(spec).strip():
            self.working_sets.pop(dataset, None)
            self.dirty = True
            return list(self[dataset].names) if dataset in self.objects else []
        names = self._resolve_working_set(dataset, str(spec).strip())
        if not names:
            raise SpecificationError(f"{spec!r} matches no series of {dataset}")
        self.working_sets[dataset] = str(spec).strip()
        self.dirty = True
        return names

    def working_set(self, dataset: str) -> list[str] | None:
        """The series a dataset's working set shows (None: no working set, every series)."""
        spec = self.working_sets.get(dataset)
        if not spec or dataset not in self.objects:
            return None
        try:
            return self._resolve_working_set(dataset, spec)
        except Exception:  # noqa: BLE001 - a selection removed or a pattern gone stale: show everything
            return None

    def _resolve_working_set(self, dataset: str, spec: str) -> list[str]:
        from ..data import Dataset
        from ..selection import Selection

        data = self.objects.get(dataset)
        if not isinstance(data, Dataset):
            raise SpecificationError(f"no dataset named {dataset!r}")
        chosen = self.objects.get(spec)
        if isinstance(chosen, Selection):  # a selection: its series, those the dataset has
            return [n for n in chosen if n in data.names]
        patterns = [p.strip() for p in spec.split(",") if p.strip()]
        found = set(data.series(*patterns))  # names and patterns, as Data > Select series reads them
        return [n for n in data.names if n in found]

    def unfreeze(self, *names: str) -> None:
        """Let these results (all, without names) be recomputed again."""
        self.frozen -= set(names or self.frozen)
        self.dirty = True
        self._after_change()

    def _after_change(self) -> None:
        if self.mode == "automatic" and not self._recomputing and not self._refreshing:
            self.recompute()

    def needed(self) -> list[bool]:
        """For each step of the history, whether the current objects depend on it. Typed code, steps that write
        nothing (exports, saved rounds) and deferred steps always count; pruned steps never do."""
        wanted = set(self._snapshot().values())
        keep = [False] * len(self.history)
        for i in range(len(self.history) - 1, -1, -1):
            r = self.history[i]
            if r.pruned or not (r.ok or r.skipped or r.deferred):
                continue
            if r.typed or r.skipped or r.deferred or not r.writes or any(v in wanted for v in r.writes.values()):
                keep[i] = True
                wanted |= set(r.reads.values())
        return keep

    def dead_ends(self) -> list[CommandRecord]:
        """Steps nothing current depends on: results later replaced or deleted, and the steps only they used."""
        return [r for r, k in zip(self.history, self.needed()) if not k and (r.ok or r.pruned)]

    def prune(self) -> list[CommandRecord]:
        """Remove the dead ends from the history (and so from the script and the saved project)."""
        dead = {id(r) for r in self.dead_ends()}
        removed = [r for r in self.history if id(r) in dead]
        self.history = [r for r in self.history if id(r) not in dead]
        if removed:
            self.dirty = True
            self._emit("removed", records=tuple(removed), detail={"reason": "dead ends cleaned up"})
        return removed

    def pending(self) -> dict[str, CommandRecord]:
        """Results not computed yet (deferred when the project was opened, or added with ``add(cmd, deferred=True)``):
        name -> the step that makes it."""
        return {n: r for r in self.history if r.deferred for n in r.outputs}

    def compute(self, names: Any = None) -> list[CommandRecord]:
        """Run deferred steps, in history order: all, or those that make (or lead to) the named results. Each runs
        against the objects it reads as they were at its place (``CommandRecord.inputs``), as if it had run there."""
        from ..output import quiet_show

        done: list[CommandRecord] = []
        # steps held when the project opened (they write files: run_held runs them), and those that use what they make
        # or the files they write (a comparison reading the store held saves write), and the steps using theirs
        blocked = {n for r in self.history if r.held for n in r.outputs}
        steps = []
        for i, r in enumerate(self.history):
            if not r.deferred or r.held:
                continue
            if (blocked and _mentioned(r, sorted(blocked))) or _waits_for(self.history, r, i):
                blocked |= set(r.outputs)
            else:
                steps.append(i)
        if names is not None:  # the deferred steps the named results need, back through their inputs
            need, chosen = set(names), set()
            produced = [n for j in steps for n in self.history[j].outputs]
            for i in reversed(steps):
                r = self.history[i]
                if set(r.outputs) & need:
                    chosen.add(i)
                    need |= _mentioned(r, produced)
            steps = [i for i in steps if i in chosen]
        with quiet_show():
            for i in steps:
                self._recomputing = True
                try:
                    self._step_sources = self.history[i].sources or None  # the model files as the step read them
                    with _generator_of(self.history[i]), self._inputs_at(self.history[i]):  # as at its place
                        self.run(self.history[i].command)
                finally:
                    self._recomputing = False
                    self._step_sources = None
                done.append(self.history.pop())
                self.history[i] = done[-1]
        self._refresh_waits()
        self.push()
        self._after_change()
        return done

    def _refresh_waits(self) -> None:
        """Bring the notes of steps waiting for held ones up to date (some have run since)."""
        pending = set(self.pending())
        for j, r in enumerate(self.history):
            note = r.note
            if r.deferred and not r.held and r.note.startswith(WAIT_NOTE):
                waits = _waits_for(self.history, r, j)
                note = _wait_note(self.history, waits) if waits else ""
            elif r.held and "; it uses " in r.note:
                base, _, _ = r.note.partition("; it uses ")
                using = sorted(_mentioned(r, sorted(pending - set(r.outputs))))
                note = base + (USES_NOTE.format(names=", ".join(using)) if using else "")
            if note != r.note:  # (a record unchanged stays the same object: callers hold it, as run_held's argument)
                self.history[j] = replace(r, note=note)

    def held(self) -> list[CommandRecord]:
        """The steps that write files (exports) kept unrun when the project was opened: ``run_held`` runs one."""
        return [r for r in self.history if r.held]

    def run_held(self, step: CommandRecord | int, path: str | None = None) -> CommandRecord:
        """Run a step held when the project was opened because it writes files outside it (``held``): to the file
        (or folder) it names, or to ``path`` instead. It runs now, on the results as they are, and its record takes
        the held step's place in the history; returns it. Opening a project never writes files: only this, called by
        you, does."""
        from ..output import quiet_show

        i = step if isinstance(step, int) else next((j for j, r in enumerate(self.history) if r is step), -1)
        if not 0 <= i < len(self.history) or not self.history[i].held:
            raise SpecificationError("that step is not one held when the project was opened")
        record = self.history[i]
        cmd = record.command if path is None else record.command.with_destination(str(path))
        waiting = sorted(n for n in self.pending() if n not in record.outputs)
        if waiting and (missing := sorted(_mentioned(record, waiting))):
            raise SpecificationError(f"compute {', '.join(missing)} first: the step uses them")
        before = len(self.history)
        with quiet_show():  # run now, as the dialog would (an export says the cautions of the results as they are)
            try:
                self._step_sources = record.sources or None
                with _generator_of(record):
                    self.run(cmd)
            finally:
                self._step_sources = None
        if len(self.history) <= before:
            raise SpecificationError("the step did not run")
        done = self.history.pop()
        self.history[i] = done
        if path is not None:  # written elsewhere: the steps not run yet that name its file (or folder) follow it there
            old, new = _written_paths(record.command), written_files(cmd)
            for j in range(i + 1, len(self.history)):
                r = self.history[j]
                if r.deferred and len(new) == 1 and (moved := _redirected(r.command, old, new[0])) is not r.command:
                    call = moved if type(moved).__name__ == "Call" else _dialog_call(moved, self) if r.call is not None else None
                    self.history[j] = replace(r, command=moved, code=moved.to_code(), call=call)
        self._refresh_waits()
        self.dirty = True
        self.push()
        self._after_change()
        return done

    @contextmanager
    def _inputs_at(self, record: CommandRecord) -> Iterator[None]:
        """Run a deferred step against the objects it reads as they were at its place in the history: those a later
        step has replaced since are put back for the step, then the current ones again (unless the step writes them)."""
        current = self._snapshot()
        swapped = {n: (self.objects.get(n, _MISSING), current.get(n), self._ids.get(n)) for n in record.inputs
                   if n in record.reads and current.get(n) != record.reads[n]}
        for n in swapped:
            self.objects[n] = record.inputs[n]
            self.versions[n], self._ids[n] = record.reads[n], id(record.inputs[n])
        try:
            yield
        finally:
            written = set(self.history[-1].writes) if self.history and self.history[-1].command is record.command else set()
            for n, (obj, version, ident) in swapped.items():
                if n in written:
                    continue
                if obj is _MISSING:
                    self.objects.pop(n, None)
                    self.versions.pop(n, None)
                    self._ids.pop(n, None)
                else:
                    self.objects[n], self.versions[n], self._ids[n] = obj, version, ident  # type: ignore[assignment]

    # typed code: the Immediate window runs cells itself and reports them here

    def push(self) -> None:
        """Copy the workspace objects into the code namespace (after a dialog command changed them)."""
        for name in [n for n, v in self.namespace.items() if is_workspace_value(n, v) and n not in self.objects]:
            del self.namespace[name]
        self.namespace.update(self.objects)

    def pull(self) -> None:
        """Take objects created, replaced or deleted by typed code into the workspace."""
        current = {n: v for n, v in self.namespace.items() if is_workspace_value(n, v)}
        for name in [n for n in self.objects if n not in current]:
            del self.objects[name]
        for name, value in current.items():
            if self.objects.get(name, _MISSING) is not value:
                self.objects[name] = value

    def begin_code(self) -> dict[str, int]:
        """Call before typed code runs elsewhere (the Immediate window); pass the result to ``end_code``."""
        self._remember_initial()
        self.push()
        if self.record_calls:
            from .._api import recording

            self._code_recording = recording(self.namespace, source="immediate")
            self._code_recording.__enter__()
        return self._snapshot()

    def end_code(self, before: dict[str, int], code: str, ok: bool, error: str | None = None, source: str = "immediate") -> CommandRecord:
        """Record typed code that has already run in ``self.namespace``."""
        from .code import RunCode

        self._redo.clear()
        self._undo.clear()  # typed code may change objects in place: the steps before it cannot be undone

        recorder = None
        if self._code_recording is not None:
            recorder = self._code_recording.recorder
            self._code_recording.__exit__(None, None, None)
            self._code_recording = None
        self.pull()
        cmd = RunCode(code, source=source)  # type: ignore[arg-type]
        calls = None
        if ok and recorder is not None and cmd.replayable:
            from dataclasses import replace

            recorder.calls = [(replace(c, source=source), v) for c, v in recorder.calls]
            last = recorder.calls[-1][1] if recorder.calls else None
            calls = self._typed_calls(code, recorder, last, before)
        if calls:
            self._record_calls(calls, before, 0.0, ())
            self._after_change()
            return self.history[-1]
        cmd, code, error = _without_secrets(cmd, cmd.to_code(), error, recorder)  # type: ignore[assignment]
        record = self._record(cmd, code, ok, error, before, cmd.reads(self, before))
        if ok:
            self._after_change()
        return record

    def run_code(self, code: str, source: str = "script") -> Any:
        """Run Python in the session's namespace and record it, as the Immediate window does."""
        from .code import RunCode

        return self.run(RunCode(code, source=source))

    def resolved_failures(self) -> dict[int, int]:
        """Failed dialog steps that a later step of the same dialog on the same target ran successfully: the failed
        step's place in the history -> the place of the step that resolved it. They stay in the history (greyed) but
        are no longer problems; nothing else changes (failed steps are never saved or replayed). Undoing the
        successful step makes the failure count again."""
        out: dict[int, int] = {}
        later: dict[tuple[str, Any], int] = {}  # retry key -> the earliest later successful step
        for i in range(len(self.history) - 1, -1, -1):
            record = self.history[i]
            key = _retry_key(record)
            if key is None:
                continue
            if record.ok:
                later[key] = i
            elif not record.skipped and key in later:
                out[i] = later[key]
        return out

    # -- stale results ----------------------------------------------------------------------

    def producer(self, name: str) -> CommandRecord | None:
        """The step that made the current version of ``name`` (None for objects placed directly)."""
        version = self._snapshot().get(name)
        return next((r for r in reversed(self.history) if r.ok and r.writes.get(name) == version), None)

    def _writers(self) -> dict[int, CommandRecord]:
        """Each version of an object -> the step that wrote it (the last one, as ``producer``)."""
        return {v: r for r in self.history if r.ok for v in r.writes.values()}

    def _chain(self, name: str, writers: dict[int, CommandRecord] | None = None,
               versions: dict[str, int] | None = None) -> list[CommandRecord]:
        """The steps that made the current version of ``name``, in order: the step that made it (a load, a
        derivation) and those that then changed it in place (series generated, added from another dataset, filtered
        into it...), each working on the version the one before wrote. One step for most results (``producer``);
        none for an object placed directly. The chain stops at typed code kept as code, which is not run again. Only a
        dataset's goes back past its last step: other results changed in place (a forecast round adjusted, a model
        whose parameters were set) are taken from their last step, as they always were."""
        from ..data import Dataset

        writers = self._writers() if writers is None else writers
        out: list[CommandRecord] = []
        version, seen = (self._snapshot() if versions is None else versions).get(name), set()
        whole = not isinstance(self.objects.get(name), Dataset)
        while version is not None and version not in seen and not (whole and out):
            seen.add(version)
            record = writers.get(version)
            if record is None:
                break
            out.append(record)
            if record.typed:
                break
            version = record.reads.get(name)
        out.reverse()
        return out

    def stale(self, frozen: bool = False) -> dict[str, str]:
        """Objects computed from inputs that have changed since: name -> reason. Frozen results count as up to
        date (so nothing is recomputed because of them); ``frozen=True`` lists instead the frozen results whose
        inputs have changed. A dataset changed in place counts as out of date when what any of the steps that made it
        used has changed (``_chain``): a series added from another dataset that was read again, not only the last
        series generated into it."""
        return {n: why for n, (why, _) in self._stale_steps(frozen).items()}

    def _stale_steps(self, frozen: bool = False) -> dict[str, tuple[str, int]]:
        """``stale``, with the place in each object's ``_chain`` of the first step that is out of date."""
        versions = self._snapshot()
        writers = self._writers()
        memo: dict[str, tuple[str, int] | None] = {}

        def reason(name: str, seen: frozenset[str]) -> tuple[str, int] | None:
            if name in self.frozen and seen:
                return None  # a frozen input is taken as it is (before the memo, which holds its own warning)
            if name in memo:
                return memo[name]
            why = None
            for at, record in enumerate(self._chain(name, writers, versions)):
                for used, version in record.reads.items():
                    if used in record.writes:
                        continue  # updated by the same step, e.g. adding a series to data
                    if versions.get(used) != version:
                        changed = self._change(used, version, versions.get(used), name, record.series.get(used),
                                               used in record.schema)
                        if changed:
                            why = (changed, at)
                            break
                    if used not in seen and reason(used, seen | {name}):
                        why = (f"it depends on {used}, which is out of date", at)
                        break
                if why:
                    break
            memo[name] = why
            return why

        found = {n: r for n in self.objects if (r := reason(n, frozenset()))}
        return {n: r for n, r in found.items() if (n in self.frozen) == frozen}

    def _chain_reads(self, name: str) -> dict[str, int]:
        """What the steps that made ``name`` read (``_chain``), less what each wrote itself."""
        reads: dict[str, int] = {}
        for record in self._chain(name):
            reads.update({u: v for u, v in record.reads.items() if u not in record.writes})
        return reads

    def _change(self, used: str, then: int, now: int | None, name: str, only: frozenset[str] | None = None,
                whole: bool = False) -> str | None:
        """Why ``used`` counts as changed for ``name`` (None: only series were added to a dataset, or
        only series the step did not use, when ``only`` lists those it did). For a step that used the dataset whole
        (``whole``: Check data), a series added counts too."""
        if now is None:
            return f"{used} no longer exists"
        old, new = self._series.get(then), self._series.get(now)
        if old is None or new is None:
            return f"{used} has changed since {name} was computed"
        if old["(rows)"] != new["(rows)"]:
            return f"the periods or entities of {used} have changed since {name} was computed"
        if old.get("(sample)") != new.get("(sample)"):
            return f"the active sample of {used} has changed since {name} was computed"
        changed = [s for s in old if s not in ("(rows)", "(sample)") and old[s] != new.get(s) and (only is None or s in only)]
        if whole:
            added = [s for s in new if s not in old]
            if added and not changed:
                listed = ", ".join(added[:3]) + (" …" if len(added) > 3 else "")
                return f"{listed} {'was' if len(added) == 1 else 'were'} added to {used} since {name} was computed"
        if not changed:
            return None
        listed = ", ".join(changed[:3]) + (" …" if len(changed) > 3 else "")
        return f"{listed} in {used} {'has' if len(changed) == 1 else 'have'} changed since {name} was computed"

    def recompute(self, names: Any = None) -> list[CommandRecord]:
        """Re-run, in history order, the steps that produced stale objects (all, or those named). Named results are
        recomputed with the out-of-date results they depend on, upstream first, each once; a frozen result is
        taken as it is."""
        from ..output import quiet_show

        done: list[CommandRecord] = []
        wanted = None if names is None else set(names)
        self._recomputing = True
        try:
            with quiet_show():
                return self._recompute_steps(wanted, done)
        finally:
            self._recomputing = False

    def _recompute_steps(self, wanted: set[str] | None, done: list[CommandRecord]) -> list[CommandRecord]:
        rerun: set[str] = set()  # results recomputed already: each once (one still out of date is not retried)
        for _ in range(len(self.history) + 1):
            stale = self._stale_steps()
            chosen = stale if wanted is None else self._prerequisites(wanted, {n: why for n, (why, _) in stale.items()})
            units = {n: unit for n in stale if n in chosen and n not in rerun if (unit := self._rerun_unit(n, stale[n][1]))}
            if not units:
                break
            # a result whose inputs are up to date (none waiting here), the one whose first out-of-date step comes first:
            # a step run again later in the history (a refresh, an earlier recalculation) is not taken for an input's
            ready = [n for n in units if not (set(self._chain_reads(n)) - {n}) & set(units)] or list(units)
            _, unit = min((units[n] for n in ready), key=lambda u: self.history.index(u[0]))
            for record in unit:
                rerun |= set(record.writes) | set(record.outputs)
                if record.loaded is not None and load_target(record.command) is not None:
                    done.append(self._reload_as_read(record))
                    continue
                with _generator_of(record):  # the generator the result was first made with
                    self.run(record.command)
                done.append(self.history[-1])
        return done

    def _rerun_unit(self, name: str, first: int) -> tuple[CommandRecord, list[CommandRecord]] | None:
        """The steps to run again to bring ``name`` up to date, its ``_chain``'s step ``first`` being out of date: the
        step that made it alone, as before, for a result made in one step; for a dataset then changed in place, the
        whole chain from the step that made it, so each step works on what the one before made, as when the project
        is opened (a dataset read from a file or a data service starts again from the data as read, not read again).
        A dataset that no step here made (placed directly, or made by typed code) has its steps from ``first`` run
        again on it as it is."""
        chain = self._chain(name)
        if first >= len(chain):
            return None
        base = chain[0]
        if len(chain) == 1 or name in base.reads or base.typed:
            return chain[first], chain[first:]
        if load_target(base.command) == name and base.loaded is None:
            return chain[first], chain[first:]  # no copy of the data as read (a project from before copies were kept by step)
        return chain[first], chain

    def _reload_as_read(self, record: CommandRecord) -> CommandRecord:
        """Put back the dataset a load step read, as it read it (``CommandRecord.loaded``), recorded as that step:
        what opening the project does, so the steps after it can run again without reading the source again."""
        name = load_target(record.command)
        self._remember_initial()
        self._snapshot()
        self.objects[name] = self.loaded[name] = record.loaded
        self.made.add(name)
        version = self._snapshot()[name]
        again = CommandRecord(record.command, record.code, True, writes={name: version},
                              outputs=(name,), call=record.call, loaded=record.loaded, sources=dict(record.sources),
                              random_generator=record.random_generator)
        self.history.append(again)
        self.dirty = True
        self._emit("step", records=(again,))
        self.push()
        return again

    def _prerequisites(self, names: set[str], stale: dict[str, str]) -> set[str]:
        """The named results and the out-of-date results they depend on, back through their inputs (not through a
        frozen result, which is taken as it is)."""
        need: set[str] = set()
        queue = list(names)
        while queue:
            name = queue.pop()
            if name in need:
                continue
            need.add(name)
            queue += [u for u in self._chain_reads(name) if u in stale and u not in self.frozen]
        return need

    def script(self) -> str:
        """Python that reproduces the session's successful commands, importing any plugin classes it uses. Steps run
        with a random generator other than the default are preceded by ``set_random_generator(...)``. The files the
        steps read are listed at its top with their SHA-256 as read, and checked before the first step
        (``pymetrix.script_inputs``); ``pymetrix.commands.export_script`` writes the script with copies of them."""
        from .script_export import build_script

        return build_script(self)


def _noun(obj: Any) -> str:
    """What a result is, for a caution that names it: "forecast", "fit", or "" (said by name alone)."""
    from .._lineage import Forecast

    if isinstance(obj, Forecast):
        return "forecast"
    return "fit" if type(obj).__name__.startswith("Fitted") else ""


def _note_call(session: Session, call: Any) -> None:
    """Remember the call that made a step's result (``pymetrix.calls.call_of``), for its saved provenance."""
    output = getattr(call, "output", "") if type(call).__name__ == "Call" else ""
    if output and output in session.objects:
        from ..calls import _remember_call

        _remember_call(session.objects[output], call)


def _deferred_outputs(cmd: Any, session: Session, given: Any) -> tuple[str, ...]:
    """The objects a step added without running will make: ``given``, else its call's output (a dialog's call too),
    a dialog's ``name``, or the names typed code assigns at its top level."""
    if given is not None:
        names = (given,) if isinstance(given, str) else tuple(given)
    elif type(cmd).__name__ == "Call":
        names = (cmd.output,) if cmd.output else ()
    elif type(cmd).__name__ == "RunCode":
        import ast

        try:
            body = ast.parse(cmd.code).body
        except SyntaxError:
            body = []
        found: dict[str, None] = {}
        for stmt in body:
            targets = stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target] if isinstance(stmt, (ast.AnnAssign, ast.AugAssign)) else []
            for t in targets:
                for node in ast.walk(t):
                    if isinstance(node, ast.Name):
                        found[node.id] = None
        names = tuple(found)
    else:
        call = _dialog_call(cmd, session)
        name = call.output if call is not None and call.output else getattr(cmd, "name", "")
        names = (name,) if isinstance(name, str) and name else ()
    if not names or not all(isinstance(n, str) and n.isidentifier() for n in names):
        raise SpecificationError("a deferred step must say which objects it makes: give outputs=['name', ...]")
    return tuple(dict.fromkeys(names))


def _deferred(session: Session, record: CommandRecord, note: str | None = None) -> CommandRecord:
    """A step recorded without running, deferred: what it reads, told from the command since it has not run (the
    objects it says it reads, those its fields name and its call's refs), as they are now, at its place, so the steps
    that make them are not dead ends and ``compute`` runs it against them; and a note when an object it names is
    missing (other than results of pending steps), so it may not compute; or ``note`` when given (the step is then not
    checked: a step kept pending because it would read outside a project being opened)."""
    cmd = record.command
    call = record.call if record.call is not None else cmd if type(cmd).__name__ == "Call" else _dialog_call(cmd, session)
    versions = session._snapshot()
    used = set(cmd.reads(session, versions)) if hasattr(cmd, "reads") else _named_objects(cmd, session)
    if call is not None and call is not cmd:
        used |= call.refs()
    waiting = sorted(session.pending())
    if note is None:
        note = "" if waiting and _mentioned(record, waiting) else _missing_inputs(cmd, call, session)
    return replace(record, ok=False, deferred=True, call=call, note=note, reads={n: versions[n] for n in used if n in versions},
                   inputs={n: session.objects[n] for n in used if n in session.objects})


def _missing_inputs(cmd: Any, call: Any, session: Session) -> str:
    """Why a step not run cannot run where it stands: the objects it names that do not exist there ("" if none)."""
    problems: list[str] = []
    try:
        problems += cmd.validate(session)
        if call is None and getattr(cmd, "to_call", None) is not None and _takes_session(cmd.to_call):
            cmd.to_call(session)  # a dialog whose call is built from the objects it names: they must exist
    except Exception as exc:  # noqa: BLE001 - the reason is the note
        problems.append(str(exc))
    if call is not None and call is not cmd:
        problems += [f"no object named {n!r}" for n in sorted(call.refs()) if n not in session.objects]
    return "; ".join(dict.fromkeys(problems))


def _generator_of(record: CommandRecord) -> Any:
    """A context in which the step's random draws use the generator it was run with."""
    from .._random import random_generator

    return random_generator(record.random_generator)


def _dialog_call(cmd: Any, session: Session | None = None) -> Any:
    """The API call a dialog command makes, for dialogs built on calls (None for the others). Dialogs acting on
    whatever object they are given (Forecast: ``fit.forecast(...)``) take the session, to find that object's class."""
    to_call = getattr(cmd, "to_call", None)
    if to_call is None:
        return None
    try:
        return to_call(session) if _takes_session(to_call) else to_call()
    except Exception:  # noqa: BLE001 - a call that cannot be described is not recorded with the step
        return None


def _takes_session(to_call: Any) -> bool:
    import inspect

    return bool(inspect.signature(to_call).parameters)


def _dialog_call_before(cmd: Any, session: Session) -> Any:
    """The call of a dialog whose call is built from the session, as it stands before the step runs (Calculate series
    for each ``ip_*``: the series matched then, not those the step adds). None for the others: theirs is made after."""
    to_call = getattr(cmd, "to_call", None)
    return _dialog_call(cmd, session) if to_call is not None and _takes_session(to_call) else None


def _check_code(cmd: Any, code: str) -> None:
    """Refuse a dialog step whose code is not Python (``forecast = .forecast(...)``: an object field left empty), before
    it runs: such a step could never be replayed, so it must not reach the history. Typed code is the user's own."""
    if type(cmd).__name__ == "RunCode" or not code:
        return
    import ast

    try:
        ast.parse(code)
    except SyntaxError:
        raise CommandError("the step could not be written as Python, so it was not run: a field it needs is empty or "
                           f"not valid ({code.strip().splitlines()[0][:80] if code.strip() else type(cmd).__name__})") from None


def _pymetrix_names() -> set[str]:
    """The names ``from pymetrix import *`` gives a script."""
    import pymetrix

    return set(pymetrix.__all__)


def _qualify(code: str, names: list[str]) -> str:
    """``code`` with each use of pymetrix's ``names`` as a module or function (``nowcast.combine(...)``) written
    ``pymetrix.nowcast.combine(...)``, so a result of the same name (``nowcast = ...``) cannot hide it in the script."""
    if not names:
        return code
    import ast

    tree = ast.parse(code)
    targets = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    targets |= {id(n.func) for n in ast.walk(tree) if isinstance(n, ast.Call)}
    spots = sorted(((n.lineno, n.col_offset, n.end_col_offset, n.id) for n in ast.walk(tree)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in names and id(n) in targets), reverse=True)
    lines = [line.encode("utf-8") for line in code.split("\n")]  # offsets are in UTF-8 bytes
    for row, start, end, name in spots:
        lines[row - 1] = lines[row - 1][:start] + f"pymetrix.{name}".encode() + lines[row - 1][end:]
    return "\n".join(line.decode("utf-8") for line in lines)


def _script_names() -> set[str]:
    """The names a session's script gets from its imports: pymetrix's (``from pymetrix import *``), the short module
    names (np, pd, sp, datetime) and Python's builtins."""
    import builtins

    import pymetrix

    return set(pymetrix.__all__) | {name for name, _ in _IMPORTS} | {n for n in dir(builtins) if not n.startswith("_")}


def _shadowing(cmd: Any, code: str, objects: Any, reads: set[str]) -> list[str]:
    """The names a dialog step's Python uses from the script's imports (``nowcast.combine(...)``, ``fan_chart(...)``)
    that a result of the session would hide in the script: one this step makes (``nowcast = nowcast.combine(...)``),
    or one already in the session that the step does not use as a result. In the script the name would then be the
    result, and the step would fail or call something else."""
    if type(cmd).__name__ == "RunCode" or not code:
        return []
    import ast

    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    made = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    used = {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
    used |= {n.func.id for n in ast.walk(tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)}
    clash = (used & _script_names()) - set(reads)  # used as the import, not as a result the step reads
    return sorted(n for n in clash if n in made or n in objects)


def _dialog_code(cmd: Any, session: Session) -> str:
    """A dialog's code: its call's, when the call needs the session to build; else its own ``to_code``."""
    to_call = getattr(cmd, "to_call", None)
    if to_call is not None and _takes_session(to_call):
        call = _dialog_call(cmd, session)
        if call is not None:
            return call.to_code()
    return cmd.to_code()


def _engine_line() -> str:
    """The Kalman filter engine, when the session chose one: replayed scripts then filter the same way."""
    from .. import statespace

    if statespace.ENGINE == "auto":
        return ""
    return f"import pymetrix.statespace\npymetrix.statespace.ENGINE = {statespace.ENGINE!r}  # the filter this session used\n"


def _mentioned(record: CommandRecord, names: list[str]) -> set[str]:
    """Which of ``names`` a step uses: named in a dialog's fields, or appearing in typed code."""
    import re
    from dataclasses import fields as dc_fields

    text = " ".join(str(getattr(record.command, f.name)) for f in dc_fields(record.command))  # type: ignore[arg-type]
    return {n for n in names if re.search(rf"(?<![\w.]){re.escape(n)}(?!\w)", text)}


def span_errors(cmd: Any) -> list[str]:
    """A step's start must not be after its end (when both are periods of the same frequency)."""
    import pandas as pd

    start, end = getattr(cmd, "start", None), getattr(cmd, "end", None)
    if not (isinstance(start, str) and isinstance(end, str) and start.strip() and end.strip()):
        return []
    try:
        a, b = pd.Period(start.strip()), pd.Period(end.strip())
    except (ValueError, TypeError):
        return []
    if a.freq != b.freq:
        return []
    return [f"the start ({start.strip()}) is after the end ({end.strip()})"] if a > b else []


def _not_run(code: str, why: str | None = None) -> str:
    """A step kept unrun when the project was opened, commented out under why (the record's error; by default, that
    the project's typed code is not trusted). Code that already says it was not run is left as it is."""
    if code.startswith("# not run"):  # a step whose plugin is missing, or that pymetrix removed: its line says why
        return code
    why = (why or "").removeprefix("not run: ").strip()
    if not why or "typed code is not trusted" in why:
        why = "its typed code is not trusted"
    lines = "\n".join(f"# {line}" for line in code.splitlines())
    return f"# Not run when the project was opened ({why}):\n{lines}"


def pd_numeric(data: Any, name: str) -> bool:
    """True for a numeric series (categories such as region are offered first for grouping)."""
    import pandas as pd

    return bool(pd.api.types.is_numeric_dtype(data.frame[name].dtype))
