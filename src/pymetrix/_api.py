"""The ``@api`` decorator and call recording, without the command layer (so core modules can import it).

See ``pymetrix.calls`` for what a recorded call is.
"""

from __future__ import annotations

import functools
import inspect
import re
import threading
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .errors import SpecificationError

if TYPE_CHECKING:
    from .calls import Call

__all__ = ["API_CALLS", "CallSpec", "Recorder", "api", "call_migration", "complement", "percent_complement", "recording", "rename_values",
           "renamed_arguments", "renamed_call"]

_CALL_ID = re.compile(r"^[a-z][a-z0-9_]*:[a-z][a-z0-9_]*(\.[a-z][a-z0-9_]*)*$")


@dataclass(frozen=True)
class CallSpec:
    """What ``@api`` knows about a public function: its ID, schema version, plugin and where it lives."""

    id: str
    version: int
    function: Callable[..., Any]  # the undecorated function
    plugin: str
    plugin_version: str
    show: Callable[[Any], Any] | None = None  # arguments always written in generated code, even at their default
    secrets: frozenset[str] = frozenset()  # credential arguments (api_key): used by the call, never recorded
    positional: frozenset[str] = frozenset()  # optional arguments generated code still gives by position, in order

    @property
    def kind(self) -> str:
        """``"method"`` (first parameter ``self``), ``"classmethod"`` (``cls``) or ``"function"``."""
        first = next(iter(self.signature.parameters), "")
        return {"self": "method", "cls": "classmethod"}.get(first, "function")

    @functools.cached_property
    def signature(self) -> inspect.Signature:
        return inspect.signature(self.function)

    @property
    def owner(self) -> Any:
        """The class a method or classmethod belongs to (None for functions)."""
        if self.kind == "function":
            return None
        import importlib

        obj: Any = importlib.import_module(self.function.__module__)
        for part in self.function.__qualname__.split(".")[:-1]:
            obj = getattr(obj, part)
        return obj

    @property
    def name(self) -> str:
        return self.function.__name__

    def schema(self) -> dict[str, Any]:
        from .schema import json_schema

        return json_schema(self.function)


API_CALLS: dict[str, CallSpec] = {}
_MIGRATIONS: dict[tuple[str, int], Callable[[dict[str, Any]], dict[str, Any]]] = {}


def _snake(name: str) -> str:
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", name).lower()


# public as pymetrix.extension.api (supported: keep its parameters)
def api(id: str | None = None, version: int = 1, show: Callable[[Any], Any] | None = None,
        as_dataset: bool = True, secrets: tuple[str, ...] = (), positional: tuple[str, ...] = ()) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Make a public function or method a recorded call (see the module docstring). ``id`` defaults to
    ``plugin:class.method`` in lower case (``pymetrix:equation.fit``). ``show(arguments)`` names arguments that
    generated code writes even at their default (``vintage='latest'``). ``as_dataset=False``: a ``data`` argument
    given as plain pandas is passed on as it is, for functions that take arrays rather than a ``Dataset``.
    ``secrets`` names credential arguments (``api_key``): the call uses them, but the recorded call, its Python, the
    project and the provenance leave them out, so a replay finds the credential where the provider keeps it (an
    environment variable, ``connectors.set_api_key``). Every argument named like a credential must be listed
    (``SECRET_NAME``; tests/test_secret_arguments.py checks). ``positional`` names optional arguments that generated
    code gives by position while every argument before them is given (``reconcile(data, ['a', 'b'], 'total')``)."""

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        from ._maturity import stamp
        from .plugins import _defining_plugin

        plugin = _defining_plugin(fn.__module__, id)  # pymetrix's own calls are pymetrix's, whoever imported them
        cid = id or f"{plugin.prefix.replace('-', '_')}:{'.'.join(_snake(p) for p in fn.__qualname__.split('.'))}"
        if not _CALL_ID.match(cid):
            raise SpecificationError(f"call ID {cid!r} must look like 'plugin:name' or 'plugin:class.method' (lower case)")
        known = API_CALLS.get(cid)
        if known is not None and (known.function.__module__, known.function.__qualname__) != (fn.__module__, fn.__qualname__):
            raise SpecificationError(f"call ID {cid!r} is already used by {known.function.__module__}.{known.function.__qualname__}")
        names = list(inspect.signature(fn).parameters)
        unknown = [n for n in secrets if n not in names]
        if unknown:
            raise SpecificationError(f"{fn.__qualname__} has no argument {', '.join(unknown)} (named in secrets=)")
        spec = CallSpec(cid, version, fn, plugin.name, plugin.version, show, frozenset(secrets), frozenset(positional))
        API_CALLS[cid] = spec
        data_at = names.index("data") if "data" in names and as_dataset else None  # plain DataFrames are accepted wherever data is
        # recorded functions and methods (pymetrix's and the plugins') take their leading arguments by position and
        # warn past them (pymetrix._positional; @positional above @api sets another count)
        from ._positional import _LEADING, _positional_names, check, leading

        method = spec.kind != "function"  # self or cls first
        by_position = _positional_names(fn)
        lead = leading(fn, extra=spec.positional, method=method)
        shown = fn.__qualname__ if method else fn.__name__

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if len(args) > lead:
                given = _LEADING.get(cid)
                check(shown, by_position, lead if given is None else given + method, len(args), method)
            if data_at is not None:
                args, kwargs = _coerce_data(args, kwargs, data_at)
            recorder = _STATE.recorder
            if recorder is None or _STATE.depth:
                result = fn(*args, **kwargs)
                if getattr(result, "provenance", None) is not None:  # checked here: this path runs on every call
                    stamp(spec, result)  # the tier of the code that made it, in its provenance
                return result
            _STATE.depth += 1
            try:
                call = recorder.make(spec, args, kwargs)
                result = fn(*args, **kwargs)
                stamp(spec, result)
            finally:
                _STATE.depth -= 1
            recorder.done(call, result)
            return result

        wrapper.__api__ = spec  # type: ignore[attr-defined]
        return wrapper

    return decorate


def _coerce_data(args: tuple[Any, ...], kwargs: dict[str, Any], at: int) -> tuple[tuple[Any, ...], dict[str, Any]]:
    import pandas as pd

    if len(args) > at and isinstance(args[at], (pd.DataFrame, pd.Series)):
        from .data.coerce import as_dataset

        args = (*args[:at], as_dataset(args[at]), *args[at + 1:])
    elif isinstance(kwargs.get("data"), (pd.DataFrame, pd.Series)):
        from .data.coerce import as_dataset

        kwargs = {**kwargs, "data": as_dataset(kwargs["data"])}
    return args, kwargs


# public as pymetrix.extension.call_migration (supported: keep its parameters)
def call_migration(call_id: str, from_version: int):
    """Register a function turning a call's arguments saved at ``from_version`` into those of the next version."""

    def decorate(fn: Callable[[dict[str, Any]], dict[str, Any]]) -> Callable[[dict[str, Any]], dict[str, Any]]:
        _MIGRATIONS[(call_id, from_version)] = fn
        return fn

    return decorate


class _BothNames(SpecificationError, TypeError):
    """An argument given by both its old and its new name: a SpecificationError, and still the TypeError it was."""


def check_coverage(x: Any, what: str = "coverage") -> float:
    """``x`` as a probability strictly between 0 and 1, the coverage of a band or interval (or a test's size), or a
    ``SpecificationError`` saying so: every band method checks its coverage here."""
    from .errors import SpecificationError

    try:
        value = float(x)
    except (TypeError, ValueError):
        raise SpecificationError(f"{what} is a probability between 0 and 1, e.g. 0.95 for 95%; got {x!r}") from None
    if not 0 < value < 1:
        hint = f" (for {value:g}%, write {value / 100:g})" if what == "coverage" and 1 < value < 100 else ""
        raise SpecificationError(f"{what} is a probability between 0 and 1, e.g. 0.95 for 95%; got {x!r}{hint}")
    return value


def check_coverages(xs: Any, what: str = "coverage") -> None:
    """Each of a sequence of coverages (a fan's bands), checked by ``check_coverage``; None passes."""
    if xs is not None:
        for x in xs:
            check_coverage(x, what)


# public as pymetrix.extension.complement (supported: keep its parameters)
def complement(x: Any) -> Any:
    """``1 - x``, rounded to 12 places so that ``alpha=0.05`` is ``coverage=0.95`` exactly (and back): the conversion
    between a band's coverage and a test's size, each checked to be strictly between 0 and 1 (``check_coverage``).
    ``None`` stays ``None``."""
    return None if x is None else round(1 - check_coverage(x), 12)


complement.formula = "1 - {old}"  # type: ignore[attr-defined]


def percent_complement(x: Any) -> Any:
    """``1 - x/100``: a coverage given in per cent (``'95'``) as a size (``0.05``)."""
    return None if x is None or x == "" else round(1 - float(x) / 100, 12)


percent_complement.formula = "1 - {old}/100"  # type: ignore[attr-defined]


def _split(rename: Any) -> tuple[str, Callable[[Any], Any] | None]:
    if isinstance(rename, str):
        return rename, None
    if not (isinstance(rename, tuple) and len(rename) == 2 and isinstance(rename[0], str) and callable(rename[1])):
        raise SpecificationError(f"a rename is 'new' or ('new', convert), not {rename!r}")
    return rename[0], rename[1]


def _formula(convert: Callable[[Any], Any], old: str, new: str) -> str:
    text = getattr(convert, "formula", None) or f"{getattr(convert, '__name__', 'convert')}({{old}})"
    return f"{new} = {text.format(old=old, new=new)}"


def rename_values(values: Mapping[str, Any], renames: Mapping[str, Any]) -> dict[str, Any]:
    """``values`` (saved settings, a recorded call's arguments, a dialog step's fields) with each old name renamed,
    and its value converted where the rename says how: ``{"alpha": 0.05}`` under ``alpha=("coverage", complement)``
    is ``{"coverage": 0.95}``. A value saved under both names keeps the new one. No warning: saved files are not
    the user's code."""
    out = dict(values)
    for old, rename in renames.items():
        if old in out:
            new, convert = _split(rename)
            value = out.pop(old)
            if new not in out:
                out[new] = convert(value) if convert is not None else value
    return out


# public as pymetrix.extension.renamed_arguments (supported: keep its parameters)
def renamed_arguments(**renames: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    """Accept keyword arguments by their old names (``old="new"``), with a DeprecationWarning; both names at once raise
    a SpecificationError (also a TypeError). ``old=("new", convert)`` also converts the value on the way through
    (``alpha=("coverage", complement)``: ``alpha=0.05`` is ``coverage=0.95``), and the warning names the conversion.
    The wrapper records its renames in ``__renamed__`` (``{old: new or (new, convert)}``, merged with those of a
    function it wraps). Put it above ``@api``, so the call is recorded under the new names; saved calls with the old
    names need a ``call_migration`` (``renamed_call`` writes one from the same renames). For a settings class, wrap its
    ``__init__`` and add the old field names to ``codec.FIELD_ALIASES``."""
    for rename in renames.values():
        _split(rename)

    def decorate(fn: Callable[..., Any]) -> Callable[..., Any]:
        name = fn.__qualname__.removesuffix(".__init__")  # Scenario(), FittedVAR.proxy_svar()

        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            for old, rename in renames.items():
                if old in kwargs:
                    import warnings

                    new, convert = _split(rename)
                    if new in kwargs:
                        raise _BothNames(f"{name}() got both {old!r} and {new!r}; {old!r} is now called {new!r}")
                    value = kwargs.pop(old)
                    if convert is None:
                        warnings.warn(f"argument {old!r} of {name}() is now called {new!r}", DeprecationWarning, stacklevel=2)
                        kwargs[new] = value
                    else:
                        kwargs[new] = convert(value)
                        warnings.warn(f"argument {old!r} of {name}() is now called {new!r}, with {_formula(convert, old, new)}: "
                                      f"{old}={value!r} is {new}={kwargs[new]!r}", DeprecationWarning, stacklevel=2)
            return fn(*args, **kwargs)

        wrapper.__renamed__ = {**getattr(fn, "__renamed__", {}), **renames}  # type: ignore[attr-defined]
        return wrapper

    return decorate


# public as pymetrix.extension.renamed_call (supported: keep its parameters)
def renamed_call(call_id: str, from_version: int, **renames: Any) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Register the ``call_migration`` of a call whose arguments were renamed at ``from_version + 1``, from the same
    renames as its ``renamed_arguments`` (``old="new"`` or ``old=("new", convert)``): a call saved before replays with
    the new names and converted values. Returns the migration."""
    for rename in renames.values():
        _split(rename)

    def migrate(arguments: dict[str, Any]) -> dict[str, Any]:
        return rename_values(arguments, renames)

    migrate.__name__ = f"_renamed_{from_version}"
    return call_migration(call_id, from_version)(migrate)


# -- recording --------------------------------------------------------------------------------------------------------


class _State(threading.local):
    def __init__(self) -> None:
        self.recorder: Recorder | None = None
        self.depth = 0  # inside a recorded call: calls it makes are part of it, not steps of their own


_STATE = _State()


class Recorder:
    """Collects the outermost ``@api`` calls made while a session records. ``failed`` says a call could not be
    recorded (an argument that is neither a setting nor a named object), so the code is kept as typed code."""

    def __init__(self, objects: Mapping[str, Any] | None = None, source: str = "script") -> None:
        self.objects = objects if objects is not None else {}
        self.source = source
        self.calls: list[tuple[Call, Any]] = []
        self.failed = False
        self.secrets: list[str] = []  # credentials given to the calls (secrets=): kept out of typed code that is recorded
        self._made: dict[int, Call] = {}  # results of recorded calls not yet used, by identity: a chain uses them

    def _names(self) -> dict[int, str]:
        return {id(v): k for k, v in self.objects.items()}

    def make(self, spec: CallSpec, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Call | None:
        try:
            bound = spec.signature.bind(*args, **kwargs)
        except TypeError:
            return None  # the call itself will raise
        bound.apply_defaults()
        self.secrets += [v for k, v in bound.arguments.items() if k in spec.secrets and isinstance(v, str) and v]
        values = {k: v for k, v in bound.arguments.items() if k not in spec.secrets}  # a credential is never recorded
        names = self._names()

        def nested(value: Any) -> Any:  # a named object is used by name, even if a call in this cell made it
            return None if id(value) in names else self._chained(value)
        try:
            target = None
            if spec.kind != "function":
                first = values.pop(next(iter(spec.signature.parameters)))  # self, or cls (which the call's ID names)
                target = nested(first) or _encode_argument(first, names) if spec.kind == "method" else None
            arguments = {k: nested(v) or _encode_argument(v, names) for k, v in values.items()}
        except Exception:  # noqa: BLE001 - SerialisationError: an argument that cannot be recorded
            self.failed = True
            return None
        from .calls import Call

        return Call(spec.id, spec.version, target, arguments, source=self.source)

    def done(self, call: Call | None, result: Any) -> None:
        if call is not None:
            self.calls.append((call, result))
            self._made[id(result)] = call

    def _chained(self, value: Any) -> Any:
        """A value that an earlier call just returned (``data.over(...).fit(...)``): that call, nested in this one."""
        call = self._made.pop(id(value), None) if not isinstance(value, (bool, int, float, str, type(None))) else None
        if call is None:
            return None
        self.calls = [(c, r) for c, r in self.calls if c is not call]
        return _nested_call(call)


SECRET_NAME = re.compile(r"(?:^|_)(?:api_?key|apikey|access_?key|token|password|passwd|passphrase|secret|credentials?)(?:$|_)",
                         re.IGNORECASE)  # an argument named like a credential: @api must list it in secrets=


def without_secrets(function: str, arguments: Mapping[str, Any]) -> Mapping[str, Any]:
    """A recorded call's ``arguments`` without its function's credential arguments (``secrets=``), at every level:
    calls nested in it lose theirs too (a project saved before they were left out loses them when it is read).
    ``arguments`` itself when there is nothing to take out."""
    spec = API_CALLS.get(function)
    drop = spec.secrets if spec is not None else frozenset()
    out = {k: _strip_nested(v) for k, v in arguments.items() if k not in drop}
    same = len(out) == len(arguments) and all(out[k] is v for k, v in arguments.items())
    return arguments if same else out


def _strip_nested(value: Any) -> Any:
    if isinstance(value, Mapping):
        inner = value.get("$call") if len(value) == 1 else None
        if isinstance(inner, Mapping) and "function" in inner:
            changed = {k: _strip_nested(inner[k]) for k in ("receiver", "target") if k in inner}
            arguments = inner.get("arguments") or {}
            kept = without_secrets(str(inner["function"]), arguments)
            if kept is not arguments:
                changed["arguments"] = dict(kept)
            if all(changed[k] is inner.get(k) for k in changed):
                return value
            return {"$call": {**inner, **changed}}
        out = {k: _strip_nested(v) for k, v in value.items()}
        return value if all(out[k] is v for k, v in value.items()) else out
    if isinstance(value, list):
        items = [_strip_nested(v) for v in value]
        return value if all(a is b for a, b in zip(items, value)) else items
    return value


def secret_literals(code: str, values: Iterable[str] = ()) -> set[str]:
    """The credentials typed ``code`` holds as text: ``values`` (those its calls were given, see ``Recorder.secrets``)
    and every string given as an argument named like a credential (``api_key="..."``) or as the key of
    ``set_api_key(provider, "...")``."""
    import ast

    found = {v for v in values if isinstance(v, str) and v}
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return found
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else func.id if isinstance(func, ast.Name) else ""
        given = [kw.value for kw in node.keywords if kw.arg and (SECRET_NAME.search(kw.arg) or (name == "set_api_key" and kw.arg == "key"))]
        if name == "set_api_key" and len(node.args) >= 2:
            given.append(node.args[1])
        found |= {g.value for g in given if isinstance(g, ast.Constant) and isinstance(g.value, str) and g.value}
    return found


def scrub_code(code: str, secrets: Iterable[str]) -> str:
    """``code`` with each string literal holding one of ``secrets`` replaced by ``None``: recorded typed code never holds
    a credential, and replayed it uses the one kept where the provider keeps it (``api_key=None``: the environment
    variable or ``connectors.set_api_key``). The rest of the code is kept exactly as typed."""
    import ast
    import io
    import tokenize

    secrets = {s for s in secrets if s}
    if not secrets:
        return code
    try:
        tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, SyntaxError, IndentationError):
        tokens = None
    if tokens is None:  # not plain Python (IPython syntax): the literals themselves
        for value in sorted(secrets, key=len, reverse=True):
            for quote in ("'", '"'):
                code = code.replace(f"{quote}{value}{quote}", "None")
        tokens = []
    starts = [0]
    for line in code.splitlines(keepends=True):
        starts.append(starts[-1] + len(line))
    spans = []
    for tok in tokens:
        if tok.type != tokenize.STRING:
            continue
        try:
            value = ast.literal_eval(tok.string)
        except (ValueError, SyntaxError):
            continue
        if isinstance(value, str) and value in secrets:
            spans.append((starts[tok.start[0] - 1] + tok.start[1], starts[tok.end[0] - 1] + tok.end[1]))
    for a, b in reversed(spans):
        code = code[:a] + "None" + code[b:]
    for value in secrets:  # anywhere else (inside an f-string, a comment): never kept as typed
        code = code.replace(value, "***")
    return code


def _nested_call(call: Call) -> dict[str, Any]:
    """``call`` as the value of an argument or receiver of another call: ``{"$call": ...}``."""
    return {"$call": {"function": call.function, "version": call.version, "receiver": call.receiver, "arguments": dict(call.arguments)}}


def _encode_argument(value: Any, names: Mapping[int, str]) -> Any:
    """Named objects (datasets, results, a named equation or sample) by name, as the code that uses them names
    them; other settings and specifications by value. Numbers, text and tuples are always values."""
    from .codec import Ref, SerialisationError, encode

    if isinstance(value, Ref):
        return {"$ref": value.name}
    name = None if value is None or isinstance(value, (bool, int, float, str, tuple)) else names.get(id(value))
    if name is not None:
        return {"$ref": name}
    try:
        return encode(value, names)
    except SerialisationError:
        raise SerialisationError(f"a {type(value).__name__} that is not a named object cannot be recorded") from None


class recording:
    """``with recording(session.objects) as rec:`` collects the ``@api`` calls made inside the block in ``rec.calls``."""

    def __init__(self, objects: Mapping[str, Any] | None = None, source: str = "script") -> None:
        self.recorder = Recorder(objects, source)
        self._previous: tuple[Recorder | None, int] | None = None

    def __enter__(self) -> Recorder:
        self._previous = (_STATE.recorder, _STATE.depth)
        _STATE.recorder, _STATE.depth = self.recorder, 0
        return self.recorder

    def __exit__(self, *exc: Any) -> None:
        assert self._previous is not None
        _STATE.recorder, _STATE.depth = self._previous


class _quiet:
    """Run pymetrix functions without recording them (a call being replayed records itself, not its parts)."""

    def __enter__(self) -> None:
        _STATE.depth += 1

    def __exit__(self, *exc: Any) -> None:
        _STATE.depth -= 1


