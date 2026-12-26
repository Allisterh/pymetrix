"""API calls as commands: the public function *is* the command, so scripts and dialogs record the same step.

Public functions and methods carry ``@api``::

    class Equation:
        @api("pymetrix:equation.fit")
        def fit(self, data, span=None, method=None, ...): ...

Outside a session nothing happens: ``api`` only checks whether a session is recording. Inside one (typed code
in the Immediate or Code window, ``Session.run_code``, or a dialog), each outermost call of an ``@api`` function
is recorded as a ``Call``: the function's stable ID and schema version, its receiver and every argument (defaults
applied, so the record shows the effective options), encoded by ``pymetrix.codec``. Datasets and results are
recorded by name (``{"$ref": "data"}``); settings and specifications by value.

A ``Call`` is a ``Command``: the session runs it, records it, saves it in projects and replays it, and its
``to_code()`` is the one canonical Python for that step::

    fit = Equation('c ~ y + c[-1]').fit(data, method=OLS(cov='hac'))

Dialogs build their ``Call`` (``to_call``) and run it, so the code a dialog writes and the code a user types
give the same record. ``API_CALLS`` lists every call by ID; ``schema.catalogue()`` includes them. When an
argument changes in a way old projects would not survive, raise the call's ``version`` and register a
``call_migration``, as for commands.

``Call`` (with ``invoke`` and ``to_code``), ``make_call``, ``call_of`` and ``call_record`` are a public interface for
programs that write and read projects, with ``pymetrix.codec``'s JSON and ``Session.attachments`` (docs/guide.md,
"Reading and writing projects from programs"): public, provisional before 1.0.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from ._api import _MIGRATIONS, API_CALLS, CallSpec, Recorder, _quiet, api, call_migration, recording
from .codec import _CODECS, CODE_OF, TYPE_ALIASES, Ref, SerialisationError, decode, encode
from .commands.registry import Command, MigrationError, Widget, command, migration
from .errors import SpecificationError

if TYPE_CHECKING:
    from .commands.session import Session

__all__ = ["API_CALLS", "WRITING_CALLS", "Call", "CallSpec", "api", "as_calls", "call_migration", "call_of", "call_record", "make_call", "method_call", "python_code",
           "recording", "register_writing_call"]

VALUE = "pymetrix:value"
MATRIX_EXPRESSION = "pymetrix:matrix.expression"  # pymetrix.matrix_expr: a matrix step, written as its expression
ATTRIBUTE = "pymetrix:attribute"  # typed code's attribute of a named object, recorded as that expression: fit.system


@api(VALUE)
def _value(value: Any) -> Any:
    """A setting kept under a name (``ce = Equation('c ~ y')``): the step that typed code defining a setting, and the
    Define equation and Create named sample dialogs, record. Its code is the setting itself."""
    return value


@api(ATTRIBUTE)
def _attribute(obj: Any, name: str) -> Any:
    """An attribute of a session object that typed code calls a method on or passes to a call (``fit.system`` in
    ``fit.system.filter(data)``): recorded as that expression on the object, not as a copy of the attribute's value,
    which may have no code that rebuilds it. Its code is ``obj.name``. Public attributes only (no leading underscore)."""
    if not (isinstance(name, str) and name.isidentifier() and not name.startswith("_")):
        raise SpecificationError(f"{name!r} is not a public attribute name")
    return getattr(obj, name)


# -- the command ------------------------------------------------------------------------------------------------------

# Calls that write files outside the session, by ID: what names the file (an argument, or "$receiver" for the object
# the method is called on, such as a forecast store's folder). A step making one of these calls, itself or nested in
# it, is never run while a project is being opened (``Command.writes_files``). Plugins add theirs here.
WRITING_CALLS: dict[str, str] = {"pymetrix:figure.save": "path", "pymetrix:forecast_store.save": "$receiver"}


def register_writing_call(call_id: str, destination: str = "path") -> None:
    """Say that the recorded call ``call_id`` (an ``@api`` ID, ``"prefix:name"``) writes a file or folder outside the
    session, named by its argument ``destination`` (or ``"$receiver"``: the object the method is called on). A step
    making the call, typed as code or nested in another call, is then held when a project opens, as the core's own
    exports are, and can be run to another file (``Call.with_destination``). Plugins call it as they register their
    calls (``pymetrix.extension.register_writing_call``, extension API 1.23). Registering the same call again with the
    same destination does nothing; with another, it is an error."""
    if not (isinstance(call_id, str) and re.fullmatch(r"[\w.-]+:[\w.-]+", call_id)):
        raise SpecificationError(f"a writing call is named by its @api ID, 'prefix:name', not {call_id!r}")
    if not (isinstance(destination, str) and (destination == "$receiver" or destination.isidentifier())):
        raise SpecificationError(f"{call_id}: the destination is an argument's name or '$receiver', not {destination!r}")
    known = WRITING_CALLS.get(call_id)
    if known is not None and known != destination:
        raise SpecificationError(f"{call_id} is registered as writing to {known!r}, not {destination!r}")
    WRITING_CALLS[call_id] = destination


def _destination(encoded: Any) -> str:
    """The file or folder an encoded argument names: a path, or an object kept as its path (a store's folder)."""
    if isinstance(encoded, Mapping) and "value" in encoded:
        encoded = encoded["value"]
    return str(encoded).strip() if isinstance(encoded, str) else ""


def _writing_calls(encoded: dict[str, Any]) -> list[Any]:
    """The calls in an encoded call (``{"function", "receiver", "arguments"}``), and those nested in it, that write
    files (``WRITING_CALLS``): the encoded dictionaries themselves, so a caller may change them."""
    found: list[Any] = []

    def walk(v: Any) -> None:
        if isinstance(v, Mapping):
            inner = v.get("$call")
            if isinstance(inner, Mapping) and inner.get("function") in WRITING_CALLS:
                found.append(inner)
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)

    if encoded.get("function") in WRITING_CALLS:
        found.append(encoded)
    walk(encoded.get("receiver"))
    walk(encoded.get("arguments"))
    return found



@command(menu=None, id="pymetrix:call")
@dataclass(frozen=True)
class Call(Command):
    """A call of a public pymetrix function, recorded from typed code or built by a dialog."""
    maturity: ClassVar[str] = "beta"

    label: ClassVar[str] = "Python"
    schema_version: ClassVar[int] = 2  # 2: target became receiver

    function: Annotated[str, Widget("text", help="the call's stable ID, e.g. pymetrix:equation.fit")]
    version: Annotated[int, Widget("number", min=1, help="the call's schema version when it was recorded")] = 1
    receiver: Annotated[Any, Widget("hidden")] = None  # the object a method is called on, encoded (None for functions)
    arguments: Annotated[Mapping[str, Any], Widget("hidden")] = field(default_factory=dict)  # every argument, encoded
    output: Annotated[str, Widget("text", help="the name the result is kept under; empty to keep none")] = ""
    source: Annotated[str, Widget("hidden")] = field(default="script", compare=False)  # immediate, editor, script or a dialog's ID

    def __post_init__(self) -> None:
        # a credential argument (``@api(secrets=...)``) is never part of a recorded call, however the call was made:
        # recorded, built by a dialog, or read from a project saved before credentials were left out
        from ._api import _strip_nested, without_secrets

        arguments = without_secrets(self.function, self.arguments) if isinstance(self.arguments, Mapping) else self.arguments
        if arguments is not self.arguments:
            object.__setattr__(self, "arguments", arguments)
        receiver = _strip_nested(self.receiver)
        if receiver is not self.receiver:
            object.__setattr__(self, "receiver", receiver)

    def with_output(self, name: str) -> Call:
        return dataclasses.replace(self, output=name)

    writes_files: ClassVar[bool] = True  # some calls write files (WRITING_CALLS): written_files says which

    def _encoded(self) -> dict[str, Any]:
        return {"function": self.function, "receiver": self.receiver, "arguments": dict(self.arguments)}

    def written_files(self) -> tuple[str, ...]:
        """The files (or folders) the call, or a call nested in it, writes (``WRITING_CALLS``); () for most calls."""
        out = []
        for call in _writing_calls(self._encoded()):
            where = WRITING_CALLS[call["function"]]
            value = call.get("receiver") if where == "$receiver" else (call.get("arguments") or {}).get(where)
            out.append(_destination(value) or call["function"])
        return tuple(dict.fromkeys(out))

    def with_destination(self, path: str) -> Call:
        """The call writing to ``path`` instead: its one writing call's file (or folder) replaced."""
        import copy

        encoded = copy.deepcopy(self._encoded())
        calls = _writing_calls(encoded)
        if len(calls) != 1:
            raise SpecificationError(f"{self.function} writes {len(calls)} files: their places cannot be chosen one by one")
        call, where = calls[0], WRITING_CALLS[calls[0]["function"]]
        if where == "$receiver":
            receiver = call.get("receiver")
            if not (isinstance(receiver, dict) and "value" in receiver):
                raise SpecificationError(f"{call['function']}: the folder it writes to cannot be chosen")
            receiver["value"] = str(path)
        else:
            call.setdefault("arguments", {})[where] = str(path)
        return dataclasses.replace(self, receiver=encoded["receiver"], arguments=encoded["arguments"])

    @property
    def spec(self) -> CallSpec:
        spec = API_CALLS.get(self.function)
        if spec is None:
            raise MigrationError(f"no call {self.function!r} is installed")
        return spec

    def _current(self) -> dict[str, Any]:
        """The arguments brought up to the installed function's version."""
        target = self.spec.version
        if self.version > target:
            raise MigrationError(f"{self.function} was saved by a newer {self.spec.plugin} (call version {self.version}; installed: "
                                 f"{target}); upgrade {self.spec.plugin}")
        out = dict(self.arguments)
        for v in range(self.version, target):
            step = _MIGRATIONS.get((self.function, v))
            if step is None:
                raise MigrationError(f"{self.function}: no migration from version {v} to {v + 1}")
            out = step(dict(out))
        known = set(self.spec.signature.parameters)
        unknown = sorted(set(out) - known)
        if unknown:
            raise MigrationError(f"{self.function} has no argument {', '.join(unknown)}")
        return out

    def refs(self) -> set[str]:
        """The named objects the call uses."""
        found: set[str] = set()

        def walk(v: Any) -> None:
            if isinstance(v, Mapping):
                if "$ref" in v and len(v) == 1:
                    found.add(v["$ref"])
                for x in v.values():
                    walk(x)
            elif isinstance(v, list):
                for x in v:
                    walk(x)

        walk(self.receiver)
        walk(dict(self.arguments))
        return found

    def reads(self, session: Session, versions: dict[str, int]) -> set[str]:
        return self.refs() & set(versions)

    def validate(self, session: Session) -> list[str]:
        if self.function not in API_CALLS:
            return [f"no call {self.function!r} is installed"]
        missing = sorted(n for n in self.refs() if n not in session.objects)
        return [f"no object named {n!r}" for n in missing]

    def invoke(self, objects: Mapping[str, Any]) -> Any:
        """Run the call against the named ``objects`` and return its result (nothing is stored). Calls nested in it
        (a chain such as ``data.over(...).fit(...)``) run first."""
        spec = self.spec
        local = dict(objects)

        def run_nested(inner: Mapping[str, Any]) -> str:
            token = f"__call_{len(local)}"
            local[token] = _inner_call(inner).invoke(local)
            return token

        receiver, args_in = _nested(self.receiver, run_nested), _nested(self._current(), run_nested)
        objects = local
        arguments = {k: decode(v, objects) for k, v in args_in.items()}
        args: list[Any] = []
        if spec.kind == "method":
            args.append(decode(receiver, objects))
        elif spec.kind == "classmethod":
            args.append(spec.owner)
        kwargs: dict[str, Any] = {}
        # with values for *args, the arguments before it go by position too
        star = any(p.kind is p.VAR_POSITIONAL and arguments.get(n) for n, p in spec.signature.parameters.items())
        for name, p in spec.signature.parameters.items():
            if name not in arguments:
                continue
            value = arguments[name]
            if p.kind is p.POSITIONAL_ONLY or (star and p.kind is p.POSITIONAL_OR_KEYWORD):
                args.append(value)
            elif p.kind is p.VAR_POSITIONAL:
                args.extend(value)
            elif p.kind is p.VAR_KEYWORD:
                kwargs.update(value)
            else:
                kwargs[name] = value
        with _quiet():
            result = spec.function(*args, **kwargs)
        from ._maturity import stamp

        stamp(spec, result)  # as the call made directly does: the tier of the code that made it
        return result

    def run(self, session: Session) -> Any:
        result = self.invoke(session.objects)
        if self.output:
            session.objects[self.output] = result
        return result

    def to_code(self) -> str:
        def code_of(inner: Mapping[str, Any]) -> str:  # a nested call is written in place: data.over(...).fit(...)
            return _inner_call(inner).to_code()

        spec = self.spec
        arguments = _nested(self._current(), code_of)
        receiver = _nested(self.receiver, code_of)
        if self.function == VALUE:  # a setting kept under a name: ce = Equation('c ~ y')
            code = _saved_code(arguments["value"], top=True)
            return f"{self.output} = {code}" if self.output else code
        if self.function == ATTRIBUTE:  # an attribute of a named object: fit.system
            code = f"{_receiver_code(arguments['obj'])}.{decode(arguments['name'])}"
            return f"{self.output} = {code}" if self.output else code
        if self.function == MATRIX_EXPRESSION:  # a matrix step: its code is the expression it ran (b = X.T @ y)
            code = str(decode(arguments["expression"])).strip()
            return f"{self.output} = {code}" if self.output else code
        always =set(spec.show(arguments) or ()) if spec.show else set()
        parts: list[str] = []
        positional = True
        params = list(spec.signature.parameters.values())[0 if spec.kind == "function" else 1:]
        # the first argument is given by position when it is required, or when nothing is (with_sample(...))
        loose = not any(p.default is p.empty and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params)
        from ._positional import _LEADING, leading

        method = spec.kind != "function"  # and never past what the call takes by position (pymetrix._positional)
        lead = leading(spec.function, _LEADING.get(spec.id), extra=spec.positional, method=method) - method
        if any(p.kind is p.VAR_POSITIONAL and decode(arguments.get(n) or ()) for n, p in spec.signature.parameters.items()):
            lead = len(params)  # values for *args: the arguments before it go by position
        for at, (name, p) in enumerate(spec.signature.parameters.items()):
            if name not in arguments:
                continue
            value = arguments[name]
            if p.kind is p.VAR_POSITIONAL:
                parts.extend(python_code(v, top=True) for v in decode(value))
                continue
            if p.kind is p.VAR_KEYWORD:
                parts.extend(f"{k}={_saved_code(v, top=True)}" for k, v in value.items())
                continue
            if p.default is not p.empty and _same(value, p.default) and name not in always:
                positional = False  # later arguments are named, so leaving this one out is safe
                continue
            # with nothing required, a first number is named (solve(order=2)), anything else is not (example('sample_macro'))
            loose = loose and not isinstance(value, (bool, int, float))
            if (positional and at - method < lead and (p.default is p.empty or loose or name in spec.positional)
                    and p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)):
                parts.append(_saved_code(value, top=True))
                loose = False
            else:
                positional = False
                parts.append(f"{name}={_saved_code(value, top=True)}")
        if spec.kind == "method":
            callee = f"{_receiver_code(receiver)}.{spec.name}"
        elif spec.kind == "classmethod":
            callee = f"{spec.owner.__name__}.{spec.name}"
        else:
            callee = _function_name(spec)
        code = f"{callee}({', '.join(parts)})"
        return f"{self.output} = {code}" if self.output else code

    def same_as(self, other: Call) -> bool:
        """The same call (function, version, receiver, arguments and output), wherever it was recorded."""
        return (self.function, self.version, self.receiver, dict(self.arguments), self.output) == \
            (other.function, other.version, other.receiver, dict(other.arguments), other.output)

    def __setstate__(self, state: dict[str, Any]) -> None:  # pickled before the rename
        if "target" in state:
            state["receiver"] = state.pop("target")
        self.__dict__.update(state)
        self.__post_init__()





@migration("pymetrix:call", 1)
def _call_receiver(fields: dict[str, Any]) -> dict[str, Any]:  # schema 2: target became receiver
    if "target" in fields:
        fields["receiver"] = fields.pop("target")
    return fields


# -- the call that made a result -------------------------------------------------------------------------------------

_MADE: dict[int, tuple[Any, Call]] = {}  # id(result) -> (a weak reference to it, the call a session step made it with)


def _remember_call(result: Any, call: Call) -> None:
    """Note that a session step made ``result`` with ``call`` (``call_of`` gives it back while the result lives)."""
    import weakref

    key = id(result)
    try:
        ref = weakref.ref(result, lambda _ref, key=key: _MADE.pop(key, None) if _MADE.get(key, (None,))[0] is _ref else None)
    except TypeError:  # numbers, text and other values that cannot be referred to weakly: not results
        return
    _MADE[key] = (ref, call)


def call_of(result: Any) -> Call | None:
    """The call a session step made ``result`` with (a dialog's, or typed code recorded as calls), or None: made
    outside a session, by typed code kept as code, or not by a step. ``save_result`` saves it in the provenance."""
    found = _MADE.get(id(result))
    return found[1] if found is not None and found[0]() is result else None


def call_record(call: Call) -> dict[str, Any]:
    """A call as plain JSON (``function``, ``version``, ``receiver``, ``arguments``, ``output``): ``Call(**record)``
    rebuilds it, and ``Call(**record).invoke(objects)`` runs it again on the named objects."""
    return {"function": call.function, "version": call.version, "receiver": call.receiver, "arguments": dict(call.arguments),
            "output": call.output}


def _inner_call(inner: Mapping[str, Any]) -> Call:
    """A call nested in another (``{"$call": ...}``), including one saved before ``target`` became ``receiver``."""
    receiver = inner["receiver"] if "receiver" in inner else inner.get("target")
    return Call(inner["function"], inner.get("version", 1), receiver, inner.get("arguments", {}))


def _nested(value: Any, replace: Any) -> Any:
    """``value`` with each ``{"$call": ...}`` replaced by ``{"$ref": replace(call)}``."""
    if isinstance(value, Mapping):
        if "$call" in value and len(value) == 1:
            return {"$ref": replace(value["$call"])}
        return {k: _nested(v, replace) for k, v in value.items()}
    if isinstance(value, list):
        return [_nested(v, replace) for v in value]
    return value


def make_call(call_id: str, receiver: Any = None, /, *, output: str = "", recorded_by: str = "", **arguments: Any) -> Call:
    """The ``Call`` of ``call_id`` on ``receiver`` (for methods) with ``arguments``, defaults applied, as recording the
    call would give: how dialogs build the call they run. Name workspace objects with ``Ref("data")``; a ``Call`` as
    the receiver, an argument or a value of a mapping argument is nested in this one (``data.series(...).fit(...)``,
    ``nowcast.combine({"bridge": bridge.nowcast(...)})``). A ``*args`` parameter is given
    by name, as a tuple."""
    from ._api import _encode_argument, _nested_call

    spec = API_CALLS[call_id]
    params = list(spec.signature.parameters.values())
    leading = [receiver] if spec.kind == "method" else ([spec.owner] if spec.kind == "classmethod" else [])
    positional: list[Any] = []
    for p in params:
        if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) and p.name in arguments and any(
                q.kind is q.VAR_POSITIONAL and q.name in arguments for q in params):
            positional.append(arguments.pop(p.name))  # before *args, so these go by position too
        elif p.kind is p.VAR_POSITIONAL:
            positional.extend(arguments.pop(p.name, ()))
    bound = spec.signature.bind(*leading, *positional, **arguments)
    bound.apply_defaults()
    values = {k: v for k, v in bound.arguments.items() if k not in spec.secrets}  # a credential is never recorded
    if spec.kind != "function":
        values.pop(params[0].name)

    def encoded(value: Any) -> Any:
        if isinstance(value, Mapping) and any(isinstance(v, Call) for v in value.values()):  # {"bridge": bridge.nowcast(...)}
            return {k: encoded(v) for k, v in value.items()}
        return _nested_call(value) if isinstance(value, Call) else _encode_argument(value, {})

    encoded_receiver = encoded(receiver) if spec.kind == "method" else None
    return Call(call_id, spec.version, encoded_receiver, {k: encoded(v) for k, v in values.items()}, output=output,
                source=recorded_by)


def method_call(cls: type, method: str, receiver: Any, /, *, output: str = "", recorded_by: str = "", **arguments: Any) -> Call:
    """The call of ``cls``'s recorded ``method`` on ``receiver`` (a ``Ref``, or a ``Call`` to chain on): how dialogs that act
    on whatever object they are given (Forecast: ``fit.forecast(...)``) build theirs, ``cls`` being that object's class."""
    spec = getattr(getattr(cls, method, None), "__api__", None)
    if spec is None:
        raise SpecificationError(f"{cls.__name__}.{method} is not a recorded call")
    return make_call(spec.id, receiver, output=output, recorded_by=recorded_by, **arguments)


def _same(value: Any, default: Any) -> bool:
    try:
        if value == encode(default):
            return True
        # a tuple default given as a list (dialogs record [0.0, 1.0] for (0.0, 1.0)) is still the default
        return isinstance(default, tuple) and isinstance(value, list) and value == encode(list(default))
    except SerialisationError:
        return False


def _class_name(cls: type) -> str:
    """How scripts (``from pymetrix import *``) name a settings class: ``OLS``, or ``priors.Gamma`` for one that
    pymetrix exports only through a module."""
    import types

    import pymetrix

    if getattr(pymetrix, cls.__name__, None) is cls:
        return cls.__name__
    for name in pymetrix.__all__:  # what `from pymetrix import *` gives a script
        module = getattr(pymetrix, name, None)
        if isinstance(module, types.ModuleType) and getattr(module, cls.__name__, None) is cls:
            return f"{name}.{cls.__name__}"
    return cls.__name__


def _function_name(spec: CallSpec) -> str:
    """How scripts (``from pymetrix import *``) name a function: ``sweep``, or ``templates.rbc`` for one that pymetrix
    exports only through a module. A function the star import does not give is imported by name
    (``function_import``), unless that name is already one of pymetrix's or another recorded function's: then it is
    written with its module (``pymetrix_finance.returns``) so the two cannot be confused."""
    import types

    import pymetrix

    if getattr(pymetrix, spec.name, None) is not None and getattr(getattr(pymetrix, spec.name), "__api__", None) is spec \
            and spec.name in pymetrix.__all__:
        return spec.name
    for name in pymetrix.__all__:  # what `from pymetrix import *` gives a script
        module = getattr(pymetrix, name, None)
        if isinstance(module, types.ModuleType) and getattr(getattr(module, spec.name, None), "__api__", None) is spec:
            return f"{name}.{spec.name}"
    if _name_taken(spec):
        return f"{_function_module(spec)}.{spec.name}"
    return spec.name


def _function_module(spec: CallSpec) -> str:
    """The public module a recorded function is imported from: its package when the package exports it
    (``pymetrix_finance``), otherwise the module that defines it (``pymetrix.heatmap``)."""
    import importlib

    module = spec.function.__module__
    package = module.split(".")[0]
    if package != "pymetrix":
        try:
            if getattr(getattr(importlib.import_module(package), spec.name, None), "__api__", None) is spec:
                return package
        except ImportError:
            pass
    return module


def _name_taken(spec: CallSpec) -> bool:
    """Whether a bare ``from module import name`` for this function would clash: the name is one ``from pymetrix
    import *`` gives (bound to something else), or another recorded function has it."""
    import pymetrix

    if spec.name in pymetrix.__all__:
        return True
    return any(other is not spec and other.kind == "function" and other.name == spec.name for other in API_CALLS.values())


def function_import(spec: CallSpec) -> str:
    """The import line a script needs for a recorded free function ``from pymetrix import *`` does not give (an
    empty string when it does): ``from pymetrix_finance import risk_contributions``, or ``import pymetrix_finance``
    for one written with its module."""
    import pymetrix

    if spec.kind != "function" or "." in spec.function.__qualname__:
        return ""
    callee = _function_name(spec)
    if callee == spec.name and spec.name in pymetrix.__all__:
        return ""
    module = _function_module(spec)
    if callee == spec.name:
        return f"from {module} import {spec.name}"
    if callee == f"{module}.{spec.name}":
        return f"import {module}"
    return ""  # through a module the star import gives (templates.rbc)


def _receiver_code(value: Any) -> str:
    code = _saved_code(value)
    return code if "$ref" in value or code.endswith(")") and not code.startswith("(") else f"({code})"


def _holds_ref(value: Any) -> bool:
    if isinstance(value, Mapping):
        return ("$ref" in value and len(value) == 1) or any(_holds_ref(v) for v in value.values())
    return isinstance(value, list) and any(_holds_ref(v) for v in value)


def _saved_code(value: Any, top: bool = False) -> str:
    """``python_code`` of a saved value. A setting holding references (``System([ce, ie])``) cannot be built
    without the objects they name, so it is written from its saved fields."""
    if not (isinstance(value, Mapping) and "$type" in value and _holds_ref(value)):
        return python_code(decode(value), top=top)
    from .codec import _find

    cls = _find(TYPE_ALIASES.get(value["$type"], value["$type"]))
    shown: list[str] = []
    first = bool(getattr(cls, "code_positional", 0))
    for f in dataclasses.fields(cls):
        if not f.init or f.name not in value:
            continue
        saved = value[f.name]
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
            shown.append(_saved_code(saved) if first else f"{f.name}={_saved_code(saved)}")
            first = False
            continue
        default = f.default if f.default is not dataclasses.MISSING else f.default_factory()  # type: ignore[misc]
        if _same(saved, default):
            first = False
            continue
        shown.append(_saved_code(saved) if first else f"{f.name}={_saved_code(saved)}")
        first = False
    return f"{_class_name(cls)}({', '.join(shown)})"


def python_code(obj: Any, top: bool = False) -> str:
    """Python that rebuilds ``obj``: settings dataclasses show their fields by name, those with defaults only where
    they differ (specifications marked ``code_positional`` give their first field by position); named objects are
    their names. Tuples are written as tuples
    when they are arguments of a call (``top``), and as lists inside settings, which turn lists into tuples."""
    if isinstance(obj, Ref):
        return obj.name
    if isinstance(obj, Enum):
        return f"{type(obj).__name__}.{obj.name}"
    if type(obj) in _CODECS:
        code = CODE_OF.get(type(obj))
        return code(obj) if code is not None else repr(obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        shown: list[str] = []
        first = bool(getattr(type(obj), "code_positional", 0))  # specifications: Equation('c ~ y'), VAR(['c', 'y'], ...)
        for f in dataclasses.fields(obj):
            if not f.init:
                continue
            value = getattr(obj, f.name)
            if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING:
                shown.append(python_code(value) if first else f"{f.name}={python_code(value)}")
                first = False
                continue
            default = f.default if f.default is not dataclasses.MISSING else f.default_factory()  # type: ignore[misc]
            try:
                if encode(value) == encode(default):
                    first = False
                    continue
            except SerialisationError:
                pass
            shown.append(python_code(value) if first else f"{f.name}={python_code(value)}")
            first = False
        return f"{_class_name(type(obj))}({', '.join(shown)})"
    if isinstance(obj, tuple) and top:
        return f"({python_code(obj[0])},)" if len(obj) == 1 else f"({', '.join(python_code(v) for v in obj)})"
    if isinstance(obj, (list, tuple)):
        return f"[{', '.join(python_code(v) for v in obj)}]"
    if isinstance(obj, (set, frozenset)):
        return f"{{{', '.join(python_code(v) for v in sorted(obj, key=repr))}}}" if obj else "set()"
    if isinstance(obj, Mapping):
        return f"{{{', '.join(f'{_key_code(k)}: {python_code(v, top)}' for k, v in obj.items())}}}"  # an argument's dict holds arguments; a key is never a list
    if isinstance(obj, float) and not math.isfinite(obj):
        return f"float({str(obj)!r})"
    return repr(obj)


def _key_code(key: Any) -> str:
    """Python for a mapping's key: hashable all the way down (a tuple inside a tuple key stays a tuple, a frozenset is
    a frozenset), so ``{(('a', 'b'), 1): 2}`` and ``{('x',): 1}`` are written as they are."""
    if type(key) is tuple:
        inner = [_key_code(v) for v in key]
        return f"({inner[0]},)" if len(inner) == 1 else f"({', '.join(inner)})"
    if isinstance(key, frozenset):
        return f"frozenset({{{', '.join(_key_code(v) for v in sorted(key, key=repr))}}})" if key else "frozenset()"
    return python_code(key, True)


# -- typed code as calls ----------------------------------------------------------------------------------------------


def as_calls(code: str, recorder: Recorder, namespace: Mapping[str, Any], result: Any) -> list[Call] | None:
    """The calls that typed ``code`` consists of, or None when it is more than calls.

    Code counts as calls when every statement is ``name = <call>`` (or, last, a bare ``<call>``), each statement
    made exactly one recorded call, and each name holds that call's result. Anything else (imports, loops, helper
    variables, arguments that are neither settings nor named objects) stays typed code, run and recorded as typed.
    """
    import ast

    if recorder.failed:
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    body = tree.body
    if not body:
        return None
    defined = [_setting_defined(stmt, namespace) for stmt in body]
    if len(body) - sum(d is not None for d in defined) != len(recorder.calls):
        return None  # a setting built from a call's result (or a statement that is not a call) is more than calls
    calls = iter(recorder.calls)
    names = {id(v): k for k, v in namespace.items()}
    out = []
    for i, (stmt, setting) in enumerate(zip(body, defined)):
        if setting is not None:
            name, value = setting
            try:
                encoded = encode(value, {k: v for k, v in names.items() if v != name})
            except SerialisationError:
                return None
            out.append(Call(VALUE, 1, None, {"value": encoded}, output=name, source=recorder.source))
            continue
        call, value = next(calls)
        call = _with_attributes(call, stmt, namespace)
        if call is None:
            return None  # an attribute of a session object used in a way the calls cannot record: kept as typed code
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name) \
                and isinstance(stmt.value, ast.Call):
            name = stmt.targets[0].id
            if namespace.get(name) is not value:
                return None
            out.append(call.with_output(name))
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and i == len(body) - 1 and value is result:
            out.append(call)
        else:
            return None
    return out


def _attribute_chain(node: Any, namespace: Mapping[str, Any]) -> tuple[str, list[str]] | None:
    """``(name, [attr, ...])`` when ``node`` is ``name.attr...`` (at least one attribute) and ``name`` is a session
    object in ``namespace`` (not a module, class or function, which scripts name as typed code does)."""
    import ast

    from .commands.session import is_workspace_value

    path: list[str] = []
    while isinstance(node, ast.Attribute):
        path.insert(0, node.attr)
        node = node.value
    if not (path and isinstance(node, ast.Name) and node.id in namespace and is_workspace_value(node.id, namespace[node.id])):
        return None
    return node.id, path


def _arguments_of(spec: CallSpec, node: Any) -> list[tuple[str, Any]]:
    """The arguments of call ``node`` written directly as one parameter of ``spec`` each: ``(parameter, expression)``,
    by position or by name. Arguments given through ``*args``, ``**kwargs`` or an old name are left out."""
    import ast

    params = list(spec.signature.parameters.values())[0 if spec.kind == "function" else 1:]
    out: list[tuple[str, Any]] = []
    for p, arg in zip(params, node.args):
        if isinstance(arg, ast.Starred) or p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            break
        out.append((p.name, arg))
    named = {p.name for p in params if p.kind in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY)}
    out += [(k.arg, k.value) for k in node.keywords if k.arg in named]
    return out


def _with_attributes(call: Call, stmt: Any, namespace: Mapping[str, Any]) -> Call | None:
    """``call``, recorded from statement ``stmt``, with each attribute of a session object that the code calls a method
    on (``fit.system`` in ``fit.system.filter(data)``) or passes as an argument (``method=fit.method``) recorded as that
    expression (``ATTRIBUTE`` calls on the object), not as a copy of the attribute's value: a copy may have no code
    that rebuilds it (a state-space system's arrays), and would not follow the object when it changes. None when such
    an attribute is used any other way (inside a list or a dictionary, subscripted, in arithmetic): the code then stays
    typed code, which replays as typed."""
    import ast

    expr = stmt.value if isinstance(stmt, (ast.Assign, ast.Expr)) else None
    if not isinstance(expr, ast.Call):
        return call
    handled: set[int] = set()

    def chained(node: Any) -> Any:
        chain = _attribute_chain(node, namespace)
        if chain is None or any(a.startswith("_") for a in chain[1]):
            return None
        built: Any = {"$ref": chain[0]}
        for attr in chain[1]:
            built = {"$call": {"function": ATTRIBUTE, "version": API_CALLS[ATTRIBUTE].version, "receiver": None,
                               "arguments": {"obj": built, "name": attr}}}
        handled.add(id(node))
        return built

    def fixed(encoded: Any, node: Any) -> Any:  # an encoded receiver or argument, made by expression ``node``
        inner = encoded.get("$call") if isinstance(encoded, Mapping) and len(encoded) == 1 else None
        if isinstance(inner, Mapping) and isinstance(node, ast.Call):  # a call nested in this one: data.over(...).fit(...)
            return {"$call": fix(dict(inner), node)}
        return chained(node) or encoded

    def fix(encoded: dict[str, Any], node: Any) -> dict[str, Any]:
        spec = API_CALLS.get(encoded["function"])
        callee = node.func.attr if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) else \
            node.func.id if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) else None
        if spec is None or callee != spec.name:  # not the call recorded (a helper of the user's that makes it, say)
            return encoded
        out = {**encoded, "arguments": dict(encoded.get("arguments") or {})}
        if spec.kind == "method" and isinstance(node.func, ast.Attribute):
            out["receiver"] = fixed(encoded.get("receiver"), node.func.value)
        for name, arg in _arguments_of(spec, node):
            if name in out["arguments"]:
                out["arguments"][name] = fixed(out["arguments"][name], arg)
        return out

    done = fix({"function": call.function, "receiver": call.receiver, "arguments": dict(call.arguments)}, expr)
    # any other attribute of a session object used as a value (in a list, subscripted, an unrecorded method's receiver)
    funcs = {id(n.func) for n in ast.walk(expr) if isinstance(n, ast.Call)}
    outer = {id(n.value): n for n in ast.walk(expr) if isinstance(n, ast.Attribute)}  # x in x.attr -> x.attr
    for node in ast.walk(expr):
        if not isinstance(node, ast.Attribute) or id(node) in funcs or id(node) in handled:
            continue
        longer = outer.get(id(node))
        if longer is not None and id(longer) not in funcs:
            continue  # part of a longer chain, checked as that chain
        if _attribute_chain(node, namespace) is not None:
            return None
    if not handled:
        return call
    return dataclasses.replace(call, receiver=done["receiver"], arguments=done["arguments"])


def _setting_defined(stmt: Any, namespace: Mapping[str, Any]) -> tuple[str, Any] | None:
    """``(name, value)`` when ``stmt`` is ``name = Setting(...)``: a settings class (a dataclass the codec saves, not data
    or a result) called directly, its instance now held under ``name``."""
    import ast

    if not (isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Call)):
        return None
    func: Any = stmt.value.func
    path: list[str] = []
    while isinstance(func, ast.Attribute):
        path.insert(0, func.attr)
        func = func.value
    if not isinstance(func, ast.Name) or func.id not in namespace:
        return None
    cls: Any = namespace[func.id]
    for part in path:
        cls = getattr(cls, part, None)
    name = stmt.targets[0].id
    value = namespace.get(name)
    if not (isinstance(cls, type) and isinstance(value, cls) and (dataclasses.is_dataclass(cls) or cls in _CODECS)):
        return None
    from .codec import _is_data_or_result

    return None if _is_data_or_result(value) else (name, value)
