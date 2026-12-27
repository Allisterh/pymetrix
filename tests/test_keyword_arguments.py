"""A public function takes its leading arguments by position, the rest by keyword (docs/design/beta-plan.md, decision
6; GOVERNANCE.md, Decided 8; pymetrix._positional). Until 0.2, passing one of the rest by position still works and
warns, at the caller's line; 0.2 makes them keyword-only.

pymetrix's own code, its plugins, scripts and examples, the code in its docs and its help pages' examples pass the rest by keyword, so a user
never sees the warning for a call they did not write. When the scan fails, write the arguments it names by keyword, or,
if one is part of the specification (what is estimated, on what), give the function ``@positional(n)``."""

from __future__ import annotations

import ast
import inspect
import re
import warnings
from pathlib import Path

import pytest

import pymetrix as pm
from pymetrix._positional import _positional_names, leading_of, positional

ROOT = Path(__file__).resolve().parents[1]


# Records pymetrix builds (results, recorded calls, estimates), not settings a user writes: they keep their fields by
# position.
RECORDS = {"TestResult", "Call", "PointEstimate", "Draws", "Parameter", "Solution", "JohansenResult", "MonteCarloResult",
           "PathSensitivity", "BootstrapReport", "Constraints", "PlotData", "DisaggregationStudy",
           "PathAggregation", "ReverseStress", "FeedbackIteration", "TailModelEvaluation", "JointTailFrequencies"}


def _settings_classes() -> dict[type, str]:
    """pymetrix's tiered public dataclasses that are settings (``RECORDS`` aside): class -> where it is public."""
    import dataclasses
    import importlib

    from pymetrix._maturity import category
    from pymetrix._public import PUBLIC_MODULES

    out: dict[type, str] = {}
    for module in ("pymetrix", *PUBLIC_MODULES):
        for n in getattr(importlib.import_module(module), "__all__", []):
            c = getattr(importlib.import_module(module), n, None)
            if (isinstance(c, type) and dataclasses.is_dataclass(c) and c.__module__.startswith("pymetrix.")
                    and c.__name__ not in RECORDS and category(c) == "tiered"):
                out.setdefault(c, f"{module}.{n}")
    return out


def _limits() -> dict[str, tuple[int, list[str]]]:
    """Each top-level function, and each settings class, that warns: name -> (its leading count, its positional
    parameters)."""
    out = {}
    for n in pm.__all__:
        f = getattr(pm, n, None) if n not in pm._MACRO else None
        if not inspect.isfunction(f):
            continue
        lead = leading_of(f)
        names = _positional_names(f)
        if lead is not None and lead < len(names):
            out[n] = (lead, names)
    for c in _settings_classes():
        names = _positional_names(c.__init__)[1:]
        if c.__dict__.get("__leading__", len(names)) < len(names):
            out[c.__name__] = (c.__leading__, names)
    return out


def test_a_late_argument_by_position_warns_at_the_callers_line_and_still_works():
    data = pm.Dataset.example("sample_macro")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        by_position = pm.date_cycles(data, "c", "bbq")  # a recorded call (@api); date_cycles(data, series) lead
        line = inspect.currentframe().f_lineno - 1
    [w] = [w for w in caught if issubclass(w.category, DeprecationWarning) and "by keyword" in str(w.message)]
    assert str(w.message) == ("pass method by keyword: date_cycles() takes 2 arguments by position (data, series), "
                              "and from pymetrix 0.2 the rest are keyword-only")
    assert (Path(w.filename).name, w.lineno) == (Path(__file__).name, line)
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        by_keyword = pm.date_cycles(data, "c", method="bbq")
    assert by_keyword.table().to_frame().equals(by_position.table().to_frame())


def test_a_function_that_is_not_a_recorded_call_warns_too():
    e = pm.Dataset.example("sample_macro").to_frame()[["c", "i"]].diff().dropna().to_numpy()
    with pytest.warns(DeprecationWarning, match="pass horizon by keyword: diebold_mariano") as caught:
        pm.diebold_mariano(e[:, 0], e[:, 1], 2)
    assert Path(caught[0].filename).name == Path(__file__).name


def test_the_count_and_the_default():
    @positional()
    def f(a, b, c=1, d=2):
        return a + b + c + d

    @positional(3)
    def g(a, b, c=1, d=2):
        return a + b + c + d

    assert (f.__leading__, g.__leading__) == (2, 3)
    with pytest.warns(DeprecationWarning, match=r"pass c, d by keyword: f\(\) takes 2 arguments by position \(a, b\)"):
        assert f(1, 2, 3, 4) == 10
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert f(1, 2, c=3) == g(1, 2, 3) == 8
    assert leading_of(pm.choice_logit) == 3 and leading_of(pm.at_risk) is not None  # @positional above @api


def test_a_methods_lead_is_its_data_span_and_what_it_works_on():
    from pymetrix.data.dataset import Dataset
    from pymetrix.var import FittedVAR

    # self is not counted: fit(data, span), irf(periods), example(name), plot(names, kind) by @positional(2)
    assert (leading_of(pm.VAR.fit), leading_of(FittedVAR.irf), leading_of(Dataset.example)) == (2, 1, 1)
    assert (leading_of(Dataset.plot), leading_of(Dataset.validate)) == (2, 0)
    data = pm.Dataset.example("sample_macro")
    with pytest.warns(DeprecationWarning, match=r"pass strict by keyword: Dataset\.validate\(\) takes 0 arguments by "
                                                r"position \(none\)") as caught:
        data.validate(True)
    assert Path(caught[0].filename).name == Path(__file__).name
    fit = pm.VAR(["c", "i"], lags=2).fit(data, ("2000Q1", "2019Q4"))
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        fit.irf(8)
        data.plot(["c", "i"], "line")
        data.series("c", "i")  # *patterns: past the named arguments, nothing is late


def _calls(tree: ast.AST, limits, ours: set[str]):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or any(isinstance(a, ast.Starred) for a in node.args):
            continue
        fn = node.func
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id in ("pm", "pymetrix"):
            name = fn.attr
        elif isinstance(fn, ast.Name) and fn.id in ours:
            name = fn.id
        else:
            continue
        if name in limits and len(node.args) > limits[name][0]:
            yield node.lineno, name, limits[name][1][limits[name][0]:len(node.args)]


def _method_limits() -> dict[str, tuple[int, int]]:
    """pymetrix's recorded methods by name: name -> (the longest lead of a method of that name, the most positional
    parameters one has), self not counted. A call is flagged only when no method of its name takes it by position."""
    from pymetrix._api import API_CALLS

    out: dict[str, tuple[int, int]] = {}
    for spec in API_CALLS.values():
        if spec.kind == "function" or spec.plugin != "pymetrix":
            continue
        lead, most = leading_of(_Spec(spec)), len(_positional_names(spec.function)) - 1
        old = out.get(spec.function.__name__, (0, 0))
        out[spec.function.__name__] = (max(old[0], lead), max(old[1], most))
    return {n: v for n, v in out.items() if v[0] < v[1]}


class _Spec:
    """Something carrying a recorded call's spec, as a recorded function does (``leading_of`` reads ``__api__``)."""

    def __init__(self, spec):
        self.__api__ = spec


def _method_calls(tree: ast.AST, methods):
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or not isinstance(node.func, ast.Attribute) or node.func.attr not in methods:
            continue
        if any(isinstance(a, ast.Starred) for a in node.args) or (isinstance(node.func.value, ast.Name)
                                                                    and node.func.value.id in ("pm", "pymetrix")):
            continue
        lead, most = methods[node.func.attr]
        if lead < len(node.args) <= most:
            yield node.lineno, f".{node.func.attr}", f"{len(node.args)} by position"


def _ours(tree: ast.AST, path: Path, limits) -> set[str]:
    """The bare names that are pymetrix's functions in ``path``: imported from pymetrix, or defined in it by the module
    that defines the function."""
    in_package = path.is_relative_to(ROOT / "src" / "pymetrix")
    out = {a.asname or a.name for x in ast.walk(tree) if isinstance(x, ast.ImportFrom)
           and ((x.module or "").split(".")[0] == "pymetrix" or (x.level and in_package)) for a in x.names}
    if in_package:
        out |= {x.name for x in ast.walk(tree) if isinstance(x, ast.FunctionDef | ast.ClassDef)} & set(limits)
    return out


def test_pymetrix_its_plugins_scripts_examples_and_docs_pass_the_rest_by_keyword():
    """Functions everywhere; methods in the docs and help examples, whose receivers are pymetrix's (elsewhere a method's
    name can be another library's: tests/test_keyword_arguments.py's runs and the suite's warnings cover those)."""
    limits = _limits()
    methods = _method_limits()
    wrong = []
    for folder in ("src", "packages", "scripts", "examples"):
        for path in (ROOT / folder).rglob("*.py"):
            if "/tests/" in path.as_posix():
                continue
            tree = ast.parse(path.read_bytes())
            wrong += [f"{path.relative_to(ROOT)}:{ln} {n}: {late}" for ln, n, late in _calls(tree, limits, _ours(tree, path, limits))]
    for path in [ROOT / "README.md", *(ROOT / "docs").rglob("*.md"), *(ROOT / "src" / "pymetrix").rglob("*.md")]:
        text = path.read_text(encoding="utf-8")
        for block in re.finditer(r"```(?:python|py|pycon)?\n(.*?)```", text, re.S):
            code = "\n".join(line[4:] if line.startswith((">>> ", "... ")) else line for line in block.group(1).splitlines())
            try:
                tree = ast.parse(code)
            except SyntaxError:
                continue
            at = text[:block.start()].count("\n") + 1
            sketch = path.is_relative_to(ROOT / "docs" / "design")  # design notes sketch APIs that may not exist
            wrong += [f"{path.relative_to(ROOT)}:{at + ln} {n}: {late}" for ln, n, late in
                      [*_calls(tree, limits, set(limits)), *([] if sketch else _method_calls(tree, methods))]]
    from pymetrix import help as hp
    from pymetrix.plugins import registry

    hp._load_all()
    for group in hp.HELP_GROUPS:  # the help pages' examples (tests/test_help_examples.py runs them)
        for entry in registry(group).entries():
            example = getattr(entry.obj, "example", "")
            if example and registry(group).of(entry.obj) is entry:
                tree = ast.parse(hp.help_page(entry).example)
                wrong += [f"help {group}/{entry.qualified}:{ln} {n}: {late}" for ln, n, late in
                          [*_calls(tree, limits, set(limits)), *_method_calls(tree, methods)]]
    assert not wrong, "pass these by keyword (or give the function @positional(n)):\n" + "\n".join(wrong)


def test_a_settings_class_takes_its_required_fields_by_position():
    assert (pm.Equation.__leading__, pm.ARMA.__leading__, pm.Minnesota.__leading__) == (1, 2, 0)
    with pytest.warns(DeprecationWarning, match=r"pass draws by keyword: Bootstrap\(\) takes 1 argument by position "
                                                r"\(kind\)") as caught:
        boot = pm.Bootstrap("wild", 99)
    assert Path(caught[0].filename).name == Path(__file__).name and boot.draws == 99
    with warnings.catch_warnings():
        warnings.simplefilter("error", DeprecationWarning)
        assert pm.ARMA(1, 1) == pm.ARMA(ar=1, ma=1)
        pm.Equation("c ~ y", name="eq_c")


def test_every_settings_class_has_its_own_lead():
    """A new settings class gets ``@positional()`` above ``@dataclass`` (``@positional(n)`` for a longer lead); a new
    field of an existing one goes after the others, and is best ``kw_only`` (``field(kw_only=True)``)."""
    missing = sorted(where for c, where in _settings_classes().items() if "__leading__" not in c.__dict__)
    assert not missing, "give these @positional() above @dataclass:\n" + "\n".join(missing)


def test_generated_code_stays_within_the_lead():
    """Generated code (a step's Python, a recorded call's code) gives a recorded call's arguments without a default,
    and its ``positional`` ones, by position: a count set by ``@positional`` never cuts below them."""
    from pymetrix._api import API_CALLS
    from pymetrix._positional import _LEADING, leading

    def written(spec) -> int:  # what generated code gives by position, self not counted
        return leading(spec.function, extra=spec.positional) - (spec.kind != "function")

    short = [cid for cid, n in _LEADING.items() if n < written(API_CALLS[cid])]
    assert not short, short
