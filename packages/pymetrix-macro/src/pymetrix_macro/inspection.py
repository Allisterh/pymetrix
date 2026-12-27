"""What an IRIS or Dynare model file declares, read without building, solving or running anything (issue #30).

    report = inspect_model_file("qpm.model")               # or a .mod file, or the file's text with dialect=
    report.ok                                              # no errors: read_iris / read_mod should take it
    report.mapping()                                       # {"endogenous": [...], "shocks": [...], "observables": {...}, ...}
    report.symbols                                         # each name: its role, its spelling, its label, its line
    report.diagnostics                                     # code, severity, message, line, symbol
    report.compare(read_iris("qpm.model", params=...))     # the mapping against what the reader built: [] when they agree

**What it reads.** The declarations (transition and measurement variables and shocks, parameters, exogenous and log
variables in IRIS; ``var``, ``varexo``, ``varexo_det``, ``parameters``, ``predetermined_variables`` and ``varobs``
in Dynare), the equations of each block with their lines, the measurement equations (IRIS) or the observed
variables (Dynare's ``varobs``, each measuring itself), the shocks and which are measurement errors (IRIS's
``!measurement_shocks``; in Dynare, a ``stderr`` on a ``varobs`` variable), descriptions (IRIS's quoted text,
Dynare's ``long_name``), section keywords as written and in IRIS's spelling (``!Transition-Variables`` is
``!transition_variables``), and Dynare's commands, which are listed and never run.

**It shares the readers' parsing.** The IRIS sections, declarations, comments, ``!for`` loops and ``!if`` blocks are
read by the functions ``read_iris`` uses; Dynare's comments, declarations and macro directives (``@#define``,
``@#for``, ``@#include``) by those of ``read_mod``. So what the inspection accepts the reader reads, and ``compare``
checks the two agree on a file.

**It never executes.** No parameter expression is evaluated beyond the numbers the preprocessor's ``!if`` needs, no
steady state is found, nothing is solved, no Dynare command runs, and no MATLAB is read. Macro directives are
expanded (text in, text out), and ``@#include`` reads the included file. The file is read, never written; nothing is
recorded in a session (it is not a recorded call).

- **`!if` conditions:** an IRIS `!if` condition goes to the restricted evaluator, which takes values, comparisons
  and logic only. A call, an import, an attribute (dunder or not), a lambda or a builtin is refused as a
  ``preprocessor`` error on the `!if` line, and nothing is opened or run.
- **`@#include`:** a Dynare `@#include` reads only a file in the model file's folder or under it. A path going up
  (``..``) or an absolute one is refused as a ``preprocessor`` error without being opened. From text, with no folder,
  every include is refused.

The source is the caller's to trust. Which files are inspected, and whether a model is registered or promoted after
inspection, is theirs to decide (tests/test_model_file_inspection.py pins all of this).

**Diagnostics** are rows with a stable ``code``, a ``severity`` ("error": the reader will refuse the file or the mapping
is ambiguous; "warning": something is read but not carried over; "note"), a message, the line and the symbol:

- ``unknown_section`` (IRIS) and ``unknown_statement`` (Dynare): a directive the reader does not know;
- ``ignored_section`` (IRIS's ``!links``, ``!autoswaps`` ...) and ``not_run`` (each Dynare command);
- ``unresolved_symbol``: a name an equation uses that nothing declares;
- ``duplicate_name``: a name declared twice, in one role or in two (the mapping is ambiguous, and refused);
- ``section_alias``: two spellings of one IRIS section (``!variables`` and ``!transition_variables``), merged;
- ``equation_count``: equations and endogenous variables in different numbers;
- ``measurement_lhs``, ``unknown_observable``: a measurement equation without a measurement variable on its left, or
  a ``varobs`` name that is not a variable;
- ``no_measurement``: a measurement variable with no measurement equation;
- ``no_value``: a parameter the file gives no value (give it to the reader);
- ``preprocessor``: an ``!if`` or a macro directive that cannot be worked out without values.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from pymetrix.output import Table
from pymetrix import ModelError, SpecificationError

__all__ = ["DIALECTS", "ModelFileInspection", "inspect_model_file"]

DIALECTS = ("auto", "iris", "dynare")
ROLES = ("endogenous", "shock", "measurement shock", "observable", "parameter", "exogenous", "reported", "local")
_FUNCTIONS = {"exp", "log", "ln", "log10", "sqrt", "abs", "sign", "min", "max", "normcdf", "normpdf", "erf", "diff",
              "difflog", "steady_state", "STEADY_STATE", "expectation", "ttrend", "pi", "inf", "nan", "Inf", "NaN"}
_DYNARE_BLOCKS = {"initval", "endval", "histval", "steady_state_model", "shocks", "mshocks", "estimated_params",
                  "estimated_params_init", "estimated_params_bounds", "observation_trends", "optim_weights",
                  "planner_objective", "osr_params_bounds", "occbin_constraints", "surprise", "irf_calibration",
                  "moment_calibration", "homotopy_setup", "filter_initial_state", "verbatim", "matched_moments",
                  "conditional_forecast_paths", "ramsey_constraints", "svar_identification", "epilogue", "model_replace",
                  "model_remove", "steady_state_model_replace"}
_DYNARE_COMMANDS = {"steady", "check", "stoch_simul", "estimation", "simul", "perfect_foresight_setup",
                    "perfect_foresight_solver", "perfect_foresight_with_expectation_errors_setup",
                    "perfect_foresight_with_expectation_errors_solver", "resid", "model_diagnostics", "model_info",
                    "write_latex_dynamic_model", "write_latex_static_model", "write_latex_original_model",
                    "write_latex_parameter_table", "write_latex_definitions", "write_latex_prior_table",
                    "collect_latex_files", "shock_decomposition", "realtime_shock_decomposition", "plot_shock_decomposition",
                    "initial_condition_decomposition", "squeeze_shock_decomposition", "identification", "calib_smoother",
                    "forecast", "conditional_forecast", "plot_conditional_forecast", "osr", "ramsey_model", "ramsey_policy",
                    "discretionary_policy", "evaluate_planner_objective", "occbin_setup", "occbin_solver",
                    "occbin_write_regimes", "occbin_graph", "dynare_sensitivity", "dynare_version", "set_dynare_seed",
                    "save_params_and_steady_state", "load_params_and_steady_state", "print_bytecode_dynamic_model",
                    "print_bytecode_static_model", "rplot", "unit_root_vars", "model_comparison", "bvar_density",
                    "bvar_forecast", "sbvar", "ms_estimation", "ms_simulation", "markov_switching", "method_of_moments",
                    "smoother2histval", "histval_file", "initval_file", "datafile", "trend_component_model",
                    "var_model", "var_expectation_model", "pac_model", "pac_target_info", "send_endogenous_variables_to_workspace",
                    "send_exogenous_variables_to_workspace", "send_irfs_to_workspace", "compilation_setup", "options",
                    "mode_compute", "dsample", "estimated_params_remove", "steady_state_model", "trend_var",
                    "deflator", "log_trend_var", "log_deflator", "change_type", "external_function", "write_mod_file"}


def _line(text: str, pos: int) -> int:
    return text.count("\n", 0, max(pos, 0)) + 1


def _word_line(text: str, word: str, start: int = 0) -> int | None:
    m = re.search(rf"(?<![\w$&]){re.escape(word)}(?!\w)", text[start:])
    return _line(text, start + m.start()) if m else None


def _identifiers(expr: str) -> set[str]:
    expr = re.sub(r"\"[^\"]*\"|'[^']*'", " ", expr)
    expr = re.sub(r"\d+(?:\.\d*)?(?:[eE][-+]?\d+)?", " ", expr)
    return set(re.findall(r"(?<![\w.&$])[A-Za-z_]\w*", expr))


@dataclass(frozen=True, eq=False)
class ModelFileInspection:
    """What a model file declares and where, read without running it: see ``pymetrix_macro.inspection``.

    ``symbols``: a row per name (name, role, spelling as written, label, line, log). ``equations``: a row per equation
    (block, label, equation as written, line, and the observable it measures for a measurement equation).
    ``sections``: each section or block keyword (keyword in the reader's spelling, as written, line). ``commands``:
    Dynare's commands (never run), with their lines. ``diagnostics``: code, severity, message, line, symbol."""

    dialect: str
    source: str
    fingerprint: str
    symbols: pd.DataFrame
    equations: pd.DataFrame
    sections: pd.DataFrame
    diagnostics: pd.DataFrame
    commands: tuple[tuple[str, int], ...] = ()
    measured: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # observable -> the model variables it measures

    @property
    def ok(self) -> bool:
        """True when no diagnostic is an error: the reader should take the file and the mapping is unambiguous."""
        return not (self.diagnostics["severity"] == "error").any()

    @property
    def errors(self) -> pd.DataFrame:
        return self.diagnostics[self.diagnostics["severity"] == "error"].reset_index(drop=True)

    def names(self, role: str) -> list[str]:
        """The names with ``role`` (one of ``ROLES``), in the order the file declares them."""
        if role not in ROLES:
            raise SpecificationError(f"role is one of {', '.join(ROLES)}, not {role!r}")
        return self.symbols.loc[self.symbols["role"] == role, "name"].tolist()

    def mapping(self) -> dict[str, Any]:
        """The economic roles, by name: ``endogenous``, ``shocks``, ``measurement_shocks``, ``parameters``,
        ``exogenous`` and ``observables`` ({observable: [model variables its measurement equation uses]})."""
        return {"endogenous": self.names("endogenous"), "shocks": self.names("shock"),
                "measurement_shocks": self.names("measurement shock"), "parameters": self.names("parameter"),
                "exogenous": self.names("exogenous"), "observables": {k: list(v) for k, v in self.measured.items()}}

    def compare(self, loaded: Any) -> list[str]:
        """How the mapping differs from a model the reader built from the same file (a ``Template`` from ``read_iris``,
        a ``DynareModel`` from ``read_mod``): an empty list when the endogenous variables, shocks and observables agree,
        and every parameter the loaded model uses is declared."""
        out = []
        if hasattr(loaded, "endogenous") and hasattr(loaded, "varobs"):  # a DynareModel
            endo, shocks, observed = list(loaded.endogenous), list(loaded.exogenous), list(loaded.varobs)
            params = set(loaded.params)
        else:  # a Template
            endo = [v for v in loaded.model.endogenous]
            shocks = list(loaded.shocks)
            observed = list(loaded.measurement.observables) if loaded.measurement is not None else []
            params = set(loaded.model.params)
        mine = self.mapping()
        expected_shocks = mine["shocks"] + (mine["exogenous"] if self.dialect == "dynare" else [])
        for what, have, want in (("endogenous variables", endo, mine["endogenous"]), ("shocks", shocks, expected_shocks),
                                 ("observables", observed, list(mine["observables"]))):
            if set(have) != set(want):
                extra, missing = sorted(set(have) - set(want)), sorted(set(want) - set(have))
                out.append(f"{what}: the model has {', '.join(extra) or 'nothing more'}; the inspection "
                           f"{', '.join(missing) or 'nothing more'}")
        declared = set(mine["parameters"])
        built = {p for p in params if not p.startswith(("ss_", "sd_", "corr_"))}
        stray = sorted(built - declared)
        if stray:
            out.append(f"parameters the model uses that the file does not declare: {', '.join(stray)}")
        return out

    def to_frame(self, view: str = "symbols") -> pd.DataFrame:
        """``"symbols"``, ``"equations"``, ``"sections"``, ``"diagnostics"`` or ``"commands"``."""
        if view == "commands":
            return pd.DataFrame(list(self.commands), columns=["command", "line"])
        if view in ("symbols", "equations", "sections", "diagnostics"):
            return getattr(self, view).copy()
        raise SpecificationError(f"view is 'symbols', 'equations', 'sections', 'diagnostics' or 'commands', not {view!r}")

    def summary(self) -> Table:
        """By role, how many names and the first few; the notes give the diagnostics."""
        rows, index = [], []
        for role in ROLES:
            names = self.names(role)
            if names:
                shown = ", ".join(names[:8]) + (f", ... ({len(names) - 8} more)" if len(names) > 8 else "")
                rows.append([len(names), shown])
                index.append(role)
        notes = [f"{self.dialect.upper() if self.dialect == 'iris' else 'Dynare'} file {self.source or '(text)'}; "
                 f"{len(self.equations)} equations; {'no errors' if self.ok else f'{len(self.errors)} errors'}"]
        for _, d in self.diagnostics.iterrows():
            notes.append(f"{d['severity']}: {d['message']}" + (f" (line {d['line']})" if pd.notna(d["line"]) else ""))
        return Table(["names", "which"], rows, index=index, title="Model file", notes=notes)

    def __repr__(self) -> str:
        return (f"<ModelFileInspection {self.dialect} {self.source or '(text)'}: {len(self.symbols)} names, "
                f"{len(self.equations)} equations, {len(self.diagnostics)} diagnostics{'' if self.ok else ', errors'}>")

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


class _Report:
    def __init__(self) -> None:
        self.symbols: list[dict[str, Any]] = []
        self.equations: list[dict[str, Any]] = []
        self.sections: list[dict[str, Any]] = []
        self.diagnostics: list[dict[str, Any]] = []
        self.commands: list[tuple[str, int]] = []
        self.measured: dict[str, tuple[str, ...]] = {}

    def say(self, code: str, severity: str, message: str, line: int | None = None, symbol: str = "") -> None:
        self.diagnostics.append({"code": code, "severity": severity, "message": message, "line": line, "symbol": symbol})

    def declare(self, name: str, role: str, spelling: str, label: str, line: int | None, log: bool = False) -> None:
        self.symbols.append({"name": name, "role": role, "spelling": spelling, "label": label, "line": line, "log": log})

    def duplicates(self) -> None:
        seen: dict[str, dict[str, Any]] = {}
        for s in self.symbols:
            if s["role"] == "local":
                continue
            first = seen.get(s["name"])
            if first is None:
                seen[s["name"]] = s
                continue
            where = f" (line {first['line']})" if first["line"] else ""
            same = "again as" if first["role"] == s["role"] else f"as {first['role']}{where} and as"
            self.say("duplicate_name", "error", f"{s['name']} is declared {same} {s['role']}: the mapping is ambiguous",
                     s["line"], s["name"])

    def unresolved(self, block: str, equation: str, line: int | None, known: set[str]) -> None:
        for name in sorted(_identifiers(equation) - known - _FUNCTIONS):
            self.say("unresolved_symbol", "error", f"{name}, in a {block} equation, is not declared", line, name)

    def build(self, dialect: str, source: str, fingerprint: str) -> ModelFileInspection:
        self.duplicates()
        cols = {"symbols": ["name", "role", "spelling", "label", "line", "log"],
                "equations": ["block", "label", "equation", "line", "observable"],
                "sections": ["keyword", "spelling", "line"],
                "diagnostics": ["code", "severity", "message", "line", "symbol"]}
        frames = {k: pd.DataFrame(getattr(self, k), columns=c) for k, c in cols.items()}
        for k in ("symbols", "equations", "sections", "diagnostics"):
            frames[k]["line"] = frames[k]["line"].astype("Int64")
        return ModelFileInspection(dialect, source, fingerprint, frames["symbols"], frames["equations"], frames["sections"],
                                   frames["diagnostics"], tuple(self.commands), dict(self.measured))


def inspect_model_file(source: str | Path, *, dialect: str = "auto", params: Mapping[str, float] | None = None) -> ModelFileInspection:
    """What an IRIS (``.model``) or Dynare (``.mod``) model file declares, with source lines and diagnostics, read
    without evaluating, solving or running anything: see ``pymetrix_macro.inspection``. ``source``: a path, or the
    file's text. ``dialect``: ``"auto"`` (by the file's suffix, or for text by its keywords), ``"iris"`` or
    ``"dynare"``. ``params``: values for IRIS's ``!if`` conditions, as ``read_iris`` takes them (the file's numbers
    otherwise). Not a recorded call: it only reads."""
    from pymetrix.extension import read_model_file

    if dialect not in DIALECTS:
        raise SpecificationError(f"dialect is one of {', '.join(DIALECTS)}, not {dialect!r}")
    is_text = isinstance(source, str) and ("\n" in source or ";" in source or "!" in source)
    path = None if is_text else Path(source)
    text = str(source) if path is None else read_model_file(path)
    if dialect == "auto":
        suffix = path.suffix.lower() if path is not None else ""
        if suffix == ".mod":
            dialect = "dynare"
        elif suffix == ".model":
            dialect = "iris"
        elif path is None and re.search(r"(?m)^\s*!(transition|measurement|parameters|variables)", text, re.I):
            dialect = "iris"
        elif path is None and re.search(r"(?m)^\s*(var|varexo|parameters)\b", text):
            dialect = "dynare"
        else:
            raise SpecificationError("give dialect='iris' or 'dynare': the file's suffix or text does not say which it is")
    fingerprint = "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()
    report = _Report()
    if dialect == "iris":
        _inspect_iris(text, report, params or {})
    else:
        _inspect_dynare(text, report, path)
    return report.build(dialect, str(path) if path is not None else "", fingerprint)


# -- IRIS --------------------------------------------------------------------------------------------------------------

_IRIS_ROLES = {"!transition_variables": "endogenous", "!variables": "endogenous", "!transition_shocks": "shock",
               "!shocks": "shock", "!measurement_variables": "observable", "!measurement_shocks": "measurement shock",
               "!parameters": "parameter", "!exogenous_variables": "exogenous"}


def _inspect_iris(original: str, r: _Report, params: Mapping[str, float]) -> None:
    from . import iris

    clean = iris._strip_comments(original, blank=True)  # places kept: lines are the file's
    text = clean
    exact = True
    if "!for" in text:
        try:
            text = iris._expand_for(text)
            exact = False
        except ModelError as exc:
            r.say("preprocessor", "error", str(exc), _word_line(clean, "!for"))
            return
    if "!if" in text:
        try:
            text = iris._resolve_if(text, params)
            exact = False
        except ModelError as exc:
            r.say("preprocessor", "error", f"{exc}; the !if blocks are read as written", _word_line(clean, "!if"))

    def line_of(pos: int, word: str) -> int | None:
        return _line(text, pos) if exact else _word_line(clean, word)

    spellings: dict[str, set[str]] = {}
    declared_roles: dict[str, list[str]] = {}
    labels: dict[str, str] = {}
    log_names: list[str] = []
    all_but = False
    previous = ""
    blocks: dict[str, list[tuple[str, str, int | None]]] = {}
    substitutions: dict[str, str] = {}
    for keyword, written, at, start, end in iris._sections(text):
        body = text[start:end]
        r.sections.append({"keyword": keyword, "spelling": written, "line": line_of(at, written)})
        spellings.setdefault(keyword.replace("!variables", "!transition_variables").replace("!shocks", "!transition_shocks")
                             .replace("!equations", "!transition_equations"), set()).add(written.lower())
        if keyword == "!all_but":
            all_but = previous == "!log_variables"
            if not all_but:
                r.say("unknown_section", "error", "!all_but must follow !log_variables", line_of(at, written))
            log_names += [n for n, _, _ in iris._declared(body)]
            continue
        previous = keyword
        if keyword in _IRIS_ROLES:
            for name, label, value, pos in iris._declared_at(body):
                role = _IRIS_ROLES[keyword]
                r.declare(name, role, name, label, line_of(start + pos, name))
                declared_roles.setdefault(role, []).append(name)
                if label:
                    labels[name] = label
                if role == "parameter" and value is None:
                    r.say("no_value", "note", f"the parameter {name} has no value in the file: give it with params=",
                          line_of(start + pos, name), name)
        elif keyword == "!log_variables":
            log_names += [n for n, _, _ in iris._declared(body)]
        elif keyword in iris._IGNORED:
            r.say("ignored_section", "warning", f"{written} is not read", line_of(at, written))
        elif keyword in ("!transition_equations", "!equations", "!measurement_equations", "!reporting_equations",
                         "!dtrends", "!substitutions", "!parameter_values"):
            kind = {"!equations": "transition", "!transition_equations": "transition", "!measurement_equations": "measurement",
                    "!reporting_equations": "reporting", "!dtrends": "dtrends", "!substitutions": "substitutions",
                    "!parameter_values": "parameter values"}[keyword]
            offset = 0
            for raw in body.split(";"):
                here = start + offset
                offset += len(raw) + 1
                if not raw.strip():
                    continue
                parsed = iris._equations(raw)
                if not parsed:
                    continue
                label, eq = parsed[0]
                lead = len(raw) - len(raw.lstrip())
                line = line_of(here + lead, eq.split()[0] if eq.split() else "")
                if kind == "substitutions":
                    key, _, value = eq.partition("=")
                    substitutions[key.strip()] = value.strip()
                    continue
                blocks.setdefault(kind, []).append((label, eq, line))
        elif keyword == "!modelname":
            continue
        else:
            r.say("unknown_section", "error", f"{written} is not an IRIS section pymetrix reads", line_of(at, written), written)
    for keyword, written in spellings.items():
        if len(written) > 1:
            r.say("section_alias", "note", f"{' and '.join(sorted(written))} are one section ({keyword}): their contents "
                  "are read together")
    endo = declared_roles.get("endogenous", [])
    logs = set(endo) - set(log_names) if all_but else set(log_names)
    for s in r.symbols:
        s["log"] = s["name"] in logs
    for name in sorted(set(log_names) - set(endo)):
        r.say("unresolved_symbol", "error", f"{name}, in !log_variables, is not a transition variable", _word_line(clean, name), name)
    valued = {eq.partition("=")[0].strip() for _, eq, _ in blocks.pop("parameter values", [])}
    r.diagnostics[:] = [d for d in r.diagnostics if not (d["code"] == "no_value" and d["symbol"] in valued)]

    def substitute(eq: str) -> str:
        for _ in range(len(substitutions) + 1):
            eq = re.sub(r"\$(\w+)\$", lambda m: f"({substitutions[m.group(1)]})" if m.group(1) in substitutions else m.group(0), eq)
        return eq

    known = {s["name"] for s in r.symbols}
    reported: list[str] = []
    for kind in ("transition", "measurement", "reporting", "dtrends"):
        for label, eq, line in blocks.get(kind, []):
            eq_full = substitute(eq)
            for bad in re.findall(r"\$\w+\$", eq_full):
                r.say("unresolved_symbol", "error", f"no substitution for {bad}", line, bad)
            lhs, sep, rhs = eq_full.partition("+=" if kind == "dtrends" else "=")
            observable = ""
            if kind == "measurement":
                observable = lhs.strip()
                if observable not in declared_roles.get("observable", []):
                    r.say("measurement_lhs", "error", f"the measurement equation for {observable!r} has no measurement "
                          "variable on its left", line, observable)
                else:
                    r.measured[observable] = tuple(sorted(_identifiers(rhs) & set(endo)))
            if kind == "reporting":
                name = lhs.strip()
                r.declare(name, "reported", name, label, line)
                reported.append(name)
            r.equations.append({"block": kind, "label": label, "equation": eq, "line": line, "observable": observable})
            r.unresolved(kind, rhs if kind in ("reporting", "dtrends") else eq_full, line, known | set(reported))
    n_eq, n_var = len(blocks.get("transition", [])), len(endo)
    if n_eq != n_var:
        r.say("equation_count", "error", f"{n_eq} transition equations for {n_var} transition variables")
    for o in declared_roles.get("observable", []):
        if o not in r.measured:
            r.say("no_measurement", "warning", f"the measurement variable {o} has no measurement equation",
                  next((s["line"] for s in r.symbols if s["name"] == o), None), o)


# -- Dynare ------------------------------------------------------------------------------------------------------------


def _inspect_dynare(original: str, r: _Report, path: Path | None) -> None:
    from . import dynare
    from .dynare_macros import MacroError, _blank_comments, expand_macros, has_macros

    text = _blank_comments(original)
    lines: list[int] | None = None
    if has_macros(text):
        try:
            expanded, lines = expand_macros(text, base=path.parent if path is not None else None)
        except (MacroError, ModelError, SpecificationError, OSError) as exc:
            r.say("preprocessor", "error", f"the macro directives cannot be expanded: {exc}", getattr(exc, "line", None))
            return
        text = _blank_comments(expanded)
        r.say("preprocessor", "note", "macro directives were expanded (as Dynare's preprocessor does) before reading")

    def line_at(pos: int) -> int:
        n = _line(text, pos)
        return lines[n - 1] if lines is not None and 0 < n <= len(lines) else n

    statements: list[tuple[str, int]] = []  # each statement, as read_mod normalises it, with its line
    offset = 0
    for raw in text.split(";"):
        lead = len(raw) - len(raw.lstrip())
        statements.append((" ".join(raw.split()), line_at(offset + lead)))
        offset += len(raw) + 1
    declared: dict[str, list[str]] = {}
    decorated: dict[str, tuple[str, str]] = {}
    equations: list[tuple[str, int]] = []
    locals_: list[str] = []
    varobs: list[tuple[str, int]] = []
    measurement_errors: list[tuple[str, int]] = []
    assigned: set[str] = set()
    it = iter(statements)
    for st, line in it:
        head = st.split(None, 1)[0] if st.split() else ""
        rest = st[len(head):].strip()
        bare = re.sub(r"\(.*$", "", head)
        if head in ("var", "varexo", "varexo_det", "parameters", "predetermined_variables"):
            r.sections.append({"keyword": head, "spelling": head, "line": line})
            decorated.update(dynare._decorations(rest))
            if head == "predetermined_variables":
                continue
            role = {"var": "endogenous", "varexo": "shock", "varexo_det": "exogenous", "parameters": "parameter"}[head]
            for name in dynare._names(rest):
                r.declare(name, role, name, decorated.get(name, ("", ""))[1], line)
                declared.setdefault(role, []).append(name)
        elif re.match(r"^model\b", st):
            r.sections.append({"keyword": "model", "spelling": st, "line": line})
            for inner, inner_line in it:
                if inner == "end":
                    break
                if not inner:
                    continue
                body = re.sub(r"^\[[^\]]*\]\s*", "", inner)
                label_m = re.match(r"^\[([^\]]*)\]", inner)
                label = ""
                if label_m:
                    name_m = re.search(r"name\s*=\s*['\"]([^'\"]*)['\"]", label_m.group(1))
                    label = name_m.group(1) if name_m else label_m.group(1)
                if body.startswith("#"):
                    local = body[1:].partition("=")[0].strip()
                    locals_.append(local)
                    r.declare(local, "local", local, "", inner_line)
                    r.equations.append({"block": "local", "label": label, "equation": body, "line": inner_line, "observable": ""})
                    continue
                equations.append((body, inner_line))
                r.equations.append({"block": "model", "label": label, "equation": body, "line": inner_line, "observable": ""})
        elif bare in _DYNARE_BLOCKS and not head.startswith(("steady_state_model(",)) and (head == bare or head.startswith(bare + "(")):
            r.sections.append({"keyword": bare, "spelling": st, "line": line})
            current = None
            for inner, inner_line in it:
                if inner == "end":
                    break
                if bare == "shocks":
                    m = re.match(r"^var\s+(\w+)", inner)
                    if m:
                        current = m.group(1)
                        if "=" in inner:
                            measurement_errors.append((current, inner_line))
                    elif inner.startswith("stderr") and current:
                        measurement_errors.append((current, inner_line))
        elif head == "varobs":
            r.sections.append({"keyword": "varobs", "spelling": "varobs", "line": line})
            varobs += [(n, line) for n in dynare._names(rest)]
        elif "=" in st and st.split("=")[0].strip() in declared.get("parameter", []):
            assigned.add(st.split("=")[0].strip())
        elif st and st != "end":
            r.commands.append((st, line))
            if bare in _DYNARE_COMMANDS:
                r.say("not_run", "note", f"the command {bare} is listed, not run", line, bare)
            else:
                r.say("unknown_statement", "warning", f"{st[:60]!r} is not a statement pymetrix reads", line, bare)
    endo = declared.get("endogenous", [])
    for name, line in varobs:
        if name not in endo:
            r.say("unknown_observable", "error", f"varobs names {name}, which is not declared with var", line, name)
        else:
            r.measured[name] = (name,)  # each observed variable measures itself (not a symbol of its own)
    seen_errors = set()
    for name, line in measurement_errors:
        if name in r.measured and name not in seen_errors:
            seen_errors.add(name)
            r.say("measurement_error", "note", f"the stderr on {name} is its measurement error (sd_{name})", line, name)
    for p in declared.get("parameter", []):
        if p not in assigned:
            r.say("no_value", "note", f"the parameter {p} has no value in the file (estimated_params may give one)",
                  next((s["line"] for s in r.symbols if s["name"] == p), None), p)
    known = {s["name"] for s in r.symbols}
    for eq, line in equations:
        r.unresolved("model", re.sub(r"\(\s*[+-]?\d+\s*\)", "", eq), line, known)
    if equations and len(equations) != len(endo):
        occbin = re.search(r"\[[^\]]*\b(bind|relax)\s*=", text) is not None
        r.say("equation_count", "error", f"{len(equations)} equations for {len(endo)} variables"
              + ("; the file has OccBin's bind/relax equations, which read_mod does not read (build the model and use "
                 "occbin)" if occbin else ""))
    if not equations:
        r.say("equation_count", "error", "no model block")
