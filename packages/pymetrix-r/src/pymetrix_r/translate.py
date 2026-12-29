"""R scripts translated into pymetrix: the statements of phase 1 (docs/design/r-translator.md, section 4) and what
each becomes, as ops of core's intermediate representation (``pymetrix.translation``).

- Reading data: ``read.csv``, ``readr``'s readers, ``readxl::read_excel``, ``haven::read_dta``: ``Dataset.read``.
  The file's axes come from the script where it says them (``ts(d, start = c(1990, 1), frequency = 4)``: a time
  axis from 1990Q1; ``pdata.frame(d, index = c("firm", "year"))`` and ``plm(..., index = ...)``: a panel), from
  ``read_options``, or from the file's first rows as File > Load data guesses them.
- Data frames: dplyr's verbs (in pipes ``%>%`` and ``|>``, or called directly) and base R's ``d$y <- ...``,
  ``d[["y"]] <- ...``, ``d[cond, ]``, ``d[, c(...)]``, ``subset``, ``transform``: ``with_series``, ``with_sample``,
  ``keep``, ``drop``, ``rename``, ``aggregate``. A data frame's filter is a sample (rows kept, estimation on the
  rows chosen), as EViews's ``smpl``: pymetrix's datasets keep their rows on their axes.
- Estimation: ``lm``, ``glm``, ``fixest::feols``, ``plm``, ``summary``; ``sandwich``'s covariances in
  ``lmtest::coeftest`` (the equation fitted again with that covariance); ``bptest``, ``bgtest``.
- Time series: ``ts``, ``window``; ``tseries`` and ``urca``'s ADF and KPSS tests; ``vars::VAR``, ``VARselect``,
  ``irf``, ``fevd``.

Anything else is a row of the report with the reason, never dropped.
"""

from __future__ import annotations

import keyword
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from pymetrix.translation import (ERROR, NOTE, TRANSLATED, Arg, Code, New, Outcome, Py, RefTo, SampleSpec, Step, Text,
                                  Translation, TranslationReport, Untranslated, allocate_name, error, left, left_reason,
                                  pymetrix_imports, quote, render, report_rows, reserved_names)

from .expressions import Converter, Gap, py_name
from .left import COVERED, reason
from .parse import Node, Program, RStatement, parse_r, show
from ._beta import positional

__all__ = ["RTranslation", "translate_r"]

LANGUAGE = "R"
RECORDED_BY = "r:script"
ATTACHMENTS = "pymetrix-r"
FIXEST_VCOV = ("cluster", "iid")  # what feols does without vcov= or cluster=: by the fixest version the script was written for

_READERS = {"read.csv": ",", "read.csv2": ";", "read.table": None, "read.delim": "\t", "read_csv": ",", "read_csv2": ";",
            "read_tsv": "\t", "read_delim": None, "fread": None, "read_excel": "excel", "read_xlsx": "excel",
            "read_xls": "excel", "read_dta": "dta", "read_stata": "dta", "read_parquet": "parquet"}
_GAP_READERS = {"read_sav": "SPSS", "read_spss": "SPSS", "read_sas": "SAS", "read_xpt": "SAS transport"}
_VERBS = {"mutate", "transmute", "filter", "select", "rename", "arrange", "group_by", "ungroup", "summarise", "summarize",
          "subset", "transform", "relocate"}
_FREQ = {1: "Y", 4: "Q", 12: "M"}
_ESTIMATORS = {"lm", "glm", "feols", "plm"}
_TESTS = {"adf.test", "ur.df", "kpss.test", "ur.kpss"}
_COV = {"vcovHC", "vcovCL", "NeweyWest", "vcovHAC", "kernHAC", "vcovPL", "vcovBS", "sandwich"}


class RTranslation(Translation):
    """An R script translated (``translate_r``): ``script``, readable Python that uses pymetrix's public API;
    ``report``, a row per line (translated, translated with a note, left out, or error, with the reason); and
    ``run(session)``, the same work as recorded steps (recorded as ``r:script``; the script and the report kept in
    the project under ``pymetrix-r``)."""

    language: ClassVar[str] = LANGUAGE
    recorded_by: ClassVar[str] = RECORDED_BY
    attachments: ClassVar[str] = ATTACHMENTS


@dataclass
class _Frame:
    """A data frame of the script: its Python variable, its columns where known, its axes and grouping."""

    var: str
    columns: list[str] | None = None
    entity: str | None = None
    time: str | None = None
    group: tuple[str, ...] = ()
    where: str | None = None  # the filter so far (a sample's condition)
    line: int = 0


@dataclass
class _Model:
    """A model fitted by the script: what to fit it again with another covariance."""

    var: str
    kind: str  # lm, glm, feols, plm, var
    equation: Any = None  # New("Equation", ...)
    data: str = ""
    fit_args: tuple[Arg, ...] = ()  # the fit's arguments other than data and method
    method: str = "OLS"  # the method's class: OLS, ML, RandomEffects ...
    cov: Any = None  # the covariance written in the method
    entity: str | None = None
    fes: tuple[str, ...] = ()
    variables: tuple[str, ...] = ()


@dataclass
class _Cov:
    """A covariance of sandwich's, kept by name for coeftest: pymetrix's ``cov`` and the method's other arguments."""

    cov: Any
    extra: dict[str, Any] = field(default_factory=dict)
    note: str = ""
    model: str = ""


@dataclass
class _Series:
    """A column of a data frame by another name: ``y <- d$y``, ``y <- ts(d$y, ...)``."""

    frame: str  # the R name of the data frame
    column: str


@dataclass
class _Origin:
    """What the first pass found about a data frame read from a file: the axes the script gives it."""

    entity: str | None = None
    time: str | None = None
    start: str | None = None
    freq: str | None = None
    where: str = ""  # which line says so


class Translator:
    """The translation's state: the data frames, models, covariances and scalars made so far, by their R names."""

    def __init__(self, data: Any, read_options: Any, folder: Path | None, fixest_vcov: str) -> None:
        from pymetrix.errors import SpecificationError

        if fixest_vcov not in FIXEST_VCOV:
            raise SpecificationError(f"fixest_vcov must be one of {', '.join(FIXEST_VCOV)}: what feols does without vcov=")
        self.data = {str(k): str(v) for k, v in dict(data or {}).items()}
        self.read_options = {str(k): dict(v) for k, v in dict(read_options or {}).items()}
        self.folder = folder
        self.fixest_vcov = fixest_vcov
        self.frames: dict[str, _Frame] = {}
        self.models: dict[str, _Model] = {}
        self.covs: dict[str, _Cov] = {}
        self.series: dict[str, _Series] = {}
        self.scalars: dict[str, str] = {}
        self.aliases: dict[str, str] = {}  # R name -> the R name of the data frame it is (pdata.frame, ts, d2 <- d)
        self.objects: dict[str, str] = {}  # R name -> Python variable, for anything else made (tests, IRFs, summaries)
        self.taken: dict[str, str] = {}
        self.reserved = reserved_names("data", "session") | set(keyword.kwlist)
        self.libraries: set[str] = set()
        self.origins: dict[str, _Origin] = {}  # by the R name the file is read into
        self.origin_of: dict[str, str] = {}  # an R data frame name -> the name its file was read into
        self.uses_plugin = False  # the script reads a .dta file, through this plugin's reader
        self.line = 0

    # names

    def name(self, r_name: str, what: str, notes: list[str]) -> str:
        """The Python variable for the script's object ``r_name`` (the same one when it is made again)."""
        for table in (self.frames, self.models):
            if r_name in table and table[r_name].var:
                return table[r_name].var
        if r_name in self.objects:
            return self.objects[r_name]
        if r_name in self.scalars:
            return self.scalars[r_name]
        base = py_name(r_name)
        var, note = allocate_name(r_name, base, f"{what} {r_name}", self.taken, self.reserved)
        if base != r_name and not note:
            note = f"{r_name} is called {var} (Python names have no dots)"
        if note:
            notes.append(note)
        return var

    def frame(self, r_name: str) -> _Frame:
        seen = set()
        while r_name in self.aliases and r_name not in seen:
            seen.add(r_name)
            r_name = self.aliases[r_name]
        f = self.frames.get(r_name)
        if f is None:
            raise error(f"{r_name} is not a data frame the script has read or made")
        return f

    def frame_name(self, r_name: str) -> str:
        seen = set()
        while r_name in self.aliases and r_name not in seen:
            seen.add(r_name)
            r_name = self.aliases[r_name]
        return r_name

    # the first pass: the axes the script gives each file

    def prescan(self, program: Program) -> None:
        for st in program.statements:
            node = st.node
            if node is None:
                continue
            for n in _walk(node):
                if n.kind == "assign" and n.target.kind == "name":
                    root = _data_root(n.value)
                    if root is not None and root != n.target.value:
                        self.origin_of[n.target.value] = self.origin_of.get(root, root)
                    if n.value.kind == "call" and n.value.fn_name in _READERS:
                        self.origin_of[n.target.value] = n.target.value
            for n in _walk(node):
                if n.kind != "call":
                    continue
                fn = n.fn_name
                if fn in ("pdata.frame", "plm"):
                    index = n.arg("index")
                    data = n.arg("x", 0) if fn == "pdata.frame" else n.arg("data")
                    names = _strings(index) if index is not None else None
                    if data is not None and data.kind == "name" and names:
                        o = self.origins.setdefault(self.origin_of.get(data.value, data.value), _Origin())
                        o.entity = names[0]
                        o.time = names[1] if len(names) > 1 else None
                        o.where = f"line {st.line}"
                elif fn == "ts":
                    x = n.arg("data", 0)
                    root = _data_root(x) if x is not None else None
                    if root is None:
                        continue
                    period = _ts_start(n)
                    if period is not None:
                        o = self.origins.setdefault(self.origin_of.get(root, root), _Origin())
                        o.start, o.freq = period
                        o.where = f"line {st.line}"

    # statements

    def statement(self, st: RStatement) -> Outcome:
        if st.node is None:
            return Outcome(st, ERROR, st.problem)
        self.line = st.line
        notes: list[str] = []
        try:
            nodes = st.node.body if st.node.kind == "statements" else [st.node]
            ops: list[Any] = []
            for node in nodes:
                ops += self.top(node, notes)
        except Untranslated as out:
            return Outcome(st, out.status, out.reason)
        status = NOTE if notes else TRANSLATED
        return Outcome(st, status, "; ".join(dict.fromkeys(notes)), ops)

    def top(self, node: Node, notes: list[str]) -> list[Any]:
        k = node.kind
        if k == "assign":
            if node.op == "<<-" or node.op == "->>":
                raise left("<<- assigns in an enclosing environment: functions are translated in phase 3")
            return self.assign(node.target, node.value, notes)
        if k == "call":
            return self.call(node, notes)
        if k in ("binop",) and node.op in ("%>%", "|>"):
            return self.call(_unpipe(node), notes)
        if k == "binop":  # ggplot(...) + geom_point(): the call the expression starts with says what it is
            head = node
            while head.kind == "binop":
                head = head.left
            why = reason(head.fn_name) if head.kind == "call" else None
            if why is not None:
                raise left(why)
        if k in ("if", "for", "while", "repeat", "function", "break", "next"):
            raise left(left_reason(f"control flow ({k}) is translated in phase 3 of the R front end, not yet",
                                   "write the loop in Python around the translated lines"))
        if k == "block":
            raise left("a block of statements in braces is translated in phase 3 of the R front end, not yet")
        if k in ("name", "dollar", "index", "index2", "paren"):
            raise left(left_reason("display only (R prints the value)", "print(...) in a script"))
        if k in ("num", "str", "const"):
            raise left("a value on its own line does nothing in a script")
        raise left(f"{show(node)} is not translated")

    # calls on their own line

    def call(self, node: Node, notes: list[str]) -> list[Any]:
        fn = node.fn_name
        if fn in ("library", "require"):
            return self.library(node, notes)
        if fn in ("suppressMessages", "suppressWarnings", "suppressPackageStartupMessages") and node.args:
            inner = node.args[0].value
            if inner is not None and inner.kind == "call":
                return self.call(inner, notes)
        if fn == "print" and node.args and node.args[0].value is not None:
            inner = node.args[0].value
            if inner.kind == "call" and inner.fn_name in ("summary", "coeftest", *_TESTS, "irf", "fevd", "VARselect", "bptest", "bgtest"):
                return self.call(inner, notes)
            if inner.kind == "name" and (inner.value in self.models or inner.value in self.objects):
                return self.display(inner.value, notes)
        if fn == "summary":
            return self.summary_of(node, None, notes)
        if fn == "coeftest":
            return self.coeftest(node, None, notes)
        if fn in _TESTS:
            return self.unit_root(node, None, notes)
        if fn in ("bptest", "bgtest"):
            return self.lm_test(node, None, notes)
        if fn in ("irf", "fevd"):
            return self.var_response(node, None, notes)
        if fn == "VARselect":
            return self.var_select(node, None, notes)
        if fn in ("write.csv", "write_csv", "write_parquet"):
            raise left(left_reason("writing data out is not translated yet", 'data.write("d.parquet"), or save the project'))
        if fn in _ESTIMATORS or fn in ("VAR",):
            raise left(left_reason(f"{fn}() whose result is not kept is display only", f"m <- {fn}(...) translates"))
        why = reason(fn)
        if why is not None:
            raise left(why)
        if fn in _COV:
            raise left(left_reason("a covariance on its own is display only", "coeftest(m, vcov = ...) translates"))
        raise left(f"{fn or show(node.fn)}() is not translated" + (f" ({node.package} is not covered)" if node.package else ""))

    def library(self, node: Node, notes: list[str]) -> list[Any]:
        pkg = node.args[0].value if node.args else None
        if pkg is None or pkg.kind not in ("name", "str"):
            raise left("library() of a name made as the script runs is not translated")
        name = pkg.value
        self.libraries.add(name)
        if name in COVERED:
            notes.append(f"pymetrix covers {name}'s {COVERED[name]}; its other functions are reported where they are used")
            return []
        raise left(f"{name} is not translated: its functions are reported where they are used")

    # assignments

    def assign(self, target: Node, value: Node, notes: list[str]) -> list[Any]:
        if target.kind in ("dollar", "index2") and target.obj.kind == "name":
            column = target.value if target.kind == "dollar" else _column_arg(target)
            if column is None:
                raise left("d[[name]] with a name made as the script runs is translated in phase 3")
            return self.set_column(target.obj.value, column, value, notes)
        if target.kind == "call" and target.fn_name in ("names", "colnames", "levels", "attr", "class"):
            raise left(f"{target.fn_name}(...) <- is not translated")
        if target.kind == "index":
            raise left("assigning to rows or cells (d[i, j] <- ...) is not translated")
        if target.kind not in ("name", "str"):
            raise left(f"assigning to {show(target)} is not translated")
        name = target.value
        value = _unpipe(value) if value.kind == "binop" and value.op in ("%>%", "|>") else value
        if _is_scalar(value, self.scalars):
            return self.scalar(name, value, notes)
        if value.kind == "name":
            return self.alias(name, value.value, notes)
        if value.kind == "dollar" and value.obj.kind == "name":
            frame = self.frame_name(value.obj.value)
            self.frame(frame)
            self.series[name] = _Series(frame, value.value)
            notes.append(f"{name} is the series {value.value} of {self.frame(frame).var}: used by name where the script "
                         "uses it")
            return []
        if value.kind == "index":
            return self.base_index(name, value, notes)
        if value.kind != "call":
            raise left(f"{show(value)} is not translated")
        fn = value.fn_name
        if fn in _READERS or fn in _GAP_READERS:
            return self.read(name, value, notes)
        if fn in _VERBS:
            return self.chain(name, value, notes)
        if fn in ("lm", "glm"):
            return self.lm(name, value, notes)
        if fn == "feols":
            return self.feols(name, value, notes)
        if fn == "plm":
            return self.plm(name, value, notes)
        if fn in _COV:
            return self.covariance(name, value, notes)
        if fn == "coeftest":
            return self.coeftest(value, name, notes)
        if fn == "summary":
            return self.summary_of(value, name, notes)
        if fn in _TESTS:
            return self.unit_root(value, name, notes)
        if fn in ("bptest", "bgtest"):
            return self.lm_test(value, name, notes)
        if fn == "VAR":
            return self.var(name, value, notes)
        if fn == "VARselect":
            return self.var_select(value, name, notes)
        if fn in ("irf", "fevd"):
            return self.var_response(value, name, notes)
        if fn == "ts":
            return self.ts(name, value, notes)
        if fn == "window":
            return self.window(name, value, notes)
        if fn in ("pdata.frame",):
            return self.pdata(name, value, notes)
        if fn in ("as.data.frame", "as_tibble", "tibble", "as.tibble", "data.frame") and len(value.args) == 1:
            inner = value.args[0].value
            if inner is not None and inner.kind == "name":
                return self.alias(name, inner.value, notes)
        why = reason(fn)
        if why is not None:
            raise left(why)
        raise left(f"{fn or show(value.fn)}() is not translated" + (f" ({value.package} is not covered)" if value.package else ""))

    def scalar(self, name: str, value: Node, notes: list[str]) -> list[Any]:
        var = self.name(name, "value", notes)
        self.scalars[name] = var
        return [Code(f"{var} = {_python_value(value, self.scalars)}", (var,))]

    def alias(self, name: str, other: str, notes: list[str]) -> list[Any]:
        if other in self.frames or other in self.aliases:
            frame = self.frame(other)
            self.aliases[name] = self.frame_name(other)
            notes.append(f"{name} is {frame.var}: a pymetrix dataset does not change, so the two names need no copy")
            return []
        if other in self.models:
            self.models[name] = self.models[other]
            notes.append(f"{name} is {self.models[other].var}")
            return []
        if other in self.series:
            self.series[name] = self.series[other]
            notes.append(f"{name} is the series {self.series[other].column}")
            return []
        if other in self.scalars:
            return self.scalar(name, Node("name", 0, 0, value=other), notes)
        raise error(f"{other} is not something the script has made")

    # reading data

    def read(self, name: str, node: Node, notes: list[str]) -> list[Any]:
        fn = node.fn_name
        if fn in _GAP_READERS:
            raise Gap(left_reason(f"{_GAP_READERS[fn]} files are not read by pymetrix yet",
                                  'in R, write.csv(d, "d.csv") or arrow::write_parquet(d, "d.parquet"), then read that'))
        path_node = node.arg("file", 0) or node.arg("path") or node.arg("input")
        if path_node is None or path_node.kind != "str":
            raise left(f"{fn}() of a path made as the script runs is not translated: write the path in quotes")
        written = path_node.value
        kind = _READERS[fn]
        if fn in ("read.table", "read_delim", "fread"):
            sep = node.arg("sep") or node.arg("delim")
            kind = sep.value if sep is not None and sep.kind == "str" else ("," if fn == "fread" else None)
            if kind is None:
                raise left(f"{fn}() without sep= splits at white space: not translated (give sep=)")
        path = self._path(written)
        suffix = Path(path).suffix.lower()
        kw: dict[str, Any] = {}
        mapped: list[str] = []
        for a in node.args:
            if a.name is None or a.name in ("file", "path", "input"):
                continue
            k, v = a.name, a.value
            if k in ("sep", "delim") and kind not in ("excel", "dta", "parquet"):
                if v.kind == "str" and v.value != ",":
                    kw["sep"] = v.value
                continue
            if k in ("na.strings", "na"):
                kw["na_values"] = _strings(v)
                continue
            if k in ("skip",) and v.kind == "num":
                kw["skiprows"] = int(float(v.value))
                continue
            if k == "sheet" and kind == "excel":
                kw["sheet_name"] = v.value if v.kind == "str" else int(float(v.value)) - 1
                if v.kind == "num":
                    mapped.append("sheet numbers count from 1 in R, from 0 in pandas")
                continue
            if k in ("header", "col_names") and v.kind == "const" and v.value in ("TRUE", "T"):
                continue
            if k in ("stringsAsFactors", "show_col_types", "progress", "check.names", "encoding", "fileEncoding"):
                continue
            raise left(f"{fn}()'s option {k} is not translated: the data read without it could differ")
        if kind in (";", "\t") and "sep" not in kw:
            kw["sep"] = kind
        if fn == "read.csv2" or fn == "read_csv2":
            kw["decimal"] = ","
        if kind == "dta":
            if suffix != ".dta":
                raise left(f"{fn}() of a file that is not .dta")
            self.uses_plugin = True
            notes.append("read by pymetrix-r's .dta reader (pandas'), numbers kept as numbers: value labels are not read")
        origin = self.origins.get(name, _Origin())
        options = dict(self.read_options.get(written, self.read_options.get(Path(written).name, {})))
        axes = {k: v for k, v in options.items() if k in ("time", "entity", "start", "freq")}
        if origin.start:
            axes = {"start": origin.start, "freq": origin.freq}
            notes.append(f"a time axis from {origin.start} ({_FREQ_WORD[origin.freq]}), as ts() says ({origin.where})")
        if origin.entity:
            axes = {"entity": origin.entity, **({"time": origin.time} if origin.time else {})}
            freq = _freq_of_column(path, kind, kw, origin.time) if origin.time else None
            if freq:
                axes["freq"] = freq
            notes.append(f"a panel by {origin.entity}" + (f" and {origin.time}" if origin.time else "") + f", as {origin.where} says")
        columns = _columns_of(path, kind, kw)
        if not axes:
            found = _sniff(path) if kind in (",", ";", "\t", "excel") else {}
            if found:
                axes = found
                notes.append("the rows are identified by " + " and ".join(f"{v} ({k})" for k, v in found.items())
                             + ", as File > Load data guesses from the first rows")
            elif kind != "parquet":
                notes.append(f"pymetrix needs the column that identifies the rows: give read_options={{{written!r}: "
                             "{'entity': 'id'}} (or 'time', or 'start' and 'freq')")
        kw = {**kw, **{k: v for k, v in options.items() if k not in ("time", "entity", "start", "freq")}, **axes}
        var = self.name(name, "data frame", notes)
        self.frames[name] = _Frame(var, [c for c in columns if c not in axes.values()] if columns is not None else None,
                                   axes.get("entity"), axes.get("time") or ("time" if "start" in axes else None),
                                   line=self.line)
        self.aliases.pop(name, None)
        if mapped:
            notes += mapped
        if path != written:
            notes.append(f"{written} is read from {path}")
        args = [Arg("source", path, "pos")] + ([Arg("kw", kw, "varkw")] if kw else [])
        return [Step("pymetrix:dataset.read", None, var, "Dataset.read", tuple(args))]

    def _path(self, written: str) -> str:
        for key in (written, Path(written).name):
            if key in self.data:
                return self.data[key]
        if self.folder is not None and not Path(written).is_absolute():
            candidate = self.folder / written
            if candidate.exists():
                return str(candidate)
        return written

    # data frames: dplyr's verbs and base R

    def chain(self, name: str, node: Node, notes: list[str]) -> list[Any]:
        """A verb, or a pipe of verbs, made into a data frame called ``name``: one step per verb."""
        base, verbs = _verbs(node)
        if base is None or base.kind != "name":
            raise left("a pipe that does not start from a data frame by name is not translated")
        source = self.frame(base.value)
        group = source.group
        where = source.where
        columns = list(source.columns) if source.columns is not None else None
        receiver = source.var
        ops: list[Any] = []
        var = None
        steps: list[tuple[str, tuple[Arg, ...]]] = []
        for verb in verbs:
            fn = verb.fn_name
            if fn == "group_by":
                group = tuple(_names_of(verb.args, self))
                continue
            if fn == "ungroup":
                group = ()
                continue
            if fn == "arrange":
                notes.append("arrange: left out, a dataset's rows follow its axes")
                continue
            if fn == "relocate":
                notes.append("relocate: left out, the order of a dataset's series does not matter")
                continue
            if fn in ("mutate", "transform"):
                exprs = {}
                for a in verb.args:
                    if a.name is None or a.value is None:
                        raise left(f"{fn}() takes name = expression arguments")
                    if a.name.startswith("."):
                        raise left(f"{fn}()'s option {a.name} is not translated")
                    conv = Converter("expr", base.value, self.scalars, group if fn == "mutate" else (), "dplyr" in self.libraries
                                     or "tidyverse" in self.libraries)
                    text = conv.text(a.value)
                    notes += conv.notes
                    if where and not conv.rowwise:
                        raise Gap(f"{fn}() with a group-wise statistic, lag or cumsum after a filter is not translated: "
                                  "pymetrix's formula would also use the rows the filter left out")
                    column = py_name(a.name)
                    if column != a.name:
                        notes.append(f"the column {a.name} is called {column}")
                    exprs[column] = text
                    if columns is not None and column not in columns:
                        columns.append(column)
                if group and fn == "mutate":
                    notes.append("grouped: each group-wise statistic is computed within each group (by=)")
                steps.append(("with_series", (Arg("exprs", exprs, "varkw"),)))
                continue
            if fn in ("filter", "subset"):
                conds = []
                select_cols = None
                for a in verb.args:
                    if a.name == "select" and fn == "subset":
                        select_cols = a.value
                        continue
                    if a.name is not None:
                        raise left(f"{fn}()'s option {a.name} is not translated")
                    conv = Converter("cond", base.value, self.scalars, ())
                    if any(n.kind == "name" and n.value in self.scalars for n in _walk(a.value)):
                        raise left("a condition with a variable of the script in it is translated in phase 3: write the value in")
                    conds.append(conv.convert(a.value))
                    notes += conv.notes
                if group and fn == "filter":
                    raise Gap("a filter within groups (after group_by) is not translated")
                if conds:
                    cond = " and ".join(f"({c})" if len(conds) > 1 else c for c in conds)
                    where = f"({where}) and ({cond})" if where else cond
                    notes.append(f"{fn}: a sample of the rows where {cond} (the rows stay in the dataset, as EViews's smpl: "
                                 "estimates and tests use the sample; series' formulas still see every row)")
                    steps.append(("with_sample", (Arg("sample", SampleSpec(where=Text.plain(where)), "pos"),)))
                if select_cols is not None:
                    keep, drop = _selection(select_cols, self)
                    steps.append(("keep", (Arg("names", tuple(keep), "star"),)) if keep else ("drop", (Arg("names", tuple(drop), "star"),)))
                continue
            if fn == "select":
                keep, drop = _selection_args(verb.args, self)
                if keep:
                    keep = [c for c in keep if c not in (source.entity, source.time)]
                    steps.append(("keep", (Arg("names", tuple(keep), "star"),)))
                    columns = list(keep)
                else:
                    steps.append(("drop", (Arg("names", tuple(drop), "star"),)))
                    if columns is not None:
                        columns = [c for c in columns if c not in drop]
                continue
            if fn == "rename":
                names = {}
                for a in verb.args:
                    if a.name is None or a.value is None or a.value.kind not in ("name", "str"):
                        raise left("rename() takes new = old")
                    names[a.value.value] = py_name(a.name)
                steps.append(("rename", (Arg("names", names, "varkw"),)))
                if columns is not None:
                    columns = [names.get(c, c) for c in columns]
                continue
            if fn in ("summarise", "summarize"):
                if not group:
                    raise Gap("summarise() without group_by makes one row: not translated (mean(x) in a series, or "
                              "data.describe())")
                how = {}
                for a in verb.args:
                    v = a.value
                    if a.name is None or v is None or v.kind != "call" or v.fn_name not in _AGG or len(v.args) < 1 \
                            or v.args[0].value is None or v.args[0].value.kind != "name" or v.args[0].value.value != a.name:
                        raise Gap("summarise() is translated when each summary is one function of one column, keeping its "
                                  "name (x = mean(x, na.rm = TRUE)); otherwise not yet")
                    how[a.name] = _AGG[v.fn_name]
                    if v.arg("na.rm") is None or v.arg("na.rm").value not in ("TRUE", "T"):
                        notes.append(f"{v.fn_name}() without na.rm = TRUE: R gives NA for a group with a missing value; "
                                     "pymetrix skips missing values")
                if len(group) != 1:
                    raise Gap("summarise() by more than one group is not translated")
                if where:
                    raise Gap("summarise() after a filter is not translated yet: Dataset.aggregate uses every row, not "
                              "the sample")
                steps.append(("keep", (Arg("names", (group[0], *how), "star"),)))
                steps.append(("aggregate", (Arg("by", group[0], "pos"), Arg("how", how))))
                notes.append("summarise: one row per group (Dataset.aggregate); series not summarised are left out")
                columns = list(how)
                group = ()
                where = None
                continue
            raise left(f"{fn}() in a pipe is not translated")
        var = self.name(name, "data frame", notes)
        for verb, args in steps:
            ops.append(Step(f"pymetrix:dataset.{verb}", receiver, var, f"{receiver}.{verb}", args))
            receiver = var
        if not ops:
            self.aliases[name] = self.frame_name(base.value)
            notes.append(f"{name} is {source.var}")
            return []
        self.frames[name] = _Frame(var, columns, source.entity, source.time, group, where, self.line)
        self.aliases.pop(name, None)
        return ops

    def set_column(self, frame_name: str, column: str, value: Node, notes: list[str]) -> list[Any]:
        frame = self.frame(frame_name)
        var = frame.var
        if value.kind == "const" and value.value == "NULL":
            if frame.columns is not None and column in frame.columns:
                frame.columns.remove(column)
            return [Step("pymetrix:dataset.drop", var, var, f"{var}.drop", (Arg("names", (column,), "star"),))]
        conv = Converter("expr", frame_name, self.scalars, (), "dplyr" in self.libraries or "tidyverse" in self.libraries)
        text = conv.text(value)
        notes += conv.notes
        name = py_name(column)
        if name != column:
            notes.append(f"the column {column} is called {name}")
        if frame.where and not conv.rowwise:
            raise Gap("a group-wise statistic, lag or cumsum after a filter is not translated: pymetrix's formula would "
                      "also use the rows the filter left out")
        if frame.where:
            notes.append("made on every row of the dataset, the sample's and the rows the filter left out (which R has "
                         "dropped); estimates still use the sample")
        if frame.columns is not None and name not in frame.columns:
            frame.columns.append(name)
        return [Step("pymetrix:dataset.with_series", var, var, f"{var}.with_series", (Arg("exprs", {name: text}, "varkw"),))]

    def base_index(self, name: str, node: Node, notes: list[str]) -> list[Any]:
        if node.obj.kind != "name":
            raise left("indexing an expression is not translated")
        frame = self.frame(node.obj.value)
        args = node.args
        if len(args) != 2:
            raise left("d[...] with one index is translated as d[, c(...)] (columns) or d[rows, ] only")
        rows, cols = args[0].value, args[1].value
        ops: list[Any] = []
        var = self.name(name, "data frame", notes)
        receiver = frame.var
        where = frame.where
        columns = list(frame.columns) if frame.columns is not None else None
        if rows is not None:
            conv = Converter("cond", self.frame_name(node.obj.value), self.scalars, ())
            cond = conv.convert(rows)
            notes += conv.notes
            where = f"({where}) and ({cond})" if where else cond
            notes.append("d[cond, ]: a sample of the rows where the condition holds; base R also keeps a row of NAs where "
                         "the condition is NA, dplyr's filter and pymetrix drop it")
            ops.append(Step("pymetrix:dataset.with_sample", receiver, var, f"{receiver}.with_sample",
                            (Arg("sample", SampleSpec(where=Text.plain(where)), "pos"),)))
            receiver = var
        if cols is not None:
            keep, drop = _selection(cols, self)
            if keep:
                ops.append(Step("pymetrix:dataset.keep", receiver, var, f"{receiver}.keep", (Arg("names", tuple(keep), "star"),)))
                columns = list(keep)
            else:
                ops.append(Step("pymetrix:dataset.drop", receiver, var, f"{receiver}.drop", (Arg("names", tuple(drop), "star"),)))
        if not ops:
            self.aliases[name] = self.frame_name(node.obj.value)
            return []
        self.frames[name] = _Frame(var, columns, frame.entity, frame.time, (), where, self.line)
        self.aliases.pop(name, None)
        return ops

    def pdata(self, name: str, node: Node, notes: list[str]) -> list[Any]:
        data = node.arg("x", 0)
        if data is None or data.kind != "name":
            raise left("pdata.frame() of an expression is not translated")
        frame = self.frame(data.value)
        index = _strings(node.arg("index")) if node.arg("index") is not None else []
        if not index or frame.entity != index[0]:
            raise left("pdata.frame() is translated when its index names the columns the file is read with "
                       "(index = c(\"id\", \"year\"))")
        self.aliases[name] = self.frame_name(data.value)
        notes.append(f"{name} is {frame.var}: read as a panel by {', '.join(index)} where the file is read (line {frame.line})")
        return []

    # time series

    def ts(self, name: str, node: Node, notes: list[str]) -> list[Any]:
        x = node.arg("data", 0)
        period = _ts_start(node)
        if period is None:
            freq = node.arg("frequency")
            raise Gap(f"ts() with frequency {show(freq) if freq is not None else 'not given'} is not translated: "
                      "frequencies 1, 4 and 12 are, with start = c(year, period)")
        root = _data_root(x) if x is not None else None
        if root is None:
            raise left("ts() of an expression is not translated: ts(d, ...) or ts(d$y, ...)")
        frame = self.frame(root)
        if self.origins.get(self.origin_of.get(root, root), _Origin()).start is None:
            raise Gap("ts() of a data frame that is not read from a file is not translated")
        if x.kind == "dollar":
            self.series[name] = _Series(self.frame_name(root), x.value)
            notes.append(f"{name} is the series {x.value} of {frame.var}, which is read with a time axis from {period[0]} "
                         f"(line {frame.line})")
        else:
            self.aliases[name] = self.frame_name(root)
            notes.append(f"{name} is {frame.var}, read with a time axis from {period[0]} (line {frame.line})")
        return []

    def window(self, name: str, node: Node, notes: list[str]) -> list[Any]:
        x = node.arg("x", 0)
        if x is None or x.kind != "name":
            raise left("window() of an expression is not translated")
        r = x.value
        series = self.series.get(r)
        frame = self.frame(series.frame if series is not None else r)
        freq = self._freq_of(frame)
        ends = []
        for key in ("start", "end"):
            v = node.arg(key)
            ends.append(_period(v, freq) if v is not None else None)
            if v is not None and ends[-1] is None:
                raise left(f"window()'s {key} = {show(v)} is not translated: c(year, period) is")
        var = self.name(name if series is None else f"{name}_data", "data frame", notes)
        step = Step("pymetrix:dataset.with_sample", frame.var, var, f"{frame.var}.with_sample",
                    (Arg("sample", SampleSpec(ends[0], ends[1]), "pos"),))
        new = _Frame(var, frame.columns, frame.entity, frame.time, (), None, self.line)
        if series is not None:
            self.frames[f"{name}_data"] = new
            self.series[name] = _Series(f"{name}_data", series.column)
            notes.append(f"{name} is the series {series.column} of {var}, whose sample is {ends[0] or '...'} to {ends[1] or '...'}")
        else:
            self.frames[name] = new
        notes.append("window: a sample of the periods, the rows kept")
        return [step]

    def _freq_of(self, frame: _Frame) -> str | None:
        for origin in self.origins.values():
            if origin.freq:
                return origin.freq
        return None

    # estimation

    def _data_arg(self, node: Node, fn: str) -> _Frame:
        data = node.arg("data")
        if data is None:
            pos = [a.value for a in node.args if a.name is None]
            data = pos[1] if len(pos) > 1 else None
        if data is None:
            raise left(f"{fn}() without data= uses the workspace's vectors: not translated (give data = d)")
        if data.kind != "name":
            raise left(f"{fn}(data = {show(data)}): data given by an expression is not translated: name it first")
        return self.frame(data.value)

    def formula(self, node: Node, frame_r: str, notes: list[str]) -> tuple[str, list[str]]:
        """An R formula as pymetrix's text, and the categorical columns it has."""
        if node is None or node.kind != "binop" or node.op != "~":
            raise left("the model's formula is not translated: y ~ x1 + x2")
        conv = Converter("formula", frame_r, {}, (), "dplyr" in self.libraries or "tidyverse" in self.libraries)
        lhs = conv.plain(node.left)
        terms, intercept = self._terms(node.right, conv, notes)
        notes += conv.notes
        rhs = " + ".join(terms) if terms else ("1" if intercept else "")
        if not intercept:
            rhs = f"{rhs} - 1" if rhs else "- 1"
        return f"{lhs} ~ {rhs}", conv.categoricals

    def _terms(self, node: Node, conv: Converter, notes: list[str]) -> tuple[list[str], bool]:
        out: list[str] = []
        intercept = True

        def walk(n: Node, sign: int) -> None:
            nonlocal intercept
            if n.kind == "binop" and n.op in ("+", "-"):
                walk(n.left, sign)
                walk(n.right, sign if n.op == "+" else -sign)
                return
            if n.kind == "unary" and n.op in ("+", "-"):  # -1 + x: R's formula minus, not a negative number
                walk(n.operand, sign if n.op == "+" else -sign)
                return
            if n.kind == "num" and n.value in ("0", "1"):
                intercept = (n.value == "1") == (sign > 0)
                return
            if sign < 0:
                raise Gap(f"- {show(n)} in a formula (a term taken out) is not translated")
            if n.kind == "binop" and n.op == "*":
                a, b = self._term(n.left, conv, notes), self._term(n.right, conv, notes)
                if a.startswith("C(") or b.startswith("C("):
                    raise Gap("interactions with factors are not translated yet")
                out.extend([a, b, f"{a}*{b}"])
                return
            out.append(self._term(n, conv, notes))

        walk(node, 1)
        seen: list[str] = []
        for t in out:
            if t not in seen:
                seen.append(t)
        return seen, intercept

    def _term(self, n: Node, conv: Converter, notes: list[str]) -> str:
        if n.kind == "name" and n.value == ".":
            raise Gap("y ~ . (every other column) is not translated: name the regressors")
        if n.kind == "call" and n.fn_name in ("factor", "as.factor") and len(n.args) == 1 and n.args[0].value.kind == "name":
            g = conv.column(n.args[0].value.value)
            conv.categoricals.append(g)
            notes.append(f"factor({g}) is C({g}): treatment dummies with the first level left out, as R's default "
                         "contrasts; pymetrix sorts the levels as text, R numbers as numbers (2 before 10) and text in "
                         "the locale's order, so check which level is left out")
            return f"C({g})"
        if n.kind == "call" and n.fn_name == "relevel":
            inner = n.arg("x", 0)
            ref = n.arg("ref", 1)
            if inner is not None and inner.kind == "call" and inner.fn_name in ("factor", "as.factor"):
                inner = inner.args[0].value
            if inner is None or inner.kind != "name" or ref is None or ref.kind not in ("str", "num"):
                raise Gap("relevel() is translated as relevel(factor(g), ref = \"b\")")
            g = conv.column(inner.value)
            conv.categoricals.append(g)
            level = f'"{ref.value}"' if ref.kind == "str" else _num(ref.value)
            return f"C({g}, base={level})"
        if n.kind == "call" and n.fn_name in ("poly", "ns", "bs", "offset", "s", "splines::ns"):
            raise Gap(f"{n.fn_name}() in a formula is not translated yet")
        if n.kind == "binop" and n.op == ":":
            a, b = self._term(n.left, conv, notes), self._term(n.right, conv, notes)
            if a.startswith("C(") or b.startswith("C("):
                raise Gap("interactions with factors are not translated yet")
            return f"{a}*{b}"
        if n.kind == "binop" and n.op == "|":
            raise left("| in a formula is translated in feols() only")
        # R's formula operators, which pymetrix's expressions would read as arithmetic: (a + b)^2 is a + b + a:b and
        # x^2 is x (I(x^2) is the square), a/b is a + a:b, and a*b*c or (a + b)*c cross every term
        inner = n.operand if n.kind == "paren" else n
        if inner.kind == "binop" and inner.op in ("^", "/", "*", "+", "-", ":") and (n.kind == "paren" or inner.op in ("^", "/", "*")):
            meaning = {"^": "^ crosses terms ((a + b)^2 is a + b + a:b, and x^2 is x)", "/": "/ nests terms (a/b is a + a:b)",
                       "*": "* crosses every term (a*b*c is a + b + c + a:b + a:c + b:c + a:b:c)"}.get(
                inner.op, "brackets group terms ((a + b)*c is a + b + c + a:c + b:c)")
            raise Gap(f"in an R formula {meaning}, which is not translated: write the terms out, with : for products, "
                      "or I(x^2) for arithmetic")
        return conv.plain(n)

    def _fit_step(self, var: str, equation: New, frame: _Frame, method: New | None, extra: tuple[Arg, ...]) -> Step:
        args = [Arg("data", RefTo(frame.var), "pos"), *extra]
        if method is not None:
            args.append(Arg("method", method))
        return Step("pymetrix:equation.fit", equation, var, f"{equation.code()}.fit", tuple(args))

    def lm(self, name: str, node: Node, notes: list[str]) -> list[Any]:
        fn = node.fn_name
        frame = self._data_arg(node, fn)
        data_r = self.frame_name(node.arg("data").value if node.arg("data") is not None else "")
        text, _ = self.formula(node.arg("formula", 0), data_r, notes)
        extra: list[Arg] = []
        family_new = None
        method_cls = "OLS"
        for a in node.args:
            if a.name in (None, "formula", "data"):
                continue
            if a.name == "weights" and a.value.kind == "name":
                extra.append(Arg("weights", a.value.value))
                notes.append("weights: pymetrix's weighted least squares, as R's (each squared residual times its weight)")
            elif a.name == "subset":
                conv = Converter("cond", data_r, self.scalars, ())
                extra.append(Arg("where", conv.convert(a.value)))
                notes += conv.notes
            elif a.name == "family" and fn == "glm":
                family_new, method_cls = self._family(a.value, notes)
            elif a.name == "na.action" and show(a.value) in ("na.omit", "na.exclude"):
                continue
            else:
                raise left(f"{fn}()'s option {a.name} is not translated: the estimate without it would differ")
        if fn == "glm" and family_new is None:
            notes.append("glm's default family is gaussian: least squares")
        eq_args = [Arg("text", text, "pos")] + ([Arg("family", family_new)] if family_new is not None else [])
        equation = New("Equation", tuple(eq_args))
        method = New("ML") if method_cls == "ML" else None
        var = self.name(name, "model", notes)
        if frame.where:
            notes.append(f"estimated on the sample of {frame.var} (the rows its filter kept)")
        self.models[name] = _Model(var, fn if method_cls == "OLS" or fn == "lm" else "glm", equation, frame.var, tuple(extra),
                                   method_cls)
        return [self._fit_step(var, equation, frame, method, tuple(extra))]

    def _family(self, node: Node, notes: list[str]) -> tuple[Any, str]:
        name = node.fn_name if node.kind == "call" else (node.value if node.kind in ("name", "str") else "")
        link = node.arg("link", 0) if node.kind == "call" else None
        link_name = link.value if link is not None and link.kind in ("str", "name") else None
        if name == "binomial":
            if link_name in (None, "logit"):
                return New("Logit"), "ML"
            if link_name == "probit":
                notes.append("probit: glm's standard errors use the expected information, pymetrix's the observed "
                             "(the inverse Hessian); they differ slightly for probit (not for logit or Poisson)")
                return New("Probit"), "ML"
        if name == "poisson" and link_name in (None, "log"):
            return New("Poisson"), "ML"
        if name == "gaussian" and link_name in (None, "identity"):
            return None, "OLS"
        raise Gap(f"glm's family {show(node)} is not translated: binomial (logit, probit), poisson and gaussian are")

    def feols(self, name: str, node: Node, notes: list[str]) -> list[Any]:
        frame = self._data_arg(node, "feols")
        data_r = self.frame_name(node.arg("data").value)
        fml = node.arg("fml", 0)
        if fml is None or fml.kind != "binop" or fml.op != "~":
            raise left("feols()'s formula is not translated: y ~ x | fe1 + fe2")
        iv = None
        if fml.left.kind == "binop" and fml.left.op == "~":  # y ~ x | fe | endog ~ z
            iv = (fml.left.right, fml.right)
            fml = fml.left
            raise Gap("feols() with an instrumental-variable part (| endog ~ z) is not translated yet")
        rhs = fml.right
        fes: list[str] = []
        if rhs.kind == "binop" and rhs.op == "|":
            fe_node = rhs.right
            rhs = rhs.left
            for t in _plus_terms(fe_node):
                if t.kind != "name":
                    raise Gap(f"the fixed effect {show(t)} is not translated (combined effects such as a^b are not yet)")
                fes.append(t.value)
        conv = Converter("formula", data_r, {}, (), True)
        lhs = conv.plain(fml.left)
        terms, intercept = self._terms(rhs, conv, notes)
        notes += conv.notes
        if fes:
            terms = [t for t in terms if t != "1"] + [f"fe({f})" for f in fes]
        text = f"{lhs} ~ {' + '.join(terms)}" if terms else f"{lhs} ~ 1"
        del iv
        cov, cov_note = self._feols_cov(node, fes)
        notes.append(cov_note)
        if isinstance(cov, New):
            notes.append("fixest adjusts clustered standard errors by G/(G-1) and (n-1)/(n-K) with K counting only the fixed "
                         "effects not nested in the cluster (ssc defaults); pymetrix counts the absorbed effects in K, so "
                         "standard errors can differ slightly")
        for a in node.args:
            if a.name not in (None, "fml", "data", "cluster", "vcov", "se", "notes", "warn", "fixef.rm"):
                raise left(f"feols()'s option {a.name} is not translated: the estimate without it would differ")
        method = New("OLS", (Arg("cov", cov),)) if cov != "classic" else None
        equation = New("Equation", (Arg("text", text, "pos"),))
        var = self.name(name, "model", notes)
        self.models[name] = _Model(var, "feols", equation, frame.var, (), "OLS", cov, fes=tuple(fes))
        return [self._fit_step(var, equation, frame, method, ())]

    def _feols_cov(self, node: Node, fes: list[str]) -> tuple[Any, str]:
        cluster = node.arg("cluster")
        vcov = node.arg("vcov") or node.arg("se")
        if cluster is not None:
            groups = _formula_names(cluster)
            return New("Cluster", tuple(Arg("levels", g, "pos") for g in groups)), f"clustered by {', '.join(groups)}"
        if vcov is not None:
            if vcov.kind == "binop" or vcov.kind == "unary":
                groups = _formula_names(vcov)
                return New("Cluster", tuple(Arg("levels", g, "pos") for g in groups)), f"clustered by {', '.join(groups)}"
            word = vcov.value if vcov.kind == "str" else ""
            if word in ("iid", "standard"):
                return "classic", "vcov = \"iid\": classic standard errors"
            if word in ("hetero", "hc1", "white"):
                return "white", "vcov = \"hetero\": White's HC1 standard errors (cov=\"white\")"
            if word in ("cluster",) and fes:
                return New("Cluster", (Arg("levels", fes[0], "pos"),)), f"vcov = \"cluster\": clustered by {fes[0]}"
            if word in ("twoway",) and len(fes) >= 2:
                return New("Cluster", (Arg("levels", fes[0], "pos"), Arg("levels", fes[1], "pos"))), \
                    f"vcov = \"twoway\": clustered by {fes[0]} and {fes[1]}"
            raise Gap(f"feols()'s vcov = {show(vcov)} is not translated")
        if not fes or self.fixest_vcov == "iid":
            return "classic", ("feols() without vcov=: classic standard errors, written out (fixest_vcov=\"iid\": the "
                               "default of the fixest version the script is taken to be written for)" if fes else
                               "feols() without fixed effects or vcov=: classic standard errors")
        return New("Cluster", (Arg("levels", fes[0], "pos"),)), (
            f"feols() without vcov=: clustered by the first fixed effect, {fes[0]}, written out: fixest's default in the "
            "versions up to 0.12 (fixest_vcov=\"cluster\"); newer versions may default to iid: give vcov= in R, or "
            "translate with fixest_vcov=\"iid\"")

    def plm(self, name: str, node: Node, notes: list[str]) -> list[Any]:
        frame = self._data_arg(node, "plm")
        data_r = self.frame_name(node.arg("data").value)
        model = node.arg("model")
        effect = node.arg("effect")
        model_word = model.value if model is not None and model.kind == "str" else "within"
        effect_word = effect.value if effect is not None and effect.kind == "str" else "individual"
        if frame.entity is None:
            raise left("plm() needs the data read as a panel: pdata.frame(d, index = c(\"id\", \"year\")) or index = in plm()")
        for a in node.args:
            if a.name not in (None, "formula", "data", "model", "effect", "index"):
                raise left(f"plm()'s option {a.name} is not translated: the estimate without it would differ")
        text, _ = self.formula(node.arg("formula", 0), data_r, notes)
        method = None
        method_cls = "OLS"
        if model_word == "within":
            fes = {"individual": [frame.entity], "time": [frame.time], "twoways": [frame.entity, frame.time]}.get(effect_word)
            if fes is None or None in fes:
                raise left(f"plm()'s effect = \"{effect_word}\" is not translated (or the data have no time axis)")
            lhs, rhs = text.split("~", 1)
            rhs = rhs.replace("- 1", "").strip()
            text = f"{lhs.strip()} ~ {rhs + ' + ' if rhs and rhs != '1' else ''}{' + '.join(f'fe({f})' for f in fes)}"
            notes.append("within: the fixed effects absorbed (fe()), with plm's degrees of freedom (n - N - k)")
        elif model_word == "pooling":
            notes.append("pooling: least squares on the stacked data")
        elif model_word == "random":
            if effect_word != "individual":
                raise Gap(f"plm() random effects with effect = \"{effect_word}\" are not translated")
            method, method_cls = New("RandomEffects"), "RandomEffects"
            notes.append("random effects: plm's default variance components are Swamy and Arora's; linearmodels' "
                         "(pymetrix's) may differ, so the estimates can differ slightly")
        elif model_word == "fd":
            method, method_cls = New("FirstDifference"), "FirstDifference"
            notes.append("first differences: plm keeps an intercept in the differenced equation by default; pymetrix's "
                         "FirstDifference has none")
        elif model_word == "between":
            method, method_cls = New("Between"), "Between"
        else:
            raise left(f"plm()'s model = \"{model_word}\" is not translated")
        equation = New("Equation", (Arg("text", text, "pos"),))
        var = self.name(name, "model", notes)
        self.models[name] = _Model(var, "plm", equation, frame.var, (), method_cls, entity=frame.entity)
        return [self._fit_step(var, equation, frame, method, ())]

    # covariances and tests

    def covariance(self, name: str | None, node: Node, notes: list[str]) -> list[Any]:
        """A sandwich covariance kept by name (``V <- vcovHC(m, type = "HC1")``) for coeftest; no step of its own."""
        cov = self._cov(node)
        if name is not None:
            self.covs[name] = cov
            notes.append("kept for coeftest(m, vcov = ...), where the equation is fitted again with it" +
                         (f"; {cov.note}" if cov.note else ""))
        return []

    def _cov(self, node: Node, model_r: str | None = None) -> _Cov:
        if node.kind == "name" and node.value in self.covs:
            return self.covs[node.value]
        if node.kind == "name" and node.value in ("vcovHC", "vcovCL", "NeweyWest"):
            # coeftest(m, vcov = vcovHC): the function, called on the model with its defaults
            node = Node("call", node.line, node.col, fn=node, args=[])
        if node.kind != "call" or node.fn_name not in _COV:
            raise left(f"the covariance {show(node)} is not translated: vcovHC, vcovCL and NeweyWest are")
        fn = node.fn_name
        model = node.arg("x", 0)
        model_name = model.value if model is not None and model.kind == "name" else model_r
        m = self.models.get(model_name or "")
        if m is not None and m.kind == "plm":
            raise Gap("plm's vcovHC (Arellano's clustered covariance, type HC0 by default, without the G/(G-1) "
                      "adjustment) is not translated: pymetrix's Cluster adjusts by G/(G-1) and (n-1)/(n-k)")
        if m is not None and m.kind not in ("lm",):
            raise Gap(f"sandwich's {fn} of a {m.kind} model is not translated: of lm models it is")
        if fn == "vcovHC":
            t = node.arg("type", 1 if model is not None else 0)
            word = t.value if t is not None and t.kind == "str" else "HC3"
            for a in node.args:
                if a.name not in (None, "x", "type"):
                    raise left(f"vcovHC()'s option {a.name} is not translated")
            table = {"HC0": "hc0", "HC1": "white", "HC2": "hc2", "HC3": "hc3", "const": "classic"}
            if word not in table:
                raise Gap(f"vcovHC(type = \"{word}\") is not translated: HC0 to HC3 are (HC4 and HC5: cov=\"hc4\" in "
                          "pymetrix, not mapped yet)")
            note = "vcovHC's default type is HC3 (cov=\"hc3\"), not HC1" if t is None else ""
            return _Cov(table[word], {}, note, model_name or "")
        if fn == "vcovCL":
            cluster = node.arg("cluster")
            if cluster is None:
                raise Gap("vcovCL() without cluster= clusters by observation: not translated")
            for a in node.args:
                if a.name not in (None, "x", "cluster", "type"):
                    raise left(f"vcovCL()'s option {a.name} is not translated")
            t = node.arg("type")
            if t is not None and (t.kind != "str" or t.value != "HC1"):
                raise Gap("vcovCL() with a type other than HC1 is not translated")
            groups = _formula_names(cluster)
            return _Cov(New("Cluster", tuple(Arg("levels", g, "pos") for g in groups)), {},
                        "vcovCL's default (type HC1, adjusted by G/(G-1) and (n-1)/(n-k)) equals pymetrix's Cluster",
                        model_name or "")
        if fn == "NeweyWest":
            lag = node.arg("lag")
            prewhite = node.arg("prewhite")
            if lag is None or lag.kind != "num" or prewhite is None or prewhite.value not in ("FALSE", "F"):
                raise Gap("NeweyWest() is translated with lag = L and prewhite = FALSE: its automatic bandwidth and "
                          "prewhitening are not in pymetrix's regressions")
            for a in node.args:
                if a.name not in (None, "x", "lag", "prewhite", "adjust"):
                    raise left(f"NeweyWest()'s option {a.name} is not translated")
            adjust = node.arg("adjust")
            correction = adjust is not None and adjust.value in ("TRUE", "T")
            return _Cov("hac", {"hac_lags": int(float(lag.value)), "hac_correction": correction},
                        "Newey-West with Bartlett weights and the lag given" + ("" if correction else
                                                                              ", no n/(n-k) adjustment (adjust = FALSE)"),
                        model_name or "")
        raise Gap(f"sandwich's {fn}() is not translated: vcovHC, vcovCL and NeweyWest (with lag and prewhite = FALSE) are")

    def coeftest(self, node: Node, name: str | None, notes: list[str]) -> list[Any]:
        model = node.arg("x", 0)
        if model is None or model.kind != "name" or model.value not in self.models:
            raise error("coeftest() of a model the script has not fitted")
        m = self.models[model.value]
        vcov = node.arg("vcov.") or node.arg("vcov") or node.arg(None, 1)
        for a in node.args:
            if a.name not in (None, "x", "vcov", "vcov.", "type", "cluster"):
                raise left(f"coeftest()'s option {a.name} is not translated")
        if vcov is None:
            notes.append("coeftest without vcov: the model's own standard errors")
            return self._show(m.var, name, notes, "summary")
        if vcov.kind == "name" and vcov.value in ("vcovHC", "vcovCL", "NeweyWest"):
            extra_args = [a for a in node.args if a.name in ("type", "cluster", "lag", "prewhite")]
            vcov = Node("call", vcov.line, vcov.col, fn=vcov, args=[*extra_args])
        cov = self._cov(vcov, model.value)
        if m.kind != "lm":
            raise Gap(f"coeftest() with a sandwich covariance of a {m.kind} model is not translated")
        if cov.cov == "hac" and not any(f.var == m.data and f.time for f in self.frames.values()):
            raise Gap("NeweyWest() on data without a time axis (R orders by row) is not translated: pymetrix's HAC "
                      "covariance needs a time series; read the data with ts() or a date column")
        if cov.note:
            notes.append(cov.note)
        label = {"white": "hc1", "hc0": "hc0", "hc2": "hc2", "hc3": "hc3", "hac": "hac", "classic": "classic"}
        suffix = label.get(cov.cov, "cl") if isinstance(cov.cov, str) else "cl"
        out = self.name(name or f"{model.value}_{suffix}", "model", notes)
        method = New("OLS", (Arg("cov", cov.cov), *(Arg(k, v) for k, v in cov.extra.items())))
        notes.append(f"the equation fitted again with this covariance ({out}): the same coefficients, these standard errors")
        frame_var = m.data
        step = Step("pymetrix:equation.fit", m.equation, out, f"{m.equation.code()}.fit",
                    (Arg("data", RefTo(frame_var), "pos"), *m.fit_args, Arg("method", method)))
        self.models[name or f"{model.value}_{suffix}"] = _Model(out, "lm", m.equation, frame_var, m.fit_args, "OLS", cov.cov)
        ops: list[Any] = [step]
        if name is None:
            ops.append(Code(f"print({out}.summary())"))
        return ops

    def summary_of(self, node: Node, name: str | None, notes: list[str]) -> list[Any]:
        x = node.arg("object", 0)
        if x is None:
            raise left("summary() of nothing")
        if x.kind == "call" and x.fn_name in ("lm", "glm", "feols", "plm"):
            inner = f"{name or 'model'}_{x.fn_name}"
            ops = self.assign(Node("name", 0, 0, value=inner), x, notes)
            return ops + self._show(self.models[inner].var, name, notes, "summary")
        if x.kind != "name":
            raise left(f"summary() of {show(x)} is not translated")
        r = x.value
        for a in node.args:
            if a.name not in (None, "object"):
                if a.name == "vcov" and r in self.models and self.models[r].kind == "feols":
                    raise Gap("summary(m, vcov = ...) of a feols model is not translated yet: give vcov= in feols()")
                raise left(f"summary()'s option {a.name} is not translated")
        if r in self.models:
            return self._show(self.models[r].var, name, notes, "summary")
        if r in self.objects:
            return self._show(self.objects[r], name, notes, "")
        if r in self.frames or r in self.aliases:
            frame = self.frame(r)
            out = self.name(name or f"{r}_summary", "summary", notes) if name else None
            notes.append("summary(d) is data.describe(): count, mean, sd and quantiles for each series (R's summary "
                         "gives the quartiles and mean, without the standard deviation)")
            code = f"{frame.var}.describe()"
            if out:
                self.objects[name] = out
                return [Code(f"{out} = {code}", (out,))]
            return [Code(f"print({code})")]
        raise error(f"summary() of {r}, which the script has not made")

    def _show(self, var: str, name: str | None, notes: list[str], method: str) -> list[Any]:
        value = f"{var}.{method}()" if method else var
        if name is None:
            return [Code(f"print({value})")]
        out = self.name(name, "summary", notes)
        self.objects[name] = out
        return [Code(f"{out} = {value}", (out,))]

    def display(self, r: str, notes: list[str]) -> list[Any]:
        if r in self.models:
            return self._show(self.models[r].var, None, notes, "summary")
        return self._show(self.objects[r], None, notes, "")

    def lm_test(self, node: Node, name: str | None, notes: list[str]) -> list[Any]:
        fn = node.fn_name
        model = node.arg("formula", 0) or node.arg("x", 0)
        if model is None or model.kind != "name" or model.value not in self.models:
            raise left(f"{fn}() of a formula or of a model the script has not fitted is not translated: {fn}(m)")
        m = self.models[model.value]
        if m.kind != "lm":
            raise Gap(f"{fn}() of a {m.kind} model is not translated")
        opts: dict[str, Any] = {}
        if fn == "bptest":
            for a in node.args:
                if a.name not in (None, "formula", "studentize"):
                    raise left(f"bptest()'s option {a.name} is not translated")
            student = node.arg("studentize")
            if student is not None and student.value in ("FALSE", "F"):
                raise Gap("bptest(studentize = FALSE), the original Breusch-Pagan test, is not translated: the "
                          "studentised (Koenker) one is")
            test = "breusch_pagan"
            notes.append("Koenker's studentised Breusch-Pagan test, as bptest's default, on the model's regressors")
        else:
            order = node.arg("order")
            for a in node.args:
                if a.name not in (None, "formula", "order"):
                    raise left(f"bgtest()'s option {a.name} is not translated")
            lags = int(float(order.value)) if order is not None and order.kind == "num" else 1
            opts["lags"] = lags
            test = "breusch_godfrey"
            notes.append("bgtest's chi-squared (LM) form, the first lagged residuals set to 0 as bgtest's fill = 0")
        out = self.name(name or f"{model.value}_{'bp' if fn == 'bptest' else 'bg'}", "test", notes)
        self.objects[name or out] = out
        args = [Arg("name", test, "pos")] + ([Arg("opts", opts, "varkw")] if opts else [])
        ops: list[Any] = [Step("pymetrix:fitted_equation.test", m.var, out, f"{m.var}.test", tuple(args))]
        if name is None:
            ops.append(Code(f"print({out})"))
        return ops

    def _series_arg(self, x: Node) -> tuple[_Frame, str]:
        if x is None:
            raise left("a test of nothing")
        if x.kind == "dollar" and x.obj.kind == "name":
            return self.frame(x.obj.value), x.value
        if x.kind == "name" and x.value in self.series:
            s = self.series[x.value]
            return self.frame(s.frame), s.column
        raise left(f"a test of {show(x)} is not translated: of a column (d$y) or a series named before")

    def unit_root(self, node: Node, name: str | None, notes: list[str]) -> list[Any]:
        fn = node.fn_name
        frame, column = self._series_arg(node.arg("x", 0) or node.arg("y", 0))
        n_rows = Py(f"len({frame.var}.frame)")
        opts: dict[str, Any] = {}
        if fn == "adf.test":
            for a in node.args:
                if a.name not in (None, "x", "k", "alternative"):
                    raise left(f"adf.test()'s option {a.name} is not translated")
            alt = node.arg("alternative")
            if alt is not None and alt.kind == "str" and alt.value != "stationary":
                raise Gap("adf.test(alternative = \"explosive\") is not translated")
            k = node.arg("k")
            opts["trend"] = "ct"
            if k is not None and k.kind == "num":
                opts["lags"] = int(float(k.value))
            else:
                opts["lags"] = Py(f"int((len({frame.var}.frame) - 1) ** (1 / 3))")
                notes.append("adf.test's default lags, trunc((n - 1)^(1/3)), written out")
            notes.append("tseries' adf.test always has a constant and a trend; its p-value is interpolated in a table and "
                         "kept within [0.01, 0.1], pymetrix's is MacKinnon's")
            test = "adf"
        elif fn == "ur.df":
            for a in node.args:
                if a.name not in (None, "y", "type", "lags", "selectlags"):
                    raise left(f"ur.df()'s option {a.name} is not translated")
            t = node.arg("type")
            word = t.value if t is not None and t.kind == "str" else "none"
            opts["trend"] = {"none": "n", "drift": "c", "trend": "ct"}[word]
            lags = node.arg("lags")
            k = int(float(lags.value)) if lags is not None and lags.kind == "num" else 1
            sel = node.arg("selectlags")
            sel_word = sel.value if sel is not None and sel.kind == "str" else "Fixed"
            if sel_word == "Fixed":
                opts["lags"] = k
            else:
                opts["lags"] = {"AIC": "aic", "BIC": "bic"}[sel_word]
                opts["max_lags"] = k
                notes.append("the lag chosen by the criterion may differ: urca searches 1 to lags, pymetrix 0 to max_lags")
            if t is None:
                notes.append("ur.df's default type is \"none\" (no constant), with one lag: written out")
            notes.append("urca reports critical values from its tables; pymetrix MacKinnon's p-value and critical values")
            test = "adf"
        elif fn in ("kpss.test", "ur.kpss"):
            if fn == "kpss.test":
                for a in node.args:
                    if a.name not in (None, "x", "null", "lshort"):
                        raise left(f"kpss.test()'s option {a.name} is not translated")
                null = node.arg("null")
                word = null.value if null is not None and null.kind == "str" else "Level"
                opts["trend"] = {"Level": "c", "Trend": "ct"}.get(word, "c")
                short = node.arg("lshort")
                rule = 12 if short is not None and short.value in ("FALSE", "F") else 4
            else:
                for a in node.args:
                    if a.name not in (None, "y", "type", "lags", "use.lag"):
                        raise left(f"ur.kpss()'s option {a.name} is not translated")
                t = node.arg("type")
                word = t.value if t is not None and t.kind == "str" else "mu"
                opts["trend"] = {"mu": "c", "tau": "ct"}[word]
                lags = node.arg("lags")
                lw = lags.value if lags is not None and lags.kind == "str" else "short"
                use = node.arg("use.lag")
                rule = {"short": 4, "long": 12, "nil": 0}[lw]
                if use is not None and use.kind == "num":
                    rule = -int(float(use.value))
            if rule > 0:
                opts["lags"] = Py(f"int({rule} * (len({frame.var}.frame) / 100) ** 0.25)")
                notes.append(f"the lags, trunc({rule}(n/100)^(1/4)), written out")
            else:
                opts["lags"] = -rule
            test = "kpss"
        else:
            raise left(f"{fn}() is not translated")
        del n_rows
        out = self.name(name or f"{column}_{test}", "test", notes)
        self.objects[name or out] = out
        notes.append("on the dataset's sample, missing values left out")
        step = Step("pymetrix:dataset.test", frame.var, out, f"{frame.var}.test",
                    (Arg("name", test, "pos"), Arg("args", (column,), "star"), Arg("opts", opts, "varkw")))
        ops: list[Any] = [step]
        if name is None:
            ops.append(Code(f"print({out})"))
        return ops

    # VARs

    def _var_data(self, x: Node) -> tuple[_Frame, list[str]]:
        if x is None:
            raise left("VAR() of nothing")
        if x.kind == "name" and (x.value in self.frames or x.value in self.aliases):
            frame = self.frame(x.value)
            if frame.columns is None:
                raise left("the VAR's series are not known when translating (the file was not found): write "
                           "VAR(d[, c(\"y1\", \"y2\")], ...)")
            return frame, list(frame.columns)
        if x.kind == "index" and x.obj.kind == "name" and len(x.args) == 2 and x.args[0].value is None:
            frame = self.frame(x.obj.value)
            keep, drop = _selection(x.args[1].value, self)
            if not keep:
                raise left("VAR(d[, -...]) is not translated: name the series")
            return frame, keep
        if x.kind == "call" and x.fn_name == "cbind":
            frames, cols = set(), []
            for a in x.args:
                v = a.value
                if v.kind == "dollar" and v.obj.kind == "name":
                    frames.add(self.frame_name(v.obj.value))
                    cols.append(v.value)
                elif v.kind == "name" and v.value in self.series:
                    frames.add(self.series[v.value].frame)
                    cols.append(self.series[v.value].column)
                else:
                    raise left("cbind() in VAR() is translated for columns (d$y) and series named before")
            if len(frames) != 1:
                raise left("a VAR of series from more than one data frame is not translated")
            return self.frame(frames.pop()), cols
        if x.kind == "call" and x.fn_name == "ts":
            return self._var_data(x.arg("data", 0))
        raise left(f"VAR({show(x)}) is not translated: VAR(d), VAR(d[, c(...)]) or VAR(cbind(d$y1, d$y2))")

    def var(self, name: str, node: Node, notes: list[str]) -> list[Any]:
        frame, variables = self._var_data(node.arg("y", 0))
        args: list[Arg] = [Arg("variables", variables, "pos")]
        p = node.arg("p")
        lag_max = node.arg("lag.max")
        ic = node.arg("ic")
        for a in node.args:
            if a.name not in (None, "y", "p", "type", "lag.max", "ic"):
                if a.name in ("exogen", "season"):
                    raise Gap(f"VAR()'s {a.name} is not translated yet")
                raise left(f"VAR()'s option {a.name} is not translated")
        if lag_max is not None and lag_max.kind == "num":
            word = ic.value if ic is not None and ic.kind == "str" else "AIC"
            crit = {"AIC": "aic", "HQ": "hq", "SC": "bic", "FPE": "fpe"}.get(word)
            if crit is None:
                raise left(f"VAR(ic = \"{word}\") is not translated")
            args += [Arg("lags", crit), Arg("max_lags", int(float(lag_max.value)))]
            notes.append(f"the lag order chosen by {word} up to {int(float(lag_max.value))}, as vars does (SC is the BIC)")
        else:
            args.append(Arg("lags", int(float(p.value)) if p is not None and p.kind == "num" else 1))
            if p is None:
                notes.append("vars' default order p = 1, written out")
        t = node.arg("type")
        word = t.value if t is not None and t.kind == "str" else "const"
        trend = {"const": "c", "both": "ct", "none": "n"}.get(word)
        if trend is None:
            raise Gap("VAR(type = \"trend\"), a trend without a constant, is not translated")
        if trend != "c":
            args.append(Arg("trend", trend))
        model = New("VAR", tuple(args))
        var = self.name(name, "VAR", notes)
        self.models[name] = _Model(var, "var", model, frame.var, variables=tuple(variables))
        notes.append("the series in the order given: the order of the Cholesky identification, as in vars")
        return [Step("pymetrix:var.fit", model, var, f"{model.code()}.fit", (Arg("data", RefTo(frame.var), "pos"),))]

    def var_select(self, node: Node, name: str | None, notes: list[str]) -> list[Any]:
        frame, variables = self._var_data(node.arg("y", 0))
        lag_max = node.arg("lag.max")
        k = int(float(lag_max.value)) if lag_max is not None and lag_max.kind == "num" else 10
        t = node.arg("type")
        word = t.value if t is not None and t.kind == "str" else "const"
        trend = {"const": "c", "both": "ct", "none": "n"}.get(word)
        if trend is None:
            raise Gap("VARselect(type = \"trend\") is not translated")
        for a in node.args:
            if a.name not in (None, "y", "lag.max", "type"):
                raise left(f"VARselect()'s option {a.name} is not translated")
        model = New("VAR", (Arg("variables", variables, "pos"), Arg("lags", 1), *([Arg("trend", trend)] if trend != "c" else [])))
        out = self.name(name or "lag_selection", "lag selection", notes)
        self.objects[name or out] = out
        notes.append(f"the criteria on a common sample, as vars; pymetrix lists 0 lags too (vars 1 to {k}), and vars' "
                     "criteria may count the deterministic terms differently: compare the orders chosen, not the values")
        ops: list[Any] = [Step("pymetrix:var.select_order", model, out, f"{model.code()}.select_order",
                               (Arg("data", RefTo(frame.var), "pos"), Arg("max_lags", k)))]
        if name is None:
            ops.append(Code(f"print({out})"))
        return ops

    def var_response(self, node: Node, name: str | None, notes: list[str]) -> list[Any]:
        fn = node.fn_name
        x = node.arg("x", 0)
        if x is None or x.kind != "name" or x.value not in self.models or self.models[x.value].kind != "var":
            raise left(f"{fn}() of something that is not a VAR the script has fitted is not translated")
        m = self.models[x.value]
        n_ahead = node.arg("n.ahead")
        periods = int(float(n_ahead.value)) if n_ahead is not None and n_ahead.kind == "num" else 10
        opts: dict[str, Any] = {"periods": periods}
        if fn == "irf":
            for a in node.args:
                if a.name not in (None, "x", "impulse", "response", "n.ahead", "ortho", "cumulative", "boot", "ci", "runs", "seed"):
                    raise left(f"irf()'s option {a.name} is not translated")
            ortho = node.arg("ortho")
            if ortho is not None and ortho.value in ("FALSE", "F"):
                opts["orthogonal"] = False
            cumulative = node.arg("cumulative")
            if cumulative is not None and cumulative.value in ("TRUE", "T"):
                opts["cumulative"] = True
            boot = node.arg("boot")
            runs = node.arg("runs")
            ci = node.arg("ci")
            if boot is not None and boot.value in ("FALSE", "F"):
                opts["draws"] = 0
            else:
                opts["draws"] = int(float(runs.value)) if runs is not None and runs.kind == "num" else 100
                opts["coverage"] = float(ci.value) if ci is not None and ci.kind == "num" else 0.95
                notes.append("bands by pymetrix's bootstrap with vars' number of runs (100 by default) and coverage: they "
                             "differ from vars' in their draws, never in the responses")
            if node.arg("impulse") is not None or node.arg("response") is not None:
                notes.append("every impulse and response is computed; the ones irf() names are among them")
            notes.append("orthogonalised by the Cholesky factor of the residuals' covariance, in the VAR's order, as vars")
            if periods != 10 and n_ahead is None:
                pass
            if n_ahead is None:
                notes.append("vars' default horizon, n.ahead = 10, written out")
        else:
            for a in node.args:
                if a.name not in (None, "x", "n.ahead"):
                    raise left(f"fevd()'s option {a.name} is not translated")
            notes.append("pymetrix's shares are percentages (0 to 100), vars' fractions (0 to 1)")
        out = self.name(name or f"{x.value}_{fn}", fn, notes)
        self.objects[name or out] = out
        ops: list[Any] = [Step(f"pymetrix:fitted_var.{fn}", m.var, out, f"{m.var}.{fn}",
                               tuple(Arg(k, v) for k, v in opts.items()))]
        if name is None:
            ops.append(Code(f"print({out})"))
        return ops


_AGG = {"mean": "mean", "sum": "sum", "min": "min", "max": "max", "median": "median", "sd": "std", "first": "first",
        "last": "last"}
_FREQ_WORD = {"Y": "annual", "Q": "quarterly", "M": "monthly"}


# -- helpers on trees ---------------------------------------------------------------------------------------------------


def _walk(node: Any):
    """Every node of a tree, depth first."""
    if not isinstance(node, Node):
        return
    stack = [node]
    while stack:
        n = stack.pop()
        yield n
        kids: list[Any] = [n.left, n.right, n.operand, n.fn, n.obj, n.body, n.cond, n.then, n.orelse, n.seq, n.target, n.value]
        kids += [a.value for a in n.args] + [a.value for a in n.params]
        for k in kids:
            if isinstance(k, Node):
                stack.append(k)
            elif isinstance(k, list):
                stack.extend(x for x in k if isinstance(x, Node))


def _unpipe(node: Node) -> Node:
    """``a %>% f(b)`` and ``a |> f(b)`` as ``f(a, b)``; ``a %>% f`` as ``f(a)``."""
    if node.kind == "binop" and node.op in ("%>%", "|>"):
        left_ = _unpipe(node.left)
        right = node.right
        from .parse import Arg as PArg

        if right.kind == "call":
            args = list(right.args)
            dot = [i for i, a in enumerate(args) if a.value is not None and a.value.kind == "name" and a.value.value in (".", "_")]
            if dot:
                args[dot[0]] = PArg(args[dot[0]].name, left_)
            else:
                args = [PArg(None, left_), *args]
            return Node("call", right.line, right.col, fn=right.fn, args=args, end_line=right.end_line)
        if right.kind in ("name", "ns"):
            return Node("call", right.line, right.col, fn=right, args=[PArg(None, left_)], end_line=right.end_line)
    return node


def _verbs(node: Node) -> tuple[Node | None, list[Node]]:
    """A chain of dplyr verbs: the data frame it starts from and the verbs in order, each without its data argument."""
    node = _unpipe(node)
    if node.kind == "call" and node.fn_name in _VERBS and node.args:
        first = node.args[0]
        base, verbs = _verbs(first.value) if first.name in (None, ".data", "x", "data") and first.value is not None else (None, [])
        rest = Node("call", node.line, node.col, fn=node.fn, args=list(node.args[1:]), end_line=node.end_line)
        return base, [*verbs, rest]
    return node, []


def _data_root(node: Any) -> str | None:
    """The data frame an expression starts from: ``d`` of ``d %>% mutate(...)``, ``filter(d, ...)``, ``d$y``,
    ``pdata.frame(d, ...)``, ``ts(d, ...)``; None when it is not one."""
    if node is None:
        return None
    node = _unpipe(node)
    if node.kind == "name":
        return node.value
    if node.kind in ("dollar", "index", "index2") and node.obj.kind == "name":
        return node.obj.value
    if node.kind == "call" and node.args and (node.fn_name in _VERBS or node.fn_name in ("pdata.frame", "ts", "window",
                                                                                          "as.data.frame", "as_tibble")):
        return _data_root(node.args[0].value)
    return None


def _strings(node: Any) -> list[Any]:
    """The values of ``c("a", "b")``, ``"a"`` or ``c(1, 2)``."""
    if node is None:
        return []
    if node.kind == "str":
        return [node.value]
    if node.kind == "num":
        return [float(node.value.rstrip("L"))]
    if node.kind == "call" and node.fn_name == "c":
        out = []
        for a in node.args:
            out += _strings(a.value)
        return out
    if node.kind == "unary" and node.op == "-" and node.operand.kind == "num":
        return [-float(node.operand.value.rstrip("L"))]
    return []


def _num(text: str) -> str:
    v = float(text.rstrip("L"))
    return str(int(v)) if v.is_integer() else repr(v)


def _ts_start(node: Node) -> tuple[str, str] | None:
    """``ts(..., start = c(1990, 1), frequency = 4)``: the first period as pymetrix writes it, and the frequency."""
    freq_node = node.arg("frequency") or node.arg("deltat")
    start = node.arg("start")
    if freq_node is None or freq_node.kind != "num" or node.arg("deltat") is not None:
        return None
    freq = _FREQ.get(int(float(freq_node.value)))
    if freq is None or start is None:
        return None
    p = _period(start, freq)
    return (p, freq) if p is not None else None


def _period(node: Node, freq: str | None) -> str | None:
    values = _strings(node)
    if not values or len(values) > 2 or not all(isinstance(v, float) and v.is_integer() for v in values):
        return None
    year = int(values[0])
    sub = int(values[1]) if len(values) == 2 else 1
    if freq == "Y" or freq is None:
        return str(year) if sub == 1 else None
    if freq == "Q":
        return f"{year}Q{sub}" if 1 <= sub <= 4 else None
    if freq == "M":
        return f"{year}-{sub:02d}" if 1 <= sub <= 12 else None
    return None


def _column_arg(node: Node) -> str | None:
    if len(node.args) == 1 and node.args[0].value is not None and node.args[0].value.kind == "str":
        return node.args[0].value.value
    return None


def _names_of(args: list[Any], tr: Translator) -> list[str]:
    out = []
    for a in args:
        if a.value is None or a.value.kind not in ("name", "str") or a.name is not None:
            raise left("group_by() takes column names")
        out.append(a.value.value)
    return out


def _selection_args(args: list[Any], tr: Translator) -> tuple[list[str], list[str]]:
    keep, drop = [], []
    for a in args:
        v = a.value
        if a.name is not None:
            raise left("select() renaming columns (new = old) is not translated: use rename()")
        if v.kind in ("name", "str"):
            keep.append(v.value)
        elif v.kind == "unary" and v.op == "-" and v.operand.kind in ("name", "str"):
            drop.append(v.operand.value)
        elif v.kind == "unary" and v.op == "-" and v.operand.kind == "call" and v.operand.fn_name == "c":
            drop += [x.value.value for x in v.operand.args if x.value is not None and x.value.kind in ("name", "str")]
        elif v.kind == "call" and v.fn_name == "c":
            k, d = _selection_args(v.args, tr)
            keep += k
            drop += d
        else:
            raise Gap(f"select() with {show(v)} (a helper such as starts_with, or columns by position) is not translated")
    if keep and drop:
        raise left("select() keeping and dropping at once is not translated")
    return keep, drop


def _selection(node: Node, tr: Translator) -> tuple[list[str], list[str]]:
    from .parse import Arg as PArg

    if node.kind == "call" and node.fn_name == "c":
        return _selection_args(node.args, tr)
    if node.kind == "unary" and node.op == "-":
        return _selection_args([PArg(None, node)], tr)
    if node.kind == "str":
        return [node.value], []
    raise left(f"columns chosen by {show(node)} (by position or a condition) are not translated: by name, c(\"a\", \"b\")")


def _plus_terms(node: Node) -> list[Node]:
    if node.kind == "binop" and node.op == "+":
        return _plus_terms(node.left) + _plus_terms(node.right)
    return [node]


def _formula_names(node: Node) -> list[str]:
    """The names of a one-sided formula (``~g``, ``~g + h``), a string or ``c("g", "h")``."""
    if node.kind == "unary" and node.op == "~":
        node = node.operand
    if node.kind in ("str", "call"):
        names = _strings(node)
        if names and all(isinstance(n, str) for n in names):
            return names
    out = []
    for t in _plus_terms(node):
        if t.kind != "name":
            raise Gap(f"clustering by {show(t)} is not translated: by columns (~g + h)")
        out.append(t.value)
    return out


def _is_scalar(node: Node, scalars: dict[str, str]) -> bool:
    """A value known as the script runs that is a number, text, TRUE/FALSE, or c() of them, or arithmetic on them."""
    if node.kind in ("num", "str"):
        return True
    if node.kind == "const":
        return node.value in ("TRUE", "FALSE", "T", "F", "NULL") or node.value.startswith("NA")
    if node.kind == "name":
        return False
    if node.kind == "paren":
        return _is_scalar(node.operand, scalars)
    if node.kind == "unary" and node.op in ("-", "+", "!"):
        return _is_scalar(node.operand, scalars) or (node.operand.kind == "name" and node.operand.value in scalars)
    if node.kind == "binop" and node.op in ("+", "-", "*", "/", "^", ":"):
        return all(_is_scalar(x, scalars) or (x.kind == "name" and x.value in scalars) for x in (node.left, node.right))
    if node.kind == "call" and node.fn_name == "c":
        return all(a.value is not None and (_is_scalar(a.value, scalars) or (a.value.kind == "name" and a.value.value in scalars))
                   for a in node.args)
    return False


def _python_value(node: Node, scalars: dict[str, str]) -> str:
    k = node.kind
    if k == "num":
        return _num(node.value)
    if k == "str":
        return quote(node.value)
    if k == "const":
        return {"TRUE": "True", "T": "True", "FALSE": "False", "F": "False", "NULL": "None"}.get(node.value, "float(\"nan\")")
    if k == "name":
        return scalars[node.value]
    if k == "paren":
        return f"({_python_value(node.operand, scalars)})"
    if k == "unary":
        inner = _python_value(node.operand, scalars)
        return f"not {inner}" if node.op == "!" else f"{node.op}{inner}"
    if k == "binop":
        if node.op == ":":
            return f"list(range({_python_value(node.left, scalars)}, {_python_value(node.right, scalars)} + 1))"
        op = "**" if node.op == "^" else node.op
        return f"{_python_value(node.left, scalars)} {op} {_python_value(node.right, scalars)}"
    if k == "call" and node.fn_name == "c":
        return "[" + ", ".join(_python_value(a.value, scalars) for a in node.args) + "]"
    raise Gap(f"{show(node)} is not translated")


def _columns_of(path: str, kind: Any, kw: dict[str, Any]) -> list[str] | None:
    """The file's columns, read from its first line where it is found (None otherwise)."""
    try:
        if not Path(path).exists():
            return None
        import pandas as pd

        if kind == "excel":
            return [str(c) for c in pd.read_excel(path, nrows=0, sheet_name=kw.get("sheet_name", 0)).columns]
        if kind == "dta":
            return [str(c) for c in pd.read_stata(path, iterator=True).variable_labels()]
        if kind == "parquet":
            import pyarrow.parquet as pq

            return [str(c) for c in pq.read_schema(path).names]
        return [str(c) for c in pd.read_csv(path, nrows=0, sep=kw.get("sep", ",")).columns]
    except Exception:  # noqa: BLE001 - a file that cannot be read is reported when the script reads it
        return None


def _freq_of_column(path: str, kind: Any, kw: dict[str, Any], column: str) -> str | None:
    """The frequency of a file's time column when its values are years (1800 to 2200): "Y"; None otherwise (the
    reader then says what it needs)."""
    try:
        import pandas as pd

        if not Path(path).exists() or kind not in (",", ";", "\t"):
            return None
        values = pd.read_csv(path, usecols=[column], sep=kw.get("sep", ","))[column].dropna()
        if pd.api.types.is_integer_dtype(values) and values.between(1800, 2200).all():
            return "Y"
    except Exception:  # noqa: BLE001 - a file that cannot be read is reported when the script reads it
        return None
    return None


def _sniff(path: str) -> dict[str, str]:
    """The time and identifier columns File > Load data would guess from the file's first rows."""
    if not Path(path).exists():
        return {}
    from pymetrix.extension import sniff_data_file as sniff

    found = sniff(path)
    out = {}
    if found.time:
        out["time"] = found.time
        if found.freq:
            out["freq"] = found.freq
    if found.entity:
        out["entity"] = found.entity
    return out


# -- the whole script ---------------------------------------------------------------------------------------------------


def _source(source: Any) -> tuple[str, str, Path | None]:
    if isinstance(source, Path) or (isinstance(source, str) and "\n" not in source and source.strip().lower().endswith(".r")):
        path = Path(source)
        raw = path.read_bytes()
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        return text, path.name, path.parent
    return str(source), "", None


def _merge_lines(program: Program) -> Program:
    """Statements that share a line (``x <- 1; y <- 2``) as one, so each line has one row."""
    out: list[RStatement] = []
    for st in program.statements:
        if out and st.line <= out[-1].last_line:
            prev = out[-1]
            if prev.node is None or st.node is None:
                problem = prev.problem or st.problem
                out[-1] = RStatement(prev.text, prev.line, max(prev.last_line, st.last_line), None, problem)
                continue
            body = prev.node.body if prev.node.kind == "statements" else [prev.node]
            node = Node("statements", prev.line, prev.node.col, body=[*body, st.node], end_line=st.last_line)
            out[-1] = RStatement(prev.text, prev.line, max(prev.last_line, st.last_line), node)
        else:
            out.append(st)
    return Program(program.source, program.lines, tuple(out), program.comments)


@positional(2)
def translate_r(source: Any, data: Any = None, *, read_options: Any = None, folder: Any = None,
                fixest_vcov: str = "cluster") -> RTranslation:
    """An R script translated: ``.script`` (readable Python), ``.report`` (a row per line: translated, translated
    with a note, left out or error, with the reason) and ``.run(session)`` (steps mode).

    ``source`` is the script's text, or the path of a ``.R`` file. ``data`` maps the files its ``read.csv`` lines
    read (the path as written, or its file name) to where they are now; without it a path is read as written, from
    the script's folder (``folder``, default the script's own). ``read_options`` gives ``Dataset.read``'s options for
    a file, by the same key (``{"wages.csv": {"entity": "id"}}``): which column identifies the rows, or ``start``
    and ``freq``; where the script does not say (``ts``, ``pdata.frame``) and they are not given, they are guessed
    from the file's first rows, as File > Load data does. ``fixest_vcov`` is what ``feols`` does without ``vcov=``:
    ``"cluster"`` (by the first fixed effect, fixest's default up to version 0.12) or ``"iid"``; the translation
    always writes the covariance out."""
    text, name, own_folder = _source(source)
    program = _merge_lines(parse_r(text))
    tr = Translator(data, read_options, Path(folder) if folder is not None else own_folder, fixest_vcov)
    tr.prescan(program)
    outcomes = [tr.statement(st) for st in program.statements]
    body, where = render(outcomes, [], {"": program}, [])
    used = pymetrix_imports(body)
    title = f"{name}: an R script" if name else "An R script"
    head = [f'"""{title}, translated by pymetrix-r (translate_r).', "",
            "Each R line is a comment above what it became; lines left out say why. The translation report has a row for",
            'every line, with the R behaviours that differ from pymetrix\'s."""', ""]
    if used:
        head.append(f"from pymetrix import {', '.join(used)}")
    if tr.uses_plugin:
        head.append("import pymetrix_r  # noqa: F401 - reads Stata (.dta) files")
    first = len(head) + 2
    script = "\n".join(head) + "\n\n" + body + "\n"
    rows = report_rows(program, outcomes, name)
    ops = tuple((o.statement.line, op, "") for o in outcomes for op in o.ops)
    return RTranslation(script, TranslationReport(tuple(rows), name, LANGUAGE), name, ops, (), {}, {}, {name: program.source},
                        {(name, line): first + i for (f, line), i in where.items()})
