"""R expressions into pymetrix's: the formulas of ``mutate`` and ``d$y <- ...`` (pymetrix's expression language,
``with_series``), the conditions of ``filter`` and ``subset`` (a row condition, ``Sample(where=...)``, which pandas
evaluates) and the right-hand sides of model formulas (docs/design/r-translator.md, section 4).

``Converter(mode, ...)`` turns a parsed R expression (``parse.Node``) into text, collecting notes on the R
behaviours that differ (``round``, ``lag``, missing values) and raising ``Gap`` for what has no pymetrix equivalent
yet. A scalar of the script used in an expression is a ``Var`` part, put in by value when the step runs.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from pymetrix.translation import LEFT, Text, Untranslated, Var

from .parse import Node

__all__ = ["Converter", "Gap", "py_name"]

_SENTINEL = "\x00"


class Gap(Untranslated):
    """What has no pymetrix equivalent yet: the line is left out with this reason (a gap, listed in known gaps)."""

    def __init__(self, reason: str) -> None:
        super().__init__(LEFT, reason)


def py_name(name: str) -> str:
    """An R name as a Python one: dots become underscores (``log.gdp`` -> ``log_gdp``); other characters too."""
    out = re.sub(r"[^0-9A-Za-z_]", "_", name)
    if not out or out[0].isdigit():
        out = "x_" + out
    return out


_SAME = {"log": "log", "exp": "exp", "sqrt": "sqrt", "abs": "abs", "log10": "log10", "floor": "floor", "ceiling": "ceil"}
_COND_FUNCTIONS = {"log": "log", "exp": "exp", "sqrt": "sqrt", "abs": "abs", "log10": "log10", "floor": "floor",
                   "ceiling": "ceil", "log1p": "log1p", "expm1": "expm1"}
_SUMMARY = {"mean": "mean", "sum": "sum", "sd": "sd", "min": "min", "max": "max", "median": "median"}
_COMPARE = {"==", "!=", "<", ">", "<=", ">="}


@dataclass
class Converter:
    """Converts R expressions in one context.

    ``mode``: ``"expr"`` (pymetrix's expression language: a series' formula), ``"cond"`` (a row condition, as pandas
    evaluates it) or ``"formula"`` (a term of a model formula: as ``"expr"``, with ``factor`` and ``I``).
    ``frame``: the R name of the data frame whose columns the names are (``d$x`` is then ``x``). ``scalars``: the
    script's scalars, R name -> Python variable, put in by value. ``group``: the columns a ``group_by`` groups by,
    for group-wise statistics. ``dplyr``: whether dplyr is loaded (``lag`` and ``lead`` are then dplyr's).
    ``renamed``: R column names made by the script -> their pymetrix names."""

    mode: str = "expr"
    frame: str = ""
    scalars: dict[str, str] = field(default_factory=dict)
    group: tuple[str, ...] = ()
    dplyr: bool = True
    renamed: dict[str, str] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    categoricals: list[str] = field(default_factory=list)
    rowwise: bool = True  # False once a group-wise statistic, a lag or a cumulative sum is used: it reads other rows

    def note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def text(self, node: Node) -> Text:
        """The expression as a ``Text``: its scalars as ``Var`` parts."""
        raw = self.convert(node)
        parts: list[Any] = []
        for i, piece in enumerate(raw.split(_SENTINEL)):
            if i % 2:
                parts.append(Var(piece))
            elif piece:
                parts.append(piece)
        return Text(tuple(parts))

    def plain(self, node: Node) -> str:
        """The expression as text, with no scalars in it (a formula's term, a column's name)."""
        raw = self.convert(node)
        if _SENTINEL in raw:
            raise Gap("a model formula with a variable of the script in it is not translated: write the value in")
        return raw

    # nodes

    def convert(self, node: Node, parent: int = 0) -> str:
        k = node.kind
        if k == "num":
            return _number(node.value)
        if k == "str":
            if self.mode == "cond":
                return "'" + node.value.replace("'", "\\'") + "'"
            raise Gap(f'text in a formula ("{node.value}") is not in pymetrix\'s expressions: compare a number code, or '
                      "use the condition in a filter (a sample)")
        if k == "const":
            return self.constant(node.value)
        if k == "name":
            return self.name(node.value)
        if k == "paren":
            return f"({self.convert(node.operand)})"
        if k == "dollar":
            if node.obj.kind == "name" and (not self.frame or node.obj.value == self.frame):
                return self.column(node.value)
            raise Gap(f"{_show(node)}: a column of another data frame is not translated (pymetrix's formulas use the "
                      "series of one dataset)")
        if k == "index2" and node.obj.kind == "name" and len(node.args) == 1 and node.args[0].value is not None \
                and node.args[0].value.kind == "str":
            return self.column(node.args[0].value.value)
        if k == "unary":
            return self.unary(node)
        if k == "binop":
            return self.binop(node)
        if k == "call":
            return self.call(node)
        raise Gap(f"{_show(node)} is not translated in a formula")

    def constant(self, word: str) -> str:
        if word in ("TRUE", "T"):
            return "True" if self.mode == "cond" else "1"
        if word in ("FALSE", "F"):
            return "False" if self.mode == "cond" else "0"
        if word.startswith("NA"):
            if self.mode == "cond":
                raise Gap("NA in a row condition: use is.na(x), which translates")
            return "na"
        if word == "Inf":
            raise Gap("Inf in a formula is not translated")
        raise Gap(f"{word} in a formula is not translated")

    def name(self, name: str) -> str:
        if name in self.scalars:
            return _SENTINEL + self.scalars[name] + _SENTINEL
        return self.column(name)

    def column(self, name: str) -> str:
        if name in self.renamed:
            return self.renamed[name]
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
            if self.mode == "cond":
                return f"`{name}`"
            raise Gap(f"the column {name!r} has a name pymetrix's formulas cannot use: rename it first (rename(d, new = `{name}`))")
        return name

    def unary(self, node: Node) -> str:
        op = node.op
        if op == "-":
            return f"-{self.convert(node.operand, 30)}"
        if op == "+":
            return self.convert(node.operand, 30)
        if op == "!":
            inner = node.operand
            if inner.kind == "call" and inner.fn_name == "is.na" and self.mode == "cond":
                x = self.convert(inner.args[0].value)
                self.note("!is.na(x) is written x == x (true where x is not missing): row conditions take no functions of "
                          "missing values")
                return f"({x} == {x})"
            text = self.convert(inner, 30)
            return f"not ({text})" if self.mode == "cond" else f"not({text})"
        raise Gap(f"{op} is not translated in a formula")

    def binop(self, node: Node) -> str:
        op = node.op
        if op in ("+", "-", "*", "/"):
            left, right = self.convert(node.left, _PREC[op]), self.convert(node.right, _PREC[op] + 1)
            return f"{left} {op} {right}"
        if op == "^":
            power = "**" if self.mode == "cond" else "^"
            return f"{self.convert(node.left, 40)}{power}{self.convert(node.right, 40)}"
        if op in _COMPARE:
            return f"{self.convert(node.left, 5)} {op} {self.convert(node.right, 5)}"
        if op in ("&", "&&", "|", "||"):
            word = "and" if op in ("&", "&&") else "or"
            return f"({self.convert(node.left)}) {word} ({self.convert(node.right)})"
        if op == "%in%":
            if self.mode != "cond":
                raise Gap("%in% is translated in row conditions (filter, subset), not in series' formulas")
            values = node.right
            if values.kind == "call" and values.fn_name == "c":
                items = [self.convert(a.value) for a in values.args]
            elif values.kind in ("num", "str"):
                items = [self.convert(values)]
            else:
                raise Gap("%in% takes the values written out: x %in% c(1, 2)")
            return f"{self.convert(node.left, 5)} in [{', '.join(items)}]"
        if op == "%%":
            raise Gap("%% (the remainder) is not in pymetrix's expressions")
        if op == ":" and self.mode == "formula":
            return f"{self.convert(node.left, 40)}*{self.convert(node.right, 40)}"
        raise Gap(f"the operator {op} is not translated in a formula")

    def call(self, node: Node) -> str:
        fn = node.fn_name
        args = [a for a in node.args]
        pos = [a.value for a in args if a.name is None]
        named = {a.name: a.value for a in args if a.name is not None}
        if not fn:
            raise Gap(f"{_show(node)}: a call of a function that is not named is not translated")
        if self.mode == "cond":
            return self.cond_call(node, fn, pos, named)
        if fn in _SAME and len(pos) == 1 and not named:
            return f"{_SAME[fn]}({self.convert(pos[0])})"
        if fn == "log" and len(pos) == 1 and set(named) <= {"base"}:
            x = self.convert(pos[0])
            if "base" in named:
                return f"log({x})/log({self.convert(named['base'])})"
            return f"log({x})"
        if fn == "log" and len(pos) == 2 and not named:
            return f"log({self.convert(pos[0])})/log({self.convert(pos[1])})"
        if fn == "log1p" and len(pos) == 1:
            return f"log(1 + {self.convert(pos[0], 10)})"
        if fn == "log2" and len(pos) == 1:
            return f"log({self.convert(pos[0])})/log(2)"
        if fn in ("ifelse", "if_else") and len(pos) == 3:
            return f"iif({self.convert(pos[0])}, {self.convert(pos[1])}, {self.convert(pos[2])})"
        if fn == "case_when":
            return self.case_when(pos)
        if fn == "is.na" and len(pos) == 1:
            return f"isna({self.convert(pos[0])})"
        if fn in ("coalesce", "replace_na") and len(pos) == 2:
            return f"fillna({self.convert(pos[0])}, {self.convert(pos[1])})"
        if fn == "round" and len(pos) in (1, 2):
            self.note("R's round rounds a half to the even digit (round(2.5) is 2); pymetrix's away from zero (3)")
            digits = named.get("digits", pos[1] if len(pos) == 2 else None)
            inner = self.convert(pos[0])
            return f"round({inner}, {self.convert(digits)})" if digits is not None else f"round({inner})"
        if fn in ("lag", "lead") and pos:
            return self.shift(fn, node, pos, named)
        if fn in _SUMMARY and len(pos) == 1:
            return self.summary(fn, pos[0], named)
        if fn == "n" and not pos and self.group:
            self.rowwise = False
            return f"count(1, by={self.group[0]})" if len(self.group) == 1 else self._group_gap()
        if fn == "cumsum" and len(pos) == 1:
            if self.group:
                raise Gap("cumsum() within groups is not translated: pymetrix's cumsum runs within each entity of a "
                          "panel, not by a column")
            self.rowwise = False
            self.note("cumsum: R gives NA from the first missing value on; pymetrix's cumsum skips missing values")
            return f"cumsum({self.convert(pos[0])})"
        if fn == "scale" and len(pos) == 1 and not named:
            x = self.convert(pos[0])
            self.rowwise = False
            if self.group:  # a grouped mutate standardises within each group
                by = f", by={self.group[0]}" if len(self.group) == 1 else self._group_gap()
                return f"({x} - mean({x}{by}))/sd({x}{by})"
            return f"({x} - mean({x}))/sd({x})"
        if fn in ("as.numeric", "as.double", "as.integer") and len(pos) == 1:
            self.note(f"{fn}(x) is x as it is: pymetrix's series are numbers")
            return self.convert(pos[0], parent=40)
        if fn == "I" and len(pos) == 1:
            return self.convert(pos[0], 40)
        if fn == "diff":
            raise Gap("diff(x) is one value shorter than x in R: c(NA, diff(x)) translates, as d(x)")
        if fn == "c" and len(pos) == 2 and pos[0].kind == "const" and pos[0].value.startswith("NA") \
                and pos[1].kind == "call" and pos[1].fn_name == "diff":
            inner = pos[1]
            x = self.convert(inner.args[0].value)
            lag = inner.arg("lag", 1)
            return f"d({x}, 1, {self.convert(lag)})" if lag is not None else f"d({x})"
        if fn in ("rnorm", "runif"):
            raise Gap(f"{fn}: random draws are not translated yet (pymetrix's draws would never be R's)")
        if fn in ("factor", "as.factor", "relevel"):
            raise Gap(f"{fn}() is translated as a term of a model formula (C(g)), not inside a series' formula")
        if fn in ("paste", "paste0", "sprintf", "substr", "gsub", "sub", "toupper", "tolower"):
            raise Gap(f"{fn}: text functions on columns are not in pymetrix's expressions")
        raise Gap(f"the function {fn}() is not translated in a formula")

    def cond_call(self, node: Node, fn: str, pos: list[Any], named: dict[str, Any]) -> str:
        if fn == "is.na" and len(pos) == 1:
            x = self.convert(pos[0])
            self.note("is.na(x) is written x != x (true where x is missing): row conditions take no functions of missing values")
            return f"({x} != {x})"
        if fn == "between" and len(pos) == 3:
            x = self.convert(pos[0], 5)
            return f"({x} >= {self.convert(pos[1], 5)}) and ({x} <= {self.convert(pos[2], 5)})"
        if fn in _COND_FUNCTIONS and len(pos) == 1 and not named:
            return f"{_COND_FUNCTIONS[fn]}({self.convert(pos[0])})"
        raise Gap(f"{fn}() in a row condition is not translated: make a series of it first (mutate), then filter on it")

    def case_when(self, pos: list[Any]) -> str:
        if not pos:
            raise Gap("case_when() with no cases")
        cases = []
        for p in pos:
            if p.kind != "binop" or p.op != "~":
                raise Gap("case_when() takes condition ~ value cases")
            cases.append((p.left, p.right))
        cond, value = cases[-1]
        if cond.kind == "const" and cond.value in ("TRUE", "T"):
            out, cases = self.convert(value), cases[:-1]
        else:
            out = "na"
        for cond, value in reversed(cases):
            out = f"iif({self.convert(cond)}, {self.convert(value)}, {out})"
        return out

    def shift(self, fn: str, node: Node, pos: list[Any], named: dict[str, Any]) -> str:
        if not self.dplyr:
            raise Gap(f"{fn}() without dplyr is stats::lag, which does not shift a data frame's column: not translated")
        n_node = named.get("n", pos[1] if len(pos) > 1 else None)
        n = 1
        if n_node is not None:
            if n_node.kind != "num":
                raise Gap(f"{fn}(x, n): n must be a number")
            n = int(float(_number(n_node.value)))
        if "default" in named or "order_by" in named:
            raise Gap(f"{fn}() with default= or order_by= is not translated")
        x = pos[0]
        if x.kind not in ("name", "dollar"):
            raise Gap(f"{fn}() of an expression is not translated: make a series of it first")
        name = self.convert(x)
        self.rowwise = False
        self.note("dplyr's lag and lead shift by row order (within groups); pymetrix's x[-1] by the time axis (within "
                  "each entity): the same when the rows are sorted by time")
        return f"{name}[{'-' if fn == 'lag' else '+'}{n}]"

    def summary(self, fn: str, x: Any, named: dict[str, Any]) -> str:
        na_rm = named.get("na.rm")
        if set(named) - {"na.rm"}:
            raise Gap(f"{fn}() with {', '.join(sorted(set(named) - {'na.rm'}))} is not translated")
        if not (na_rm is not None and na_rm.kind == "const" and na_rm.value in ("TRUE", "T")):
            self.note(f"{fn}() without na.rm = TRUE: R gives NA when any value is missing; pymetrix skips missing values")
        inner = self.convert(x)
        self.rowwise = False
        if self.group:
            if len(self.group) > 1:
                return self._group_gap()
            return f"{fn}({inner}, by={self.group[0]})"
        return f"{fn}({inner})"

    def _group_gap(self) -> str:
        raise Gap("group-wise statistics by more than one column are not translated: group by one")


_PREC = {"+": 10, "-": 10, "*": 20, "/": 20}


def _number(text: str) -> str:
    if text.endswith("i"):
        raise Gap(f"{text}: complex numbers are not in pymetrix's expressions")
    text = text.rstrip("L")
    if text.lower().startswith("0x"):
        return str(int(text, 16))
    value = float(text)
    return str(int(value)) if value.is_integer() and abs(value) < 1e15 else repr(value)


def _show(node: Node) -> str:
    from .parse import show

    return show(node)
