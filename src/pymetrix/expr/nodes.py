"""Expression tree nodes.

One tree serves data transformations, regression formulas, model equations,
restrictions and analytic derivatives. Nodes are immutable. After parsing,
every lag sits on a ``Name`` (``x[-1]`` is ``Name("x", -1)``), and difference
functions such as ``dlog`` are expanded into primitive operations.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field



from ..errors import ExpressionError  # noqa: E402,F401 (one class for formulas and matrix expressions, in pymetrix.errors)


PRIMITIVES = frozenset({"log", "exp", "sqrt", "abs", "sign", "step", "not",  # step(x): 1 where x >= 0, else 0; not(x): 1 where x is 0
                        "log10", "floor", "ceil", "isna"})  # isna(x): 1 where x is missing, else 0 (never missing itself)
# Elementwise functions of several arguments: round(x[, n]) (n decimals, half away from zero), fillna(x, v) (v where x
# is missing) and iif(c, a, b) (a where c is true, b where false, missing where c is). ``na`` (no brackets) is the
# missing value, stored as Call("na", ()).
CHOICES: dict[str, tuple[int, int]] = {"round": (1, 2), "fillna": (2, 2), "iif": (3, 3)}
NA = "na"
# Functions of the data's rows, with no meaning in a model: the calendar of the time axis (year(), quarter(), month(),
# day(): of each period's first day; obsnum(): the observation's number, from 1, within each entity in time order),
# and random draws (normrnd(mu = 0, sigma = 1, seed=s), unifrnd(a = 0, b = 1, seed=s): one draw a row, from the
# generator pymetrix.set_random_generator chose, seeded, so a formula gives the same draws each time). They need
# a dataset (data.eval, Calculate series, regressors), not model solvers. Random draws are stored with the seed last,
# Call("normrnd", (mu, sigma, Num(seed))).
CALENDAR = frozenset({"year", "quarter", "month", "day", "obsnum"})
RANDOM: dict[str, tuple[float, float]] = {"normrnd": (0.0, 1.0), "unifrnd": (0.0, 1.0)}
# Intervention regressors from a date written in quotes (``pulse("2024Q1")``): functions of the data's time axis, as
# the calendar is. pulse: 1 in that period; step("2024Q1"): 1 from that period on (step(x) of a number is the Heaviside
# step); ramp(start[, end]): 1, 2, 3... from start on, or rising from 1/n at start to 1 at end and 1 after;
# temporary(date, decay): 1, decay, decay^2... from the date (a pulse through 1 / (1 - decay L)); seasonal_pulse:
# 1 in the date's season of the date's year and of every later year. The fewest and most arguments of each; the date
# is stored as a ``Text`` node, the decay as a number.
INTERVENTIONS: dict[str, tuple[int, int]] = {"pulse": (1, 1), "ramp": (1, 2), "temporary": (2, 2), "seasonal_pulse": (1, 1)}
DATA_ONLY = CALENDAR | frozenset(RANDOM) | frozenset(INTERVENTIONS)
# Index-number operations on whole series (pymetrix.indexnumbers): rebase(x, base[, value]), splice(old, new[, at]
# [, "difference"][, "forward"]), deflate(nominal, price[, base[, value]]) and implicit_deflator(nominal, real[, value]),
# the fewest and most arguments of each.
# A base or an overlap is a year (2020) or a period or span in quotes ("2020Q1", "2019:2021"), kept as a number or a
# ``Text``. Each value depends on the whole series (its average over the base), so, like the expanding windows, they
# work on series (data.eval, derived series), not in models, and cannot be lagged inside a formula.
SERIES_OPS: dict[str, tuple[int, int]] = {"rebase": (2, 3), "splice": (2, 5), "deflate": (2, 4), "implicit_deflator": (2, 3)}
SERIES_OP_INPUTS: dict[str, int] = {"rebase": 1, "splice": 2, "deflate": 2, "implicit_deflator": 2}  # leading series arguments
# Comparisons and logical connectives give 1 where true and 0 where false (missing where an operand is missing), so a
# condition is a 0/1 series: ``recession = gy < 0``, ``both = (u > 5) and (infl > 2)``.
COMPARISONS = frozenset({"<", "<=", ">", ">=", "==", "!="})
LOGICAL = frozenset({"and", "or"})
# ``max(a, b, ...)`` and ``min(a, b, ...)`` with two or more arguments are period by period (an effective lower bound:
# ``max(i_rule, i_floor)``); with one argument they are group-wise statistics, below. Stored as nested pairs.
ELEMENTWISE = frozenset({"max", "min"})
MARKERS = frozenset({"fe", "C", "seasonal"})  # only valid as terms of a linear-form equation
# Group-wise functions of series: ``mean(y, country)`` (or ``mean(y, by=country)``) is each country's mean of y, on
# every row; without a group, over all rows. ``max`` and ``min`` group only with ``by=``. They need series (pandas), so work in data.eval, derived series
# and linear-form regressors, not inside model solvers.
GROUPWISE = frozenset({"mean", "sum", "min", "max", "sd", "median", "count", "demean", "share", "rank", "kmeans"})
# ``kmeans(x, k)`` (or ``kmeans(x, k, country)``, ``kmeans(x, k, by=country)``): each value's k-means cluster among
# the group's values of x, numbered by the clusters' centres, 1 the lowest to k the highest (one dimension; the best of
# ten k-means++ starts with seed 0, so the same each time); missing where x is, or where the group has k or fewer values.
# Moving-window statistics over the time axis (see pymetrix.expr.functions): the name and how many series each takes
# (the window length comes last). Stored with every lag explicit: movavg(x, 3) is Call("movavg", (x, x[-1], x[-2])).
_TRAILING: dict[str, int] = {"movavg": 1, "movsum": 1, "movsd": 1, "movvar": 1, "movmin": 1, "movmax": 1,
                             "movcov": 2, "movcorr": 2, "movbeta": 2}
# Centred windows (``cmovavg(x, 5)``: x[+2] ... x[-2]; an even n has one more lag than leads, as pandas'
# rolling(n, center=True)) are stored the same way, their leads explicit, so models see them as leads.
CENTRED: dict[str, str] = {f"c{fn}": fn for fn in _TRAILING}
# Where the current value stands in its trailing window (pymetrix.expr.functions): movzscore(x, n), its robust form
# movrzscore(x, n) (median and scaled MAD), movpctrank(x, n) (percentile rank, 0 to 100, the value itself included)
# and movquantile(x, n, q). Trailing only. movquantile keeps q after the lags, a number: WINDOW_EXTRA counts such
# trailing arguments, so movquantile(x, 3, 0.9) is Call("movquantile", (x, x[-1], x[-2], Num(0.9))).
_STANDING: dict[str, int] = {"movzscore": 1, "movrzscore": 1, "movpctrank": 1, "movquantile": 1}
WINDOW_EXTRA: dict[str, int] = {"movquantile": 1}
MOVING: dict[str, int] = {**_TRAILING, **{c: _TRAILING[fn] for c, fn in CENTRED.items()}, **_STANDING}
# Expanding windows (``cumavg(x)``: every period up to t, within each entity) cannot be written with fixed lags: like
# the group-wise functions they need series (data.eval, derived series, linear-form regressors), not model solvers.
# expzscore, exprzscore and exppctrank are the expanding forms of the standing functions.
EXPANDING: dict[str, str] = {**{"cum" + fn[3:]: fn for fn in _TRAILING},
                             **{"exp" + fn[3:]: fn for fn in _STANDING if fn not in WINDOW_EXTRA}}


def window_width(fn: str, nargs: int) -> int:
    """The window length n of a moving call to ``fn`` with ``nargs`` arguments (its lags, then any extra numbers)."""
    return (nargs - WINDOW_EXTRA.get(fn, 0)) // MOVING[fn]


def window_lead(fn: str, n: int) -> int:
    """The longest lead of an n-period window of moving function ``fn``: 0 for a trailing one, (n - 1) // 2 for a
    centred one; its arguments run from that lead down, one period at a time."""
    return (n - 1) // 2 if fn in CENTRED else 0

_PREC = {"or": -2, "and": -1, **dict.fromkeys(COMPARISONS, 0), "+": 1, "-": 1, "*": 2, "/": 2, "^": 4}


class Expr:
    """Base class for expression nodes."""

    __slots__ = ()

    def children(self) -> tuple[Expr, ...]:
        return ()

    def rebuild(self, children: tuple[Expr, ...]) -> Expr:
        return self

    def walk(self) -> Iterator[Expr]:
        """Every node of the tree, depth first: this one, then each child's subtree in order. With a stack rather than
        nested generators, which hand each node up through every level above it (quadratic in a long sum's depth)."""
        stack: list[Expr] = [self]
        while stack:
            node = stack.pop()
            yield node
            kids = node.children()
            if kids:
                stack.extend(reversed(kids))

    def map(self, fn: Callable[[Expr], Expr | None]) -> Expr:
        """Rebuild the tree; ``fn`` returns a replacement node or None to recurse."""
        out = fn(self)
        if out is not None:
            return out
        kids = self.children()
        if not kids:
            return self
        return self.rebuild(tuple(k.map(fn) for k in kids))

    def refs(self) -> frozenset[Name]:
        """Variables with their lags, e.g. ``{Name("c", 0), Name("c", -1)}``."""
        return frozenset(n for n in self.walk() if isinstance(n, Name))

    def variables(self) -> frozenset[str]:
        return frozenset(n.id for n in self.refs())

    def params(self) -> frozenset[str]:
        return frozenset(n.id for n in self.walk() if isinstance(n, Coef))

    def calls(self, fn: str) -> list[Call]:
        return [n for n in self.walk() if isinstance(n, Call) and n.fn == fn]

    def shift(self, k: int) -> Expr:
        """Lag (k < 0) or lead (k > 0) every variable in the expression."""
        if k == 0:
            return self
        rows = [n for n in self.walk() if row_function(n) or (isinstance(n, Call) and n.fn in SERIES_OPS)]
        if rows:  # they have no variable to carry the lag: year()[-1] would silently be year()
            names = ", ".join(sorted({n.fn + "()" for n in rows}))
            raise ExpressionError(f"{names} cannot be lagged, led or differenced in a formula: make it a series first "
                                  f"(s = {rows[0]}), then use s[-1] or d(s)")
        out = self.map(lambda n: Name(n.id, n.lag + k) if isinstance(n, Name) else None)
        if isinstance(self, BinOp) and self.source and isinstance(out, BinOp):  # dlog(c) -> dlog(c)[-1]
            import re

            m = re.fullmatch(r"(.*)\[([+-]\d+)\]", self.source)
            base, lag = (m.group(1), int(m.group(2)) + k) if m else (self.source, k)
            return BinOp(out.op, out.left, out.right, out.grouped or self.grouped, base if lag == 0 else f"{base}[{lag:+d}]")
        return out

    def substitute(self, values: Mapping[str, float]) -> Expr:
        """Replace parameters by numbers."""
        return self.map(
            lambda n: Num(float(values[n.id])) if isinstance(n, Coef) and n.id in values else None
        )

    def __add__(self, other: object) -> Expr:
        return add(self, lift(other))

    def __radd__(self, other: object) -> Expr:
        return add(lift(other), self)

    def __sub__(self, other: object) -> Expr:
        return sub(self, lift(other))

    def __rsub__(self, other: object) -> Expr:
        return sub(lift(other), self)

    def __mul__(self, other: object) -> Expr:
        return mul(self, lift(other))

    def __rmul__(self, other: object) -> Expr:
        return mul(lift(other), self)

    def __truediv__(self, other: object) -> Expr:
        return div(self, lift(other))

    def __rtruediv__(self, other: object) -> Expr:
        return div(lift(other), self)

    def __pow__(self, other: object) -> Expr:
        return power(self, lift(other))

    def __neg__(self) -> Expr:
        return neg(self)


@dataclass(frozen=True, slots=True)
class Num(Expr):
    """A number."""

    value: float

    def __str__(self) -> str:
        v = float(self.value)
        return str(int(v)) if v.is_integer() and abs(v) < 1e15 else repr(v)


@dataclass(frozen=True, slots=True)
class Name(Expr):
    """A variable, with its lag (negative) or lead (positive)."""

    id: str
    lag: int = 0

    def __str__(self) -> str:
        return self.id if self.lag == 0 else f"{self.id}[{self.lag:+d}]"


@dataclass(frozen=True, slots=True)
class Level(Expr):
    """The grouping in a group-wise function: an axis (``country``, ``time``) or a series of categories."""

    id: str

    def __str__(self) -> str:
        return self.id


@dataclass(frozen=True, slots=True)
class Text(Level):
    """A date written in quotes, the argument of an intervention function: ``pulse("2024Q1")``. A ``Level``, so
    nothing that reads series or compiles expressions mistakes it for a variable."""

    def __str__(self) -> str:
        return f'"{self.id}"'


def is_intervention(node: Expr) -> bool:
    """Whether ``node`` is an intervention regressor: ``pulse("2024Q1")``, ``step("2024Q1")`` (not ``step(x)``), ..."""
    if not isinstance(node, Call):
        return False
    return node.fn in INTERVENTIONS or (node.fn == "step" and bool(node.args) and isinstance(node.args[0], Text))


def row_function(node: Expr) -> bool:
    """Whether ``node`` is a function of the data's rows (``DATA_ONLY``, or ``step`` of a date)."""
    return isinstance(node, Call) and (node.fn in DATA_ONLY or is_intervention(node))


@dataclass(frozen=True, slots=True)
class Coef(Expr):
    """A parameter (coefficient)."""

    id: str

    def __str__(self) -> str:
        return self.id


@dataclass(frozen=True, slots=True)
class Neg(Expr):
    """A negation: ``-operand``."""

    operand: Expr

    def children(self) -> tuple[Expr, ...]:
        return (self.operand,)

    def rebuild(self, children: tuple[Expr, ...]) -> Expr:
        return Neg(children[0])

    def __str__(self) -> str:
        return f"-{_wrap(self.operand, 3)}"


@dataclass(frozen=True, slots=True)
class BinOp(Expr):
    """A binary operation: ``left op right`` (``+``, ``-``, ``*``, ``/``, ``^``, comparisons)."""

    op: str
    left: Expr
    right: Expr
    # One term in a linear-form equation, not split at its + or -: written in parentheses,
    # or expanded from d(), dlog() or pch(), whose text ``source`` keeps for labels.
    grouped: bool = field(default=False, compare=False)
    source: str = field(default="", compare=False)

    def children(self) -> tuple[Expr, ...]:
        return (self.left, self.right)

    def rebuild(self, children: tuple[Expr, ...]) -> Expr:
        same = children == (self.left, self.right)
        return BinOp(self.op, children[0], children[1], self.grouped, self.source if same else "")

    def __str__(self) -> str:
        if self.source:
            return self.source
        p = _PREC[self.op]
        if self.op == "^":
            return f"{_wrap(self.left, p + 1)}^{_wrap(self.right, p)}"
        left = _wrap(self.left, p)
        right = _wrap(self.right, p + (self.op in "-/"))
        sep = f" {self.op} " if self.op in ("+", "-") or self.op in COMPARISONS or self.op in LOGICAL else self.op
        return f"{left}{sep}{right}"


@dataclass(frozen=True, slots=True)
class Call(Expr):
    """A function applied to arguments: ``log(y)``, ``max(a, b)``."""

    fn: str
    args: tuple[Expr, ...]

    def children(self) -> tuple[Expr, ...]:
        return self.args

    def rebuild(self, children: tuple[Expr, ...]) -> Expr:
        return Call(self.fn, children)

    def __str__(self) -> str:
        if self.fn in MOVING:  # written with its window, not its lags: movavg(x, 4)
            k = MOVING[self.fn]
            n = window_width(self.fn, len(self.args))
            at = window_lead(self.fn, n)  # the argument without a lead or lag
            extra = [str(a) for a in self.args[k * n:]]  # movquantile's q
            return f"{self.fn}({', '.join([*(str(self.args[i * n + at]) for i in range(k)), str(n), *extra])})"
        if self.fn == NA and not self.args:
            return NA
        if self.fn in RANDOM and self.args:  # the defaults left out, the seed by name: normrnd(seed=7)
            *params, seed = self.args
            defaults = RANDOM[self.fn]
            while params and params[-1] == Num(defaults[len(params) - 1]):
                params.pop()
            return f"{self.fn}({', '.join([*(str(a) for a in params), f'seed={seed}'])})"
        if self.fn == "C" and len(self.args) == 2:  # the reference level by name: C(region, base="north")
            return f"C({self.args[0]}, base={self.args[1]})"
        if self.fn == "temporary" and len(self.args) == 2:
            return f"temporary({self.args[0]}, decay={self.args[1]})"
        if self.fn in ELEMENTWISE and len(self.args) == 2 and isinstance(self.args[1], Level):
            return f"{self.fn}({self.args[0]}, by={self.args[1]})"  # max(y, country) would mean the larger of the two
        return f"{self.fn}({', '.join(str(a) for a in self.args)})"

    @property
    def elementwise(self) -> bool:
        """``max(a, b)`` or ``min(a, b)`` period by period (not a group-wise statistic)."""
        return self.fn in ELEMENTWISE and len(self.args) == 2 and not isinstance(self.args[1], Level)


def missing_test(node: BinOp) -> tuple[Expr, bool] | None:
    """``(x, True)`` for ``x == na`` (or ``na == x``), ``(x, False)`` for ``x != na``; None for anything else."""
    if node.op not in ("==", "!="):
        return None
    for this, other in ((node.right, node.left), (node.left, node.right)):
        if isinstance(this, Call) and this.fn == NA and not this.args:
            return other, node.op == "=="
    return None


def _prec(e: Expr) -> int:
    if isinstance(e, BinOp):
        return _PREC[e.op]
    if isinstance(e, Neg) or (isinstance(e, Num) and e.value < 0):
        return 3
    return 5


def _wrap(e: Expr, p: int) -> str:
    s = str(e)
    return f"({s})" if _prec(e) < p else s


# Constructors that fold constants; used when building expressions in code
# (derivatives, linear-form equations). The parser keeps the user's structure.


def lift(v: object) -> Expr:
    return v if isinstance(v, Expr) else Num(float(v))  # type: ignore[arg-type]


def _is(e: Expr, v: float) -> bool:
    return isinstance(e, Num) and e.value == v


def add(a: Expr, b: Expr) -> Expr:
    if _is(a, 0):
        return b
    if _is(b, 0):
        return a
    if isinstance(a, Num) and isinstance(b, Num):
        return Num(a.value + b.value)
    return BinOp("+", a, b)


def sub(a: Expr, b: Expr) -> Expr:
    if _is(b, 0):
        return a
    if _is(a, 0):
        return neg(b)
    if isinstance(a, Num) and isinstance(b, Num):
        return Num(a.value - b.value)
    return BinOp("-", a, b)


def mul(a: Expr, b: Expr) -> Expr:
    if _is(a, 0) or _is(b, 0):
        return Num(0.0)
    if _is(a, 1):
        return b
    if _is(b, 1):
        return a
    if isinstance(a, Num) and isinstance(b, Num):
        return Num(a.value * b.value)
    return BinOp("*", a, b)


def div(a: Expr, b: Expr) -> Expr:
    if _is(a, 0):
        return Num(0.0)
    if _is(b, 1):
        return a
    if isinstance(a, Num) and isinstance(b, Num) and b.value != 0:
        return Num(a.value / b.value)
    return BinOp("/", a, b)


def power(a: Expr, b: Expr) -> Expr:
    if _is(b, 0):
        return Num(1.0)
    if _is(b, 1):
        return a
    if isinstance(a, Num) and isinstance(b, Num):
        return Num(a.value**b.value)
    return BinOp("^", a, b)


def neg(a: Expr) -> Expr:
    if isinstance(a, Num):
        return Num(-a.value)
    if isinstance(a, Neg):
        return a.operand
    return Neg(a)
