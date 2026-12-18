"""Parser for expressions and equations.

Grammar (lowest to highest precedence)::

    equation := expr ("~" | "=") expr
    expr     := and_ ("or" and_)*                       # conditions: 1 where true, 0 where false
    and_     := not_ ("and" not_)*
    not_     := "not" not_ | compare
    compare  := sum (("<" | "<=" | ">" | ">=" | "==" | "!=") sum)?
    sum      := term (("+" | "-") term)*
    term     := unary (("*" | "/") unary)*
    unary    := "-" unary | power
    power    := postfix ("^" unary)?          # "**" is accepted for "^"
    postfix  := atom ("[" signed-integer "]")*  # x[-1] lags, x[+1] leads
    atom     := number | name | name "(" args ")" | "(" expr ")" | "\"" date "\""   # a date only in pulse("2024Q1") etc.
    args     := arg ("," arg)*        arg := expr | "by" "=" name | "seed" "=" integer | "decay" "=" number   # by= groups; seed= seeds draws
              | "base" "=" (string | number)                                      # C(g, base="b"): the reference level

Names listed in ``params`` become parameters (``Coef``); every other name is
a variable. ``d``, ``dlog`` and ``pch`` are expanded into primitive
operations so that all lags are explicit in the tree; moving-window
functions (``movavg(x, 4)``) keep every lag of their window as an argument.
Distribution functions (``normcdf(x)``, ``tinv(p, df)``) take their
parameters as further arguments (see ``pymetrix.expr.functions``). ``na``
without brackets is the missing value; random draws take ``seed=``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from .functions import DISTRIBUTIONS, SPECIAL, arity, signature
from .nodes import (CALENDAR, CENTRED, CHOICES, COMPARISONS, ELEMENTWISE, EXPANDING, GROUPWISE, LOGICAL, MARKERS, MOVING, NA,
                    INTERVENTIONS, PRIMITIVES, RANDOM, SERIES_OP_INPUTS, SERIES_OPS, BinOp, Call, Coef, Expr, ExpressionError, Level, Name, Neg, Num, Text,
                    window_lead)

_TOKEN = re.compile(
    r"""
    (?P<ws>\s+)
  | (?P<num>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][-+]?\d+)?)
  | (?P<name>[^\W\d]\w*)            # letters, digits and _, not starting with a digit: α and β too
  | (?P<op>==|!=|<=|>=|\*\*|[-+*/^()\[\],=~<>])
  | (?P<str>"[^"\n]*"|'[^'\n]*')    # a date, in an intervention: pulse("2024Q1")
    """,
    re.VERBOSE,
)

_FUNCTIONS = sorted(PRIMITIVES | MARKERS | GROUPWISE | {"d", "dlog", "pch"} | set(DISTRIBUTIONS) | SPECIAL | set(MOVING) | set(EXPANDING)
                    | set(CHOICES) | CALENDAR | set(RANDOM) | set(INTERVENTIONS) | set(SERIES_OPS))
_INTERVENTION_SHAPES = {"pulse": 'pulse("2024Q1")', "ramp": 'ramp("2024Q1") or ramp("2024Q1", "2024Q4")',
                        "temporary": 'temporary("2024Q1", decay=0.7)', "seasonal_pulse": 'seasonal_pulse("2024Q1")'}

# other packages' names for functions pymetrix spells differently: the hint after "unknown function"
_OTHER_NAMES = {"diff": "d(x) (the first difference; d(x, 2) the second; x - x[-4] over four periods)", "ln": "log(x)",
                "lag": "x[-1] (the lag of x)", "lead": "x[1] (the lead of x)", "pct_change": "pch(x)", "pchange": "pch(x)",
                "growth": "pch(x) or dlog(x)", "std": "sd(x)", "stdev": "sd(x)", "avg": "mean(x)", "average": "mean(x)",
                "mavg": "movavg(x, n)", "movav": "movavg(x, n)", "rolling_mean": "movavg(x, n)", "cumprod": "exp(cumsum(log(x)))",
                "power": "x^n", "pow": "x^n", "sqr": "x^2",
                "ceiling": "ceil(x)", "if": "iif(condition, a, b)", "ifelse": "iif(condition, a, b)",
                "isnan": "isna(x)", "isnull": "isna(x)", "ismissing": "isna(x)", "nan": "na (the missing value)",
                "coalesce": "fillna(x, v)", "nan_to": "fillna(x, v)", "randn": "normrnd(seed=1)", "rand": "unifrnd(seed=1)",
                "rnorm": "normrnd(seed=1)", "runif": "unifrnd(seed=1)", "obsid": "obsnum()"}


def _suggestion(fn: str) -> str:
    """A hint for a function name pymetrix does not know: another package's name for one it has, or a close spelling."""
    if fn.lower() in _OTHER_NAMES:
        return f": did you mean {_OTHER_NAMES[fn.lower()]}?"
    import difflib

    close = difflib.get_close_matches(fn, _FUNCTIONS, n=1, cutoff=0.75)
    return f": did you mean {close[0]}()?" if close else ""

def _whole(e: Expr) -> bool:
    """A whole number, or minus one: the lag in EViews' ``x(-1)``."""
    if isinstance(e, Neg):
        e = e.operand
    return isinstance(e, Num) and float(e.value).is_integer()


Token = tuple[str, str, int]  # kind, text, position


_STATA_OPERATORS = {"L": "x[-1]", "F": "x[1]", "D": "d(x)", "S": "x - x[-1]"}


def _foreign(text: str, pos: int) -> str:
    """A hint for a character pymetrix's formulas do not use, when it is another package's syntax: R's ``a:b``,
    Stata's ``L.x``, ``i.g`` and ``a#b``, NumPy's ``np.log``."""
    char = text[pos]
    word = re.search(r"([A-Za-z_]\w*)$", text[:pos])
    before = word.group(1) if word else ""
    if char == ":":
        return ("; a:b is R's interaction: write a*b, the product (with a + b for the main effects); a span of "
                "periods is written in quotes, \"2000Q1:2019Q4\"")
    if char == "#":
        return "; a#b is Stata's interaction: write a*b, the product (with a + b for the main effects)"
    if char == "." and before in ("np", "numpy", "math", "scipy", "pd"):
        return f"; write pymetrix's functions without {before}.: log(x), exp(x), sqrt(x), abs(x)"
    if char == "." and before in ("i", "ib"):
        return "; i.g is Stata's factor variable: write C(g) for dummies of its levels (C(g, base=2) to choose the base)"
    if char == "." and before == "c":
        return "; c.x is Stata's continuous variable: write x"
    stata = re.fullmatch(r"([LFDS])(\d*)", before)
    if char == "." and stata:
        kind, n = stata.group(1), stata.group(2) or "1"
        shown = {"L": f"x[-{n}]", "F": f"x[{n}]"}.get(kind, _STATA_OPERATORS[kind])
        return f"; {before}.x is Stata's time-series operator: write {shown}"
    return ""


def _tokenize(text: str) -> list[Token]:
    tokens: list[Token] = []
    pos = 0
    while pos < len(text):
        m = _TOKEN.match(text, pos)
        if m is None:
            raise ExpressionError(f"unexpected character {text[pos]!r} at position {pos} in {text!r}{_foreign(text, pos)}")
        kind = m.lastgroup or ""
        if kind != "ws":
            value = m.group(kind)
            tokens.append((kind, "^" if value == "**" else value, pos))
        pos = m.end()
    tokens.append(("end", "", len(text)))
    return tokens


class _Parser:
    def __init__(self, text: str, params: Iterable[str]):
        self.text = text
        self.params = frozenset(params)
        self.tokens = _tokenize(text)
        self.i = 0

    def peek(self) -> Token:
        return self.tokens[self.i]

    def next(self) -> Token:
        tok = self.tokens[self.i]
        self.i += 1
        return tok

    def at(self, op: str) -> bool:
        kind, value, _ = self.peek()
        return kind == "op" and value == op

    def expect(self, op: str) -> None:
        tok = self.next()
        if tok[0] != "op" or tok[1] != op:
            self.error(f"expected {op!r}", tok)

    def error(self, msg: str, tok: Token | None = None) -> None:
        tok = tok or self.peek()
        raise ExpressionError(f"{msg} at position {tok[2]} in {self.text!r}")

    def expect_end(self) -> None:
        if self.peek()[0] != "end":
            self.error(f"unexpected {self.peek()[1]!r}")

    # grammar

    def keyword(self, word: str) -> bool:
        kind, value, _ = self.peek()
        return kind == "name" and value == word

    def expression(self) -> Expr:
        node = self.conjunction()
        while self.keyword("or"):
            self.next()
            node = BinOp("or", node, self.conjunction())
        return node

    def conjunction(self) -> Expr:
        node = self.negation()
        while self.keyword("and"):
            self.next()
            node = BinOp("and", node, self.negation())
        return node

    def negation(self) -> Expr:
        if self.keyword("not") and not (self.i + 1 < len(self.tokens) and self.tokens[self.i + 1][:2] == ("op", "(")):
            self.next()
            return Call("not", (self.negation(),))
        return self.comparison()

    def comparison(self) -> Expr:
        node = self.additive()
        kind, value, _ = self.peek()
        if kind == "op" and value in COMPARISONS:
            self.next()
            node = BinOp(value, node, self.additive())
            kind, value, _ = self.peek()
            if kind == "op" and value in COMPARISONS:
                self.error("join comparisons with 'and', as in (a < b) and (b < c)")
        return node

    def additive(self) -> Expr:
        node = self.term()
        while self.at("+") or self.at("-"):
            op = self.next()[1]
            node = BinOp(op, node, self.term())
        return node

    def term(self) -> Expr:
        node = self.unary()
        while self.at("*") or self.at("/"):
            op = self.next()[1]
            node = BinOp(op, node, self.unary())
        return node

    def unary(self) -> Expr:
        if self.at("-"):
            self.next()
            return Neg(self.unary())
        if self.at("+"):
            self.next()
            return self.unary()
        return self.power()

    def power(self) -> Expr:
        base = self.postfix()
        if self.at("^"):
            self.next()
            return BinOp("^", base, self.unary())
        return base

    def postfix(self) -> Expr:
        node = self.atom()
        while self.at("["):
            open_tok = self.next()
            sign = 1
            if self.at("-") or self.at("+"):
                sign = -1 if self.next()[1] == "-" else 1
            tok = self.next()
            if tok[0] != "num" or not tok[1].isdigit():
                self.error("a lag must be an integer, as in x[-1]", tok)
            self.expect("]")
            if node.params():
                self.error("parameters cannot be lagged", open_tok)
            node = node.shift(sign * int(tok[1]))
        return node

    def atom(self) -> Expr:
        tok = self.next()
        kind, value, _ = tok
        if kind == "num":
            return Num(float(value))
        if kind == "name" and value in LOGICAL:
            self.error(f"'{value}' joins two conditions, as in (u > 5) {value} (infl > 2)", tok)
        if kind == "name":
            if self.at("("):
                self.next()
                args: list[Expr] = []
                by: Name | None = None
                seed: int | None = None
                base: Expr | None = None
                if not self.at(")"):
                    while True:
                        if self.peek_keyword("base"):
                            if value != "C":
                                self.error(f"{value}() does not take base=; base= is the reference level of a categorical "
                                           'term, as in C(region, base="north")', tok)
                            self.next()
                            self.next()
                            base = self.base_level(tok)
                        elif self.peek_keyword("seed"):
                            self.next()
                            self.next()
                            given = self.next()
                            if given[0] != "num" or not given[1].isdigit():
                                self.error("seed= takes a whole number, e.g. seed=1", given)
                            seed = int(given[1])
                        elif self.peek_keyword("by"):
                            self.next()
                            self.next()
                            group = self.expression()
                            if not isinstance(group, Name) or group.lag != 0:
                                self.error("by= takes an axis or a series name, e.g. by=country", tok)
                            by = group  # type: ignore[assignment]
                        elif self.peek_keyword("decay"):
                            if value != "temporary":
                                self.error(f"{value}() does not take decay=; decay= is the rate of a temporary effect, as in "
                                           'temporary("2024Q1", decay=0.7)', tok)
                            self.next()
                            self.next()
                            args.append(self.expression())
                        elif self.peek()[0] == "str" and self.tokens[self.i + 1][:2] in (("op", ","), ("op", ")")):
                            args.append(Text(self.next()[1][1:-1].strip()))
                        else:
                            args.append(self.expression())
                        if not self.at(","):
                            break
                        self.next()
                self.expect(")")
                if value in SERIES_OPS and by is None and seed is None and base is None:
                    return self.series_op(value, args, tok)
                if any(isinstance(a, Text) for a in args):
                    return self.intervention(value, args, tok)
                if seed is not None and value not in RANDOM:
                    self.error(f"{value}() does not take seed=; seed= seeds random draws, as in normrnd(seed=1)", tok)
                if value in RANDOM:
                    return self.random(value, args, seed, tok)
                if base is not None:
                    if len(args) != 1 or not isinstance(args[0], Name) or args[0].lag != 0:
                        self.error('C() takes one variable name and, optionally, its reference level: C(region, base="north")', tok)
                    return Call("C", (args[0], base))
                return self.call(value, args, tok, by)
            if value == NA and value not in self.params:
                return Call(NA, ())
            return Coef(value) if value in self.params else Name(value)
        if kind == "op" and value == "(":
            node = self.expression()
            self.expect(")")
            return BinOp(node.op, node.left, node.right, grouped=True) if isinstance(node, BinOp) else node
        if kind == "str":
            self.error(f"a date in quotes ({value}) is the argument of an intervention, as in pulse({value}), step({value}) "
                       f"or temporary({value}, decay=0.7)", tok)
        self.error("expected a number, a name or '('", tok)
        raise AssertionError  # unreachable

    def intervention(self, fn: str, args: list[Expr], tok: Token) -> Expr:
        """``pulse("2024Q1")``, ``step("2024Q1")``, ``ramp(start[, end])``, ``temporary(date, decay=d)``,
        ``seasonal_pulse(date)``: a date in quotes first (and ``ramp``'s end), then ``temporary``'s decay, a number."""
        if fn == "step":
            low, high = 1, 1
        elif fn in INTERVENTIONS:
            low, high = INTERVENTIONS[fn]
        else:
            self.error(f"{fn}() does not take a date in quotes; the interventions do: "
                       + ", ".join([*_INTERVENTION_SHAPES.values(), 'step("2024Q1")']), tok)
            raise AssertionError  # unreachable
        shape = 'step("2024Q1"), 1 from that period on' if fn == "step" else _INTERVENTION_SHAPES[fn]
        if not low <= len(args) <= high or not isinstance(args[0], Text):
            self.error(f"{fn}() takes {shape}", tok)
        dates = [a for a in args if isinstance(a, Text)]
        if fn == "temporary":
            decay = args[1]
            decay = Num(-decay.operand.value) if isinstance(decay, Neg) and isinstance(decay.operand, Num) else decay
            if not isinstance(decay, Num) or not -1 <= decay.value <= 1:
                self.error("temporary(date, decay=d): the decay d is a number from -1 to 1 (0.7: the effect falls by 30% "
                           "a period)", tok)
            return Call(fn, (args[0], decay))
        if len(dates) != len(args):
            self.error(f"{fn}() takes {shape}", tok)
        for d in dates:
            if not d.id:
                self.error(f"{fn}(): the date in quotes is empty", tok)
        return Call(fn, tuple(args))

    def series_op(self, fn: str, args: list[Expr], tok: Token) -> Expr:
        """``rebase(x, base[, value])``, ``splice(old, new[, at][, "difference"][, "forward"])``,
        ``deflate(nominal, price[, base[, value]])``, ``implicit_deflator(nominal, real[, value])``: the series first, then a base or overlap (a year, or a period or
        span in quotes) and numbers (a value) or words in quotes (splice's method and direction)."""
        shapes = {"rebase": 'rebase(x, 2020), rebase(x, "2020Q1", 1) or rebase(x, "2019:2021")',
                  "splice": 'splice(old, new), splice(old, new, "2015Q1") or splice(old, new, "2015", "difference", "forward")',
                  "deflate": 'deflate(nominal, price) or deflate(nominal, price, 2020)',
                  "implicit_deflator": "implicit_deflator(nominal, real) or implicit_deflator(nominal, real, 1)"}
        low, high = SERIES_OPS[fn]
        k = SERIES_OP_INPUTS[fn]
        if not low <= len(args) <= high or any(isinstance(a, Text) for a in args[:k]):
            self.error(f"{fn}() takes {shapes[fn]}", tok)
        out = list(args[:k])
        for i, a in enumerate(args[k:]):
            a = Num(-a.operand.value) if isinstance(a, Neg) and isinstance(a.operand, Num) else a
            is_value = (fn in ("rebase", "deflate") and i == 1) or fn == "implicit_deflator"
            if is_value and not isinstance(a, Num):
                self.error(f"{fn}(): the value at the base is a number, as in {shapes[fn]}", tok)
            if not is_value:
                if isinstance(a, Num) and not float(a.value).is_integer():
                    self.error(f"{fn}(): a base or overlap is a year (2020) or a period in quotes (\"2020Q1\", \"2019:2021\")", tok)
                if not isinstance(a, (Num, Text)):
                    self.error(f"{fn}(): after the series come a period (2020, or \"2020Q1\" in quotes) and options, as in {shapes[fn]}", tok)
                if isinstance(a, Text) and not a.id:
                    self.error(f"{fn}(): the period in quotes is empty", tok)
            out.append(a)
        return Call(fn, tuple(out))

    def random(self, fn: str, args: list[Expr], seed: int | None, tok: Token) -> Expr:
        """``normrnd(mu, sigma, seed=s)``, ``unifrnd(a, b, seed=s)``: stored with the defaults filled in and the seed last."""
        names = "mu = 0, sigma = 1" if fn == "normrnd" else "a = 0, b = 1"
        if len(args) > 2:
            self.error(f"{fn}() takes at most two parameters and the seed: {fn}({names}, seed=1)", tok)
        if seed is None:
            self.error(f"{fn}() needs seed=, as in {fn}(seed=1): seeded, a formula gives the same draws each time it is "
                       "computed and when the session is replayed", tok)
        full = list(args) + [Num(d) for d in RANDOM[fn][len(args):]]
        return Call(fn, (*full, Num(float(seed))))

    def base_level(self, tok: Token) -> Expr:
        """``C(g, base=...)``'s reference level: a level in quotes (``"north"``, kept as a ``Text``) or a number
        (``2``, ``-1``, kept as a ``Num``)."""
        if self.peek()[0] == "str":
            return Text(self.next()[1][1:-1])
        level = self.unary()
        if isinstance(level, Neg) and isinstance(level.operand, Num):
            level = Num(-level.operand.value)
        if not isinstance(level, Num):
            self.error('base= takes a level in quotes or a number, as in C(region, base="north") or C(size, base=2)', tok)
        return level

    def peek_keyword(self, word: str) -> bool:
        """The next tokens are ``word =`` (a keyword argument)."""
        here = self.tokens[self.i]
        nxt = self.tokens[self.i + 1] if self.i + 1 < len(self.tokens) else None
        return bool(nxt and here[0] == "name" and here[1] == word and nxt[0] == "op" and nxt[1] == "=")

    def call(self, fn: str, args: list[Expr], tok: Token, by: Name | None = None) -> Expr:
        if by is not None and fn not in GROUPWISE:
            self.error(f"{fn}() does not take by=; by= groups a group-wise function such as mean(y, by=country)", tok)
        if fn in ELEMENTWISE and len(args) >= 2:
            if by is not None:
                self.error(f"{fn}(a, b, ...) is period by period; for each group's {fn} of a series write {fn}(y, by=country)", tok)
            node = Call(fn, (args[0], args[1]))
            for more in args[2:]:
                node = Call(fn, (node, more))  # max(a, b, c) = max(max(a, b), c)
            return node
        if fn in PRIMITIVES:
            if len(args) != 1:
                self.error(f"{fn}() takes one argument", tok)
            return Call(fn, (args[0],))
        if fn in CHOICES:
            low, high = CHOICES[fn]
            shape = {"round": "round(x) or round(x, n), n decimals", "fillna": "fillna(x, v), v where x is missing",
                     "iif": "iif(condition, a, b), a where the condition holds, b where not"}[fn]
            if not low <= len(args) <= high:
                self.error(f"{fn}() takes {low if low == high else f'{low} or {high}'} arguments: {shape}", tok)
            if fn == "round" and len(args) == 2:
                n = args[1]
                n = Num(-n.operand.value) if isinstance(n, Neg) and isinstance(n.operand, Num) else n
                if not (isinstance(n, Num) and float(n.value).is_integer()):
                    self.error("round(x, n): n, the number of decimals, is a whole number (negative rounds to tens, hundreds...)", tok)
                return Call(fn, (args[0], n))
            return Call(fn, tuple(args))
        if fn in CALENDAR:
            if args:
                self.error(f"{fn}() takes no arguments: it comes from the data's time axis", tok)
            return Call(fn, ())
        if fn in ("d", "dlog"):
            if len(args) not in (1, 2):
                self.error(f"{fn}() takes one or two arguments", tok)
            n = self.order(args, tok)
            x = args[0] if fn == "d" else Call("log", (args[0],))
            for _ in range(n):
                x = BinOp("-", x, x.shift(-1))
            text = f"{fn}({args[0]})" if n == 1 else f"{fn}({args[0]}, {n})"
            return BinOp(x.op, x.left, x.right, grouped=True, source=text)  # type: ignore[attr-defined]
        if fn == "pch":
            if len(args) != 1:
                self.error("pch() takes one argument", tok)
            x = args[0]
            return BinOp("*", Num(100.0), BinOp("-", BinOp("/", x, x.shift(-1)), Num(1.0)), grouped=True, source=f"pch({x})")
        if fn == "kmeans":
            if len(args) not in (2, 3) or (by is not None and len(args) != 2):
                self.error("kmeans() takes a series, the number of clusters and, optionally, what to group by: "
                           "kmeans(x, 3, country) or kmeans(x, 3, by=country)", tok)
            clusters = args[1]
            if not (isinstance(clusters, Num) and float(clusters.value).is_integer() and clusters.value >= 2):
                self.error("kmeans(x, k, ...): k, the number of clusters, is a whole number of at least 2", tok)
            group = Level(by.id) if by is not None else None
            if len(args) == 3:
                named = args[2]
                if not isinstance(named, Name) or named.lag != 0:
                    self.error(f"kmeans(): group by an axis or a series name, e.g. kmeans({args[0]}, {clusters}, country)", tok)
                group = Level(named.id)  # type: ignore[attr-defined]
            return Call(fn, (args[0], clusters) if group is None else (args[0], clusters, group))
        if fn in GROUPWISE:
            if len(args) not in (1, 2) or (by is not None and len(args) != 1):
                self.error(f"{fn}() takes a series and, optionally, what to group by: {fn}(y, by=country)", tok)
            if by is not None:
                return Call(fn, (args[0], Level(by.id)))
            if len(args) == 2:
                if not isinstance(args[1], Name) or args[1].lag != 0:
                    self.error(f"{fn}(): group by an axis or a series name, e.g. {fn}({args[0]}, country)", tok)
                return Call(fn, (args[0], Level(args[1].id)))  # type: ignore[union-attr]
            return Call(fn, (args[0],))
        if fn in DISTRIBUTIONS or fn in SPECIAL:
            low, high = arity(fn)
            if not low <= len(args) <= high:
                self.error(f"{fn}() takes {low if low == high else f'{low} to {high}'} argument{'s' * (high > 1)}: {signature(fn)}", tok)
            return Call(fn, tuple(args))
        if fn == "movquantile":
            if len(args) != 3:
                self.error("movquantile() takes a series, the window length and the quantile: movquantile(x, 20, 0.9)", tok)
            q = args[2]
            if not (isinstance(q, Num) and 0 <= q.value <= 1):
                self.error("movquantile(): the quantile is a number from 0 to 1, as in movquantile(x, 20, 0.9)", tok)
            args, extra = args[:2], (q,)
        else:
            extra = ()
        if fn in MOVING:
            k = MOVING[fn]
            if len(args) != k + 1:
                self.error(f"{fn}() takes {'two series' if k == 2 else 'a series'} and the window length: "
                           f"{fn}({'x, y' if k == 2 else 'x'}, 4)", tok)
            n = args[-1]
            least = 1 if CENTRED.get(fn, fn) in ("movavg", "movsum", "movmin", "movmax", "movquantile") else 2
            if not (isinstance(n, Num) and float(n.value).is_integer() and n.value >= least):
                self.error(f"{fn}(): the window length must be an integer of at least {least}", tok)
            width = int(n.value)  # type: ignore[union-attr]
            if width > 1000:
                self.error(f"{fn}(): a window of at most 1000 periods", tok)
            lead = window_lead(fn, width)
            return Call(fn, tuple(s.shift(lead - j) for s in args[:k] for j in range(width)) + extra)
        if fn in EXPANDING:
            k = MOVING[EXPANDING[fn]]
            if len(args) != k:
                self.error(f"{fn}() takes {'two series' if k == 2 else 'a series'} (every period up to t): "
                           f"{fn}({'x, y' if k == 2 else 'x'})", tok)
            return Call(fn, tuple(args))
        if fn == "seasonal":
            if args:
                self.error("seasonal() takes no arguments: its dummies come from the data's time axis", tok)
            return Call(fn, ())
        if fn in MARKERS:
            if len(args) != 1 or not isinstance(args[0], Name) or args[0].lag != 0:
                self.error(f"{fn}() takes one variable name", tok)
            return Call(fn, (args[0],))
        if fn in INTERVENTIONS:
            self.error(f"{fn}() takes a date in quotes: {_INTERVENTION_SHAPES[fn]}", tok)
        if fn == "I" and len(args) == 1:
            self.error(f"I() is R's and patsy's 'as is', which pymetrix does not need: write {args[0]} itself", tok)
        if fn not in _OTHER_NAMES and len(args) == 1 and _whole(args[0]):
            lag = args[0]
            self.error(f"{fn}({lag}) is EViews' lag or lead: write {fn}[{lag}] (square brackets)", tok)
        hint = _suggestion(fn)  # a likely name: that alone (the list of every function buried it in an error box)
        self.error(f"unknown function {fn!r}{hint}" if hint else f"unknown function {fn!r} (known: {', '.join(_FUNCTIONS)})", tok)
        raise AssertionError  # unreachable

    def order(self, args: list[Expr], tok: Token) -> int:
        if len(args) == 1:
            return 1
        n = args[1]
        if not (isinstance(n, Num) and n.value.is_integer() and n.value >= 1):
            self.error("the difference order must be a positive integer", tok)
        return int(n.value)  # type: ignore[union-attr]


def parse_expression(text: str, params: Iterable[str] = ()) -> Expr:
    """Parse an expression such as ``"dlog(y) - 0.5*x[-1]"``."""
    p = _Parser(text, params)
    node = p.expression()
    if p.at("~") or p.at("="):
        p.error("this is an equation; an expression was expected")
    p.expect_end()
    return node


def parse_equation(text: str, params: Iterable[str] = ()) -> tuple[Expr, str, Expr]:
    """Parse ``lhs ~ rhs`` (stochastic) or ``lhs = rhs`` (identity)."""
    p = _Parser(text, params)
    lhs = p.expression()
    tok = p.next()
    if tok[0] != "op" or tok[1] not in ("~", "="):
        raise ExpressionError(
            f"{text!r} is not an equation: separate the two sides with '~' for an estimated "
            "equation (e.g. 'c ~ y + c[-1]') or '=' for an identity (e.g. 'y = c + i + g')"
        )
    rhs = p.expression()
    p.expect_end()
    return lhs, tok[1], rhs
