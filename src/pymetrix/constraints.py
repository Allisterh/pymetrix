"""Linear constraints on series, for reconciliation: ``G y = g``, each row hard or soft, labelled and traceable.

    c = Constraints.from_identities(quarterly, "gdp = cons + inv + gov + x - m", low=annual)
    c = c.soft({"gdp": 0.5})       # gdp's annual values become G y = g + e, e with standard deviation 0.5
    c.report()                     # rows, rank, redundant rows, contradictions, series no row touches
    rec = reconcile(quarterly, constraints=c, fixed="gov")

``y`` stacks the series one after another, each over the same periods (``index``): ``y = (y_1', ..., y_k')'``. Each
row has a label (``gdp = cons + inv + gov + x - m [2020Q1]``), a group (the identity as written, or the series whose
low-frequency values it imposes) and a standard deviation: 0 for a hard row (met exactly), above 0 for a soft one
(``G y = g + e``, ``e`` with that standard deviation, independent across rows).

Identities are linear: series names, numbers, ``+``, ``-``, a number times a series and a series divided by a number
(``gdp = cons + inv + gov + x - m + sd``, ``total = 0.5 * a + b / 4``). Lags, functions and products of series are
refused. Chain-linked volumes do not add up, so an identity adding chained-volume series (``Variable.prices`` is
``chained``) is refused: reconcile at current or previous-year prices, then chain.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .errors import DataError, NotFoundError, SpecificationError
from .output import Table
from typing import ClassVar

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["Constraints"]


def _linear(node: Any, text: str) -> tuple[dict[str, float], float]:
    """A linear expression's coefficients by series name and its constant."""
    from .expr import BinOp, Name, Neg, Num

    def scalar(e: Any) -> float | None:
        if isinstance(e, Num):
            return float(e.value)
        if isinstance(e, Neg):
            v = scalar(e.operand)
            return None if v is None else -v
        if isinstance(e, BinOp) and e.op in ("+", "-", "*", "/"):
            a, b = scalar(e.left), scalar(e.right)
            if a is None or b is None:
                return None
            return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[e.op]
        return None

    def walk(e: Any, sign: float) -> tuple[dict[str, float], float]:
        v = scalar(e)
        if v is not None:
            return {}, sign * v
        if isinstance(e, Name):
            if e.lag:
                raise SpecificationError(f"{text!r}: an identity links values of the same period; {e.id}[{e.lag}] is a lag")
            return {e.id: sign}, 0.0
        if isinstance(e, Neg):
            return walk(e.operand, -sign)
        if isinstance(e, BinOp) and e.op in ("+", "-"):
            a, ca = walk(e.left, sign)
            b, cb = walk(e.right, sign if e.op == "+" else -sign)
            for k, x in b.items():
                a[k] = a.get(k, 0.0) + x
            return a, ca + cb
        if isinstance(e, BinOp) and e.op == "*":
            for num, other in ((e.left, e.right), (e.right, e.left)):
                s = scalar(num)
                if s is not None:
                    return walk(other, sign * s)
        if isinstance(e, BinOp) and e.op == "/":
            s = scalar(e.right)
            if s is not None and s != 0:
                return walk(e.left, sign / s)
        raise SpecificationError(f"{text!r} is not linear: an identity adds series, each times a number "
                                 f"(e.g. 'gdp = cons + inv + gov + x - m'); {e} is not allowed")

    return walk(node, 1.0)


def _identity(text: str) -> tuple[dict[str, float], float]:
    """``lhs = rhs`` as coefficients and a constant with ``sum coef * y + constant = 0``."""
    from .expr import ExpressionError, parse_equation

    try:
        lhs, op, rhs = parse_equation(text)
    except ExpressionError as e:
        raise SpecificationError(f"{text!r}: {e}") from None
    if op != "=":
        raise SpecificationError(f"{text!r} is an estimated equation; an identity uses '=' (e.g. 'gdp = cons + inv')")
    a, ca = _linear(lhs, text)
    b, cb = _linear(rhs, text)
    for k, x in b.items():
        a[k] = a.get(k, 0.0) - x
    coefs = {k: v for k, v in a.items() if v != 0}
    if not coefs:
        raise SpecificationError(f"{text!r} has no series left once its two sides are compared")
    return coefs, ca - cb


def _names(value: str | Sequence[str]) -> list[str]:
    if isinstance(value, str):
        return [v for v in value.replace(",", " ").split() if v]
    return [str(v) for v in value]


@dataclass(frozen=True, eq=False)
class Constraints:
    """Rows ``G y = g`` on the series ``names`` stacked over ``index`` (or on a plain vector when ``index`` is None),
    each with a ``label``, a ``group`` and a standard deviation ``sd`` (0: hard; above 0: soft).

    Build them with ``Constraints.from_identities`` or ``Constraints.from_matrix``; join two sets on the same series
    and periods with ``+``; make rows soft with ``soft``. ``A, b`` are the hard rows, ``H, d, R`` the soft ones."""
    maturity: ClassVar[str] = "beta"

    G: np.ndarray
    g: np.ndarray
    names: tuple[str, ...]
    index: pd.PeriodIndex | None = None
    labels: tuple[str, ...] = ()
    groups: tuple[str, ...] = ()
    sd: np.ndarray | None = None
    conversions: Mapping[str, str] | None = None  # each series' low-frequency conversion, and why

    def __post_init__(self) -> None:
        G = np.atleast_2d(np.asarray(self.G, dtype=float))
        g = np.atleast_1d(np.asarray(self.g, dtype=float)).ravel()
        m = len(g)
        if G.shape != (m, self.size):
            raise SpecificationError(f"G is {m} by {self.size} (a row per constraint, a column per value of the stacked series), "
                                     f"not {G.shape}")
        if not (np.all(np.isfinite(G)) and np.all(np.isfinite(g))):
            raise DataError("constraints have missing or infinite values")
        sd = np.zeros(m) if self.sd is None else np.asarray(self.sd, dtype=float).ravel()
        if sd.shape != (m,) or np.any(~np.isfinite(sd)) or np.any(sd < 0):
            raise SpecificationError("each row's standard deviation is 0 (hard) or positive (soft)")
        labels = tuple(self.labels) or tuple(f"row {i + 1}" for i in range(m))
        groups = tuple(self.groups) or ("constraints",) * m
        if len(labels) != m or len(groups) != m:
            raise SpecificationError(f"give one label and one group per row ({m})")
        object.__setattr__(self, "G", G)
        object.__setattr__(self, "g", g)
        object.__setattr__(self, "sd", sd)
        object.__setattr__(self, "labels", labels)
        object.__setattr__(self, "groups", groups)
        object.__setattr__(self, "names", tuple(self.names))
        if self.index is not None:
            object.__setattr__(self, "index", pd.PeriodIndex(self.index))

    # -- construction --------------------------------------------------------------------------------------------

    @classmethod
    def from_matrix(cls, G: Any, g: Any, names: Sequence[str] | None = None, index: Any = None, *,
                    labels: Sequence[str] = (), group: str = "constraints") -> Constraints:
        """Rows ``G y = g`` as given. ``names``: the series stacked in ``y`` (with ``index``, each over those periods),
        or one name per element of ``y``; by default ``y1, y2, ...``."""
        G = np.atleast_2d(np.asarray(G, dtype=float))
        if names is None:
            names = tuple(f"y{i + 1}" for i in range(G.shape[1]))
        return cls(G, g, tuple(names), None if index is None else pd.PeriodIndex(index), tuple(labels), (group,) * G.shape[0])

    @classmethod
    def from_identities(cls, data: Dataset, identities: str | Sequence[str], *, low: Dataset | None = None,
                        conversion: str | Mapping[str, str] | None = None) -> Constraints:
        """Identities among ``data``'s series (``"gdp = cons + inv + gov + x - m"``, or several), one row per period,
        and, for each series with a series of the same name in ``low``, its low-frequency values.

        The periods are those where every series is present, which must be unbroken; each dataset is read over its
        active sample. ``conversion``: how the low-frequency values aggregate (sum, average, first, last), for all
        series or by name; None: from each low-frequency series' ``Variable.measure``, as ``Dataset.to_freq`` does
        (a sum when it has none)."""
        from .aggregation import CONVERSIONS, _conversion_for, conversion_matrix
        from .data.sample import blank_outside
        from .metadata import Prices

        texts = [identities] if isinstance(identities, str) else [str(t) for t in identities]
        if not texts:
            raise SpecificationError("give one or more identities, such as 'gdp = cons + inv + gov'")
        if data.kind != "time_series" or data.time_axis is None:
            raise SpecificationError("identities among series need a time series dataset")
        if low is not None and (low.kind != "time_series" or low.time_axis is None):
            raise SpecificationError("the low-frequency data must be a time series dataset")
        parsed = [(t.strip(), *_identity(t)) for t in texts]
        names: list[str] = []
        for _, coefs, _ in parsed:
            names += [k for k in coefs if k not in names]
        for n in names:
            if n not in data.names:
                raise NotFoundError(f"no series {n!r} in the data")
        for text, coefs, _ in parsed:
            chained = [k for k in coefs if getattr(data.variables.get(k), "prices", None) == Prices.CHAINED]
            if chained and len(coefs) > 1:
                raise SpecificationError(f"{text!r} adds chain-linked volumes ({', '.join(chained)}), which do not add up: "
                                         "reconcile at current or previous-year prices, then chain-link the result")
        data = blank_outside(data)
        low = blank_outside(low) if low is not None else None
        frame = data.frame[names].astype(float)
        ok = np.isfinite(frame.to_numpy()).all(axis=1)
        if not ok.any():
            raise DataError(f"{', '.join(names)} have no period in common")
        first, last = np.flatnonzero(ok)[[0, -1]]
        if not ok[first : last + 1].all():
            raise DataError(f"{', '.join(names)} have gaps; identities need an unbroken sample")
        hi = pd.PeriodIndex(frame.index[first : last + 1])
        n, k = len(hi), len(names)
        rows, values, labels, groups = [], [], [], []
        for text, coefs, const in parsed:
            block = np.zeros((n, k * n))
            for name, c in coefs.items():
                j = names.index(name)
                block[:, j * n : (j + 1) * n] += c * np.eye(n)
            rows.append(block)
            values.append(np.full(n, -const))
            labels += [f"{text} [{p}]" for p in hi]
            groups += [text] * n
        conversions: dict[str, str] = {}
        if low is not None:
            for j, name in enumerate(names):
                if name not in low.names:
                    continue
                given = conversion.get(name) if isinstance(conversion, Mapping) else conversion
                if given is not None and given not in CONVERSIONS:
                    raise SpecificationError(f"conversion is one of {', '.join(CONVERSIONS)}, not {given!r}")
                conv, why = _conversion_for(given, low, name)
                lo_values = low[name].astype(float).dropna()
                covered = [p for p in lo_values.index if p.start_time >= hi[0].start_time and p.end_time <= hi[-1].end_time]
                if not covered:
                    continue
                lo = pd.PeriodIndex(covered)
                C = conversion_matrix(lo, hi, conv)
                block = np.zeros((len(lo), k * n))
                block[:, j * n : (j + 1) * n] = C
                rows.append(block)
                values.append(lo_values.loc[lo].to_numpy())
                labels += [f"{name} [{p}, {conv}]" for p in lo]
                groups += [name] * len(lo)
                conversions[name] = conv + (f" ({why})" if why else "")
        return cls(np.vstack(rows), np.concatenate(values), tuple(names), hi, tuple(labels), tuple(groups), None, conversions)

    # -- combining and softening ----------------------------------------------------------------------------------

    def __add__(self, other: Constraints) -> Constraints:
        if not isinstance(other, Constraints):
            return NotImplemented
        if self.names != other.names or not _same_index(self.index, other.index):
            raise SpecificationError("constraints join only on the same series and periods")
        return Constraints(np.vstack([self.G, other.G]), np.concatenate([self.g, other.g]), self.names, self.index,
                           self.labels + other.labels, self.groups + other.groups, np.concatenate([self.sd, other.sd]),
                           {**(self.conversions or {}), **(other.conversions or {})})

    def soft(self, sd: float | Mapping[str, float]) -> Constraints:
        """Rows made soft: ``{group or label: standard deviation}`` (a series' name for its low-frequency values, the
        identity as written for an identity's rows, a single row's label), or one standard deviation for every row.
        Rows on ``G y = g + e`` then miss by about that much; 0 makes them hard again."""
        new = self.sd.copy()
        if isinstance(sd, Mapping):
            for key, value in sd.items():
                hit = np.array([grp == key or lab == key for grp, lab in zip(self.groups, self.labels, strict=True)])
                if not hit.any():
                    known = ", ".join(dict.fromkeys(self.groups))
                    raise NotFoundError(f"no constraint group or row {key!r}; the groups are {known}")
                new[hit] = float(value)
        else:
            new[:] = float(sd)
        if np.any(~np.isfinite(new)) or np.any(new < 0):
            raise SpecificationError("a standard deviation is 0 (hard) or positive (soft)")
        return replace(self, sd=new)

    # -- the parts ------------------------------------------------------------------------------------------------

    @property
    def size(self) -> int:
        """The length of the stacked vector ``y``."""
        return len(self.names) * (len(self.index) if self.index is not None else 1)

    @property
    def hard(self) -> np.ndarray:
        return self.sd == 0

    @property
    def A(self) -> np.ndarray:
        return self.G[self.hard]

    @property
    def b(self) -> np.ndarray:
        return self.g[self.hard]

    @property
    def H(self) -> np.ndarray:
        return self.G[~self.hard]

    @property
    def d(self) -> np.ndarray:
        return self.g[~self.hard]

    @property
    def R(self) -> np.ndarray:
        return np.diag(self.sd[~self.hard] ** 2)

    def positions(self, name: str) -> slice:
        """Where series ``name`` sits in the stacked vector."""
        if name not in self.names:
            raise NotFoundError(f"no series {name!r} in these constraints")
        n = len(self.index) if self.index is not None else 1
        j = self.names.index(name)
        return slice(j * n, (j + 1) * n)

    def vector(self, data: Dataset | pd.DataFrame) -> np.ndarray:
        """The series stacked as ``y``, read from ``data`` over the constraints' periods."""
        frame = data.frame if hasattr(data, "frame") else data
        missing = [n for n in self.names if n not in frame.columns]
        if missing:
            raise NotFoundError(f"the data have no series {', '.join(map(repr, missing))}")
        if self.index is None:
            raise SpecificationError("these constraints are on a plain vector; pass the values themselves")
        try:
            block = frame.loc[self.index, list(self.names)].astype(float)
        except KeyError:
            raise DataError(f"the data do not cover the constraints' periods ({self.index[0]} to {self.index[-1]})") from None
        return block.to_numpy().T.ravel()

    def gaps(self, values: Any) -> pd.Series:
        """``g - G y`` by row, for values ``y`` (a stacked vector, or data holding the series)."""
        y = self.vector(values) if hasattr(values, "frame") or isinstance(values, pd.DataFrame) else np.asarray(values, dtype=float).ravel()
        return pd.Series(self.g - self.G @ y, index=list(self.labels), name="gap")

    # -- the report -----------------------------------------------------------------------------------------------

    def report(self, values: Any = None, *, bounds: Any = None) -> Table:
        """By group: its rows, hard or soft, how many repeat earlier rows (redundant: kept, they change nothing), and
        with ``values`` (the series before reconciliation) the largest gap. The notes give the rank of the hard
        rows, whether they contradict each other, and the series no row touches; with ``bounds`` (as ``reconcile``
        takes them), whether any values meet the hard rows within the bounds, and if not the least relaxation of the
        bounds that would let them."""
        from ._conditional import independent_rows

        keep, redundant = independent_rows(self.A)
        hard_rows = np.flatnonzero(self.hard)
        redundant_rows = {int(hard_rows[i]) for i in redundant}
        gaps = self.gaps(values).to_numpy() if values is not None else None
        rows, index = [], []
        for group in dict.fromkeys(self.groups):
            at = [i for i, grp in enumerate(self.groups) if grp == group]
            sds = sorted({float(self.sd[i]) for i in at})
            kind = "hard" if sds == [0.0] else ("soft, sd " + ", ".join(f"{s:g}" for s in sds if s)) + (" (some hard)" if 0.0 in sds else "")
            row = [len(at), kind, sum(i in redundant_rows for i in at)]
            if gaps is not None:
                row.append(float(np.max(np.abs(gaps[at]))))
            rows.append(row)
            index.append(group)
        columns = ["rows", "kind", "redundant rows"] + (["largest gap"] if gaps is not None else [])
        notes = [f"{len(self.g)} rows on {self.size} values ({len(self.names)} series"
                 + (f", {len(self.index)} periods, {self.index[0]} to {self.index[-1]})" if self.index is not None else ")"),
                 f"Hard rows: {int(self.hard.sum())}, of rank {len(keep)}"]
        if self.hard.any():
            A, b = self.A[keep], self.b[keep]
            from scipy import linalg

            x = linalg.lstsq(A, b)[0]
            if redundant:
                miss = float(np.max(np.abs(self.A @ x - self.b)))
                scale = max(1.0, float(np.max(np.abs(self.b))))
                notes.append("The hard rows are consistent: the redundant ones follow from the others" if miss <= 1e-8 * scale
                             else f"The hard rows contradict each other (by up to {miss:.4g}): no values meet them all")
            else:
                notes.append("The hard rows are independent, so consistent")
        untouched = [nm for nm in self.names if not np.any(self.G[:, self.positions(nm)])]
        if untouched:
            notes.append(f"No row touches {', '.join(untouched)}: reconciliation leaves {'it' if len(untouched) == 1 else 'them'} as given")
        for name, conv in (self.conversions or {}).items():
            notes.append(f"{name}: low-frequency values by {conv}")
        if bounds is not None:
            notes.append(self._bounds_note(bounds))
        return Table(columns, rows, index=index, title="Constraints", notes=notes)

    def _bounds_note(self, bounds: Any) -> str:
        from ._conditional import relaxation
        from .reconciliation import _bound_vectors, _infeasible_bounds

        if self.index is None:
            raise SpecificationError("bounds by series need constraints on series (Constraints.from_identities)")
        lower, upper, _ = _bound_vectors(bounds, self)
        lo, hi = np.where(np.isnan(lower), -np.inf, lower), np.where(np.isnan(upper), np.inf, upper)
        relaxed = relaxation(self.A, self.b, lo, hi)
        if relaxed is None:
            return "Bounds: the hard rows contradict each other, whatever the bounds"
        if float(relaxed[0].sum() + relaxed[1].sum()) <= 1e-9 * max(1.0, float(np.max(np.abs(self.b))) if len(self.b) else 1.0):
            return "Bounds: values within them can meet the hard rows"
        return "Bounds: " + str(_infeasible_bounds(self, self.A, self.b, lower, upper))

    def __len__(self) -> int:
        return len(self.g)

    def __repr__(self) -> str:
        soft = int((~self.hard).sum())
        return (f"<Constraints: {len(self.g)} rows ({soft} soft) on {', '.join(self.names)}"
                + (f", {self.index[0]} to {self.index[-1]}" if self.index is not None and len(self.index) else "") + ">")


def _same_index(a: pd.PeriodIndex | None, b: pd.PeriodIndex | None) -> bool:
    if a is None or b is None:
        return a is None and b is None
    return len(a) == len(b) and bool((a == b).all())
