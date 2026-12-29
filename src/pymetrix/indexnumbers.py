"""Index numbers: rebasing, splicing, deflating, index formulas, chain-linking and contributions to growth.

    cpi20 = rebase(cpi, 2020)                         # 100 on average in 2020 ("2020Q1", or "2019:2021" averaged)
    long = splice(old_cpi, new_cpi)                   # the old series' growth back-cast onto the new level
    real = deflate(nominal, deflator, base=2020)      # in 2020 prices
    p = price_index(prices, quantities, formula="fisher", chained=True)
    cl = chain_link(values, prices, method="annual-overlap", reference=2020)   # components, total, discrepancy
    pp = contributions_to_growth(values, prices, method="fisher")             # percentage points, adding up

The operations every statistics office, central bank and ministry applies to its series, on pandas objects (a
``Series``, or a ``DataFrame`` with a column per item or component and a row per period). ``rebase``, ``splice`` and
``deflate`` are also formula functions (``rebase(cpi, 2020)`` in a derived series); ``with_index``,
``with_chain_linked`` and ``with_contributions`` add the others' results to a ``Dataset``, as the Index numbers
dialog does (on a panel, each entity's own).

**Rebasing.** ``rebase(x, base, value=100)`` divides ``x`` by its average over the base and multiplies by ``value``:
the base is a period (``2020``, ``"2020Q1"``, ``"2020-03"``), every period of the data within it averaged (2020's four
quarters for quarterly data), or a span ``"2019:2021"`` (or a pair). Rebasing changes the level, not the growth.

**Splicing.** ``splice(old, new, at=None, method="ratio", backcast=True)`` joins a discontinued series and its
replacement at an overlap: the period ``at`` (or the average over a span), by default the first period both have. With
``method="ratio"`` the link factor is ``k = mean(new[at]) / mean(old[at])`` and the old series, times ``k``, carries
the new one back before the overlap (back-casting: the old series' growth on the new level); with
``backcast=False`` the new series, divided by ``k``, carries the old one forward after it. ``method="difference"``
shifts by ``k = mean(new[at]) - mean(old[at])`` instead (for rates and balances, where ratios mean nothing). The
link factor is ``link_factor(old, new, at, method)``, and the spliced series carries it in ``attrs["link_factor"]``.

**Deflating.** ``deflate(nominal, price, base=None, value=100)`` is ``nominal * value / price``: the price index
(rebased to ``value`` at ``base`` first, when given) taken out of a current-price series, which is then in the
prices of the base. ``implicit_deflator(nominal, real, value=100)`` is ``value * nominal / real``.

**Index formulas.** From prices ``p`` and quantities ``q`` of N items (or values and prices: ``q = v / p``), between
a reference period 0 and period t:

    Laspeyres  P = sum p_t q_0 / sum p_0 q_0         Paasche  P = sum p_t q_t / sum p_0 q_t
    Fisher     P = sqrt(Laspeyres * Paasche)         Törnqvist  log P = sum_i (s_i0 + s_it) / 2 * log(p_it / p_i0)

with s_i the items' value shares; the quantity indices swap the roles of p and q (``quantity_index``). Fixed-base
indices compare every period with the base (a span as reference: each item's unit value, sum v / sum q, and its
average quantity over the span); chained indices multiply the links between consecutive periods. Either is then
normalised to ``value`` on average over ``base`` (the first period by default). A consumer price index is weighted
by a weight reference period b (a household budget survey's year) other than the price reference period 0:

    Lowe  P = sum p_t q_b / sum p_0 q_b              Young  P = sum_i s_ib p_it / p_i0

(``formula="lowe"`` or ``"young"`` with ``weight_period``; ILO et al., Consumer Price Index Manual, 2020, chapter
9). Lowe is Young with b's shares price-updated to 0, s_ib p_i0 / p_ib normalised (``price_update_weights``, the
Manual's Table 9.2). Elementary aggregates (Jevons, Dutot, Carli over prices without weights) are left to the
statistics-office plugin.

**Chain-linking** (IMF, Quarterly National Accounts Manual, 2017, chapter 8). Each component i of an aggregate has
quarterly (or monthly, or annual) quantities q_i and prices p_i, or current-price values v_i and a price index (its
deflator: a component's price may be scaled freely). Its annual average price is pbar_i(y) = sum_q v_i / sum_q q_i,
and its volume at the previous year's prices W_i(y, q) = q_i(y, q) pbar_i(y - 1) (the first year at its own prices).
For a set S of components (the aggregate, or one component), with V_S(y) its annual value at current prices:

    annual overlap      CL(y, q) = W_S(y, q) L(y),   L(y) = CL_A(y - 1) / V_S(y - 1),   CL_A(y) = sum_q CL(y, q)
    one-period overlap  CL(y, q) = W_S(y, q) CL(y - 1, 4) / X_S(y - 1, 4)
    over the year       CL(y, q) = W_S(y, q) CL(y - 1, q) / X_S(y - 1, q)

where X_S(y, q) = sum_i q_i(y, q) pbar_i(y) is a quarter at its own year's average prices (the one-period overlap,
``one-period-overlap``, links at the last period of the year: Q4, the QNA Manual's one-quarter overlap, or December,
a one-month overlap; ``one-quarter-overlap``, its earlier name, still works). The annual overlap keeps the quarters
adding up to the annual chain-linked Laspeyres volume; the other two keep the quarter-to-quarter (or year-on-year)
growth across the link.
Every series is then scaled so its annual sum in the ``reference`` year equals the current-price value of that year.
With current-price values and values at previous-year prices (``previous_year_prices``, the form national accounts
are often kept in), W is given; only the annual overlap is then possible, and the first year's quarters follow its
values at previous-year prices pro rata. Chain-linked components do not add up to the chain-linked total (except in
the reference year and, for the annual overlap, the year after it): ``chain_link`` reports the gap as the
``discrepancy`` column, total less the sum of the components, rather than hiding it.
The years y are calendar years unless ``year_start`` (a month) says otherwise: ``year_start=4`` links quarterly or
monthly data on April-March years, named by the calendar year they end in (pandas' ``Y-MAR``: 2021 is April 2020 to
March 2021), and the last period of the year is then the January-March quarter, or March.

**Contributions to growth.** ``contributions_to_growth`` splits each period's percentage change of the aggregate
into components' contributions, in percentage points, that add up to it exactly. For a chained Fisher index (the
BEA's): with V_i the previous period's values, r_i and p_i the quantity and price relatives, P the Fisher price
index between the two periods and Q the Fisher quantity index,

    C_i = (p_i / P + 1) V_i (r_i - 1) / sum_j (p_j / P + 1) V_j,     sum_i C_i = Q - 1

(Reinsdorf, Diewert and Ehemann 2002; ``fisher_contributions``). For the annual-overlap chain-linked Laspeyres
aggregate, the QNA Manual's equations (29) and (30) (IMF 2017, chapter 8, paragraph 8.87), with x_i the component's
chain-linked volume, z the aggregate's, X and Z their annual sums and D = V / X the annual chain deflators: within a
year (equation 29),

    100 (x_i(q, y) - x_i(q - 1, y)) / z(q - 1, y) D_i(y - 1) / D_z(y - 1)

and across the year boundary, from the last quarter (n) of y - 1 to the first of y (equation 30), the same plus an
adjustment for the change in the component's relative deflator between the two years before, which makes them add up:

    100 [(x_i(1, y) - x_i(n, y - 1)) / z(n, y - 1) D_i(y - 1) / D_z(y - 1)
         + (x_i(n, y - 1) / z(n, y - 1) - X_i(y - 1) / Z(y - 1)) (D_i(y - 1) / D_z(y - 1) - D_i(y - 2) / D_z(y - 2))]

(no adjustment into the year after the first, and in the first year, with no year before, the change at its own
prices: its deflators are all 1). Checked against the Manual's Example 8.9. For annual data the adjustment is
nil and this is ``100 (W_i(y) - V_i(y - 1)) / V_S(y - 1)``, with W the values at the previous year's prices.
``method="laspeyres"`` gives the contributions to a Laspeyres index chained period to period,
``100 V_i (r_i - 1) / sum V``.

With ``change="year"`` the contributions add up to the change on the same period a year before (n periods: 4 or
12). For the annual-overlap volume, the QNA Manual's equation (31) (paragraph 8.88), equation (30) with the same
period of the year before in place of the last period:

    100 [(x_i(s, y) - x_i(s, y - 1)) / z(s, y - 1) D_i(y - 1) / D_z(y - 1)
         + (x_i(s, y - 1) / z(s, y - 1) - X_i(y - 1) / Z(y - 1)) (D_i(y - 1) / D_z(y - 1) - D_i(y - 2) / D_z(y - 2))]

(no adjustment into the year after the first). For the chained Fisher and Laspeyres indices, the period
contributions C_i(k) of the n periods to t, each weighted by the index's level at the start of its period relative
to a year before: sum_k I(k - 1) / I(t - n) C_i(k), which add up to I(t) / I(t - n) - 1.

**Description of the results.** The dataset functions and the formula functions give the series they make their
``Variable`` description (``formula_metadata``): the base (``base_period``), the prices (constant for a deflated
series, chained for a chain-linked volume) and, in ``extra["index"]``, the operation and its options.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from ._calendar import calendar_grid
from .errors import DataError, SpecificationError
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["CHAIN_METHODS", "CONTRIBUTION_METHODS", "FORMULAS", "SPLICE_METHODS", "base_periods", "chain_link",
           "contributions_to_growth", "deflate", "fisher_contributions", "implicit_deflator", "link_factor",
           "price_index", "price_update_weights", "quantity_index", "rebase", "splice", "with_chain_linked",
           "with_contributions", "with_index"]

FORMULAS = ("laspeyres", "paasche", "fisher", "tornqvist", "lowe", "young")
CHAIN_METHODS = ("annual-overlap", "one-period-overlap", "over-the-year")
CHAIN_ALIASES = {"one-quarter-overlap": "one-period-overlap"}  # the earlier name, so saved steps and scripts replay
CONTRIBUTION_METHODS = ("fisher", "annual-overlap", "laspeyres")
CHANGES = ("period", "year")
SPLICE_METHODS = ("ratio", "difference")

Formula = Literal["laspeyres", "paasche", "fisher", "tornqvist", "lowe", "young"]
ChainMethod = Literal["annual-overlap", "one-period-overlap", "over-the-year"]
ContributionMethod = Literal["fisher", "annual-overlap", "laspeyres"]
Change = Literal["period", "year"]
SpliceMethod = Literal["ratio", "difference"]


# -- periods ----------------------------------------------------------------------------------------------------------


def _period(text: Any) -> pd.Period:
    if isinstance(text, pd.Period):
        return text
    if isinstance(text, float) and text.is_integer():
        text = int(text)
    try:
        return pd.Period(str(text).strip())
    except (TypeError, ValueError):
        raise SpecificationError(f"{text!r} is not a period: write a year (2020), a quarter (2020Q1), a month (2020-03) "
                                 "or a span (2019:2021)") from None


def _bounds(base: Any) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The first and last instants a base (a period, a ``"start:end"`` span or a pair) covers."""
    if isinstance(base, (tuple, list)):
        if len(base) != 2:
            raise SpecificationError(f"a span is two periods, first and last, not {base!r}")
        first, last = base
    else:
        if isinstance(base, float) and base.is_integer():
            base = int(base)
        first, _, last = str(base).partition(":")
        last = last or first
    a, b = _period(first), _period(last)
    if b.end_time < a.start_time:
        raise SpecificationError(f"the span {base!r} ends before it starts")
    return a.start_time, b.end_time


def base_periods(index: pd.Index, base: Any) -> np.ndarray:
    """A boolean mask of the periods (or dates) of ``index`` that lie within ``base``: a period (``2020``,
    ``"2020Q1"``), a span ``"2019:2021"`` or a pair of periods."""
    start, end = _bounds(base)
    if isinstance(index, pd.PeriodIndex):
        mask = (index.start_time >= start) & (index.end_time <= end)
    elif isinstance(index, pd.DatetimeIndex):
        mask = (index >= start) & (index <= end)
    else:
        raise DataError("index numbers need a time index (periods or dates)")
    mask = np.asarray(mask, dtype=bool)
    if not mask.any():
        raise DataError(f"no period of the data lies within {base!r}: a base is a period at least as long as the data's "
                        "(a year or a quarter for quarterly data)")
    return mask


MONTHS = ("january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november",
          "december")


def _month(year_start: Any) -> int:
    """The first month of the year (1 to 12) from a number or a month's name (``"april"``, ``"Apr"``); None is January."""
    if year_start is None or (isinstance(year_start, str) and not year_start.strip()):
        return 1
    if isinstance(year_start, str):
        text = year_start.strip().lower()
        if text.isdigit():
            year_start = int(text)
        else:
            hits = [k for k, m in enumerate(MONTHS, 1) if len(text) >= 3 and m.startswith(text)]
            if len(hits) != 1:
                raise SpecificationError(f"year_start is a month, 1 to 12 or its name (4 or april), not {year_start!r}")
            return hits[0]
    if isinstance(year_start, float) and year_start.is_integer():
        year_start = int(year_start)
    if not isinstance(year_start, (int, np.integer)) or isinstance(year_start, bool) or not 1 <= year_start <= 12:
        raise SpecificationError(f"year_start is a month, 1 to 12 or its name (4 or april), not {year_start!r}")
    return int(year_start)


def _fiscal_year(when: pd.Timestamp, start: int) -> int:
    """The year a date falls in when years start in month ``start``, named (as pandas names a Y-MAR year) by the
    calendar year it ends in: with ``start`` 4, April 2020 to March 2021 is 2021."""
    return int(when.year + (1 if start > 1 and when.month >= start else 0))


def _years(index: pd.PeriodIndex, year_start: Any = None) -> tuple[np.ndarray, int]:
    """Each period's year and the number of periods in a year (1, 4, 12); with ``year_start`` (a month), the years
    start in that month and are named by the calendar year they end in (``_fiscal_year``)."""
    from .filters import periods_per_year

    if not isinstance(index, pd.PeriodIndex):
        raise DataError("chain-linking needs a period index (annual, quarterly or monthly)")
    try:
        n = int(periods_per_year(index.freqstr))
    except SpecificationError:
        raise DataError(f"chain-linking works on annual, quarterly or monthly data, not {index.freqstr}") from None
    if n not in (1, 4, 12):
        raise DataError(f"chain-linking works on annual, quarterly or monthly data, not {index.freqstr}")
    start = _month(year_start)
    if start == 1:  # calendar years (as before year_start existed, to the digit)
        years = np.asarray(index.asfreq("Y", how="end").year if n > 1 else index.year, dtype=int)
        return years, n
    starts = index.start_time
    if n == 1:
        if len(index) and any(t.month != start for t in starts):
            raise SpecificationError(f"year_start is for quarterly and monthly data; these annual periods start in "
                                     f"{MONTHS[starts[0].month - 1].title()}, not {MONTHS[start - 1].title()}")
        return np.asarray(index.year, dtype=int), n
    if n == 4 and any((t.month - start) % 3 for t in starts):
        raise SpecificationError(f"the quarters of the data do not start in {MONTHS[start - 1].title()}: for quarterly "
                                 "data, year_start is the first month of a quarter")
    return np.asarray([_fiscal_year(t, start) for t in starts], dtype=int), n


# -- rebasing, splicing, deflating -----------------------------------------------------------------------------------


def _float(x: Any, what: str) -> pd.Series:
    if not isinstance(x, pd.Series):
        raise SpecificationError(f"{what} is a pandas Series with a time index")
    return x.astype(float)


@maturity("beta")
@positional()
def rebase(x: pd.Series | pd.DataFrame, base: Any, value: float = 100.0) -> pd.Series | pd.DataFrame:
    """``x`` (a series, or each column of a frame) scaled to average ``value`` over ``base``: a period (``2020``,
    ``"2020Q1"``) whose periods of the data are averaged, or a span (``"2019:2021"``, or a pair)."""
    if isinstance(x, pd.DataFrame):
        return x.apply(lambda col: rebase(col, base, value=value))
    s = _float(x, "the series to rebase")
    level = s[base_periods(s.index, base)]
    if level.isna().any():
        raise DataError(f"{s.name or 'the series'} is missing in part of the base {base!r}: rebase on periods it has")
    mean = float(level.mean())
    if mean == 0 or not np.isfinite(mean):
        raise DataError(f"{s.name or 'the series'} averages {mean:g} over the base {base!r}: nothing to rebase on")
    return s / mean * float(value)


def _aligned(old: pd.Series, new: pd.Series) -> tuple[pd.Series, pd.Series]:
    old, new = _float(old, "old"), _float(new, "new")
    index = old.index.union(new.index).sort_values()
    return old.reindex(index), new.reindex(index)


def _overlap(old: pd.Series, new: pd.Series, at: Any) -> np.ndarray:
    both = (old.notna() & new.notna()).to_numpy()
    if at is None or (isinstance(at, str) and not at.strip()):
        if not both.any():
            raise DataError("the old and new series have no period in common: give the overlap (at=) or extend one")
        mask = np.zeros(len(both), dtype=bool)
        mask[np.flatnonzero(both)[0]] = True
        return mask
    mask = base_periods(old.index, at)
    if (mask & ~both).any():
        raise DataError(f"the old and new series do not both have values throughout the overlap {at!r}")
    return mask


def _factor(old: pd.Series, new: pd.Series, mask: np.ndarray, method: str) -> float:
    if method not in SPLICE_METHODS:
        raise SpecificationError(f"method is one of {', '.join(SPLICE_METHODS)}, not {method!r}")
    a, b = float(old[mask].mean()), float(new[mask].mean())
    if method == "difference":
        return b - a
    if a == 0:
        raise DataError("the old series is zero over the overlap: no ratio to link with (use method='difference')")
    return b / a


@maturity("beta")
@positional(3)
def link_factor(old: pd.Series, new: pd.Series, at: Any = None, method: SpliceMethod = "ratio") -> float:
    """The factor that links ``old`` to ``new`` at the overlap ``at`` (a period, or a span averaged; the first period
    both have by default): ``mean(new) / mean(old)`` there, or ``mean(new) - mean(old)`` with ``method="difference"``."""
    old, new = _aligned(old, new)
    return _factor(old, new, _overlap(old, new, at), method)


@maturity("beta")
@positional(3)
def splice(old: pd.Series, new: pd.Series, at: Any = None, method: SpliceMethod = "ratio", backcast: bool = True) -> pd.Series:
    """One series from a discontinued ``old`` and its replacement ``new``, linked at the overlap ``at`` (a period, or a
    span averaged; the first period both have by default). ``backcast``: the new series as it is, and before the
    overlap the old series times the link factor (plus it, with ``method="difference"``): the old growth on the new
    level. ``backcast=False``: the old series as it is, and after the overlap the new one divided by (less) the factor.
    The factor is in the result's ``attrs["link_factor"]``."""
    old, new = _aligned(old, new)
    mask = _overlap(old, new, at)
    k = _factor(old, new, mask, method)
    pos = np.arange(len(mask))
    hits = np.flatnonzero(mask)
    if backcast:
        out = new.copy()
        early = pos < hits[0]
        moved = old * k if method == "ratio" else old + k
        out[early] = moved[early]
        name = new.name
    else:
        out = old.copy()
        late = pos > hits[-1]
        moved = new / k if method == "ratio" else new - k
        out[late] = moved[late]
        name = old.name
    out = out.rename(name)
    out.attrs["link_factor"] = k
    return out


@maturity("beta")
@positional()
def deflate(nominal: pd.Series | pd.DataFrame, price: pd.Series, base: Any = None, value: float = 100.0) -> pd.Series | pd.DataFrame:
    """``nominal`` at constant prices: ``nominal * value / price``, the price index (or deflator) equal to ``value`` in
    its reference period; with ``base``, the index is rebased to ``value`` there first, so the result is in the
    prices of ``base``."""
    p = rebase(price, base, value=value) if base is not None else _float(price, "the price index")
    if isinstance(nominal, pd.DataFrame):
        return nominal.astype(float).mul(float(value) / p.reindex(nominal.index), axis=0)
    n = _float(nominal, "the nominal series")
    return n * float(value) / p.reindex(n.index)


@maturity("beta")
@positional()
def implicit_deflator(nominal: pd.Series, real: pd.Series, value: float = 100.0) -> pd.Series:
    """The implicit price deflator ``value * nominal / real``: the price index a current-price series and its volume
    imply (``value`` where they are equal, in the volume's reference year)."""
    n, r = _float(nominal, "the nominal series"), _float(real, "the real series")
    return float(value) * n / r.reindex(n.index)


# -- index formulas ---------------------------------------------------------------------------------------------------


def _frame(x: Any, what: str) -> pd.DataFrame:
    if isinstance(x, pd.Series):
        x = x.to_frame()
    if not isinstance(x, pd.DataFrame):
        raise SpecificationError(f"{what} is a DataFrame: a column per item, a row per period")
    return x.astype(float)


def _prices_quantities(prices: Any, quantities: Any, values: Any) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Prices and quantities on the same periods and items (columns matched by position): quantities given, or values
    over prices."""
    p = _frame(prices, "prices")
    if (quantities is None) == (values is None):
        raise SpecificationError("give quantities or values (with the prices), one of the two")
    other = _frame(quantities if quantities is not None else values, "quantities" if quantities is not None else "values")
    if other.shape[1] != p.shape[1]:
        raise SpecificationError(f"{p.shape[1]} price series but {other.shape[1]} "
                                 f"{'quantity' if quantities is not None else 'value'} series: give one of each per item")
    other = other.set_axis(p.columns, axis=1)
    index = p.index.intersection(other.index).sort_values()
    p, other = p.reindex(index), other.reindex(index)
    q = other if quantities is not None else other / p
    return p, q


def _bilateral(p0: np.ndarray, q0: np.ndarray, p1: np.ndarray, q1: np.ndarray, formula: str) -> np.ndarray:
    """The price index of period 1 on period 0 (rows of the arrays: pairs of periods, columns: items)."""
    with np.errstate(all="ignore"):
        if formula == "tornqvist":
            v0, v1 = p0 * q0, p1 * q1
            s0 = v0 / v0.sum(axis=1, keepdims=True)
            s1 = v1 / v1.sum(axis=1, keepdims=True)
            return np.exp((0.5 * (s0 + s1) * np.log(p1 / p0)).sum(axis=1))
        las = (p1 * q0).sum(axis=1) / (p0 * q0).sum(axis=1)
        if formula == "laspeyres":
            return las
        paa = (p1 * q1).sum(axis=1) / (p0 * q1).sum(axis=1)
        return paa if formula == "paasche" else np.sqrt(las * paa)


def _fixed_basket(P: np.ndarray, Q: np.ndarray, index: pd.Index, formula: str, reference: Any,
                  weight_period: Any) -> np.ndarray:
    """A Lowe or Young price index of each period on the price reference period ``reference``, weighted by the
    quantities (Lowe) or expenditure shares (Young) of ``weight_period``; the prices of a span are its average."""
    weights = base_periods(index, weight_period)
    Pb, Qb = P[weights], Q[weights]
    if np.isnan(Pb).any() or np.isnan(Qb).any():
        raise DataError(f"a price, quantity or value is missing in the weight period {weight_period!r}")
    prices = base_periods(index, reference)
    if np.isnan(P[prices]).any():
        raise DataError(f"a price is missing in the price reference period {reference!r}")
    p0 = P[prices].mean(axis=0)
    with np.errstate(all="ignore"):
        if formula == "lowe":  # sum p_t q_b / sum p_0 q_b
            qb = Qb.sum(axis=0)
            return (P * qb).sum(axis=1) / float((p0 * qb).sum())
        vb = (Pb * Qb).sum(axis=0)  # each item's expenditure in the weight period
        return (P / p0 * (vb / vb.sum())).sum(axis=1)  # Young: sum s_b p_t / p_0


def _index(prices: Any, quantities: Any, values: Any, formula: str, chained: bool, base: Any, value: float,
           kind: str, weight_period: Any = None) -> pd.Series:
    if formula not in FORMULAS:
        raise SpecificationError(f"formula is one of {', '.join(FORMULAS)}, not {formula!r}")
    basket = formula in ("lowe", "young")
    blank = weight_period is None or (isinstance(weight_period, str) and not weight_period.strip())
    if basket and kind == "quantity":
        raise SpecificationError(f"a {formula.title()} index is a price index: use price_index")
    if basket and chained:
        raise SpecificationError(f"a {formula.title()} index compares each period with the price reference period (base), "
                                 "not chained")
    if basket and blank:
        raise SpecificationError(f"a {formula.title()} index needs the weight_period: the period whose "
                                 f"{'quantities' if formula == 'lowe' else 'expenditure shares'} weight it")
    if not basket and not blank:
        raise SpecificationError("weight_period is for the Lowe and Young indices; Laspeyres, Paasche, Fisher and Törnqvist "
                                 "are weighted by the base and current periods")
    p, q = _prices_quantities(prices, quantities, values)
    if kind == "quantity":
        p, q = q, p
    P, Q = p.to_numpy(), q.to_numpy()
    reference = base if base is not None else str(p.index[0]) if len(p.index) else None
    if reference is None:
        raise DataError("no periods to index")
    if basket:
        level = _fixed_basket(P, Q, p.index, formula, reference, weight_period)
        level = np.where(np.isnan(P).any(axis=1), np.nan, level)
        return rebase(pd.Series(level, index=p.index, name=f"{formula} {kind} index"), reference, value=value)
    rows = np.isnan(P).any(axis=1) | np.isnan(Q).any(axis=1)
    P, Q = np.where(rows[:, None], np.nan, P), np.where(rows[:, None], np.nan, Q)
    if chained:
        links = np.ones(len(P))
        links[1:] = _bilateral(P[:-1], Q[:-1], P[1:], Q[1:], formula)
        level = np.cumprod(links)
    else:
        mask = base_periods(p.index, reference)
        v = P[mask] * Q[mask]
        q0 = Q[mask].mean(axis=0)
        with np.errstate(all="ignore"):
            p0 = v.sum(axis=0) / Q[mask].sum(axis=0)  # unit values over the base (the price itself for one period)
        level = _bilateral(np.broadcast_to(p0, P.shape), np.broadcast_to(q0, Q.shape), P, Q, formula)
    out = pd.Series(level, index=p.index, name=f"{formula} {kind} index")
    return rebase(out, reference, value=value)


@maturity("beta")
def price_index(prices: pd.DataFrame, quantities: pd.DataFrame | None = None, *, values: pd.DataFrame | None = None,
                formula: Formula = "fisher", chained: bool = False, base: Any = None, value: float = 100.0,
                weight_period: Any = None) -> pd.Series:
    """A price index of the items in the columns of ``prices`` (rows: periods), weighted by their ``quantities`` (or
    ``values``; columns matched by position): ``formula`` Laspeyres, Paasche, Fisher or Törnqvist, each period on the
    base (fixed-base) or ``chained`` period to period; ``value`` on average over ``base`` (the first period by
    default; a span as base uses each item's unit value and average quantity over it as the reference).

    ``formula="lowe"`` or ``"young"`` weights by a ``weight_period`` b other than the price reference period 0
    (``base``): Lowe keeps b's quantities, ``sum p_t q_b / sum p_0 q_b`` (b's expenditure shares price-updated to 0,
    as ``price_update_weights`` does); Young keeps b's expenditure shares, ``sum s_b p_t / p_0`` (ILO et al.,
    Consumer Price Index Manual 2020, paragraphs 9.53-9.58). Only the weight period needs quantities or values; the
    prices of a span (as base) are averaged."""
    return _index(prices, quantities, values, formula, chained, base, value, "price", weight_period)


@maturity("beta")
def quantity_index(prices: pd.DataFrame, quantities: pd.DataFrame | None = None, *, values: pd.DataFrame | None = None,
                   formula: Formula = "fisher", chained: bool = False, base: Any = None, value: float = 100.0) -> pd.Series:
    """A quantity (volume) index of the items, as ``price_index`` with the roles of prices and quantities swapped:
    Laspeyres weights the quantities by the base period's prices, Paasche by the current period's."""
    return _index(prices, quantities, values, formula, chained, base, value, "quantity")


@maturity("beta")
@positional()
def price_update_weights(weights: Any, prices: pd.DataFrame, weight_period: Any, base: Any,
                         total: float = 100.0) -> pd.DataFrame:
    """Expenditure weights of the weight period b price-updated to the price reference period 0, as the Consumer
    Price Index Manual (2020, Table 9.2, p. 204) does: each item's ``weights`` (b's expenditure or its share; a
    Series or mapping by item) times its update factor, its price (or price index) averaged over ``base`` divided by
    its average over ``weight_period``, then normalised to add up to ``total``. The Young index with these weights is
    the Lowe index with b's (``price_index(formula="lowe")``). Columns: ``weight``, ``factor``, ``updated`` (weight
    times factor) and ``share`` (normalised); a row per item."""
    w = weights.astype(float) if isinstance(weights, pd.Series) else pd.Series(dict(weights), dtype=float)
    p = _frame(prices, "prices")
    missing = [str(k) for k in w.index if k not in p.columns]
    if missing:
        raise SpecificationError(f"no prices for {', '.join(missing)}: the prices' columns are named as the weights")
    p = p[list(w.index)]
    pb = p[base_periods(p.index, weight_period)]
    p0 = p[base_periods(p.index, base)]
    if pb.isna().any().any() or p0.isna().any().any():
        raise DataError("a price is missing in the weight period or the price reference period")
    factor = p0.mean() / pb.mean()
    updated = w * factor
    if not np.isfinite(updated.to_numpy()).all() or float(updated.sum()) == 0:
        raise DataError("the updated weights add up to zero or are not finite")
    share = updated / float(updated.sum()) * float(total)
    return pd.DataFrame({"weight": w, "factor": factor, "updated": updated, "share": share})


# -- chain-linking ----------------------------------------------------------------------------------------------------


class _Volumes:
    """Each component's current-price values V, volumes at the previous year's average prices W (the first year at its
    own), and, from quantities, volumes at the same year's average prices X; with the years and the periods a year."""

    def __init__(self, values: Any, prices: Any, quantities: Any, previous_year_prices: Any, year_start: Any = None):
        self.start = _month(year_start)
        if previous_year_prices is not None:
            if values is None or prices is not None or quantities is not None:
                raise SpecificationError("previous_year_prices go with values (at current prices), without prices or quantities")
            V = _frame(values, "values")
            W = _frame(previous_year_prices, "previous_year_prices")
            if W.shape[1] != V.shape[1]:
                raise SpecificationError(f"{V.shape[1]} value series but {W.shape[1]} at previous-year prices: one of each per component")
            index = V.index.intersection(W.index).sort_values()
            self.names = [str(c) for c in V.columns]
            V, W = V.reindex(index), W.set_axis(V.columns, axis=1).reindex(index)
            self.index = index
            self.years, self.n = _years(index, self.start)
            self.V, self.W, self.X = V.to_numpy(), W.to_numpy().copy(), None
            self._complete()
            first = self.complete[0] if self.complete else None
            if first is not None:  # the first year's quarters: its value spread as its values at previous-year prices
                rows = self.years == first
                own = self.W[rows]
                missing = np.isnan(own).all(axis=0)  # none given for the first year (a table starts with the year after)
                own[:, missing] = self.V[rows][:, missing]  # its own values stand in: spread as at current prices
                self.W[rows] = own
                with np.errstate(all="ignore"):
                    self.W[rows] = self.W[rows] * self.V[rows].sum(axis=0) / self.W[rows].sum(axis=0)
            return
        if prices is None:
            raise SpecificationError("give prices (or price indices) with quantities or values, or values with previous_year_prices")
        p, q = _prices_quantities(prices, quantities, values)
        source = quantities if quantities is not None else values
        self.names = [str(c) for c in _frame(source, "values").columns]
        self.index = p.index
        self.years, self.n = _years(p.index, self.start)
        P, Q = p.to_numpy(), q.to_numpy()
        self.V = P * Q
        self._complete()
        pbar = {}
        for y in self.complete:
            rows = self.years == y
            with np.errstate(all="ignore"):
                pbar[y] = self.V[rows].sum(axis=0) / Q[rows].sum(axis=0)
        self.W = np.full_like(P, np.nan)
        self.X = np.full_like(P, np.nan)
        for i, y in enumerate(self.years):
            if y in pbar:
                self.X[i] = Q[i] * pbar[y]
            if y - 1 in pbar:
                self.W[i] = Q[i] * pbar[y - 1]
            elif self.complete and y == self.complete[0]:
                self.W[i] = Q[i] * pbar[y]

    def _complete(self) -> None:
        """The years with every period and every value: their annual totals and average prices exist."""
        from .aggregation import conversion_matrix

        ok = ~np.isnan(self.V).any(axis=1)
        self.complete = []
        for y in np.unique(self.years):
            rows = (self.years == y) & ok
            if rows.sum() == self.n:
                self.complete.append(int(y))
        if not self.complete:
            raise DataError("chain-linking needs at least one complete year of data")
        if self.complete != list(range(self.complete[0], self.complete[-1] + 1)):
            raise DataError("a year in the middle of the data is incomplete: chain-linking needs every year between the first and last")
        full = np.isin(self.years, self.complete)
        high = self.index[full]
        if self.n == 1:
            C = np.eye(len(high))
        elif self.start == 1:
            C = conversion_matrix(pd.PeriodIndex([pd.Period(year=y, freq="Y") for y in self.complete]), high, "sum")
        else:  # years starting in another month: each year's periods summed
            C = (np.asarray(self.complete)[:, None] == self.years[full][None, :]).astype(float)
        self._annual_rows = full
        self._C = C

    def annual(self, x: np.ndarray) -> dict[int, np.ndarray]:
        """Annual sums of ``x`` (rows: periods) for the complete years."""
        sums = self._C @ x[self._annual_rows]
        return {y: sums[k] for k, y in enumerate(self.complete)}

    def chained(self, cols: Sequence[int], method: str) -> tuple[np.ndarray, dict[int, float]]:
        """The chain-linked volume of components ``cols`` (not yet scaled to a reference year), and the link factor
        L(y) of each year's periods (annual overlap)."""
        W = self.W[:, cols].sum(axis=1)
        V = self.V[:, cols].sum(axis=1)
        out = np.full(len(W), np.nan)
        y0 = self.complete[0]
        links: dict[int, float] = {}
        if method == "annual-overlap" or self.n == 1:
            WA, VA = self.annual(W[:, None]), self.annual(V[:, None])
            L = 1.0
            for y in range(y0, self.years.max() + 1):
                rows = self.years == y
                links[y] = L
                out[rows] = L * W[rows]
                if y not in WA:
                    break
                L = L * float(WA[y][0]) / float(VA[y][0])
            return out, links
        if self.X is None:
            raise SpecificationError(f"the {method} method needs each quarter at its own year's average prices: give prices "
                                     "with quantities or values, not values at previous-year prices")
        X = self.X[:, cols].sum(axis=1)
        pos = np.arange(len(W))
        for i in pos:
            y = self.years[i]
            if y < y0:
                continue
            if y == y0:
                out[i] = W[i]
                continue
            if method == "one-period-overlap":
                prev = np.flatnonzero(self.years == y - 1)
                j = prev[-1] if len(prev) == self.n else None
            else:  # over the year: the same period of the year before
                j = i - self.n if i - self.n >= 0 and self.years[i - self.n] == y - 1 else None
            if j is None:
                continue
            with np.errstate(all="ignore"):
                out[i] = W[i] * out[j] / X[j]
        return out, links


def _year_of(vol: _Volumes, reference: Any) -> int:
    """The year ``reference`` names: a year's number (with ``year_start``, the calendar year it ends in), ``"2020/21"``
    or ``"2020-21"`` (a year starting in one calendar year and ending in the next), or any period within it (``"2020Q2"``)."""
    if isinstance(reference, (int, np.integer)) and not isinstance(reference, bool):
        return int(reference)
    if isinstance(reference, float) and reference.is_integer():
        return int(reference)
    text = str(reference).strip()
    from .data.dataset import fiscal_year_label, is_month_text

    pair = None if is_month_text(text) else fiscal_year_label(text)  # "2020-12" is a month; "2020-21" names a year
    if pair is not None:
        first, end = pair
        if end != first + 1:
            raise SpecificationError(f"{reference!r} is not a year: write 2020/21 for the year from 2020 into 2021")
        if vol.start == 1:
            raise SpecificationError(f"{reference!r} names a year that does not start in January: give year_start too")
        return end
    period = reference if isinstance(reference, pd.Period) else _period(text)
    if period.freqstr.startswith(("Y", "A")):
        return int(period.year)
    if vol.start == 1:
        return int(period.asfreq("Y", how="end").year)
    return _fiscal_year(period.start_time, vol.start)


def _reference(vol: _Volumes, reference: Any) -> int:
    if reference is None or (isinstance(reference, str) and not reference.strip()):
        return vol.complete[0]
    year = _year_of(vol, reference)
    if year not in vol.complete:
        raise DataError(f"the reference year {reference} is not a complete year of the data ({vol.complete[0]} to {vol.complete[-1]}"
                        f"{_named(vol)})")
    return year


def _named(vol: _Volumes) -> str:
    """How the years are named, for messages, when they do not start in January."""
    if vol.start == 1:
        return ""
    return (f", years from {MONTHS[vol.start - 1].title()} named by the calendar year they end in")


def _year_attrs(vol: _Volumes, **more: Any) -> dict[str, Any]:
    """What a chain-linked result records about its years: the first month (``year_start``), the period the
    one-period overlap (one quarter or one month) links at, and the complete years."""
    last = (vol.start - 2) % 12 + 1  # the month before the year starts: the year's last month
    period = MONTHS[last - 1].title() if vol.n == 12 else f"the quarter ending in {MONTHS[last - 1].title()}" if vol.n == 4 else "the year"
    return {**more, "year_start": vol.start, "link_period": period, "years": (vol.complete[0], vol.complete[-1])}


def _chain_method(method: str) -> str:
    """The chain-linking method by its name, the earlier ``one-quarter-overlap`` taken as ``one-period-overlap``."""
    method = CHAIN_ALIASES.get(method, method)
    if method not in CHAIN_METHODS:
        raise SpecificationError(f"method is one of {', '.join(CHAIN_METHODS)}, not {method!r}")
    return method


@maturity("beta")
def chain_link(values: pd.DataFrame | None = None, prices: pd.DataFrame | None = None, *, quantities: pd.DataFrame | None = None,
               previous_year_prices: pd.DataFrame | None = None, method: ChainMethod = "annual-overlap",
               reference: Any = None, year_start: int | str | None = None) -> pd.DataFrame:
    """Chain-linked volumes of an aggregate and its components (IMF QNA Manual 2017, chapter 8), from each component's
    current-price ``values`` and ``prices`` (a price index or deflator; or ``quantities`` and ``prices``; or ``values``
    and ``previous_year_prices``, its values at the previous year's average prices, which the first year may lack:
    its quarters are then spread as its current-price values). ``method``: ``annual-overlap``,
    ``one-period-overlap`` (the one-quarter overlap of quarterly data, a one-month overlap of monthly data; its
    earlier name ``one-quarter-overlap`` still works) or ``over-the-year`` (the same for annual data). ``reference``:
    the year whose annual sum
    equals its current-price value (the first complete year by default). ``year_start``: the first month of the
    year the links use, for quarterly and monthly data (4 or ``"april"`` for an April-March fiscal year; January by
    default); the years are then named by the calendar year they end in (2021 is April 2020 to March 2021, as
    pandas' ``Y-MAR``), and ``reference`` is such a year (2021, ``"2020/21"``, or a period in it). Columns: each
    component, ``total``, and ``discrepancy`` (total less the sum of the components: chain-linked volumes do not add
    up); ``attrs`` records the method, the reference year, ``year_start`` and the period the one-period overlap
    links at."""
    method = _chain_method(method)
    vol = _Volumes(values, prices, quantities, previous_year_prices, year_start)
    if {"total", "discrepancy"} & set(vol.names):
        raise SpecificationError("a component is named total or discrepancy: rename it")
    ref = _reference(vol, reference)
    rows = vol.years == ref
    out = {}
    for k, name in enumerate([*vol.names, "total"]):
        cols = [k] if k < len(vol.names) else list(range(len(vol.names)))
        level, _ = vol.chained(cols, method)
        scale = vol.V[rows][:, cols].sum() / level[rows].sum()
        out[name] = level * scale
    frame = pd.DataFrame(out, index=vol.index)
    frame["discrepancy"] = frame["total"] - frame[vol.names].sum(axis=1, min_count=len(vol.names))
    frame.attrs.update(_year_attrs(vol, method=method, reference=ref))
    return frame


def fisher_contributions(levels: Any, quantity_relatives: Any, price_relatives: Any = None) -> tuple[float, np.ndarray]:
    """The Fisher quantity index Q between two periods and each component's additive contribution C_i to its change,
    ``sum C_i = Q - 1`` (Reinsdorf, Diewert and Ehemann 2002; the BEA's formula): ``levels``, the components' values
    in the first period; ``quantity_relatives`` q_t / q_{t-1}; ``price_relatives`` p_t / p_{t-1} (1 if None)."""
    v = np.asarray(levels, dtype=float)
    r = np.asarray(quantity_relatives, dtype=float)
    p = np.ones_like(v) if price_relatives is None else np.asarray(price_relatives, dtype=float)
    A, B, C, D = v.sum(), (v * r).sum(), (v * p).sum(), (v * p * r).sum()
    if min(A, B, C, D) <= 0:
        raise DataError("a Fisher index needs a positive total value, before and after (a component may be negative, "
                        "such as imports, but the total must stay positive)")
    Q = float(np.sqrt((B / A) * (D / C)))
    P = float(np.sqrt((C / A) * (D / B)))
    weight = p / P + 1.0
    return Q, weight * v * (r - 1.0) / float((weight * v).sum())


@maturity("beta")
def contributions_to_growth(values: pd.DataFrame | None = None, prices: pd.DataFrame | None = None, *,
                            quantities: pd.DataFrame | None = None, previous_year_prices: pd.DataFrame | None = None,
                            method: ContributionMethod = "fisher", year_start: int | str | None = None,
                            change: Change = "period") -> pd.DataFrame:
    """Each component's contribution, in percentage points, to the percentage change of a chained aggregate
    (``total``), adding up to it exactly: ``fisher`` (a Fisher index chained period to period, the BEA's
    contributions), ``annual-overlap`` (the annual-overlap chain-linked Laspeyres volume of ``chain_link``) or
    ``laspeyres`` (a Laspeyres index chained period to period). ``change``: ``period``, the change on the period
    before; ``year``, the change on the same period a year before (the four-quarter or 12-month change; for annual
    data the two are the same). Inputs, and ``year_start`` (the annual overlap's years), as ``chain_link``'s.

    The year-on-year contributions to the annual-overlap volume are the QNA Manual's (IMF 2017, chapter 8, paragraph
    8.88, equation 31): the change at the previous year's annual chain deflators, plus an adjustment for the change
    in the component's relative deflator between the two years before (none in the year after the first, whose
    relative deflators are taken as unchanged). For the chained Fisher and Laspeyres indices they are the
    period-on-period contributions of the year's periods, each weighted by the aggregate's level at the start of its
    period relative to a year before, which add up because the changes do: Q(t) / Q(t - n) - 1 is
    sum_k (Q(k - 1) / Q(t - n)) (Q(k) / Q(k - 1) - 1) over the n periods k of the year to t."""
    if method not in CONTRIBUTION_METHODS:
        raise SpecificationError(f"method is one of {', '.join(CONTRIBUTION_METHODS)}, not {method!r}")
    if change not in CHANGES:
        raise SpecificationError(f"change is period (on the period before) or year (on a year before), not {change!r}")
    given = {"values": values, "prices": prices, "quantities": quantities, "previous_year_prices": previous_year_prices}
    grid, rows = _calendar(given.values())
    if grid is not None:  # a period missing from the data is a gap, not the next row: its changes, and those across it, are blank
        given = {k: (None if x is None else x.reindex(grid)) for k, x in given.items()}
    out = _contributions(**given, method=method, year_start=year_start, change=change)
    if grid is not None:
        attrs = dict(out.attrs)
        out = out.loc[out.index.isin(rows)]
        out.attrs.update(attrs)
    return out


def _calendar(inputs: Any) -> tuple[pd.PeriodIndex | None, pd.Index | None]:
    """The complete run of periods the inputs span (each period once, gaps filled), and the periods they have; None
    when they are not on periods of one frequency (the methods then say what they need)."""
    indexes = [x.index for x in inputs if isinstance(x, (pd.Series, pd.DataFrame))]
    if not indexes or not all(isinstance(i, pd.PeriodIndex) and len(i) for i in indexes) or len({i.freqstr for i in indexes}) != 1:
        return None, None
    rows = indexes[0]
    for i in indexes[1:]:
        rows = rows.union(i)
    return calendar_grid(rows, named=False), rows


def _contributions(values: Any, prices: Any, quantities: Any, previous_year_prices: Any, method: str, year_start: Any,
                   change: str) -> pd.DataFrame:
    """``contributions_to_growth`` on inputs whose rows are consecutive periods."""
    if method == "annual-overlap":
        vol = _Volumes(values, prices, quantities, previous_year_prices, year_start)
        out = _annual_overlap_contributions(vol) if change == "period" else _annual_overlap_year_on_year(vol)
        out.attrs.update(_year_attrs(vol, method=method, change=change))
        return out
    if _month(year_start) != 1:
        raise SpecificationError(f"year_start is for the annual-overlap contributions; {method} contributions are period to "
                                 "period, with no year to link on")
    if previous_year_prices is not None:
        raise SpecificationError(f"{method} contributions need prices with values or quantities")
    p, q = _prices_quantities(prices, quantities, values)
    names = [str(c) for c in _frame(quantities if quantities is not None else values, "values").columns]
    P, Q = p.to_numpy(), q.to_numpy()
    out = np.full((len(P), len(names) + 1), np.nan)
    for t in range(1, len(P)):
        v0 = P[t - 1] * Q[t - 1]
        if np.isnan(v0).any() or np.isnan(P[t]).any() or np.isnan(Q[t]).any():
            continue
        with np.errstate(all="ignore"):
            r, pr = Q[t] / Q[t - 1], P[t] / P[t - 1]
        if method == "fisher":
            total, parts = fisher_contributions(v0, r, pr)
            out[t, :-1], out[t, -1] = 100.0 * parts, 100.0 * (total - 1.0)
        else:
            parts = v0 * (r - 1.0) / v0.sum()
            out[t, :-1], out[t, -1] = 100.0 * parts, 100.0 * parts.sum()
    if change == "year":
        out = _cumulated(out, _years(p.index)[1])
    frame = pd.DataFrame(out, index=p.index, columns=[*names, "total"])
    frame.attrs.update(method=method, change=change)
    return frame


def _cumulated(period: np.ndarray, n: int) -> np.ndarray:
    """Contributions to the change over n periods from those to each period's change (percentage points; the last
    column the total): sum_k (I(k - 1) / I(t - n)) C(k) over the n periods k to t, with I the chained level."""
    growth = period[:, -1] / 100.0
    out = np.full_like(period, np.nan)
    for t in range(n, len(period)):
        steps = growth[t - n + 1:t + 1]
        if np.isnan(period[t - n + 1:t + 1]).any():
            continue
        level = np.concatenate([[1.0], np.cumprod(1.0 + steps)[:-1]])  # I(k - 1) / I(t - n)
        out[t] = level @ period[t - n + 1:t + 1]
    return out


def _annual_overlap_year_on_year(vol: _Volumes) -> pd.DataFrame:
    """Contributions to the change on the same period of the year before of the annual-overlap chain-linked volume:
    the QNA Manual's equation (31), equation (30) with the same period of the year before in place of the last one
    (no adjustment into the year after the first, whose relative deflators are taken as unchanged)."""
    x, z, X, Z, relative = _chained_shares(vol)
    n = vol.n
    out = np.full((len(z), len(vol.names) + 1), np.nan)
    for t in range(n, len(z)):
        y, before = int(vol.years[t]), t - n
        if int(vol.years[before]) != y - 1 or y - 1 not in relative or not np.isfinite(z[before]) or not np.isfinite(z[t]):
            continue
        now = relative[y - 1]
        then = relative.get(y - 2, now)
        share = x[before] / z[before] - X[y - 1] / Z[y - 1]
        out[t, :-1] = 100.0 * ((x[t] - x[before]) / z[before] * now + share * (now - then))
        out[t, -1] = 100.0 * (z[t] / z[before] - 1.0)
    return pd.DataFrame(out, index=vol.index, columns=[*vol.names, "total"])


def _chained_shares(vol: _Volumes) -> tuple[np.ndarray, np.ndarray, dict[int, np.ndarray], dict[int, float], dict[int, np.ndarray]]:
    """What the QNA Manual's contribution formulas (2017, chapter 8, equations 29-31) are written in: each component's
    annual-overlap chain-linked volume x (a column each) and the aggregate's z, unscaled (the formulas are the same at
    any reference year); their annual sums X and Z; and each component's annual chain deflator relative to the
    aggregate's, D_i(y) / D_z(y) with D = V / X."""
    cols = list(range(len(vol.names)))
    z, _ = vol.chained(cols, "annual-overlap")
    x = np.column_stack([vol.chained([k], "annual-overlap")[0] for k in cols])
    XA, ZA, VA = vol.annual(x), vol.annual(z[:, None]), vol.annual(vol.V)
    Z = {y: float(ZA[y][0]) for y in ZA}
    with np.errstate(all="ignore"):
        relative = {y: (VA[y] / XA[y]) / (VA[y].sum() / Z[y]) for y in XA}
    return x, z, XA, Z, relative


def _annual_overlap_contributions(vol: _Volumes) -> pd.DataFrame:
    """Contributions to the period-on-period change of the annual-overlap chain-linked volume: the QNA Manual's
    equation (29) within a year, the change at the previous year's relative annual chain deflator, and equation (30)
    across the year boundary, which adds an adjustment for the change in that relative deflator between the two
    years before (none into the year after the first, whose relative deflators are taken as unchanged). In the first
    year, where there is no year before, the change at that year's own prices (all its deflators are 1)."""
    x, z, X, Z, relative = _chained_shares(vol)
    ones = np.ones(len(vol.names))
    out = np.full((len(z), len(vol.names) + 1), np.nan)
    for t in range(1, len(z)):
        y, y_before = int(vol.years[t]), int(vol.years[t - 1])
        if not np.isfinite(z[t - 1]) or not np.isfinite(z[t]):
            continue
        if y == y_before:  # equation (29)
            change = (x[t] - x[t - 1]) / z[t - 1] * relative.get(y - 1, ones)
        elif y == y_before + 1 and y_before in relative:  # equation (30)
            now = relative[y_before]
            then = relative.get(y_before - 1, now)
            share = x[t - 1] / z[t - 1] - X[y_before] / Z[y_before]
            change = (x[t] - x[t - 1]) / z[t - 1] * now + share * (now - then)
        else:
            continue
        out[t, :-1] = 100.0 * change
        out[t, -1] = 100.0 * (z[t] / z[t - 1] - 1.0)
    return pd.DataFrame(out, index=vol.index, columns=[*vol.names, "total"])


# -- on a dataset (the Index numbers dialog's steps) ----------------------------------------------------------------


def _names(value: str | Sequence[str] | None) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [v for v in value.replace(",", " ").split() if v]
    return [str(v) for v in value]


def _columns(data: Dataset, names: str | Sequence[str] | None) -> pd.DataFrame | None:
    from .errors import NotFoundError

    picked = _names(names)
    if not picked:
        return None
    for n in picked:
        if n not in data.names:
            raise NotFoundError(f"no series {n!r} in the data")
    return data.frame[picked].astype(float)


def _by_entity(data: Dataset, compute: Callable[..., dict[str, pd.Series]],
               *names: str | Sequence[str] | None) -> dict[str, pd.Series]:
    """``compute`` on the named series (a frame each, or None) of a time series dataset, or of each entity of a panel
    on its own (its own base, reference year and complete years, as the formula functions do), its results put back
    on the dataset's rows. A problem with one entity's data is raised with the entity named."""
    if data.time_axis is None:
        raise DataError("index numbers need a time axis: a time series or a panel")
    frames = [_columns(data, n) for n in names]
    index = data.frame.index
    if not isinstance(index, pd.MultiIndex):
        return {k: v.reindex(index) for k, v in compute(*frames).items()}
    time = data.time_axis.name
    keys = [n for n in index.names if n != time]
    out: dict[str, np.ndarray] = {}
    for key, rows in pd.Series(0, index=index).groupby(level=keys, sort=False).indices.items():
        times = index[rows].get_level_values(time)
        parts = [None if f is None else f.iloc[rows].set_axis(times) for f in frames]
        try:
            result = compute(*parts)
        except DataError as exc:
            label = ", ".join(f"{k}={v}" for k, v in zip(keys, key if isinstance(key, tuple) else (key,), strict=True))
            raise DataError(f"{label}: {exc}") from exc
        for name, series in result.items():
            out.setdefault(name, np.full(len(index), np.nan))[rows] = series.reindex(times).to_numpy(dtype=float)
    return {k: pd.Series(v, index=index) for k, v in out.items()}


def _added(data: Dataset, series: dict[str, pd.Series], described: dict[str, dict[str, Any]] | None = None) -> Dataset:
    for name in series:
        if not str(name).isidentifier():
            raise SpecificationError(f"{name!r} is not a valid series name")
    out = data.with_series(**series)
    return _described(out, described or {})


def _described(data: Dataset, described: dict[str, dict[str, Any]]) -> Dataset:
    """``data`` with the series named in ``described`` given those ``Variable`` fields (``extra`` merged into theirs)."""
    from dataclasses import replace

    from .data import Dataset

    if not described:
        return data
    variables = dict(data.variables)
    for name, fields in described.items():
        old = variables[name]
        fields = dict(fields)
        if "extra" in fields:
            fields["extra"] = {**old.extra, **fields["extra"]}
        variables[name] = replace(old, **fields)
    return Dataset(data.frame, data.axes, variables, data.flags, data.meta)


def _base_text(base: Any) -> str | None:
    """A base, overlap or weight period as the metadata records it: ``"2020"``, ``"2020Q1"``, ``"2019:2021"``."""
    if base is None or (isinstance(base, str) and not base.strip()):
        return None
    if isinstance(base, (tuple, list)):
        return ":".join(str(_base_text(b)) for b in base)
    if isinstance(base, float) and base.is_integer():
        base = int(base)
    return str(base).strip()


def _one(found: Sequence[Any]) -> Any:
    """The value each entity of a panel gave, if they all gave the same one (None otherwise, or if none did)."""
    values = {repr(v): v for v in found}
    return next(iter(values.values())) if len(values) == 1 else None


def _year_name(year: int | None, start: int) -> str | None:
    """A chain-linking year as the metadata records it: ``"2020"``, or ``"2020/21"`` when years start in another month."""
    if year is None:
        return None
    return str(year) if start == 1 else f"{year - 1}/{str(year)[2:]}"


def _common_units(data: Dataset, names: Sequence[str]) -> dict[str, Any]:
    """The units and scale of the named series, when they all share them (a chain-linked volume keeps its components')."""
    found = {(data.variables[n].units, data.variables[n].scale) for n in names if n in data.variables}
    if len(found) == 1:
        units, scale = found.pop()
        return {"units": units, "scale": scale} if units else {}
    return {}


@maturity("beta")
@positional(4)
@api("pymetrix:with_index")
def with_index(data: Dataset, name: str, prices: str | Sequence[str], quantities: str | Sequence[str] = (), *,
               values: str | Sequence[str] = (), kind: Literal["price", "quantity"] = "price", formula: Formula = "fisher",
               chained: bool = False, base: Any = None, value: float = 100.0, weight_period: Any = None) -> Dataset:
    """``data`` with a price (or quantity, ``kind``) index ``name`` of the items whose prices and quantities (or
    values) are series of ``data``: ``price_index`` or ``quantity_index`` on those series (in a panel, each entity's
    own, on its own base: the first period it has by default). ``weight_period``: the Lowe and Young indices' (a
    price index). The new series records its base (``Variable.base_period``: the index reference period), and in
    ``extra["index"]`` the formula, the value at the base and the weight period."""
    from .metadata import Measure

    if not _names(prices):
        raise SpecificationError("give the items' price series")
    if kind not in ("price", "quantity"):
        raise SpecificationError(f"kind is price or quantity, not {kind!r}")
    if kind == "quantity" and weight_period is not None:
        raise SpecificationError("weight_period is for a Lowe or Young price index")
    bases: list[Any] = []

    def compute(p: pd.DataFrame, q: pd.DataFrame | None, v: pd.DataFrame | None) -> dict[str, pd.Series]:
        options = {"weight_period": weight_period} if weight_period is not None else {}
        fn: Callable[..., pd.Series] = price_index if kind == "price" else quantity_index
        out = fn(p, q, values=v, formula=formula, chained=chained, base=base, value=value, **options)
        bases.append(_base_text(base) if base is not None else str(out.index[0]) if len(out) else None)
        return {name: out}

    out = _by_entity(data, compute, prices, quantities, values)
    about = {"operation": f"{kind}_index", "formula": formula, "chained": bool(chained), "reference_value": float(value)}
    if weight_period is not None:
        about["weight_period"] = _base_text(weight_period)
    return _added(data, out, {name: {"measure": Measure.INDEX, "base_period": _one(bases), "extra": {"index": about}}})


@maturity("beta")
@positional(4)
@api("pymetrix:with_chain_linked")
def with_chain_linked(data: Dataset, name: str, values: str | Sequence[str], prices: str | Sequence[str] = (), *,
                      quantities: str | Sequence[str] = (), previous_year_prices: str | Sequence[str] = (),
                      method: ChainMethod = "annual-overlap", reference: Any = None, components: bool = False,
                      year_start: int | str | None = None) -> Dataset:
    """``data`` with the chain-linked volume ``name`` of the components whose series are named (``chain_link``), its
    ``{name}_discrepancy`` (the total less the sum of the chain-linked components) and, with ``components``, each
    component's chain-linked volume ``{name}_{component}``. ``values`` names the current-price series (or, with
    ``quantities``, is left empty). ``year_start``: the first month of the years linked on (``chain_link``). In a
    panel, each entity is chain-linked on its own, to its own reference year (the first complete year it has by
    default). The new series are at chained prices (``Variable.prices``), with the reference year as their
    ``base_period`` (``"2020/21"`` for a year from April) and the method, ``year_start`` and the period linked at in
    ``extra["index"]``; they keep the current-price series' units when those all share them."""
    from .metadata import Prices

    method = _chain_method(method)
    found: list[dict[str, Any]] = []

    def compute(v: Any, p: Any, q: Any, w: Any) -> dict[str, pd.Series]:
        frame = chain_link(v, p, quantities=q, previous_year_prices=w, method=method, reference=reference, year_start=year_start)
        found.append(frame.attrs)
        out = {name: frame["total"], f"{name}_discrepancy": frame["discrepancy"]}
        if components:
            out.update({f"{name}_{c}": frame[c] for c in frame.columns if c not in ("total", "discrepancy")})
        return out

    out = _by_entity(data, compute, values, prices, quantities, previous_year_prices)
    start = _month(year_start)
    year = _one([a["reference"] for a in found])
    about = {"operation": "chain_link", "method": method, "reference": year, "year_start": start,
             "link_period": _one([a["link_period"] for a in found])}
    fields = {"prices": Prices.CHAINED, "base_period": _year_name(year, start), "extra": {"index": about},
              **_common_units(data, _names(values))}
    return _added(data, out, {n: fields for n in out})


@maturity("beta")
@positional(4)
@api("pymetrix:with_contributions")
def with_contributions(data: Dataset, name: str, values: str | Sequence[str], prices: str | Sequence[str] = (), *,
                       quantities: str | Sequence[str] = (), previous_year_prices: str | Sequence[str] = (),
                       method: ContributionMethod = "fisher", year_start: int | str | None = None,
                       change: Change = "period") -> Dataset:
    """``data`` with the aggregate's percentage change ``name`` and each component's contribution to it, in
    percentage points, ``{name}_{component}`` (``contributions_to_growth``; ``year_start`` for the annual overlap;
    ``change="year"`` for the change on a year before). In a panel, each entity's own. The series record their units
    (percent, percentage points) and the method and change in ``extra["index"]``."""
    from .metadata import Measure

    def compute(v: Any, p: Any, q: Any, w: Any) -> dict[str, pd.Series]:
        frame = contributions_to_growth(v, p, quantities=q, previous_year_prices=w, method=method, year_start=year_start,
                                        change=change)
        out = {name: frame["total"]}
        out.update({f"{name}_{c}": frame[c] for c in frame.columns if c != "total"})
        return out

    out = _by_entity(data, compute, values, prices, quantities, previous_year_prices)
    about = {"extra": {"index": {"operation": "contributions", "method": method, "change": change}}, "measure": Measure.RATE}
    return _added(data, out, {n: {**about, "units": "percent" if n == name else "percentage points"} for n in out})


# -- formula functions ------------------------------------------------------------------------------------------------

WORDS = {"ratio": ("method", "ratio"), "difference": ("method", "difference"), "backward": ("backcast", True),
         "forward": ("backcast", False)}


def formula_metadata(expr: str, variables: Any) -> dict[str, Any]:
    """The description of a series made by the formula ``expr`` when it is an index-number operation, as ``Variable``
    fields (``Dataset.with_series`` and ``derive`` give them to the series): ``rebase(x, base[, value])`` is an index
    (``Measure.INDEX``) with ``base_period`` the base, keeping x's ``prices``; ``splice(old, new, ...)`` keeps the
    description of the series whose level it keeps (new, or old going forward); ``deflate(nominal, price[, base])``
    is at constant prices (``Prices.CONSTANT``) of the base (else of the price index's own base), in nominal's
    units; ``implicit_deflator(nominal, real[, value])`` is an index with real's base. ``extra["index"]`` records the
    operation and its options (the value at the base, the overlap). Any other formula: no fields. ``variables``: the
    dataset's ``Variable`` of each series, by name."""
    from .expr import parse_expression
    from .expr.nodes import Call, ExpressionError

    if not str(expr).lstrip("( ").startswith(("rebase", "splice", "deflate", "implicit_deflator")):
        return {}  # most formulas: not parsed again
    try:
        node = parse_expression(expr)
    except ExpressionError:
        return {}
    if not isinstance(node, Call) or node.fn not in ("rebase", "splice", "deflate", "implicit_deflator"):
        return {}
    return _call_metadata(node, variables)


def _argument(node: Any) -> Any:
    """A constant argument of a series operation: a number, or text in quotes."""
    from .expr.nodes import Num, Text

    return node.id if isinstance(node, Text) else node.value if isinstance(node, Num) else None


def _input_metadata(node: Any, variables: Any) -> dict[str, Any]:
    """What is known of a series argument: its ``Variable``'s description, or that of the operation that makes it."""
    from .expr.nodes import Call, Name

    if isinstance(node, Name) and node.lag == 0 and node.id in variables:
        v = variables[node.id]
        return {"base_period": v.base_period, "prices": v.prices, "units": v.units, "scale": v.scale, "measure": v.measure}
    if isinstance(node, Call) and node.fn in ("rebase", "splice", "deflate", "implicit_deflator"):
        return _call_metadata(node, variables)
    return {}


def _call_metadata(node: Any, variables: Any) -> dict[str, Any]:
    from .expr.nodes import SERIES_OP_INPUTS, Name
    from .metadata import Measure, Prices

    k = SERIES_OP_INPUTS[node.fn]
    inputs = [_input_metadata(a, variables) for a in node.args[:k]]
    constants = [_argument(a) for a in node.args[k:]]
    if node.fn == "rebase":
        value = float(constants[1]) if len(constants) > 1 else 100.0
        out: dict[str, Any] = {"measure": Measure.INDEX, "base_period": _base_text(constants[0])}
        if inputs[0].get("prices") not in (None, Prices.NONE):
            out["prices"] = inputs[0]["prices"]
        about: dict[str, Any] = {"operation": "rebase", "reference_value": value}
    elif node.fn == "splice":
        options: dict[str, Any] = {"at": None, "method": "ratio", "backcast": True}
        for c in constants:
            word = WORDS.get(str(c).strip().lower())
            if word:
                options[word[0]] = word[1]
            else:
                options["at"] = _base_text(c)
        out = {k: v for k, v in inputs[1 if options["backcast"] else 0].items() if v not in (None, "")}
        about = {"operation": "splice", **options}
    elif node.fn == "deflate":
        value = float(constants[1]) if len(constants) > 1 else 100.0
        base = _base_text(constants[0]) if constants else inputs[1].get("base_period")
        out = {k: v for k, v in inputs[0].items() if k in ("units", "scale", "measure") and v not in (None, "")}
        out.update(prices=Prices.CONSTANT, base_period=base)
        about = {"operation": "deflate", "reference_value": value}
        if isinstance(node.args[1], Name):
            about["price"] = node.args[1].id
    else:  # implicit_deflator
        value = float(constants[0]) if constants else 100.0
        out = {"measure": Measure.INDEX, "base_period": inputs[1].get("base_period")}
        about = {"operation": "implicit_deflator", "reference_value": value}
    return {**out, "extra": {"index": about}}


def series_call(fn: str, series: Sequence[pd.Series], constants: Sequence[Any], time: str | None = None) -> pd.Series:
    """The formula functions ``rebase(x, base[, value])``, ``splice(old, new[, at][, "difference"][, "forward"])``,
    ``deflate(nominal, price[, base[, value]])`` and ``implicit_deflator(nominal, real[, value])`` on series (within each entity of a panel, along the time axis
    ``time``); ``constants`` are the arguments after the series (dates as text, numbers)."""

    def one(parts: Sequence[pd.Series]) -> pd.Series:
        if fn == "rebase":
            return rebase(parts[0], constants[0], **({"value": float(constants[1])} if len(constants) > 1 else {}))
        if fn == "deflate":
            base = constants[0] if constants else None
            return deflate(parts[0], parts[1], base=base, **({"value": float(constants[1])} if len(constants) > 1 else {}))
        if fn == "implicit_deflator":
            return implicit_deflator(parts[0], parts[1], *(float(c) for c in constants))
        options: dict[str, Any] = {}
        for c in constants:
            word = WORDS.get(str(c).strip().lower())
            if word:
                options[word[0]] = word[1]
            else:
                options["at"] = c
        return splice(parts[0], parts[1], **options).reindex(parts[0].index)

    first = series[0]
    index = first.index
    series = [s.reindex(index).astype(float) for s in series]
    if not isinstance(index, pd.MultiIndex):
        return one(series).reindex(index)
    names = list(index.names)
    level = names.index(time) if time in names else next(
        (i for i in range(index.nlevels) if isinstance(index.levels[i], (pd.PeriodIndex, pd.DatetimeIndex))), index.nlevels - 1)
    keys = [n for i, n in enumerate(names) if i != level]
    out = pd.Series(np.nan, index=index)
    frame = pd.DataFrame({f"s{k}": s.to_numpy() for k, s in enumerate(series)}, index=index)
    for _, part in frame.groupby(level=keys, sort=False):
        times = part.index.get_level_values(level)
        parts = [pd.Series(part[f"s{k}"].to_numpy(), index=times) for k in range(len(series))]
        out.loc[part.index] = one(parts).reindex(times).to_numpy()
    return out
