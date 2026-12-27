"""The debt's structure for ``DSA.simulate``: maturity buckets, their currency and the dates their interest reprices.

A ``DebtStructure`` splits the debt at the end of the last year of history into ``DebtBucket``s, each a share of the
debt in local or foreign currency, with a coupon, the year its principal falls due and the years its rate resets to
the market rate of its currency. The effective interest rate, amortisation and foreign-currency share that the
assumptions otherwise give are then worked out year by year, draw by draw, from the buckets and the market rates
(which ``mapping`` can draw: ``market_rate_local``, ``market_rate_foreign``). The identity is the engine's own,
stepped one year at a time (``engine.project``); this module only keeps the stocks.

For each year t, with stocks at the end of t-1 in per cent of that year's GDP:

1. a bucket whose repricing dates include t pays the market rate of t (plus its spread) from t on;
2. interest in t is each stock times the rate in force, foreign-currency interest at the year's average exchange
   rate, ``rate x stock x (1 + eps) a / rho`` (local: ``rate x stock / rho``), so the effective rate the identity uses
   is ``j = interest x rho / d(t-1)``;
3. every stock is carried to the end of t, a foreign one revalued once by ``(1 + eps)``, all divided by ``rho``;
4. buckets falling due in t are repaid: their value at the end-of-year rate is the year's amortisation;
5. the identity gives d(t); what is not covered by the stocks left is new debt, ``d(t) - remaining``, issued in t at
   t's market rate of its currency, fixed, falling due ``new_maturity`` years later; ``new_foreign_share`` of it in
   foreign currency. The foreign share alpha(t) the identity needs is then the foreign stocks over d(t): with
   intra-year exchange-rate effects (``a`` not 1) it depends on d(t), and is found by fixed-point iteration.

The stocks therefore add up to d(t) in every year and draw, and the exchange rate revalues foreign-currency debt once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from pymetrix.errors import DataError, SpecificationError

from . import engine

CURRENCIES = ("local", "foreign")
MARKET = ("market_rate_local", "market_rate_foreign")
# the inputs a structure gives in place of the assumptions
DERIVED = ("interest", "interest_domestic", "interest_foreign", "fx_share", "short_term_share", "amortisation")
NOTE = ("debt structure: the effective interest rate, amortisation and the foreign-currency and short-term shares "
        "come from the buckets, not the assumptions")


@dataclass(frozen=True)
class DebtBucket:
    """A part of the debt at the end of the last year of history: its share of the debt and how it is serviced.

    ``share``: per cent of the debt. ``currency``: ``"local"`` or ``"foreign"``. ``rate``: the coupon, per cent a year
    (in the bucket's own currency). ``matures``: the year its principal is repaid (None: after the horizon).
    ``reprices``: None (the coupon holds to maturity), ``"annual"`` (the rate is the market rate of each year: a
    floating-rate loan), or the years at which the rate resets to that year's market rate and holds until the next.
    ``spread``: points over the market rate after a reset."""

    name: str
    share: float
    currency: str = "local"
    rate: float = 0.0
    matures: Any = None
    reprices: Any = None
    spread: float = 0.0
    maturity: ClassVar[str] = "experimental"

    def __post_init__(self) -> None:
        if self.currency not in CURRENCIES:
            raise SpecificationError(f"{self.name}: currency is 'local' or 'foreign', not {self.currency!r}")
        for what in ("share", "rate", "spread"):
            if not np.isfinite(float(getattr(self, what))):
                raise SpecificationError(f"{self.name}: {what} is a finite number")
        if float(self.share) < 0:
            raise SpecificationError(f"{self.name}: share is a per cent of the debt, not negative")
        if self.reprices is not None and self.reprices != "annual" and isinstance(self.reprices, str):
            raise SpecificationError(f"{self.name}: reprices is None, 'annual' or a list of years, not {self.reprices!r}")

    def record(self) -> dict[str, Any]:
        reprices = self.reprices if self.reprices in (None, "annual") else [str(y) for y in self.reprices]
        return {"name": self.name, "share": float(self.share), "currency": self.currency, "rate": float(self.rate),
                "matures": None if self.matures is None else str(self.matures), "reprices": reprices,
                "spread": float(self.spread)}


@dataclass(frozen=True)
class DebtStructure:
    """The debt's composition by maturity, currency and repricing, for ``DSA.simulate(..., structure=...)``.

    ``buckets``: ``DebtBucket``s whose shares add up to 100 per cent of the debt at the end of the last year of history
    (their foreign-currency share must equal the profile's ``fx_share`` there, when it gives one).
    ``market_rates``: ``{"local": rate, "foreign": rate}``, per cent a year, one number or ``{year: rate}``: the rate at
    which new debt is issued and repriced debt resets (``mapping`` can draw them as ``market_rate_local`` and
    ``market_rate_foreign``). ``new_maturity``: the years to maturity of new debt (1: it rolls over every year).
    ``new_foreign_share``: per cent of new debt in foreign currency, one number or by year (default: the buckets'
    foreign share). With a structure the effective interest rate, amortisation, short-term and foreign-currency
    shares come from the buckets, not the assumptions."""

    buckets: tuple[DebtBucket, ...]
    market_rates: dict[str, Any] = field(default_factory=dict)
    new_maturity: int = 1
    new_foreign_share: Any = None
    maturity: ClassVar[str] = "experimental"

    def __post_init__(self) -> None:
        buckets = tuple(self.buckets)
        if not buckets or not all(isinstance(b, DebtBucket) for b in buckets):
            raise SpecificationError("buckets is one or more DebtBucket")
        names = [b.name for b in buckets]
        if len(set(names)) != len(names):
            raise SpecificationError(f"each bucket has its own name; {', '.join(sorted({n for n in names if names.count(n) > 1}))} repeat")
        total = sum(float(b.share) for b in buckets)
        if abs(total - 100.0) > 1e-6:
            raise DataError(f"the buckets' shares add up to 100 per cent of the debt, not {total:.10g}")
        unknown = [k for k in self.market_rates if k not in CURRENCIES]
        if unknown:
            raise SpecificationError(f"market_rates is {{'local': ..., 'foreign': ...}}; not {', '.join(unknown)}")
        if "local" not in self.market_rates:
            raise SpecificationError("market_rates needs the local-currency rate (new and repriced local debt)")
        if int(self.new_maturity) != self.new_maturity or int(self.new_maturity) < 1:
            raise SpecificationError(f"new_maturity is a whole number of years, at least 1, not {self.new_maturity!r}")
        object.__setattr__(self, "buckets", buckets)
        object.__setattr__(self, "new_maturity", int(self.new_maturity))

    @property
    def foreign_share(self) -> float:
        """The buckets' foreign-currency share of the debt, per cent."""
        return float(sum(float(b.share) for b in self.buckets if b.currency == "foreign"))

    def baseline_rates(self, years: pd.PeriodIndex) -> dict[str, np.ndarray]:
        """The market rates by year as given (per cent), as ``mapping``'s names: the paths' baseline."""
        from .simulation import _by_year

        return {f"market_rate_{c}": _by_year(v, years, f"market_rates[{c!r}]") for c, v in self.market_rates.items()}

    def new_foreign(self, years: pd.PeriodIndex) -> np.ndarray:
        from .simulation import _by_year

        value = self.foreign_share if self.new_foreign_share is None else self.new_foreign_share
        out = _by_year(value, years, "new_foreign_share") / 100
        if np.any((out < 0) | (out > 1)):
            raise DataError("new_foreign_share is a per cent of new debt, 0 to 100")
        return out

    def check(self, profile_last: pd.Series, years: pd.PeriodIndex) -> list[str]:
        """Refuse a structure that does not fit the profile and the horizon; notes on what it replaces."""
        notes: list[str] = []
        fx = profile_last.get("fx_share", np.nan)
        if pd.notna(fx) and abs(float(fx) - self.foreign_share) > 1e-6:
            raise DataError(f"the buckets' foreign-currency share ({self.foreign_share:g} per cent) is not the "
                            f"profile's fx_share in {profile_last.name} ({float(fx):g})")
        last_hist = years[0] - 1
        for b in self.buckets:
            if b.matures is not None and pd.Period(str(b.matures), freq="Y") <= last_hist:
                raise DataError(f"{b.name} matures in {b.matures}, not after the history ({last_hist})")
            if b.reprices not in (None, "annual"):
                for y in b.reprices:
                    if pd.Period(str(y), freq="Y") <= last_hist:
                        raise DataError(f"{b.name} reprices in {y}, not after the history ({last_hist})")
        needs_foreign = any(b.currency == "foreign" and b.reprices is not None for b in self.buckets) or \
            bool(np.any(self.new_foreign(years) > 0))
        if needs_foreign and "foreign" not in self.market_rates:
            raise SpecificationError("market_rates needs the foreign-currency rate: foreign debt is repriced or issued")
        notes.append(NOTE)
        return notes

    def record(self) -> dict[str, Any]:
        def by_year(v: Any) -> Any:
            return {str(k): float(x) for k, x in dict(v).items()} if isinstance(v, (dict, pd.Series)) else (
                None if v is None else float(v))

        return {"type": "DebtStructure", "buckets": [b.record() for b in self.buckets],
                "market_rates": {k: by_year(v) for k, v in self.market_rates.items()},
                "new_maturity": self.new_maturity, "new_foreign_share": by_year(self.new_foreign_share)}


def _step(d_prev: np.ndarray, x: engine.Drivers, t: int, alpha_prev: np.ndarray, alpha_t: np.ndarray,
          j_t: np.ndarray) -> np.ndarray:
    """One year of the identity (``engine.project`` over the year t), for every draw."""
    one = x.with_(**{f: getattr(x, f)[:, t:t + 1] for f in (*engine.DRIVERS, "short")})
    one = one.with_(alpha=alpha_t[:, None], j=j_t[:, None], alpha0=alpha_prev)
    return engine.project(d_prev, one)[:, 0]


def project(d0: float, x: engine.Drivers, structure: DebtStructure, years: pd.PeriodIndex,
            market: dict[str, np.ndarray]) -> tuple[np.ndarray, engine.Drivers, dict[str, Any]]:
    """Debt by draw and year from the buckets (see the module), the drivers with the effective rate, foreign share
    and amortisation the buckets give (short-term share zero: maturing debt is in amortisation), and what was kept:
    ``{"stocks": {bucket: draws by years}, "new_local", "new_foreign", "new_debt", "amortisation", "interest"}``,
    ratios to GDP (fractions)."""
    n, T = x.g.shape
    buckets = structure.buckets
    L = len(buckets)
    K = L + 2 * T  # the buckets, then each year's new local and foreign debt
    foreign = np.zeros(K, dtype=bool)
    foreign[:L] = [b.currency == "foreign" for b in buckets]
    foreign[L + 1::2] = True
    due = np.full(K, T + 10**6)  # the year index each stock is repaid in
    position = {str(y): i for i, y in enumerate(years)}
    for k, b in enumerate(buckets):
        if b.matures is not None:
            due[k] = position.get(str(pd.Period(str(b.matures), freq="Y")), T + 10**6)
    resets = np.zeros((L, T), dtype=bool)
    for k, b in enumerate(buckets):
        if b.reprices == "annual":
            resets[k] = True
        elif b.reprices is not None:
            for y in b.reprices:
                i = position.get(str(pd.Period(str(y), freq="Y")))
                if i is not None:
                    resets[k, i] = True
    m_local = market["market_rate_local"] / 100
    m_foreign = market.get("market_rate_foreign", np.full((n, T), np.nan)) / 100
    phi = structure.new_foreign(years)
    stock = np.zeros((n, K))
    stock[:, :L] = d0 * np.array([float(b.share) for b in buckets]) / 100
    rate = np.zeros((n, K))
    rate[:, :L] = np.array([float(b.rate) for b in buckets]) / 100
    spread = np.array([float(b.spread) for b in buckets]) / 100
    d = np.empty((n, T))
    alpha = np.empty((n, T))
    j = np.empty((n, T))
    i_nv = np.empty((n, T))
    amort = np.empty((n, T))
    interest = np.empty((n, T))
    interest_nv = np.empty((n, T))
    new_debt = np.empty((n, T))
    kept = {b.name: np.empty((n, T)) for b in buckets}
    new_local, new_foreign = np.empty((n, T)), np.empty((n, T))
    d_prev = np.full(n, float(d0))
    alpha_prev = np.full(n, structure.foreign_share / 100)
    for t in range(T):
        rho = (1 + x.g[:, t]) * (1 + x.pi[:, t])
        eps, a = x.eps[:, t], x.a[:, t]
        for k in np.flatnonzero(resets[:, t]):
            m = m_foreign[:, t] if foreign[k] else m_local[:, t]
            rate[:, k] = m + spread[k]
        live = stock != 0
        service = np.where(foreign, (1 + eps[:, None]) * a[:, None], 1.0)
        interest[:, t] = np.where(live, rate * stock * service, 0.0).sum(axis=1) / rho
        interest_nv[:, t] = np.where(live, rate * stock, 0.0).sum(axis=1) / rho  # without valuation effects
        with np.errstate(divide="ignore", invalid="ignore"):
            j_t = np.where(d_prev != 0, interest[:, t] * rho / d_prev, 0.0)
            i_nv_t = np.where(d_prev != 0, interest_nv[:, t] * rho / d_prev, 0.0)
        carried = stock * np.where(foreign, 1 + eps[:, None], 1.0) / rho[:, None]
        maturing = due == t
        amort[:, t] = carried[:, maturing].sum(axis=1)
        carried[:, maturing] = 0.0
        remaining = carried.sum(axis=1)
        remaining_foreign = carried[:, foreign].sum(axis=1)
        alpha_t = alpha_prev.copy()
        for _ in range(100):  # alpha(t) depends on d(t) only through intra-year effects (a not 1)
            d_t = _step(d_prev, x, t, alpha_prev, alpha_t, j_t)
            with np.errstate(divide="ignore", invalid="ignore"):
                updated = np.where(d_t != 0, (remaining_foreign + phi[t] * (d_t - remaining)) / d_t, 0.0)
            done = np.all(np.abs(updated - alpha_t) <= 1e-15) | ~np.all(np.isfinite(updated))
            alpha_t = updated
            if done:
                break
        d_t = _step(d_prev, x, t, alpha_prev, alpha_t, j_t)
        issued = d_t - remaining
        carried[:, L + 2 * t] = (1 - phi[t]) * issued
        carried[:, L + 2 * t + 1] = phi[t] * issued
        rate[:, L + 2 * t] = m_local[:, t]
        rate[:, L + 2 * t + 1] = m_foreign[:, t] if phi[t] > 0 else 0.0
        due[L + 2 * t] = due[L + 2 * t + 1] = t + structure.new_maturity
        stock = carried
        d[:, t], alpha[:, t], j[:, t], new_debt[:, t] = d_t, alpha_t, j_t, issued
        i_nv[:, t] = i_nv_t
        for k, b in enumerate(buckets):
            kept[b.name][:, t] = stock[:, k]
        new_local[:, t] = stock[:, L::2].sum(axis=1)
        new_foreign[:, t] = stock[:, L + 1::2].sum(axis=1)
        d_prev, alpha_prev = d_t, alpha_t
    zeros = np.zeros((n, T))
    x = x.with_(j=j, i_nv=i_nv, alpha=alpha, alpha0=structure.foreign_share / 100, amort=amort, short=zeros, short0=0.0)
    return d, x, {"stocks": kept, "new_local": new_local, "new_foreign": new_foreign, "new_debt": new_debt,
                  "amortisation": amort, "interest": interest}


def project_frame(d0: float, inputs: pd.DataFrame, previous: pd.Series, exchange: str, structure: DebtStructure,
                  notes: list[str]) -> tuple[np.ndarray, engine.Drivers, pd.DataFrame]:
    """One path from the buckets, for ``DSA.project`` and ``stress``: the debt ratio by year (a fraction), the
    drivers as ``layout.drivers`` gives them with the buckets' effective rate (and its value without valuation
    effects), foreign share and amortisation, and a frame by year of what the buckets kept (``frame``). The market
    rates are the inputs' ``market_rate_local`` and ``market_rate_foreign``."""
    from . import layout

    rows = inputs.drop(columns=[c for c in (*DERIVED, *MARKET) if c in inputs.columns])
    rows["interest"] = 0.0  # a placeholder: the buckets give the rate
    prev = previous.copy()
    prev["fx_share"] = structure.foreign_share
    prev["short_term_share"] = 0.0
    own: list[str] = []
    x = layout.drivers(rows, prev, exchange, own)
    notes += [n for n in own if not n.startswith(tuple(f"{c}:" for c in DERIVED))]
    T = len(rows)
    one = x.with_(**{f: np.broadcast_to(np.asarray(getattr(x, f), dtype=float), (1, T)).copy()
                     for f in (*engine.DRIVERS, "short")})
    market = {k: inputs[k].to_numpy(dtype=float)[None, :] for k in MARKET if k in inputs.columns}
    d, one, kept = project(d0, one, structure, inputs.index, market)
    x = one.with_(**{f: getattr(one, f)[0] for f in (*engine.DRIVERS, "short")})
    return d[0], x, frame(kept, x, inputs.index, 0)


def frame(kept: dict[str, Any], x: engine.Drivers, index: pd.PeriodIndex, row: int) -> pd.DataFrame:
    """What the buckets kept for one draw, by year, in per cent: each bucket's debt and new debt (local, foreign;
    per cent of GDP, adding up to the debt), new debt issued, interest and amortisation (per cent of GDP), the
    effective interest rate and the foreign-currency share (per cent)."""
    def pick(a: Any) -> np.ndarray:
        a = np.asarray(a, dtype=float)
        return 100 * (a[row] if a.ndim == 2 else a)

    out = pd.DataFrame({name: pick(v) for name, v in kept["stocks"].items()}, index=index)
    out["new debt, local"] = pick(kept["new_local"])
    out["new debt, foreign"] = pick(kept["new_foreign"])
    out["issued"] = pick(kept["new_debt"])
    out["interest paid"] = pick(kept["interest"])
    out["amortisation"] = pick(kept["amortisation"])
    out["effective_interest"] = pick(x.j)
    out["fx_share"] = pick(x.alpha)
    return out
