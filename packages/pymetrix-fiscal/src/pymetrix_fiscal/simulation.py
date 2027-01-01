"""Stochastic debt sustainability analysis: the deterministic identity run over joint draws of the drivers (issue #25).

``DSA.simulate(paths, mapping=...)`` takes a ``pymetrix.Paths`` of annual drivers (growth, inflation, interest rates,
the primary balance, the exchange rate or its depreciation, ...), keyed by their ``draw_ids`` and weighted by their
``weights``, puts each draw's paths in place of (``kind="values"``) or on top of (``kind="innovations"``) the DSA's
assumptions, and projects every draw at once with the same engine as ``DSA.project`` (``engine.project`` over a
leading axis of draws). Identical draws equal to the assumptions give ``DSA.project`` back, year by year.

    sim = dsa.simulate(paths, mapping={"growth": "g", "depreciation": "dep"}, financing=FinancingLimit(15.0))
    sim.quantiles((0.05, 0.5, 0.95))                    # debt, weighted, failed draws left out
    sim.breaches("debt", 70.0).any_year                # the weighted share of draws above 70 per cent in any year
    sim.outcomes                                       # by draw and year: needs, borrowing, buffer, unmet, status
    sim.paths().aggregate("Y", "last")                 # a core Paths, the draws' IDs and weights kept

Two kinds of outcome are kept apart. A draw's ``status`` is numerical only: ``"failed"`` when its inputs were (the
paths' own status), or when its inputs or projected debt are not finite numbers; failed draws are kept in place with
missing values, left out of every frequency and quantile, and counted (``failed_count``, ``valid_weight``). A binding
borrowing limit and unmet financing are fiscal outcomes, by draw and year in ``outcomes``, and never make a draw
fail.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from pymetrix.errors import DataError, ModelError, SpecificationError

from . import engine, layout
from .structure import DERIVED, MARKET  # with a DebtStructure: what the buckets give, and the rates that may be drawn

# the assumptions a path may stand for (the layout's columns, in its units)
MAPPABLE = ("growth", "inflation", "interest", "interest_domestic", "interest_foreign", "primary_balance", "other_flows",
            "depreciation", "exchange_rate", "exchange_rate_avg", "fx_share", "short_term_share", "amortisation",
            "foreign_inflation")
METRICS = ("debt", "gfn", "financing_gap")
METRIC_LABELS = {"debt": "Gross debt", "gfn": "Gross financing needs", "financing_gap": "Unmet financing"}
FINANCING_STATUSES = ("met", "limit_binding", "unmet", "not_evaluated")
# words in a series' units that say it is already in local currency, its exchange-rate change in it
_FX_EMBEDDED = ("local currency", "local-currency", "includes depreciation", "including depreciation",
                "includes exchange", "including exchange")
TOLERANCE = 1e-12


@dataclass(frozen=True)
class FinancingLimit:
    """An annual limit on gross borrowing, in per cent of each year's GDP, and the unmet financing it leaves.

    The library reports the limit and the unmet gap; how unmet financing is closed (exceptional financing, arrears,
    adjustment, drawing on deposits) is the caller's decision. ``buffer`` is one such closure, opt-in and chosen by
    the caller: with the default ``buffer=0`` nothing is closed, and each year is ``"met"`` or ``"unmet"``.

    ``limit``: one number for every year, or ``{year: limit}`` / a Series by year covering the projection (a country's
    own market-access threshold; nothing national is assumed). ``buffer`` (opt-in): deposits at the end of the last
    year of history, per cent of that year's GDP, which the caller chooses to draw on when the needs exceed the limit,
    before any need is reported unmet; carried forward as a ratio to GDP (divided by one plus nominal growth each
    year). Each draw and year is then:

    - ``"met"``: the needs are within the limit;
    - ``"limit_binding"`` (only with a buffer): they exceed it, and the buffer covers the excess;
    - ``"unmet"``: they exceed it and no buffer, or not enough, covers the excess; the rest is ``unmet`` (the
      financing gap).

    The debt path is the identity's, as if the needs were financed in full (the gap is reported, as the DSA guidance
    reports a financing gap, not fed back into debt)."""

    limit: Any
    buffer: float = 0.0
    maturity: ClassVar[str] = "experimental"

    def __post_init__(self) -> None:
        if not np.isfinite(float(self.buffer)) or float(self.buffer) < 0:
            raise SpecificationError(f"buffer is a non-negative share of GDP, not {self.buffer!r}")

    def limits(self, years: pd.PeriodIndex) -> np.ndarray:
        """The limit for each of ``years``, per cent of GDP."""
        return _by_year(self.limit, years, "limit")

    def record(self) -> dict[str, Any]:
        limit = self.limit
        if isinstance(limit, (dict, pd.Series)):
            limit = {str(k): float(v) for k, v in dict(limit).items()}
        else:
            limit = float(limit)
        return {"type": "FinancingLimit", "limit": limit, "buffer": float(self.buffer)}


def _by_year(value: Any, years: pd.PeriodIndex, what: str) -> np.ndarray:
    """One number per year: a scalar for all, or ``{year: value}`` / a Series by year that covers ``years``."""
    if isinstance(value, (dict, pd.Series)):
        given = {str(pd.Period(str(k), freq="Y")): float(v) for k, v in dict(value).items()}
        missing = [str(y) for y in years if str(y) not in given]
        if missing:
            raise DataError(f"{what} has no value for {', '.join(missing)}")
        out = np.array([given[str(y)] for y in years], dtype=float)
    else:
        try:
            out = np.full(len(years), float(value))
        except (TypeError, ValueError):
            raise SpecificationError(f"{what} is a number, or {{year: number}}, not {type(value).__name__}") from None
    if not np.all(np.isfinite(out)):
        raise DataError(f"{what} is a finite number for every year")
    return out


def _financing(gfn: np.ndarray, rho: np.ndarray, rule: FinancingLimit | None, years: pd.PeriodIndex) -> dict[str, np.ndarray]:
    """Borrowing, buffer use, unmet needs and the buffer left, by draw and year (per cent of GDP), and the status codes
    (0 met, 1 limit binding, 2 unmet)."""
    shape = gfn.shape
    if rule is None:
        zero = np.zeros(shape)
        return {"limit": np.full(shape, np.nan), "borrowing": gfn.copy(), "buffer_used": zero, "unmet": zero.copy(),
                "buffer": np.zeros(shape), "code": np.zeros(shape, dtype=int)}
    limit = np.broadcast_to(rule.limits(years), shape)
    borrowing = np.minimum(gfn, limit)
    excess = np.maximum(gfn - limit, 0.0)
    used, unmet, left = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    buffer = np.full(shape[:-1], float(rule.buffer))
    for t in range(shape[-1]):
        available = buffer / rho[..., t]
        used[..., t] = np.minimum(excess[..., t], available)
        unmet[..., t] = excess[..., t] - used[..., t]
        buffer = available - used[..., t]
        left[..., t] = buffer
    code = np.where(excess <= TOLERANCE, 0, np.where(unmet <= TOLERANCE, 1, 2))
    unmet = np.where(unmet <= TOLERANCE, 0.0, unmet)
    return {"limit": np.array(limit), "borrowing": borrowing, "buffer_used": used, "unmet": unmet, "buffer": left,
            "code": code}


def _fx_embedded(units: str) -> bool:
    text = units.lower()
    return any(w in text for w in _FX_EMBEDDED)


def check_mapping(mapping: Any, paths: Any, base_columns: Any, *, structured: bool = False) -> dict[str, str]:
    """``mapping`` (``{assumption: series}``) checked against the paths and the DSA's assumptions: every assumption
    one the layout has, every series one of the paths', no series used twice, and the exchange rate entering once.

    Refused, as each would revalue foreign-currency debt or its interest twice: the exchange rate and its
    depreciation both mapped; the effective rate on all debt with the split rates (or a path for one way against
    assumptions given the other); and a foreign-currency rate whose series' ``units`` say it is already in local
    currency (its depreciation included) together with an exchange-rate path, which the identity would apply to that
    interest again. With a debt structure (``structured``) the interest rates, shares and amortisation come from the
    buckets and cannot be mapped; the market rates (``market_rate_local``, ``market_rate_foreign``) can, and the same
    check holds for the foreign one."""
    if not isinstance(mapping, dict) or not mapping:
        raise SpecificationError("mapping is {assumption: series}, e.g. {'growth': 'g', 'depreciation': 'dep'}")
    mapping = {str(k): str(v) for k, v in mapping.items()}
    allowed = tuple(c for c in MAPPABLE if c not in DERIVED) + MARKET if structured else MAPPABLE
    derived = [k for k in mapping if structured and k in DERIVED]
    if derived:
        raise SpecificationError(f"with a debt structure, {', '.join(derived)} come from the buckets: map the market "
                                 "rates (market_rate_local, market_rate_foreign) instead")
    market = [k for k in mapping if not structured and k in MARKET]
    if market:
        raise SpecificationError(f"{', '.join(market)} are the rates new and repriced debt pay: give a debt structure "
                                 "(structure=DebtStructure(...)) to map them")
    unknown = [k for k in mapping if k not in allowed]
    if unknown:
        raise ModelError(f"mapping names {', '.join(unknown)}, not assumptions a path can stand for; "
                         f"they are {', '.join(allowed)}", code="unknown_name",
                         details={"field": "mapping", "names": unknown, "role": "assumption"})
    absent = [v for v in mapping.values() if v not in paths.names]
    if absent:
        raise ModelError(f"mapping names {', '.join(absent)}, not series of these paths ({', '.join(paths.names)})",
                         code="unknown_name", details={"field": "mapping", "names": absent, "role": "series of the paths"})
    seen: dict[str, str] = {}
    for k, v in mapping.items():
        if v in seen:
            raise SpecificationError(f"the series {v!r} stands for both {seen[v]} and {k}: map each series once")
        seen[v] = k
    if "exchange_rate" in mapping and "depreciation" in mapping:
        raise SpecificationError("map the exchange rate or its depreciation, not both: foreign-currency debt would be "
                                 "revalued twice")
    if "exchange_rate_avg" in mapping and "exchange_rate" not in mapping:
        raise SpecificationError("the average exchange rate is mapped with the end-of-year rate (exchange_rate), "
                                 "whose ratio it gives")
    split = {"interest_domestic", "interest_foreign"}
    effective_base = "interest" in base_columns
    if structured:
        split = set()
    if "interest" in mapping and (split & set(mapping) or not effective_base):
        raise SpecificationError("the effective interest rate on all debt (interest) already includes the foreign-"
                                 "currency part at its exchange rate: map it only where the assumptions give it, and "
                                 "not with interest_domestic or interest_foreign")
    if split & set(mapping) and effective_base:
        raise SpecificationError("the assumptions give the effective interest rate on all debt (interest): map that, "
                                 "not interest_domestic or interest_foreign")
    fx_path = "exchange_rate" in mapping or "depreciation" in mapping
    units = dict(paths.units or {})
    foreign_rate = next((k for k in ("interest_foreign", "market_rate_foreign") if k in mapping), None)
    if fx_path and foreign_rate and _fx_embedded(units.get(mapping[foreign_rate], "")):
        raise SpecificationError(
            f"{mapping[foreign_rate]!r} is in local currency ({units[mapping[foreign_rate]]}), its "
            "depreciation already in it, and an exchange-rate path is mapped too: the identity values foreign-currency "
            "interest at the exchange rate, so it would be revalued twice. Map the rate in foreign currency, or leave "
            "the exchange-rate path out")
    return mapping


def run(dsa: Any, paths: Any, mapping: Any, financing: Any = None, structure: Any = None) -> DebtSimulation:
    """``DSA.simulate``'s work: see there."""
    from pymetrix import Paths

    if not isinstance(paths, Paths):
        raise SpecificationError(f"paths is a pymetrix.Paths (Paths.from_draws, a model's simulation), not "
                                 f"{type(paths).__name__}")
    base = dsa._projection()
    years = base.index
    if not str(paths.index.freqstr).upper().startswith(("Y", "A")):
        raise DataError(f"the paths are {paths.index.freqstr}; the DSA projects years: aggregate them first "
                        "(paths.aggregate('Y', rules))")
    have = {str(p) for p in paths.index}
    missing = [str(y) for y in years if str(y) not in have]
    if missing:
        series = [str(v) for v in mapping.values()] if isinstance(mapping, dict) else list(paths.names)
        raise ModelError(f"the paths do not cover the projection years {', '.join(missing)} "
                         f"(they run {paths.index[0]} to {paths.index[-1]})", code="missing_input",
                         details={"variable": series[0] if series else "", "period": missing[0], "periods": missing,
                                  "role": "exogenous"})
    if isinstance(financing, (int, float)) and not isinstance(financing, bool):
        financing = FinancingLimit(float(financing))
    if financing is not None and not isinstance(financing, FinancingLimit):
        raise SpecificationError(f"financing is a FinancingLimit (or a number: the annual borrowing limit, per cent of "
                                 f"GDP), not {type(financing).__name__}")
    from .structure import DebtStructure

    if structure is not None and not isinstance(structure, DebtStructure):
        raise SpecificationError(f"structure is a DebtStructure, not {type(structure).__name__}")
    base_columns = {c: base[c].to_numpy(dtype=float) for c in base.columns if base[c].notna().all()}
    previous = dsa.profile.frame.iloc[-1]
    notes: list[str] = []
    if structure is not None:
        notes += structure.check(previous, years)
        for c in DERIVED:
            base_columns.pop(c, None)
        base_columns.update(structure.baseline_rates(years))
    mapping = check_mapping(mapping, paths, base_columns, structured=structure is not None)
    if paths.kind == "innovations":
        lacking = [k for k in mapping if k not in base_columns]
        if lacking or "exchange_rate" in mapping:
            raise SpecificationError(
                "innovations are added to the assumptions, so each mapped one must be in them (as the DSA uses them: "
                f"the exchange rate as depreciation); not: {', '.join(lacking or ['exchange_rate'])}")

    n_draws, n_years = paths.draws, len(years)
    pos = paths.index.astype(str).get_indexer([str(y) for y in years])
    status = np.array([s == "ok" for s in paths.status], dtype=bool)
    reasons: dict[str, str] = {d: "failed in the paths given" for d, ok in zip(paths.draw_ids, status) if not ok}

    columns: dict[str, np.ndarray] = dict(base_columns)
    if "exchange_rate" in mapping:
        columns.pop("depreciation", None)
        if "exchange_rate_avg" in mapping:
            columns.pop("average_to_end", None)
    if "depreciation" in mapping:
        columns.pop("exchange_rate", None)
    drawn: dict[str, np.ndarray] = {}
    for column, series in mapping.items():
        block = paths.frame(series).to_numpy(dtype=float).T[:, pos]  # draws by years
        if paths.kind == "innovations":
            block = base_columns[column][None, :] + block
        drawn[column] = block
    bad = np.zeros(n_draws, dtype=bool)
    for column, block in drawn.items():
        bad |= ~np.all(np.isfinite(block), axis=1)
        if column in ("growth", "inflation"):
            bad |= np.any(block <= -100, axis=1)
        if column in ("exchange_rate", "exchange_rate_avg"):
            bad |= np.any(block <= 0, axis=1)
    for d, b, ok in zip(paths.draw_ids, bad, status):
        if b and ok:
            reasons[d] = "inputs not finite, or growth, inflation or the exchange rate out of range"
    status &= ~bad
    # failed draws run on the assumptions (or the first valid draw), their values discarded: every row finite
    for column, block in drawn.items():
        fill = base_columns.get(column)
        if fill is None:
            fill = block[status][0] if status.any() else np.zeros(n_years)
        columns[column] = np.where(status[:, None], block, fill[None, :])
    d0 = float(dsa.profile.frame["debt"].iloc[-1]) / 100

    def evaluate(columns: dict[str, np.ndarray], rows: int, notes: list[str]) -> tuple[Any, Any, Any, dict[str, Any]]:
        """Debt, the drivers, the financing needs' parts (per cent) and what the structure kept, for ``rows`` draws."""
        columns = dict(columns)
        market = {k: np.broadcast_to(columns.pop(k), (rows, n_years)) for k in MARKET if k in columns}
        if structure is not None:
            columns["interest"] = np.zeros(n_years)  # a placeholder: the buckets give the rate
            if "fx_share" not in columns:
                columns["fx_share"] = np.full(n_years, structure.foreign_share)  # likewise, for the exchange-rate note
        mode = "effective" if "interest" in columns else "split"
        prev_row = previous.copy()
        if structure is not None:
            prev_row["fx_share"] = structure.foreign_share
            prev_row["short_term_share"] = 0.0
        x = layout.drivers_from_arrays(columns, prev_row, dsa.exchange, notes, years=(years[0], years[-1]),
                                       interest=mode)
        x = x.with_(**{f: np.broadcast_to(np.asarray(getattr(x, f), dtype=float), (rows, n_years)).copy()
                       for f in (*engine.DRIVERS, "short")})
        kept: dict[str, Any] = {}
        with np.errstate(all="ignore"):
            if structure is not None:
                from .structure import project as structured

                d, x, kept = structured(d0, x, structure, years, market)
            else:
                d = engine.project(d0, x)
            prev = np.concatenate([np.full((rows, 1), d0), d[:, :-1]], axis=1)
            parts = {k: 100 * np.asarray(v) for k, v in engine.financing_needs(prev, x).items()}
        return d, x, parts, kept

    d, x, parts, kept = evaluate(columns, n_draws, notes)
    if structure is not None:
        notes = [n for n in notes if not n.startswith(("interest:", "fx_share:", "short_term_share:", "amortisation:"))]
    finite = np.all(np.isfinite(d), axis=1)
    for draw, ok, fin_ in zip(paths.draw_ids, status, finite):
        if ok and not fin_:
            reasons[draw] = "projected debt not finite"
    status &= finite
    debt = 100 * d
    gfn = sum(parts.values())
    fin = _financing(gfn, (1 + x.g) * (1 + x.pi), financing, years)
    for array in (debt, gfn, *parts.values(), *(v for k, v in fin.items() if k != "code")):
        array[~status] = np.nan  # failed draws: kept in place, values missing
    code = fin.pop("code")
    labels = np.array(FINANCING_STATUSES)[np.where(status[:, None], code, 3)]
    outcomes = pd.DataFrame({
        "draw": np.repeat(np.array(paths.draw_ids, dtype=object), n_years),
        "year": np.tile(years.astype(str).to_numpy(dtype=object), n_draws),
        "gfn": gfn.ravel(), "limit": fin["limit"].ravel(), "borrowing": fin["borrowing"].ravel(),
        "buffer_used": fin["buffer_used"].ravel(), "unmet": fin["unmet"].ravel(), "buffer": fin["buffer"].ravel(),
        "financing": labels.ravel()})
    # the baseline: DSA.project itself (with a structure: the assumptions through the buckets), and its financing
    if structure is None:
        path = dsa.project()
        base_debt = path.debt.to_numpy(dtype=float)
        base_gfn = path.gfn.to_numpy(dtype=float)
        base_rho = (1 + path.frame["growth"].to_numpy(dtype=float) / 100) * (1 + path.frame["inflation"].to_numpy(dtype=float) / 100)
    else:
        bd, bx, bparts, _ = evaluate(dict(base_columns), 1, [])
        base_debt, base_gfn = 100 * bd[0], sum(bparts.values())[0]
        base_rho = ((1 + bx.g) * (1 + bx.pi))[0]
    bfin = _financing(base_gfn[None, :], base_rho[None, :], financing, years)
    baseline_outcome = pd.DataFrame({k: v[0] for k, v in bfin.items() if k != "code"}, index=years)
    baseline_outcome.insert(0, "gfn", base_gfn)
    baseline_outcome["financing"] = np.array(FINANCING_STATUSES)[bfin["code"][0]]
    if financing is None:
        notes.append("no financing constraint given: every year's needs are taken as met")
    weights = None if paths.weights is None else np.asarray(paths.weights, dtype=float)
    record = {"mapping": dict(mapping), "kind": paths.kind, "draws": n_draws, "failed": int((~status).sum()),
              "weighted": weights is not None, "seed": paths.seed, "source": paths.source,
              "financing": financing.record() if financing is not None else None,
              "structure": structure.record() if structure is not None else None}
    provenance = dsa._provenance("simulation", base, extra={"simulation": record}, notes=list(notes))
    return DebtSimulation(
        name=dsa.name, years=years, draw_ids=tuple(paths.draw_ids),
        status=tuple("ok" if s else "failed" for s in status), weights=weights,
        debt=debt, gfn=gfn, financing_needs=parts, financing_gap=fin["unmet"], outcomes=outcomes,
        baseline={"debt": base_debt, "gfn": base_gfn, "financing_gap": bfin["unmet"][0]},
        baseline_outcomes=baseline_outcome, mapping=mapping, kind=paths.kind, financing=financing,
        failure_reasons=reasons, notes=tuple(dict.fromkeys(notes)), provenance=provenance,
        structure=_kept(kept, x, status, structure))


def _kept(kept: dict[str, Any], x: Any, status: np.ndarray, structure: Any) -> dict[str, Any]:
    """What a debt structure kept, in per cent (of GDP; rates and shares per cent), failed draws missing: the
    effective interest rate, the foreign-currency share, amortisation, new debt, interest, and each bucket's stock."""
    if structure is None:
        return {}

    def pct(a: np.ndarray) -> np.ndarray:
        out = 100 * np.array(a, dtype=float)
        out[~status] = np.nan
        return out

    out = {"effective_interest": pct(x.j), "fx_share": pct(x.alpha), "amortisation": pct(kept["amortisation"]),
           "new_debt": pct(kept["new_debt"]), "interest": pct(kept["interest"]),
           "new_local": pct(kept["new_local"]), "new_foreign": pct(kept["new_foreign"])}
    out["stocks"] = {name: pct(v) for name, v in kept["stocks"].items()}
    return out


def _weights_over(ok: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
    """The valid draws' weights, scaled to sum to one over them."""
    w = np.ones(int(ok.sum())) if weights is None else np.asarray(weights, dtype=float)[ok]
    total = float(w.sum())
    return w / total if total > 0 else np.full(len(w), np.nan)


@dataclass(frozen=True, eq=False)
class DebtSimulation:
    """``DSA.simulate``'s result: debt, gross financing needs and unmet financing by draw and year (per cent of GDP),
    keyed by the draws' IDs and weighted by their weights.

    ``debt``, ``gfn`` and ``financing_gap`` are arrays of draws by years (failed draws' rows missing);
    ``financing_needs`` the parts of the needs (``engine.GFN``). ``status`` is each draw's numerical status, ``"ok"``
    or ``"failed"`` (``failure_reasons`` says why); ``outcomes`` the fiscal outcome by draw and year (needs, the
    limit, borrowing, the buffer used and left, unmet needs, and ``financing``: ``"met"``, ``"limit_binding"``,
    ``"unmet"``, or ``"not_evaluated"`` for a failed draw). ``baseline`` the same numbers for the DSA's assumptions.
    ``structure``, with a ``DebtStructure``: what the buckets gave, draws by years in per cent (``effective_interest``,
    ``fx_share``, ``amortisation``, ``new_debt``, ``interest``, ``new_local``, ``new_foreign``) and ``stocks``, each
    bucket's debt at the end of the year (per cent of GDP); the stocks and new debt add up to ``debt``.
    Frequencies and quantiles are over the draws that did not fail, their weights scaled to sum to one over them:
    ``valid_weight`` is the weight that denominator holds, ``failed_count`` the draws left out."""

    name: str
    years: pd.PeriodIndex
    draw_ids: tuple[str, ...]
    status: tuple[str, ...]
    weights: np.ndarray | None
    debt: np.ndarray
    gfn: np.ndarray
    financing_needs: dict[str, np.ndarray]
    financing_gap: np.ndarray
    outcomes: pd.DataFrame
    baseline: dict[str, np.ndarray]
    baseline_outcomes: pd.DataFrame
    mapping: dict[str, str]
    kind: str = "values"
    financing: FinancingLimit | None = None
    failure_reasons: dict[str, str] = field(default_factory=dict)
    notes: tuple[str, ...] = ()
    provenance: Any = field(default=None, repr=False)
    structure: dict[str, Any] = field(default_factory=dict, repr=False)

    maturity: ClassVar[str] = "experimental"

    # counts ------------------------------------------------------------------------------------------------------------

    @property
    def draws(self) -> int:
        return len(self.draw_ids)

    @property
    def failed(self) -> tuple[str, ...]:
        """The IDs of the draws that failed (numerically; never for a financing shortfall)."""
        return tuple(d for d, s in zip(self.draw_ids, self.status) if s == "failed")

    @property
    def failed_count(self) -> int:
        return len(self.failed)

    def _ok(self) -> np.ndarray:
        return np.array([s == "ok" for s in self.status], dtype=bool)

    @property
    def valid_weight(self) -> float:
        """The total weight of the draws that did not fail: the denominator's share of all the weight (their count
        over all draws, with equal weights)."""
        ok = self._ok()
        if self.weights is None:
            return float(ok.mean()) if self.draws else 0.0
        return float(self.weights[ok].sum())

    # the numbers ---------------------------------------------------------------------------------------------------------

    def _metric(self, metric: str) -> np.ndarray:
        if metric not in METRICS:
            raise SpecificationError(f"metric is one of {', '.join(METRICS)}, not {metric!r}")
        return getattr(self, metric)

    def frame(self, metric: str = "debt") -> pd.DataFrame:
        """One metric's draws: a row per year, a column per draw (by its ID)."""
        return pd.DataFrame(self._metric(metric).T, index=self.years, columns=list(self.draw_ids))

    def paths(self, metrics: Any = METRICS) -> Any:
        """The metrics as a core ``pymetrix.Paths`` (per cent of GDP), with the draws' IDs, status and weights, the
        baseline as the point: for ``aggregate``, ``select``, ``to_frame``/``from_frame`` and ``difference``."""
        from pymetrix import Paths

        names = [metrics] if isinstance(metrics, str) else list(metrics)
        for m in names:
            self._metric(m)
        return Paths.from_draws({m: self._metric(m) for m in names}, self.years,
                                point={m: self.baseline[m] for m in names}, source=f"DSA.simulate ({self.name})",
                                draw_ids=self.draw_ids, status=self.status, weights=self.weights,
                                units={m: "% of GDP" for m in names})

    def quantiles(self, q: Any = (0.05, 0.5, 0.95), metric: str = "debt") -> pd.DataFrame:
        """A metric's quantiles by year, weighted by the draws' weights, failed draws left out (``Paths.quantiles``:
        with equal weights, NumPy's default interpolation)."""
        return self.paths(metric).quantiles(q)

    def fan(self, metric: str = "debt", q: Any = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)) -> pd.DataFrame:
        """The fan chart's numbers: the weighted quantiles by year, with the baseline as the last column."""
        out = self.quantiles(q, metric)
        out["baseline"] = self.baseline[metric]
        return out

    def mean(self, metric: str = "debt") -> pd.Series:
        """A metric's weighted mean by year, failed draws left out."""
        ok = self._ok()
        w = _weights_over(ok, self.weights)
        return pd.Series(w @ self._metric(metric)[ok] if ok.any() else np.nan, index=self.years, name=metric)

    def breaches(self, metric: str, threshold: Any, *, above: bool = True) -> Breaches:
        """How often ``metric`` crosses ``threshold`` (per cent of GDP; one number, or ``{year: threshold}``: a
        country's own thresholds, none assumed): by year, in any year, the first year it does, and by how much.

        ``above``: a breach is the metric above the threshold (default), or below it. Frequencies are weighted shares
        of the draws that did not fail (``valid_weight`` of the weight; ``failed_count`` left out)."""
        values = self._metric(metric)
        thr = _by_year(threshold, self.years, "threshold")
        ok = self._ok()
        w = _weights_over(ok, self.weights)
        x = values[ok]
        excess = (x - thr) if above else (thr - x)
        hit = excess > 0
        annual = w @ hit if ok.any() else np.full(len(self.years), np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            cond = (w @ np.where(hit, excess, 0.0)) / annual
        anyhit = hit.any(axis=1)
        any_year = float(w @ anyhit) if ok.any() else float("nan")
        first = np.where(anyhit, hit.argmax(axis=1), -1)
        first_dist = pd.Series([float(w[first == t].sum()) for t in range(len(self.years))] + [float(w[first < 0].sum())],
                               index=[*self.years.astype(str), "never"], name="share")
        # Empty buckets would otherwise sum to zero even with no denominator.
        if self.valid_weight == 0:
            first_dist[:] = np.nan
        peak = np.where(hit, excess, -np.inf).max(axis=1) if len(self.years) else np.zeros(len(x))
        cond_any = float(w[anyhit] @ peak[anyhit] / any_year) if any_year > 0 else float("nan")
        table = pd.DataFrame({"threshold": thr, "frequency": annual, "conditional_excess": cond}, index=self.years)
        first_ids = {d: str(self.years[f]) for d, f in zip(np.array(self.draw_ids)[ok], first) if f >= 0}
        return Breaches(metric, above, table, any_year, first_dist, cond_any, self.draws, self.failed_count,
                        self.valid_weight, self.weights is not None, first_ids)

    def to_frame(self) -> pd.DataFrame:
        """By draw and year in long form: debt, gross financing needs, unmet financing, the draw's numerical status
        and weight, and the financing outcome."""
        out = self.outcomes[["draw", "year"]].copy()
        n = len(self.years)
        out["debt"] = self.debt.ravel()
        out["gfn"] = self.gfn.ravel()
        out["financing_gap"] = self.financing_gap.ravel()
        out["status"] = np.repeat(np.array(self.status, dtype=object), n)
        w = np.full(self.draws, 1.0 / self.draws) if self.weights is None else self.weights
        out["weight"] = np.repeat(w, n)
        out["financing"] = self.outcomes["financing"].to_numpy()
        return out

    def financing_counts(self) -> pd.DataFrame:
        """The weighted share of the valid draws in each financing outcome, by year (each row sums to one)."""
        ok = self._ok()
        w = _weights_over(ok, self.weights)
        n = len(self.years)
        codes = self.outcomes["financing"].to_numpy().reshape(self.draws, n)[ok]
        return pd.DataFrame({s: w @ (codes == s) for s in FINANCING_STATUSES[:3]}, index=self.years)

    def summary(self) -> Any:
        """The draws, those that failed, the weight they leave and the debt's quantiles in the last year."""
        from pymetrix.output import Table

        last = self.quantiles((0.05, 0.5, 0.95)).iloc[-1]
        rows = [["draws", self.draws], ["draws failed (numerical)", self.failed_count],
                ["valid weight (the denominator)", round(self.valid_weight, 6)],
                ["weighted", "yes" if self.weights is not None else "no (equal)"],
                [f"debt {self.years[-1]}, 5th percentile", float(last.iloc[0])],
                [f"debt {self.years[-1]}, median", float(last.iloc[1])],
                [f"debt {self.years[-1]}, 95th percentile", float(last.iloc[2])],
                [f"debt {self.years[-1]}, baseline", float(self.baseline["debt"][-1])]]
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title=f"Debt simulation: {self.name} (per cent of GDP)", notes=list(self.notes))


@dataclass(frozen=True, eq=False)
class Breaches:
    """How often a simulated metric crossed a threshold, by year and over the whole horizon.

    ``annual`` (by year: the threshold, the weighted frequency
    and the conditional excess, the mean amount beyond the threshold in the draws that crossed it), ``any_year`` (the
    weighted share of draws that crossed it in at least one year), ``first_breach`` (the share whose first crossing is
    in each year, and ``"never"``; it sums to one for positive valid weight and is all NaN otherwise), ``conditional_excess`` (over the draws that crossed it, the mean of
    each one's largest excess), ``first_breach_ids`` (each crossing draw's first year). The shares are over the draws
    that did not fail: ``valid_weight`` of all the weight, ``failed`` draws of ``draws`` left out."""

    metric: str
    above: bool
    annual: pd.DataFrame
    any_year: float
    first_breach: pd.Series
    conditional_excess: float
    draws: int
    failed: int
    valid_weight: float
    weighted: bool
    first_breach_ids: dict[str, str] = field(default_factory=dict)

    maturity: ClassVar[str] = "experimental"

    def table(self) -> Any:
        """The annual frequencies and conditional excess, with the any-year frequency and the denominator in the
        notes."""
        from pymetrix.extension import frame_table

        side = "above" if self.above else "below"
        notes = (f"Any year: {self.any_year:.6g}; conditional excess (largest per draw): {self.conditional_excess:.6g}",
                 f"Over {self.draws - self.failed} of {self.draws} draws ({self.failed} failed numerically and left out); "
                 f"valid weight {self.valid_weight:.6g}" + ("; weighted" if self.weighted else "; equal weights"))
        frame = self.annual.copy()
        frame.index = [str(i) for i in frame.index]
        return frame_table(frame, f"{METRIC_LABELS[self.metric]} {side} the threshold", notes=notes)
