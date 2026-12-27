"""``DSA``: a debt sustainability analysis's specification (a profile, assumptions, a horizon and the conventions),
and its verbs: ``project``, ``decompose`` and ``stress``."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from pymetrix.errors import DataError, SpecificationError
from pymetrix.extension import maturity

from . import engine, layout
from .assumptions import Assumptions
from .profile import DebtProfile
from .results import DebtPath, StressTestResult
from .stress import StressContext, StressTests

METHOD = "deterministic debt sustainability analysis"


@dataclass(frozen=True, eq=False)
class DSA:
    """A deterministic debt sustainability analysis: a ``DebtProfile`` (history), ``Assumptions`` (projection), the
    projection's ``span`` (all the assumptions' years by default; it must start the year after the history ends),
    the decomposition ``style`` shown by default (``"srdsf"``, the SRDSF guidance note's Box 3, or ``"mac2013"``, the
    2013 MAC DSA guidance note's Figure 2: results hold both) and how the exchange rate enters (``exchange``:
    ``"average"`` values foreign-currency interest and the year's flows at the average rate when the data give it,
    with the stock-flow adjustment that intra-year changes make, as the Debt Dynamics Tool does; ``"end"`` uses the
    end-of-year rate throughout). Frozen, so a recorded step replays it. Without assumptions (``None``) it can only
    ``decompose`` the history.

    ``structure`` (keyword-only, experimental): a ``DebtStructure``, the debt's maturity buckets by currency with
    their coupons and repricing dates, and the market rates new and repriced debt pay. ``project``, ``stress``,
    ``scenario`` and ``simulate`` then work out the effective interest rate, amortisation and foreign-currency share
    year by year from the buckets, in place of the assumptions' (which are set aside, with a note); the inputs gain
    ``market_rate_local`` (and ``market_rate_foreign``), which an interest-rate stress test moves."""

    profile: DebtProfile
    assumptions: Assumptions | None = None
    span: tuple[str, str] | None = None
    style: str = "srdsf"
    exchange: str = "average"
    name: str = "baseline"
    structure: Any = field(default=None, kw_only=True)
    _inputs: Any = field(default=None, init=False, repr=False)
    _set_aside: tuple[str, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        if self.style not in engine.STYLES:
            raise SpecificationError(f"style is 'srdsf' or 'mac2013', not {self.style!r}")
        if self.exchange not in ("average", "end"):
            raise SpecificationError(f"exchange is 'average' or 'end', not {self.exchange!r}")
        if self.structure is not None:
            from .structure import DebtStructure

            if not isinstance(self.structure, DebtStructure):
                raise SpecificationError(f"structure is a DebtStructure, not {type(self.structure).__name__}")
        if self.assumptions is None:  # the history only: decompose
            return
        years = self.assumptions.years
        if self.span is not None:
            object.__setattr__(self, "span", (str(self.span[0]), str(self.span[1])))
            first, last = pd.Period(self.span[0], freq="Y"), pd.Period(self.span[1], freq="Y")
            if first < years[0] or last > years[-1] or last < first:
                raise DataError(f"the span {self.span[0]} to {self.span[1]} is outside the assumptions' years "
                                f"({years[0]} to {years[-1]})")
        else:
            first = years[0]
        if first != self.profile.last + 1:
            raise DataError(f"the projection starts the year after the history ends ({self.profile.last + 1}), not {first}")
        object.__setattr__(self, "_inputs", self._normalise())

    # the inputs ---------------------------------------------------------------------------------------------------------

    @property
    def years(self) -> pd.PeriodIndex:
        return self._projection().index

    def _projection(self) -> pd.DataFrame:
        if self._inputs is None:
            raise SpecificationError("a projection needs assumptions: DSA(profile, assumptions)")
        return self._inputs

    def inputs(self) -> pd.DataFrame:
        """The projection's inputs as the identity uses them, in the layout's units, with the exchange rate as
        ``depreciation`` and the average rate as ``average_to_end`` (its ratio to the end-of-year rate)."""
        return self._projection().copy()

    def _normalise(self) -> pd.DataFrame:
        frame = self.assumptions.frame
        if self.span is not None:
            frame = frame.loc[self.span[0]:self.span[1]]
        frame = frame.copy()
        last = self.profile.frame.iloc[-1]
        if "depreciation" not in frame.columns and "exchange_rate" in frame.columns and frame["exchange_rate"].notna().all():
            before = last.get("exchange_rate", np.nan)
            if pd.isna(before):
                raise DataError(f"the exchange rate projection needs the rate of {self.profile.last} in the profile")
            eop = frame["exchange_rate"].astype(float)
            years = eop.index
            if isinstance(years, pd.PeriodIndex) and len(years) and len(pd.period_range(years.min(), years.max(), freq=years.freq)) != len(years):
                raise DataError("the exchange rate projection must be for consecutive years: depreciation is on the year before")
            frame["depreciation"] = 100 * (eop / eop.shift(1).fillna(float(before)) - 1)
            if "exchange_rate_avg" in frame.columns and frame["exchange_rate_avg"].notna().all():
                frame["average_to_end"] = frame["exchange_rate_avg"].astype(float) / eop
        frame = frame.drop(columns=[c for c in ("exchange_rate", "exchange_rate_avg") if c in frame.columns])
        if self.exchange == "end" and "average_to_end" in frame.columns:
            frame = frame.drop(columns=["average_to_end"])
        missing = [c for c in layout.CORE if c not in frame.columns]
        if missing:
            raise SpecificationError(f"the assumptions need {', '.join(missing)} for every projection year")
        if self.structure is not None:
            from .structure import DERIVED

            self.structure.check(last, frame.index)
            set_aside = tuple(c for c in DERIVED if c in frame.columns)
            frame = frame.drop(columns=list(set_aside))
            for column, rates in self.structure.baseline_rates(frame.index).items():
                frame[column] = rates
            object.__setattr__(self, "_set_aside", set_aside)
            return frame
        layout.interest_columns(frame)
        return frame

    # verbs ---------------------------------------------------------------------------------------------------------------

    def project(self, name: str | None = None) -> DebtPath:
        """The baseline: the debt ratio by year from the assumptions, with both decompositions of its change, gross
        financing needs and the debt-stabilising primary balance (a ``DebtPath``)."""
        return self._path(self._projection(), name or self.name, "projection")

    def decompose(self, span: Any = None) -> DebtPath:
        """The identity applied to the profile's history (``span``: some of its years): each year's change in debt
        by component, with the residual the identity leaves (a ``DebtPath`` of kind ``"history"``)."""
        d0, x, rows, notes = self.profile.history(span, self.exchange)
        d = rows["debt"].to_numpy(dtype=float) / 100
        frame_in = rows.drop(columns=["debt"])
        return self._result(d, d0, x, frame_in, rows.index, "history", "history", notes,
                            (str(rows.index[0] - 1), 100 * d0))

    def stress(self, tests: StressTests | None = None) -> StressTestResult:
        """The baseline and each of ``tests`` (``StressTests.ddt2021()`` by default), each a ``DebtPath`` projected
        with the same identity."""
        from .stress import StressTests as _Tests

        from .stress import Shock

        tests = tests if tests is not None else _Tests.ddt2021()
        self._projection()
        context = self.context(tests.window)
        paths = {self.name: self.project()}
        skipped: dict[str, str] = {}
        why = self._no_exchange_rate_test()
        for test in tests.tests:
            if test.name in paths:
                raise SpecificationError(f"a stress test cannot be called {test.name!r}, the baseline's name")
            if why and isinstance(test, Shock) and test.variable == "depreciation":
                skipped[test.name] = why  # it would only repeat the baseline: say so, rather than draw it
                continue
            inputs = test.apply(self._inputs.copy(), context)
            if self.structure is not None:
                from .structure import DERIVED

                given = [c for c in DERIVED if c in inputs.columns]
                if given:
                    raise SpecificationError(f"{test.name}: with a debt structure, {', '.join(given)} come from the "
                                             "buckets; change the market rates (market_rate_local, market_rate_foreign)")
            paths[test.name] = self._path(inputs, test.name, "projection", test=test.record())
        return StressTestResult(paths, tests, self._provenance("stress tests", self._inputs, extra={
            "tests": tests.record(), "window": context.window,
            **({"not_evaluated": dict(skipped)} if skipped else {}),
            "historical_means": {k: float(v) for k, v in context.means.items() if pd.notna(v)},
            "historical_sds": {k: float(v) for k, v in context.sds.items() if pd.notna(v)}}), skipped)

    @maturity("experimental")
    def simulate(self, paths: Any, *, mapping: dict[str, str], financing: Any = None, structure: Any = None) -> Any:
        """Debt, gross financing needs and unmet financing by draw and year, from joint draws of the drivers.

        ``paths``: a ``pymetrix.Paths`` of annual series covering the projection years, each draw keyed by its
        ``draw_ids`` and weighted by its ``weights`` (equal when None). ``mapping``: ``{assumption: series}``, the
        layout's column each series stands for (``growth``, ``inflation``, ``interest`` or ``interest_domestic`` and
        ``interest_foreign``, ``primary_balance``, ``other_flows``, ``depreciation`` or ``exchange_rate``,
        ``fx_share``, ``short_term_share``, ``amortisation``, ``foreign_inflation``), in the layout's units. With
        ``paths.kind == "values"`` a series replaces the assumption; with ``"innovations"`` it is added to it. The
        assumptions not mapped are the DSA's. ``financing``: a ``FinancingLimit`` (or a number, the annual borrowing
        limit in per cent of GDP) for the financing outcome by draw and year. ``structure``: a ``DebtStructure``
        (maturity buckets by currency, with their coupons, maturities and repricing dates, and the market rates new
        and repriced debt pay), from which the effective interest rate, amortisation and foreign-currency share are
        worked out draw by draw (the DSA's own ``structure`` by default); ``mapping`` may then draw the market rates (``market_rate_local``,
        ``market_rate_foreign``) and not the rates, shares or amortisation the buckets give.

        Every draw goes through the identity ``project`` uses (``engine.project``, all draws at once), so draws equal
        to the assumptions give ``project``'s path; the exchange rate revalues foreign-currency debt once, and a
        mapping that would do it twice is refused (``simulation.check_mapping``). A draw fails (``status``) only
        numerically; a binding limit or unmet needs are fiscal outcomes (``DebtSimulation.outcomes``), never a
        failure. Returns a ``DebtSimulation``."""
        from .simulation import run

        return run(self, paths, mapping, financing, structure if structure is not None else self.structure)

    def _no_exchange_rate_test(self) -> str:
        """Why an exchange-rate shock cannot be evaluated ("" when it can): no foreign-currency debt in the history
        or the projection, because the share was not supplied or because it is zero."""
        if self._foreign_debt():
            return ""
        given = any("fx_share" in frame.columns and frame["fx_share"].notna().any()
                    for frame in (self.profile.frame, self._inputs) if frame is not None)
        return ("the debt has no foreign-currency part, so the exchange rate does not move it" if given else
                "the foreign-currency share of debt was not supplied (the debt is treated as all in local currency, so "
                "the shock would only repeat the baseline)")

    def scenario(self, name: str, **paths: Any) -> DebtPath:
        """An alternative scenario: the baseline with some assumptions replaced (``primary_balance={"2027": 0.5}``,
        or a scalar for every year), projected the same way."""
        changed = DSA(self.profile, self._assumptions().with_paths(source=f"scenario {name!r}", **paths), self.span,
                      self.style, self.exchange, name, structure=self.structure)
        return changed.project()

    def _assumptions(self) -> Assumptions:
        self._projection()
        return self.assumptions  # type: ignore[return-value]

    def context(self, window: int = 10) -> StressContext:
        means, sds, values = self.profile.history_moments(window, self.exchange)
        return StressContext(means, sds, f"{values.index[0]} to {values.index[-1]}", self._foreign_debt())

    def _foreign_debt(self) -> bool:
        """Whether any of the debt is in foreign currency, in the history or the projection."""
        if self.structure is not None and self.structure.foreign_share > 0:
            return True
        return any("fx_share" in frame.columns and bool((frame["fx_share"].fillna(0) > 0).any())
                   for frame in (self.profile.frame, self._inputs) if frame is not None)

    # the evaluator ---------------------------------------------------------------------------------------------------------

    def _path(self, inputs: pd.DataFrame, name: str, kind: str, test: dict[str, Any] | None = None) -> DebtPath:
        notes: list[str] = []
        d0 = float(self.profile.frame["debt"].iloc[-1]) / 100
        kept = None
        if self.structure is None:
            x = layout.drivers(inputs, self.profile.frame.iloc[-1], self.exchange, notes)
            d = engine.project(d0, x)
        else:
            from .structure import NOTE, project_frame

            with np.errstate(all="ignore"):
                d, x, kept = project_frame(d0, inputs, self.profile.frame.iloc[-1], self.exchange, self.structure, notes)
            notes.append(NOTE + (f" ({', '.join(self._set_aside)} in the assumptions set aside)" if self._set_aside else ""))
        if not np.all(np.isfinite(d)):
            raise DataError(f"{name}: the projected debt ratio is not finite; check the assumptions")
        return self._result(d, d0, x, inputs, inputs.index, name, kind, notes, (str(self.profile.last), 100 * d0), test,
                            kept)

    def _result(self, d: np.ndarray, d0: float, x: Any, inputs: pd.DataFrame, index: pd.PeriodIndex, name: str, kind: str,
                notes: list[str], initial: tuple[str, float], test: dict[str, Any] | None = None,
                kept: pd.DataFrame | None = None) -> DebtPath:
        prev = np.concatenate([[d0], d[:-1]])
        decomps = {}
        for style in engine.STYLES:
            parts = engine.contributions(d, d0, x, style)
            decomps[style] = pd.DataFrame({k: 100 * v for k, v in parts.items()}, index=index)
        financing = pd.DataFrame({k: 100 * v for k, v in engine.financing_needs(prev, x).items()}, index=index)
        frame = pd.DataFrame({
            "debt": 100 * d, "change": 100 * (d - prev), "gfn": financing.sum(axis=1),
            "primary_balance": 100 * x.pb, "stabilising_balance": 100 * engine.stabilising_balance(prev, x),
            "stabilising_balance_srdsf": 100 * engine.stabilising_balance_srdsf(prev, x),
            "growth": 100 * x.g, "inflation": 100 * x.pi, "interest": 100 * x.j, "depreciation": 100 * x.eps,
            "fx_share": 100 * x.alpha, "other_flows": 100 * x.of}, index=index)
        if "revenue" in inputs.columns and inputs["revenue"].notna().all():
            frame["debt_to_revenue"] = 100 * frame["debt"] / inputs["revenue"].astype(float)
        if kept is None and not ("amortisation" in inputs.columns and inputs["amortisation"].notna().all()):
            notes.append("gross financing needs leave out medium- and long-term amortisation: none was given")
        not_supplied = tuple(part for part, column in (("amortisation", "amortisation"), ("short_term", "short_term_share"))
                             if any(n.startswith(f"{column}: not given") for n in notes))
        history = self.profile.debt if kind == "projection" else None
        spec_inputs = inputs.copy()
        prov = self._provenance(kind if test is None else "stress test", spec_inputs, extra={"scenario": name, **(
            {"test": test} if test else {})}, notes=notes)
        shown = tuple(n for n in notes if "not given" not in n or n.startswith("exchange"))  # the rest: provenance's
        sources = dict(self.assumptions.sources) if self.assumptions is not None and kind == "projection" else {}
        if test is not None:
            sources = {c: f"{s}; changed by the {name} test" if c in _changed(test) else s for c, s in sources.items()}
        if kept is not None:
            sources = {**sources, **{c: "the debt structure's market rates" for c in ("market_rate_local", "market_rate_foreign")
                                      if c in inputs.columns and c not in sources}}
        return DebtPath(name, kind, frame, decomps, financing, self.style, initial, history, spec_inputs, shown, prov,
                        not_supplied if kind == "projection" else (), sources, structure=kept)

    def _provenance(self, what: str, inputs: pd.DataFrame, extra: dict[str, Any] | None = None,
                    notes: list[str] | None = None) -> Any:
        from pymetrix.metadata import Provenance

        profile = self.profile
        spec = {"type": "DSA", "profile": {"name": profile.name, "coverage": profile.coverage, "balance": profile.balance,
                                            "mapping": dict(profile.mapping)},
                "assumptions": self.assumptions.record() if self.assumptions is not None else None, "span": list(self.span) if self.span else None,
                "style": self.style, "exchange": self.exchange,
                **({"structure": self.structure.record()} if self.structure is not None else {}),
                "inputs": {"years": [str(p) for p in inputs.index],
                           **{c: [None if pd.isna(v) else float(v) for v in inputs[c]] for c in inputs.columns}}}
        method = {"type": f"{METHOD}: {what}", "plugin": f"pymetrix-fiscal {_plugin_version()}",
                  "identity": "debt-dynamics identity with local- and foreign-currency debt (Acosta-Ormaechea and "
                              "Martinez 2021, equations (1), (7), (8))",
                  "decompositions": "srdsf: SRDSF staff guidance note (IMF 2022), Box 3; mac2013: 2013 MAC DSA staff "
                                    "guidance note, Figure 2, as DDT equation (3)",
                  "label": "PyMetrix's implementation, from the published guidance; not an IMF or World Bank product"}
        resolved = {"history": [str(profile.frame.index[0]), str(profile.last)], "history_end": str(profile.last),
                    "projection": [str(inputs.index[0]), str(inputs.index[-1])], **(extra or {})}
        if notes:
            resolved["defaults_used"] = list(notes)
        data = profile.data
        if data is None:
            return Provenance(data_vintages={}, spec=spec, method=method, sample=(str(profile.frame.index[0]), str(profile.last)),
                              nobs=len(profile.frame), dropped=0, package_version=_core_version(), resolved=resolved)
        names = [v for v in profile.mapping.values() if v in data.frame.columns]
        about = {k: v for k, v in (getattr(data.meta, "extra", None) or {}).items() if isinstance(v, (str, int, float))}
        if getattr(data.meta, "title", "") or about:  # the data's own record: which release, when it was read
            resolved["data"] = {**({"title": data.meta.title} if data.meta.title else {}), **about}
        return Provenance.from_data(spec, data, names, profile.frame.index, method, resolved=resolved,
                                    wraps="pymetrix_fiscal.DSA")


def _changed(test: dict[str, Any]) -> set[str]:
    """The inputs a recorded test changes (``StressTest.record()``): a shock's variable, a custom scenario's inputs;
    the primary balance for the constant primary balance; every driver for the historical scenario."""
    if "variable" in test:
        return {"interest", "interest_domestic", "interest_foreign"} if test["variable"] == "interest" else {test["variable"]}
    if "values" in test or "changes" in test:
        return set(test.get("values") or {}) | set(test.get("changes") or {})
    if test.get("kind") == "ConstantPrimaryBalance":
        return {"primary_balance"}
    return {"growth", "inflation", "interest", "interest_domestic", "interest_foreign", "depreciation", "primary_balance",
            "other_flows"}


def _core_version() -> str:
    import pymetrix

    return str(pymetrix.__version__)


def _plugin_version() -> str:
    from ._version import __version__

    return __version__
