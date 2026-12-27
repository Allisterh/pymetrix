"""Stress tests and alternative scenarios (settings): ``StressTest`` and its kinds, and ``StressTests``, a set of them
with presets named by source and version.

A stress test changes the projection's inputs (the layout's columns, with the exchange rate as ``depreciation``)
and the DSA projects them with the same identity as the baseline. Each kind's ``apply(inputs, context)`` returns the
changed inputs, so a framework's own tests (the LIC DSF's of 2018, with their interactions, in phase 3a) are new
kinds and a new preset beside ``ddt2021``, with nothing else to change.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import pandas as pd

from pymetrix.errors import DataError, SpecificationError

SHOCKABLE = ("growth", "inflation", "interest", "primary_balance", "depreciation", "other_flows", "foreign_inflation")


@dataclass(frozen=True)
class StressContext:
    """What a test may use besides the baseline inputs: the drivers' historical means and standard deviations (the
    layout's units, ``residual`` included) and the window they were taken over."""

    means: pd.Series
    sds: pd.Series
    window: str
    foreign_debt: bool = True  # False: no foreign-currency debt, so the exchange rate moves nothing


def _years(inputs: pd.DataFrame, years: tuple[int, int] | None) -> pd.Index:
    """The projection years numbered ``years`` (from 1, both included; None: from 1 to the last)."""
    n = len(inputs)
    first, last = (1, n) if years is None else (int(years[0]), int(years[1]))
    if not 1 <= first <= last:
        raise SpecificationError(f"years are projection years counted from 1, first then last, not {years}")
    if first > n:
        raise SpecificationError(f"the projection has {n} years; a test cannot start in year {first}")
    return inputs.index[first - 1:min(last, n)]


# with a DebtStructure the inputs hold the market rates new and repriced debt pay, not the effective rates; their
# history is that of the effective rates (the profile has no market rates): local first, then the rate on all debt
MARKET_HISTORY = {"market_rate_local": ("interest_domestic", "interest"), "market_rate_foreign": ("interest_foreign", "interest")}


def _interest_columns(inputs: pd.DataFrame) -> list[str]:
    """The interest-rate inputs a test moves: the effective rate, or the local- and foreign-currency rates, or with a
    debt structure the market rates."""
    market = [c for c in MARKET_HISTORY if c in inputs.columns]
    if market:
        return market
    return ["interest"] if "interest" in inputs.columns else ["interest_domestic", "interest_foreign"]


def _moment(values: pd.Series, column: str) -> float:
    """A historical mean or standard deviation of ``column``; for a market rate, that of the effective rate it
    stands for (``MARKET_HISTORY``)."""
    for name in (column, *MARKET_HISTORY.get(column, ())):
        v = values.get(name, float("nan"))
        if pd.notna(v):
            return float(v)
    return float("nan")


@dataclass(frozen=True)
class StressTest:
    """A stress test or alternative scenario. Subclasses say what changes (``apply``) and in words (``describe``)."""

    name: str

    kind: ClassVar[str] = "scenario"

    def apply(self, inputs: pd.DataFrame, context: StressContext) -> pd.DataFrame:  # pragma: no cover - abstract
        raise NotImplementedError

    def describe(self) -> str:  # pragma: no cover - abstract
        return self.name

    def record(self) -> dict[str, Any]:
        from dataclasses import asdict

        return {"kind": type(self).__name__, **asdict(self)}


@dataclass(frozen=True)
class HistoricalScenario(StressTest):
    """Growth, inflation, the interest rates, depreciation, the primary balance and other flows (with the identity's
    average residual added, as the DDT does: section VI.A and footnote 16) at their historical averages from the
    projection year ``start`` on; the other inputs as in the baseline."""

    name: str = "Historical"
    start: int = 2

    kind: ClassVar[str] = "historical"

    def apply(self, inputs: pd.DataFrame, context: StressContext) -> pd.DataFrame:
        out = inputs.copy()
        rows = _years(out, (self.start, len(out)))
        columns = ["growth", "inflation", *_interest_columns(out), "depreciation", "primary_balance"]
        for c in columns:
            mean = _moment(context.means, c)
            if pd.isna(mean):
                if c == "depreciation" and ("depreciation" in out or not context.foreign_debt):
                    continue  # no exchange-rate history: the baseline's (none, when no debt is in foreign currency)
                raise DataError(f"the historical scenario needs the history of {c}; the profile does not have it")
            out.loc[rows, c] = mean
        flows = float(context.means.get("other_flows", 0.0)) if pd.notna(context.means.get("other_flows", float("nan"))) else 0.0
        resid = float(context.means.get("residual", 0.0)) if pd.notna(context.means.get("residual", float("nan"))) else 0.0
        if "other_flows" not in out:
            out["other_flows"] = 0.0  # none in the baseline: none before the scenario starts either
        out.loc[rows, "other_flows"] = flows + resid
        return out

    def describe(self) -> str:
        return (f"growth, inflation, interest rates, depreciation, the primary balance and other flows (plus the average "
                f"residual) at their historical averages from projection year {self.start}")


@dataclass(frozen=True)
class ConstantPrimaryBalance(StressTest):
    """The primary balance from projection year ``start`` on held at its value in the year before; the rest as in the
    baseline (DDT section VI.B)."""

    name: str = "Constant primary balance"
    start: int = 2

    kind: ClassVar[str] = "constant_primary_balance"

    def apply(self, inputs: pd.DataFrame, context: StressContext) -> pd.DataFrame:
        out = inputs.copy()
        if self.start < 2:
            raise SpecificationError("the constant primary balance starts in projection year 2 at the earliest")
        rows = _years(out, (self.start, len(out)))
        out.loc[rows, "primary_balance"] = float(out["primary_balance"].iloc[self.start - 2])
        return out

    def describe(self) -> str:
        return f"the primary balance from projection year {self.start} on at its level in year {self.start - 1}"


@dataclass(frozen=True)
class Shock(StressTest):
    """One driver moved from the baseline in projection years ``years`` (from 1, both included): by ``size``
    historical standard deviations (``unit="sd"``, over the context's window) or by ``size`` points (``"points"``).
    ``variable`` is one of growth, inflation, interest (the effective rate, or both the local- and the foreign-
    currency rate, each by its own standard deviation; with a debt structure, the market rates new and repriced debt
    pay, by the effective rates' standard deviations), primary_balance, depreciation, other_flows and
    foreign_inflation. The DDT's shock scenarios are these, one driver at a time (section VI.C)."""

    name: str = ""
    variable: str = "growth"
    size: float = -1.0
    unit: str = "sd"
    years: tuple[int, int] = (2, 3)

    kind: ClassVar[str] = "shock"

    def __post_init__(self) -> None:
        if self.variable not in SHOCKABLE:
            raise SpecificationError(f"a shock moves one of {', '.join(SHOCKABLE)}, not {self.variable!r}")
        if self.unit not in ("sd", "points"):
            raise SpecificationError(f"a shock's unit is 'sd' (historical standard deviations) or 'points', not {self.unit!r}")
        if not self.name:
            object.__setattr__(self, "name", f"{self.variable.replace('_', ' ').capitalize()} shock")
        object.__setattr__(self, "years", tuple(int(y) for y in self.years))

    def apply(self, inputs: pd.DataFrame, context: StressContext) -> pd.DataFrame:
        out = inputs.copy()
        rows = _years(out, self.years)
        columns = _interest_columns(out) if self.variable == "interest" else [self.variable]
        for c in columns:
            if c not in out.columns:
                out[c] = 0.0
            if self.unit == "sd":
                sd = _moment(context.sds, c)
                if pd.isna(sd) and c == "depreciation" and not context.foreign_debt:
                    continue  # no exchange-rate history and no foreign-currency debt: nothing to revalue
                if pd.isna(sd):
                    raise DataError(f"the {self.name} needs the historical standard deviation of {c}, which the profile's "
                                    "history does not give")
                out.loc[rows, c] = out.loc[rows, c] + self.size * float(sd)
            else:
                out.loc[rows, c] = out.loc[rows, c] + self.size
        return out

    def describe(self) -> str:
        unit = "historical standard deviations" if self.unit == "sd" else "points"
        span = f"year {self.years[0]}" if self.years[0] == self.years[1] else f"years {self.years[0]} to {self.years[1]}"
        return f"{self.variable.replace('_', ' ')} {self.size:+g} {unit} in projection {span}"


@dataclass(frozen=True)
class Custom(StressTest):
    """A scenario of the user's: ``values`` sets inputs in given years (``{"growth": {"2027": -3.0}}``) and
    ``changes`` adds to them (``{"other_flows": {"2027": 5.0}}``: a one-off rise in debt of 5 points of GDP, such
    as a contingent liability called). Years are calendar years."""

    name: str = "Custom"
    values: dict[str, dict[str, float]] = field(default_factory=dict)
    changes: dict[str, dict[str, float]] = field(default_factory=dict)

    kind: ClassVar[str] = "custom"

    def __hash__(self) -> int:  # dict fields: hash by the record
        return hash(repr(self.record()))

    def apply(self, inputs: pd.DataFrame, context: StressContext) -> pd.DataFrame:
        out = inputs.copy()
        for how, table in (("set", self.values), ("add", self.changes)):
            for column, by_year in table.items():
                if column not in SHOCKABLE + ("fx_share", "amortisation", "short_term_share", "interest_domestic",
                                              "interest_foreign", *MARKET_HISTORY):
                    raise SpecificationError(f"{column} is not an input a scenario can change")
                targets = _interest_columns(out) if column == "interest" and "interest" not in out.columns else [column]
                if column in MARKET_HISTORY and column not in out.columns:
                    raise SpecificationError(f"{self.name}: {column} is a debt structure's (DSA(..., structure=...))")
                for c in targets:
                    if c not in out.columns:
                        out[c] = 0.0
                    for year, value in by_year.items():
                        p = pd.Period(str(year), freq="Y")
                        if p not in out.index:
                            raise DataError(f"{self.name}: {year} is not a projection year ({out.index[0]} to {out.index[-1]})")
                        out.loc[p, c] = float(value) if how == "set" else out.loc[p, c] + float(value)
        return out

    def describe(self) -> str:
        parts = [f"{c} set in {', '.join(map(str, v))}" for c, v in self.values.items()]
        parts += [f"{c} changed in {', '.join(map(str, v))}" for c, v in self.changes.items()]
        return "; ".join(parts) or "the baseline"


@dataclass(frozen=True)
class StressTests:
    """A set of stress tests run together (settings): the tests, in order, and the history ``window`` (years) their
    averages and standard deviations come from. ``name`` and ``source`` say which preset it is.

    Presets: ``ddt2021()``, the deterministic scenarios of the IMF's Debt Dynamics Tool (Acosta-Ormaechea and
    Martinez 2021, section VI.A-C). Planned, as further presets beside it: ``lic_dsf_2018()`` (phase 3a, the 2018
    LIC DSF guidance note's standardised and contingent-liability tests, section VI and Tables 8-9) and, later, the
    2027 LIC DSF's. The 2013 MAC DSA's macro-fiscal tests (its Table 3) need judgement on their sizes (planned
    adjustment, overvaluation) and interactions through new borrowing, and are not a preset yet: build them from
    ``Shock`` and ``Custom``."""

    tests: tuple[StressTest, ...] = ()
    window: int = 10
    name: str = ""
    source: str = ""

    PRESETS: ClassVar[dict[str, str]] = {
        "ddt2021": "the Debt Dynamics Tool's deterministic scenarios (Acosta-Ormaechea and Martinez 2021, section VI)"}
    PLANNED: ClassVar[dict[str, str]] = {
        "lic_dsf_2018": "the 2018 LIC DSF guidance note's stress tests (phase 3a)",
        "lic_dsf_2027": "the 2027 LIC DSF's, once its guidance note is published",
        "mac2013": "the 2013 MAC DSA guidance note's macro-fiscal stress tests (Table 3)"}

    def __post_init__(self) -> None:
        object.__setattr__(self, "tests", tuple(self.tests))
        names = [t.name for t in self.tests]
        if len(set(names)) != len(names):
            raise SpecificationError(f"each stress test needs its own name; {sorted({n for n in names if names.count(n) > 1})} repeat")
        if self.window < 3:
            raise SpecificationError("the history window is at least 3 years")

    @classmethod
    def ddt2021(cls, *, primary_balance: float = -1.0, growth: float = -1.0, interest: float = 1.0,
                depreciation: float = 1.0, years: tuple[int, int] = (2, 3), window: int = 10,
                historical: bool = True, constant_primary_balance: bool = True) -> StressTests:
        """The Debt Dynamics Tool's deterministic scenarios (Acosta-Ormaechea and Martinez 2021, section VI.A-C):
        the historical scenario (from the second projection year), the constant primary balance (the first
        projection year's, from the second on), and four shocks, one driver at a time, of a multiple of its
        historical standard deviation (10 years; depreciation over the 9 changes they give): the primary balance,
        real growth, the interest rates (local- and foreign-currency, each by its own) and the depreciation of the
        exchange rate (the average rate moving with the end-of-year rate). The default sizes (-1, -1, +1, +1
        standard deviations) and years (the second and third projection years) are those of the manual's example
        inputs (p. 16); the manual leaves both to the user."""
        tests: list[StressTest] = []
        if historical:
            tests.append(HistoricalScenario("Historical", 2))
        if constant_primary_balance:
            tests.append(ConstantPrimaryBalance("Constant primary balance", 2))
        tests += [Shock("Primary balance shock", "primary_balance", float(primary_balance), "sd", years),
                  Shock("Growth shock", "growth", float(growth), "sd", years),
                  Shock("Interest rate shock", "interest", float(interest), "sd", years),
                  Shock("Exchange rate shock", "depreciation", float(depreciation), "sd", years)]
        return cls(tuple(tests), window, "ddt2021", PRESET_SOURCE["ddt2021"])

    @classmethod
    def custom(cls, *tests: StressTest, window: int = 10, name: str = "user-defined") -> StressTests:
        return cls(tuple(tests), window, name, "user")

    def add(self, *tests: StressTest) -> StressTests:
        """These tests with ``tests`` added at the end."""
        return StressTests(self.tests + tuple(tests), self.window, self.name, self.source)

    def table(self) -> Any:
        from pymetrix.output import Table

        return Table(["kind", "what changes"], [[t.kind, t.describe()] for t in self.tests], index=[t.name for t in self.tests],
                     title=f"Stress tests{': ' + self.name if self.name else ''}", index_name="test",
                     notes=[f"Historical averages and standard deviations over the last {self.window} years of history."])

    def record(self) -> dict[str, Any]:
        return {"name": self.name, "source": self.source, "window": self.window, "tests": [t.record() for t in self.tests]}


PRESET_SOURCE = {"ddt2021": "Acosta-Ormaechea, S. and L. Martinez (2021), A Guide and Tool for Projecting Public Debt and "
                            "Fiscal Adjustment Paths with Local- and Foreign-Currency Debt, IMF Technical Notes and "
                            "Manuals 2021/005, section VI"}
