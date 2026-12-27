"""The DSA's results: ``DebtPath`` (a projected or historical path with its decompositions, gross financing needs and
debt-stabilising balance) and ``StressTestResult`` (the baseline and each stress test's path)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from .engine import GFN, STYLES

LABEL = "PyMetrix's deterministic DSA"
NOT_SUPPLIED = "Not supplied"
_LEFT_OUT = {"amortisation": "amortisation", "short_term": "short-term rollover"}  # financing parts -> how a caveat names them
_INPUTS = {  # an input's name in the assumptions table
    "growth": "Real GDP growth", "inflation": "GDP deflator inflation", "interest": "Effective interest rate",
    "interest_domestic": "Effective interest rate, local-currency debt", "interest_foreign": "Effective interest rate, "
    "foreign-currency debt", "depreciation": "Depreciation", "primary_balance": "Primary balance",
    "other_flows": "Other debt-creating flows", "amortisation": "Amortisation (medium and long term)",
    "fx_share": "Foreign-currency share of debt", "short_term_share": "Short-term share of debt",
    "foreign_inflation": "Foreign GDP deflator inflation", "revenue": "Revenue", "average_to_end": "Average to end-of-year exchange rate",
    "market_rate_local": "Market interest rate, local currency", "market_rate_foreign": "Market interest rate, foreign currency"}


def _label(style: str) -> dict[str, str]:
    return dict(STYLES[style])


@dataclass(frozen=True, eq=False)
class DebtPath:
    """A path of the debt ratio and its drivers, by year, in per cent of GDP: a projection (``kind="projection"``,
    from ``DSA.project`` or a stress test) or the identity applied to history (``kind="history"``, from
    ``DSA.decompose``).

    ``frame`` holds, by year: debt, its change, the drivers used (growth, inflation, the effective interest rate,
    depreciation, the foreign-currency share, the primary balance, other flows), gross financing needs and the
    debt-stabilising primary balance (both definitions). ``decompositions`` holds each year's change in debt split
    two ways, ``"srdsf"`` and ``"mac2013"`` (``engine.contributions``): each row adds up to the change exactly, the
    residual included. ``financing`` holds the parts of gross financing needs. ``history`` is the profile's debt
    ratio before the projection, for the charts. ``not_supplied`` names the parts of gross financing needs the inputs
    did not give (``"amortisation"``, ``"short_term"``): the needs shown are then partial, and every view says so.
    ``sources`` says where each assumption came from. ``structure``, when the DSA has a ``DebtStructure``: by year,
    each bucket's debt and new debt (adding up to the debt), new debt issued, interest paid, amortisation, the
    effective interest rate and the foreign-currency share, in per cent."""

    name: str
    kind: str
    frame: pd.DataFrame
    decompositions: dict[str, pd.DataFrame]
    financing: pd.DataFrame
    style: str = "srdsf"
    initial: tuple[str, float] = ("", float("nan"))  # (year, debt) before the first year
    history: pd.Series | None = None
    assumptions: pd.DataFrame | None = None  # the inputs as used, by year (the layout's units)
    notes: tuple[str, ...] = ()
    provenance: Any = field(default=None, repr=False)
    not_supplied: tuple[str, ...] = ()
    sources: dict[str, str] = field(default_factory=dict)
    structure: pd.DataFrame | None = field(default=None, kw_only=True)  # with a DebtStructure: what its buckets gave

    stage: ClassVar[str] = "forecast"
    next_steps: ClassVar[tuple[tuple[str, str, str, str], ...]] = (
        ("Stress tests…", "DebtStressTests", "profile", "forecast"),)
    # the charts pymetrix.plot_data gives the numbers of (pymetrix 0.1.0a31 or later): kind -> method
    plot_kinds: ClassVar[dict[str, str]] = {"path": "plot", "decomposition": "plot_decomposition", "financing": "plot_financing"}

    # the numbers -----------------------------------------------------------------------------------------------------

    @property
    def debt(self) -> pd.Series:
        return self.frame["debt"]

    @property
    def contributions(self) -> pd.DataFrame:
        """The decomposition in this path's ``style``."""
        return self.decompositions[self.style]

    def decomposition(self, style: str | None = None) -> pd.DataFrame:
        """Each year's change in debt by component, in ``style`` (``"srdsf"`` or ``"mac2013"``; this path's by
        default), with the change itself as the last column."""
        parts = self.decompositions[style or self.style].copy()
        parts["change"] = self.frame["change"]
        return parts

    @property
    def gfn(self) -> pd.Series:
        """Gross financing needs, per cent of GDP."""
        return self.frame["gfn"]

    @property
    def financing_label(self) -> str:
        """What ``gfn`` is: "Gross financing needs", or, when the inputs left parts out, "Partial financing needs
        (excludes amortisation and short-term rollover)"."""
        if not self.not_supplied:
            return "Gross financing needs"
        return f"Partial financing needs (excludes {' and '.join(_LEFT_OUT[k] for k in self.not_supplied)})"

    def financing_caveat(self) -> tuple[str, ...]:
        """The note every financing view carries when the needs are partial."""
        if not self.not_supplied:
            return ()
        names = " and ".join(dict(GFN)[k].lower() for k in self.not_supplied)
        return (f"{names[:1].upper() + names[1:]} {'was' if len(self.not_supplied) == 1 else 'were'} not supplied: these "
                "are partial financing needs (the primary deficit, interest and other flows), not gross financing needs.",)

    @property
    def stabilising_balance(self) -> pd.Series:
        """The primary balance that would hold debt at the previous year's ratio, each year (DDT Appendix IV.A)."""
        return self.frame["stabilising_balance"]

    def largest_residual(self) -> float:
        return float(self.decompositions[self.style]["residual"].abs().max())

    # views -------------------------------------------------------------------------------------------------------------

    def summary(self) -> Any:
        from pymetrix.output import Table

        f = self.frame
        first, last = f.index[0], f.index[-1]
        cum = self.contributions.sum()
        rows = [["years", f"{first} to {last}"], ["debt before", f"{self.initial[1]:.1f} % of GDP ({self.initial[0]})"],
                ["debt, last year", f"{f['debt'].iloc[-1]:.1f} % of GDP"],
                ["change", f"{f['debt'].iloc[-1] - self.initial[1]:+.1f} points"],
                ["peak debt", f"{f['debt'].max():.1f} % of GDP ({f['debt'].idxmax()})"],
                [f"{self.financing_label[:1].lower() + self.financing_label[1:]}, average", f"{f['gfn'].mean():.1f} % of GDP"],
                ["debt-stabilising primary balance, last year", f"{f['stabilising_balance'].iloc[-1]:.2f} % of GDP"],
                ["primary balance, last year", f"{f['primary_balance'].iloc[-1]:.2f} % of GDP"]]
        labels = _label(self.style)
        rows += [[f"cumulative: {labels[k][:1].lower() + labels[k][1:]}", f"{v:+.2f} points"] for k, v in cum.items()
                 if k != "residual" or self.kind == "history" or abs(v) > 1e-9]
        notes = [f"{LABEL} ({'the identity on history' if self.kind == 'history' else 'projection'}; "
                 f"decomposition: {'SRDSF guidance note, Box 3' if self.style == 'srdsf' else '2013 MAC DSA guidance note, Figure 2'})."]
        notes += [n for n in self.notes if "financing needs" not in n] + list(self.financing_caveat())
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title=f"Debt path: {self.name}", notes=notes)

    def table(self) -> Any:
        """The path by year: debt, its change, gross financing needs, the balances and the drivers."""
        from pymetrix.extension import frame_table

        cols = ["debt", "change", "gfn", "primary_balance", "stabilising_balance", "growth", "inflation", "interest",
                "depreciation", "fx_share", "other_flows"]
        frame = self.frame[[c for c in cols if c in self.frame.columns]]
        return frame_table(frame, f"{self.name}: per cent of GDP; rates in per cent")

    def decomposition_table(self, style: str | None = None) -> Any:
        from pymetrix.extension import frame_table

        style = style or self.style
        parts = self.decomposition(style)
        labels = {**_label(style), "change": "Change in debt"}
        parts.columns = [labels[c] for c in parts.columns]
        total = parts.sum().to_frame().T
        total.index = ["cumulative"]
        parts.index = [str(i) for i in parts.index]
        title = ("Contributions to the change in debt, points of GDP (SRDSF guidance note, Box 3)" if style == "srdsf"
                 else "Contributions to the change in debt, points of GDP (2013 MAC DSA guidance note, Figure 2)")
        return frame_table(pd.concat([parts, total]), title)

    def financing_table(self) -> Any:
        """The parts of the financing needs by year, and their total; a part the inputs did not give is "Not
        supplied", not zero."""
        from pymetrix.output import Table

        parts = self.financing.copy()
        names = [dict(GFN)[c] for c in parts.columns]
        rows = [[NOT_SUPPLIED if c in self.not_supplied else float(v) for c, v in zip(parts.columns, row)] + [float(total)]
                for row, total in zip(parts.to_numpy(), self.frame["gfn"])]
        return Table([*names, self.financing_label], rows, index=[str(i) for i in parts.index], index_name="year",
                     title=f"{self.financing_label}, per cent of GDP", notes=list(self.financing_caveat()))

    def plot(self) -> Any:
        """The debt ratio, history and projection, with the primary balance against the debt-stabilising balance."""
        from pymetrix.figures import Figure, Line, Panel, Rule

        debt = self.frame["debt"]
        layers: list[Any] = []
        if self.history is not None and len(self.history):
            layers.append(Line(self.history, "history", style="-"))
        layers.append(Line(debt, self.name if self.kind == "projection" else "debt", style="--" if self.kind == "projection" else "-"))
        balance = (Line(self.frame["primary_balance"], "primary balance"),
                   Line(self.frame["stabilising_balance"], "debt-stabilising primary balance", style="--"), Rule(0.0))
        return Figure((Panel(tuple(layers), title="Public debt", ylabel="% of GDP"),
                       Panel(balance, title="Primary balance", ylabel="% of GDP")), columns=2, width=10.0,
                      title=f"Debt path: {self.name}", footnote=f"{LABEL}.")

    def plot_decomposition(self, style: str | None = None) -> Any:
        """The contributions as stacked bars, with the change in debt as a line. Components that are zero in every
        year (the exchange rate, with no foreign-currency debt) are left out, so the legend and colours are for those
        that move the debt."""
        from pymetrix.figures import contributions_figure

        style = style or self.style
        labels = _label(style)
        parts = self.decompositions[style]
        if self.kind == "projection":
            parts = parts.drop(columns=["residual"])
        parts = parts.loc[:, parts.abs().max() > 1e-12].rename(columns=labels)
        return contributions_figure(parts, self.frame["change"], title="Contributions to the change in debt",
                                    total_label="change in debt", ylabel="points of GDP")

    def plot_financing(self) -> Any:
        """The parts of the financing needs as stacked bars, their total as a line; parts not supplied are left out
        and the footnote says so."""
        from dataclasses import replace

        from pymetrix.figures import contributions_figure

        label = self.financing_label
        parts = self.financing.drop(columns=list(self.not_supplied)).rename(columns=dict(GFN))
        figure = contributions_figure(parts, self.frame["gfn"], title=label, total_label=label.split(" (")[0].lower(),
                                      ylabel="% of GDP")
        caveat = self.financing_caveat()
        return replace(figure, footnote=caveat[0]) if caveat else figure

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The numbers a chart draws, unrounded (``pymetrix.plot_data``, pymetrix 0.1.0a31 or later): ``"path"``
        (``plot``), ``"decomposition"`` (``plot_decomposition``, ``style=``) or ``"financing"``. The decomposition
        chart leaves out components that are zero in every year and, for a projection, the residual (rounding only);
        ``series["transformation"]`` says so, and ``decomposition(style)`` has them all."""
        from pymetrix import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, style: str | None = None, **_: Any) -> dict[str, Any]:
        if kind == "path":
            first = str(self.frame.index[0]) if self.kind == "projection" and self.history is not None and len(self.history) else None
            return {"roles": {"history": "history", self.name: "projection" if self.kind == "projection" else "history",
                              "primary balance": "line", "debt-stabilising primary balance": "line"},
                    "forecast_start": first}
        if kind == "financing":
            return {"roles": {self.financing_label.split(" (")[0].lower(): "total"},
                    "transformations": f"parts not supplied left out: {', '.join(self.not_supplied)}" if self.not_supplied else ""}
        style = style or self.style
        parts = self.decompositions[style]
        dropped = [c for c in parts.columns if not parts[c].abs().max() > 1e-12]
        if self.kind == "projection" and "residual" not in dropped:
            dropped.append("residual")
        words = f"{'SRDSF' if style == 'srdsf' else '2013 MAC DSA'} decomposition"
        if dropped:
            labels = _label(style)
            words += "; left out: " + ", ".join(labels.get(c, c) for c in dropped)
        return {"roles": {"change in debt": "total"}, "transformations": {"change in debt": "", "*": words}}

    def residual_table(self) -> Any:
        """The identity's check: each year's change in debt, what the identity explains, and the residual."""
        from pymetrix.output import Table

        parts = self.contributions
        change = self.frame["change"]
        rows = [[float(c), float(c - r), float(r)] for c, r in zip(change, parts["residual"])]
        note = ("History: the residual is what the identity does not explain (unrecorded flows, valuation of debt in "
                "other currencies, accrual against cash, coverage)." if self.kind == "history" else
                "Projection: the identity holds by construction; the residual is rounding only.")
        return Table(["change in debt", "explained", "residual"], rows, index=[str(p) for p in change.index],
                     title="The identity's residual (points of GDP)", notes=[note], index_name="year")

    def assumptions_table(self) -> Any:
        """Each input: its units, its values by year and where it came from."""
        from pymetrix.output import Table

        from .layout import COLUMNS

        if self.assumptions is None:
            return None
        frame = self.assumptions
        years = [str(c) for c in frame.index]
        rows = [[COLUMNS.get(c, ("", "", ""))[1] or ("ratio" if c == "average_to_end" else ""),
                 *[None if pd.isna(v) else float(v) for v in frame[c]], self.sources.get(c, "")] for c in frame.columns]
        return Table(["units", *years, "source"], rows, index=[_INPUTS.get(c, c) for c in frame.columns], index_name="input",
                     title="The inputs used", notes=[f"{_INPUTS.get(c, c)}: {c} in the layout ({COLUMNS[c][0]})"
                                                     for c in frame.columns if c in COLUMNS])


@dataclass(frozen=True, eq=False)
class StressTestResult:
    """The baseline and each stress test's ``DebtPath`` (``paths``, the baseline first), the tests as run, and
    tables of each indicator by test and year."""

    paths: dict[str, DebtPath]
    tests: Any  # the StressTests run
    provenance: Any = field(default=None, repr=False)
    not_evaluated: dict[str, str] = field(default_factory=dict)  # a test not run -> why (no path: not the baseline's)

    stage: ClassVar[str] = "forecast"

    @property
    def baseline(self) -> DebtPath:
        return next(iter(self.paths.values()))

    def indicator(self, name: str = "debt") -> pd.DataFrame:
        """``name`` (``"debt"``, ``"gfn"``, ``"debt_to_revenue"`` where revenue is given...) by year (rows) and test
        (columns)."""
        return pd.DataFrame({k: p.frame[name] for k, p in self.paths.items()})

    def largest(self) -> pd.DataFrame:
        """For debt and gross financing needs: the test that raises each most above the baseline, by how much, and
        in which year."""
        rows = {}
        for name in ("debt", "gfn"):
            table = self.indicator(name)
            dev = table.sub(table.iloc[:, 0], axis=0).iloc[:, 1:]
            if dev.empty:
                continue
            stacked = dev.stack()
            (year, test) = stacked.idxmax()
            rows[name] = {"test": test, "year": str(year), "above baseline": float(stacked.max()),
                          "level": float(table.loc[year, test])}
        return pd.DataFrame(rows).T

    def summary(self) -> Any:
        from pymetrix.output import Table

        debt, gfn = self.indicator("debt"), self.indicator("gfn")
        last = debt.index[-1]
        rows = [[float(debt[k].iloc[-1]), float(debt[k].max()), str(debt[k].idxmax()), float(gfn[k].mean())]
                for k in self.paths]
        rows += [["not evaluated", "", "", ""] for _ in self.not_evaluated]
        notes = [f"{LABEL}: stress tests ({getattr(self.tests, 'name', '') or 'user-defined'}).",
                 *[f"{t.name}: {t.describe()}" for t in getattr(self.tests, "tests", ()) if t.name not in self.not_evaluated],
                 *[f"{k}: not evaluated, {v}" for k, v in self.not_evaluated.items()], *self.baseline.financing_caveat()]
        partial = bool(self.baseline.not_supplied)
        return Table([f"debt {last}", "peak debt", "peak year", "average partial FN" if partial else "average GFN"], rows,
                     index=[*self.paths, *self.not_evaluated],
                     title=f"Stress tests: debt and {'partial' if partial else 'gross'} financing needs (% of GDP)", notes=notes,
                     index_name="scenario")

    def tests_table(self) -> Any:
        """Each test: its kind, what it changes and whether it was evaluated."""
        from pymetrix.output import Table

        tests = getattr(self.tests, "tests", ())
        rows = [[t.kind, f"not evaluated: {self.not_evaluated[t.name]}" if t.name in self.not_evaluated else "evaluated",
                 t.describe()] for t in tests]
        window = getattr(self.tests, "window", 10)
        return Table(["kind", "status", "what changes"], rows, index=[t.name for t in tests], index_name="test",
                     title=f"Stress tests{': ' + self.tests.name if getattr(self.tests, 'name', '') else ''}",
                     notes=[f"Historical averages and standard deviations over the last {window} years of history."])

    def table(self, name: str = "debt") -> Any:
        from pymetrix.extension import frame_table

        frame = self.indicator(name)
        title = {"debt": "Debt (% of GDP) by scenario", "gfn": f"{self.baseline.financing_label} (% of GDP) by scenario"}.get(name, name)
        notes = [*(self.baseline.financing_caveat() if name == "gfn" else ()),
                 *[f"{k}: not evaluated, {v}" for k, v in self.not_evaluated.items()]]
        return frame_table(frame, title, notes=tuple(notes))

    def plot(self) -> Any:
        """Every scenario's debt path (the stress-test fan of scenarios), the baseline drawn heavier."""
        from pymetrix.figures import Figure, Line, Panel

        def lines(name: str) -> tuple[Any, ...]:
            table = self.indicator(name)
            history = self.baseline.history
            out: list[Any] = []
            if name == "debt" and history is not None and len(history):
                out.append(Line(history, "history", color="#555555"))
            for k, col in enumerate(table.columns):
                out.append(Line(table[col], col, width=2.6 if k == 0 else 1.4, style="-" if k == 0 else "--"))
            return tuple(out)

        partial = bool(self.baseline.not_supplied)
        footnote = " ".join([f"{LABEL}.", *(f"{k}: not evaluated." for k in self.not_evaluated),
                             *(["Partial financing needs: amortisation and short-term rollover not supplied." if
                                len(self.baseline.not_supplied) == 2 else f"{self.baseline.financing_label}."] if partial else [])])
        return Figure((Panel(lines("debt"), title="Public debt", ylabel="% of GDP"),
                       Panel(lines("gfn"), title="Partial financing needs" if partial else "Gross financing needs",
                             ylabel="% of GDP")), columns=2, width=10.0, title="Stress tests", footnote=footnote)

    def heatmap(self) -> Any:
        """Each scenario's debt less the baseline's, by year, as a heat map."""
        from pymetrix.figures import Figure, Heatmap, Panel

        table = self.indicator("debt")
        dev = table.sub(table.iloc[:, 0], axis=0).iloc[:, 1:].T
        dev.columns = [str(c) for c in dev.columns]
        return Figure((Panel((Heatmap(dev, annotate=True, fmt="{:.1f}"),), title="Debt above the baseline (points of GDP)"),),
                      title="Stress tests")


def finite(values: Any) -> bool:
    return bool(np.all(np.isfinite(np.asarray(values, dtype=float))))
