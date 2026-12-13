"""The cyclically adjusted and structural budget balance: ``cyclically_adjusted_balance`` and its result,
``CyclicalAdjustment``.

Three methods, each reimplemented from its published description:

- ``"imf"``, aggregate elasticities (Fedelino, Ivanova and Horton 2009, IMF Technical Notes and Manuals 09/05,
  equations (4) to (10), pp. 3-4): R* = R (Y*/Y)^eR and G* = G (Y*/Y)^eG for primary revenue and primary expenditure,
  CAPB = (R* - G*)/Y*; interest is not adjusted (their equation (1), p. 2);
- ``"oecd"``, disaggregated elasticities: the same, item by item, for revenue categories (personal and corporate income
  tax, social contributions, indirect taxes...) and unemployment-related spending, each with its own elasticity to the
  output gap (the weighting of the Commission's equation (5), Mourre, Astarita and Princen 2014, p. 11, done in levels);
- ``"eu"``, the budgetary semi-elasticity: CAB = b - e * gap, with b the balance in per cent of GDP and the gap in per
  cent of potential output (Mourre, Astarita and Princen 2014, European Economy Economic Papers 536, equations (1) and
  (3), pp. 9-10).

In ratio form (lower case: per cent of actual GDP; gap u = Y/Y* - 1) each adjusted item is x (1 + u)^(1 - e), in per
cent of potential GDP: the technical note's equation (10). The CAB is a ratio to potential GDP. Its cyclical component
is the actual balance less the CAB: with ``scaling="potential"`` the balance is put over potential GDP first (the
note's Method 2, equation (15), p. 5), with ``scaling="actual"`` it is left over actual GDP (Method 1, equation (12),
p. 4). Either way actual = cyclical + cyclically adjusted, exactly.

The structural balance is the CAB less one-off and temporary measures; the structural primary balance adds interest
back; the fiscal stance is the change in the structural primary balance (positive: a tightening), and the fiscal
impulse its negative.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from pymetrix.errors import DataError, SpecificationError
from pymetrix.extension import api

LABEL = "PyMetrix's implementation, from the published guidance"
METHODS = ("imf", "oecd", "eu")

IMF_SOURCE = ("Fedelino, Ivanova and Horton (2009), IMF TNM 09/05, p. 6: revenue elasticity 1 and expenditure "
              "elasticity 0, close to the OECD's estimates")
EC2014_SOURCE = ("Mourre, Astarita and Princen (2014), European Economy Economic Papers 536, Table 4.1, p. 21: "
                 "budget-balance semi-elasticity based on the 2014 (OECD) estimates")

#: The budgetary semi-elasticities of the European Commission's 2014 revision, by country (ISO two-letter codes, the
#: Commission's ``EL`` for Greece and ``UK``; ``EU28`` is the simple average): Mourre, Astarita and Princen (2014),
#: European Economy Economic Papers 536, Table 4.1, p. 21, the column "budget balance, semi-elasticity based on 2014
#: estimates". The Commission updated them in 2019 (Mourre, Poissonnier and Lausegger, European Economy Discussion
#: Paper 114); that update is not included (it could not be checked here), so pass the value you use when it
#: matters. Use one as ``semi_elasticity="ec2014:DE"``.
EC2014_SEMI_ELASTICITIES: dict[str, float] = {
    "BE": 0.61, "BG": 0.31, "CZ": 0.43, "DK": 0.62, "DE": 0.55, "EE": 0.44, "IE": 0.53, "EL": 0.48, "ES": 0.54,
    "FR": 0.60, "HR": 0.47, "IT": 0.54, "CY": 0.52, "LV": 0.38, "LT": 0.41, "LU": 0.44, "HU": 0.49, "MT": 0.46,
    "NL": 0.65, "AT": 0.58, "PL": 0.52, "PT": 0.51, "RO": 0.34, "SI": 0.48, "SK": 0.39, "FI": 0.57, "SE": 0.59,
    "UK": 0.59, "EU28": 0.50,
}

_PER_YEAR = {"Y": 1, "A": 1, "Q": 4, "M": 12}

# the frame's columns, in per cent: label for tables and charts
COLUMNS = {
    "gap": "Output gap (% of potential output)",
    "balance": "Overall balance (% of GDP)",
    "primary_balance": "Primary balance (% of GDP)",
    "balance_scaled": "Overall balance, over the scaling GDP",
    "cyclical": "Cyclical component",
    "cab": "Cyclically adjusted balance",
    "cyclical_primary": "Cyclical primary component",
    "capb": "Cyclically adjusted primary balance",
    "interest": "Interest, over the scaling GDP",
    "one_offs": "One-offs, over the scaling GDP",
    "structural": "Structural balance",
    "structural_primary": "Structural primary balance",
    "stance": "Fiscal stance: change in the structural primary balance",
    "fiscal_impulse": "Fiscal impulse: minus the stance",
}

REFERENCES = (
    "Fedelino, A., Ivanova, A. and Horton, M. (2009). Computing cyclically adjusted balances and automatic stabilizers. "
    "IMF Technical Notes and Manuals 09/05. International Monetary Fund.",
    "Mourre, G., Astarita, C. and Princen, S. (2014). Adjusting the budget balance for the business cycle: the EU "
    "methodology. European Economy Economic Papers 536. European Commission.",
    "Price, R., Dang, T.-T. and Guillemette, Y. (2014). New tax and expenditure elasticity estimates for EU budget "
    "surveillance. OECD Economics Department Working Papers 1174.",
    "Price, R., Dang, T.-T. and Botev, J. (2015). Adjusting fiscal balances for the business cycle: new tax and "
    "expenditure elasticity estimates for OECD countries. OECD Economics Department Working Papers 1275.",
)


# the arithmetic ---------------------------------------------------------------------------------------------------------

def adjust_items(items: dict[str, tuple[int, np.ndarray, float]], gap: np.ndarray) -> dict[str, np.ndarray]:
    """Each item ``name -> (sign, ratio to actual GDP, elasticity)`` adjusted to potential output, as a ratio to
    potential GDP: x (1 + u)^(1 - e) (Fedelino, Ivanova and Horton 2009, equation (10)); ``gap`` u is a fraction."""
    k = 1.0 + np.asarray(gap, dtype=float)
    return {name: np.asarray(x, dtype=float) * k ** (1.0 - e) for name, (_, x, e) in items.items()}


def implied_semi_elasticity(items: dict[str, tuple[int, np.ndarray, float]]) -> np.ndarray:
    """The budget balance's semi-elasticity to the gap that the items' elasticities imply, each year: the sum of
    sign x ratio x (e - 1) (Mourre, Astarita and Princen 2014, equations (4) and (5)); ratios as fractions."""
    out = 0.0
    for sign, x, e in items.values():
        out = out + sign * np.asarray(x, dtype=float) * (e - 1.0)
    return np.asarray(out, dtype=float)


# the result ---------------------------------------------------------------------------------------------------------------

@dataclass(frozen=True, eq=False)
class CyclicalAdjustment:
    """A cyclically adjusted (and structural) budget balance, by period, from ``cyclically_adjusted_balance``.

    ``frame`` holds, in per cent: ``gap`` (of potential output), ``potential`` (potential real output, when real GDP
    was given), ``balance`` and ``primary_balance`` (of actual GDP), ``balance_scaled`` (the balance over the scaling
    GDP: potential GDP with ``scaling="potential"``), ``cyclical`` and ``cab`` (which add up to ``balance_scaled``),
    ``cyclical_primary`` and ``capb``, ``interest`` and ``one_offs`` (over the scaling GDP), ``structural`` (the CAB
    less one-offs), ``structural_primary`` (plus interest), ``stance`` (its change: positive, a tightening) and
    ``fiscal_impulse`` (minus the stance). ``adjusted`` holds each item's adjusted ratio (``"imf"``, ``"oecd"``).
    ``elasticities`` and ``sources`` give each elasticity used and where it came from."""

    name: str
    method: str
    scaling: str
    frame: pd.DataFrame
    elasticities: dict[str, float]
    sources: dict[str, str]
    adjusted: pd.DataFrame | None = None
    gap_source: str = ""
    notes: tuple[str, ...] = ()
    provenance: Any = field(default=None, repr=False)

    stage: ClassVar[str] = "estimate"

    # the numbers ------------------------------------------------------------------------------------------------------

    @property
    def cab(self) -> pd.Series:
        """The cyclically adjusted balance, per cent of potential GDP (``"eu"``: of GDP, as the Commission)."""
        return self.frame["cab"]

    @property
    def cyclical(self) -> pd.Series:
        """The cyclical component: the balance (over the scaling GDP) less the CAB."""
        return self.frame["cyclical"]

    @property
    def structural(self) -> pd.Series:
        """The structural balance: the CAB less one-off and temporary measures."""
        return self.frame["structural"]

    @property
    def structural_primary(self) -> pd.Series:
        """The structural primary balance: the structural balance plus interest."""
        return self.frame["structural_primary"]

    @property
    def stance(self) -> pd.Series:
        """The fiscal stance: the change in the structural primary balance (positive: a tightening)."""
        return self.frame["stance"]

    @property
    def gap(self) -> pd.Series:
        """The output gap used, per cent of potential output."""
        return self.frame["gap"]

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The results by period (``frame``), or one of the views as a frame (``view="Components"``...)."""
        if view is None:
            return self.frame.copy()
        from pymetrix.extension import views_frame

        return views_frame(self, view)

    # views -----------------------------------------------------------------------------------------------------------

    def _what(self) -> str:
        return {"imf": "aggregate elasticities (IMF TNM 09/05)", "oecd": "disaggregated elasticities",
                "eu": "budgetary semi-elasticity (European Commission)"}[self.method]

    @property
    def title(self) -> str:
        """The result's name in its views: "HP-based cyclically adjusted balance" when the output gap is an HP
        filter's, since the balance then moves with the filter's choices and its end-point problem."""
        return "HP-based cyclically adjusted balance" if self.gap_source.startswith("HP") else "Cyclically adjusted balance"

    def summary(self) -> Any:
        from pymetrix.output import Table

        f = self.frame
        last = f.index[-1]
        over = "potential GDP" if self.scaling == "potential" else "GDP"
        rows = [["method", self._what()], ["periods", f"{f.index[0]} to {last}"], ["output gap from", self.gap_source],
                ["scaling", f"the balance over {over}" + (" (TNM Method 2)" if self.scaling == "potential" and self.method != "eu"
                                                          else " (TNM Method 1)" if self.method != "eu" else "")],
                [f"output gap, {last}", f"{f['gap'].iloc[-1]:+.2f} % of potential"],
                [f"overall balance, {last}", f"{f['balance'].iloc[-1]:.2f} % of GDP"],
                [f"cyclical component, {last}", f"{f['cyclical'].iloc[-1]:+.2f}"],
                [f"cyclically adjusted balance, {last}", f"{f['cab'].iloc[-1]:.2f}"],
                [f"structural balance, {last}", f"{f['structural'].iloc[-1]:.2f}"],
                [f"structural primary balance, {last}", f"{f['structural_primary'].iloc[-1]:.2f}"]]
        if len(f) > 1:
            rows.append([f"fiscal stance, {last}", f"{f['stance'].iloc[-1]:+.2f} points ("
                         f"{_direction(f['stance'].iloc[-1])})"])
        if "semi_elasticity" in f.columns:
            rows.append(["implied semi-elasticity, average", f"{f['semi_elasticity'].mean():.3f}"])
        rows += [[f"elasticity: {k}", f"{v:g} ({self.sources.get(k, '').split(':')[0]})"] for k, v in self.elasticities.items()]
        notes = [f"{LABEL}: {self._what()}; ratios in per cent ({'of GDP' if self.method == 'eu' else 'CAB and its parts of potential GDP'})."]
        notes += list(self.notes)
        return Table(["value"], [[r[1]] for r in rows], index=[r[0] for r in rows], index_name="",
                     title=f"{self.title}{': ' + self.name if self.name else ''}", notes=notes)

    def components_table(self) -> Any:
        """By period: the gap, the balance, its cyclical and cyclically adjusted components, one-offs, the structural
        and structural primary balances and the stance."""
        from pymetrix.extension import frame_table

        cols = ["gap", "balance", "balance_scaled", "cyclical", "cab", "one_offs", "structural", "interest",
                "structural_primary", "stance", "fiscal_impulse"]
        frame = self.frame[[c for c in cols if c in self.frame.columns]].rename(columns=COLUMNS)
        over = "potential GDP" if self.scaling == "potential" else "GDP"
        return frame_table(frame, f"The balance and its components, per cent of {over}")

    def elasticities_table(self) -> Any:
        """Each elasticity used and its source."""
        from pymetrix.output import Table

        return Table(["elasticity", "source"], [[float(v), self.sources.get(k, "")] for k, v in self.elasticities.items()],
                     index=list(self.elasticities), index_name="item", title="Elasticities to the output gap",
                     notes=["Elasticities of the level of each item to output; the semi-elasticity, of the balance "
                            "ratio to the gap." if self.method != "eu" else
                            "The semi-elasticity of the balance-to-GDP ratio to the output gap."])

    def adjusted_table(self) -> Any:
        """Each item, as a ratio to actual GDP and adjusted (to potential GDP)."""
        from pymetrix.extension import frame_table

        if self.adjusted is None:
            return None
        return frame_table(self.adjusted, "Each item: per cent of GDP, and cyclically adjusted (per cent of potential GDP)")

    def plot(self) -> Any:
        """The balance against the cyclically adjusted and structural balances, with the output gap."""
        from pymetrix.figures import Bars, Figure, Line, Panel, Rule

        f = self.frame
        lines = [Line(f["balance_scaled"], "overall balance"), Line(f["cab"], "cyclically adjusted balance", style="--")]
        if f["one_offs"].abs().max() > 0:
            lines.append(Line(f["structural"], "structural balance", style=":"))
        return Figure((Panel((*lines, Rule(0.0)), title="Balance", ylabel="per cent"),
                       Panel((Bars(f["gap"], "output gap"), Rule(0.0)), title="Output gap", ylabel="% of potential")),
                      columns=2, width=10.0, title=self.title, footnote=f"{LABEL}.")

    def plot_components(self) -> Any:
        """The balance as its cyclical and cyclically adjusted parts, as stacked bars."""
        from pymetrix.figures import contributions_figure

        parts = self.frame[["cab", "cyclical"]].rename(columns={"cab": "cyclically adjusted", "cyclical": "cyclical"})
        return contributions_figure(parts, self.frame["balance_scaled"], title="The balance and its components",
                                    total_label="overall balance", ylabel="per cent")

    def plot_stance(self) -> Any:
        """The fiscal stance (the change in the structural primary balance) against the output gap."""
        from pymetrix.figures import Bars, Figure, Line, Panel, Rule

        f = self.frame
        return Figure((Panel((Bars(f["stance"], "change in the structural primary balance"), Line(f["gap"], "output gap"),
                              Rule(0.0)), title="Fiscal stance", ylabel="points"),),
                      title="Fiscal stance", footnote="Positive: a tightening. " + LABEL + ".")


# the call -------------------------------------------------------------------------------------------------------------------

def _direction(change: float) -> str:
    return "a tightening" if change >= 0.005 else "a loosening" if change <= -0.005 else "unchanged"


def _per_year(index: pd.PeriodIndex) -> int:
    base = index.freqstr.split("-")[0].lstrip("0123456789").upper()
    for key, f in _PER_YEAR.items():
        if base.startswith(key):
            return f
    raise SpecificationError(f"no default trend filter settings for frequency {index.freqstr!r}")


def _column(frame: pd.DataFrame, name: str, what: str) -> pd.Series:
    if name not in frame.columns:
        raise DataError(f"{what}: no series {name!r} in the data")
    return frame[name].astype(float)


def _gap(frame: pd.DataFrame, gap: str | None, gap_form: str, real_gdp: str | None, potential: str | None,
         filter: Any) -> tuple[pd.Series, pd.Series | None, str, list[str]]:
    """The gap as a fraction, potential output (if real GDP is given), where the gap came from, and notes."""
    notes: list[str] = []
    if sum(x is not None for x in (gap, potential)) > 1:
        raise SpecificationError("give the output gap or potential output, not both")
    if gap is not None:
        if filter is not None:
            raise SpecificationError("a filter is for computing the gap from real GDP; the gap was given")
        x = _column(frame, gap, "the output gap")
        if gap_form == "percent":
            u = x / 100
        elif gap_form == "log":
            u = np.exp(x / 100) - 1
        else:
            raise SpecificationError(f"gap_form is 'percent' (100 (Y - Y*)/Y*) or 'log' (100 log(Y/Y*)), not {gap_form!r}")
        pot = None
        if real_gdp is not None:
            pot = _column(frame, real_gdp, "real GDP") / (1 + u)
        return u, pot, f"the series {gap} ({'per cent of potential' if gap_form == 'percent' else '100 x log deviation'})", notes
    if real_gdp is None:
        raise SpecificationError("give the output gap (gap=), or real GDP (real_gdp=) with potential output or a filter")
    y = _column(frame, real_gdp, "real GDP")
    if potential is not None:
        if filter is not None:
            raise SpecificationError("give potential output or a filter, not both")
        pot = _column(frame, potential, "potential output")
        return y / pot - 1, pot, f"real GDP {real_gdp} over potential output {potential}", notes
    if filter is None:
        from pymetrix import HP

        filter = HP()
        notes.append("the gap from an HP filter of log real GDP, lambda by frequency (100 for annual data): "
                     "PyMetrix's default")
    if not hasattr(filter, "trend"):
        raise SpecificationError(f"the filter must give a trend (HP, Hamilton, ...), not {type(filter).__name__}")
    ok = y.notna().to_numpy()
    where = np.flatnonzero(ok)
    if not len(where):
        raise DataError(f"{real_gdp} has no values")
    if len(where) != where[-1] - where[0] + 1:
        raise DataError(f"{real_gdp} has missing values inside its sample; the filter needs an unbroken series")
    values = y.to_numpy(dtype=float)[ok]
    if np.any(values <= 0):
        raise DataError("real GDP must be positive to take its log")
    f = _per_year(frame.index)
    trend = np.asarray(filter.trend(np.log(values), f), dtype=float)
    u = pd.Series(np.nan, index=frame.index)
    u[ok] = np.exp(np.log(values) - trend) - 1
    pot = pd.Series(np.nan, index=frame.index)
    pot[ok] = np.exp(trend)
    describe = filter.describe(f) if hasattr(filter, "describe") else type(filter).__name__
    notes.append("a one-sided filter: each gap from data up to then" if getattr(filter, "one_sided", False) else
                 "a filtered gap is revised as data arrive, its last values most (the end-point problem)")
    return u, pot, f"{describe} of log {real_gdp}", notes


@api("fiscal:cyclically_adjusted_balance")
def cyclically_adjusted_balance(data: Any, *, method: str = "imf", revenue: str | None = None,
                                expenditure: str | None = None, balance: str | None = None, interest: str | None = None,
                                one_offs: str | None = None, gdp: str | None = None, gap: str | None = None,
                                gap_form: str = "percent", real_gdp: str | None = None, potential: str | None = None,
                                filter: Any = None, elasticities: dict[str, float] | None = None,
                                revenue_parts: dict[str, str] | None = None,
                                expenditure_parts: dict[str, str] | None = None, semi_elasticity: Any = None,
                                scaling: str | None = None, span: Any = None, source: str = "",
                                name: str = "") -> CyclicalAdjustment:
    """The cyclically adjusted, structural and structural primary balances, and the fiscal stance, from a dataset's
    series (a ``CyclicalAdjustment``).

    ``revenue`` and ``expenditure`` (total, interest included) are in per cent of GDP, or levels with ``gdp`` (nominal
    GDP, the same units). ``interest`` is the interest paid, part of expenditure: it is never adjusted, and gives the
    primary balances. ``one_offs`` is the effect of one-off and temporary measures on the balance (positive when they
    improve it): the structural balance is the CAB less them. ``balance`` is the overall balance, for ``"eu"`` when
    revenue and expenditure are not given.

    The output gap: ``gap`` (a series, per cent of potential output, or ``gap_form="log"`` for 100 x log(Y/Y*), as
    the QPM's ``y_gap``); or ``real_gdp`` with ``potential`` (a series), or with a trend ``filter`` on its log
    (``pymetrix.HP()``, the default, lambda by frequency; ``pymetrix.Hamilton()``...).

    ``method``:

    - ``"imf"``: aggregate elasticities, ``elasticities={"revenue": 1, "expenditure": 0}`` by default (Fedelino,
      Ivanova and Horton 2009, p. 6); expenditure's applies to primary expenditure;
    - ``"oecd"``: ``revenue_parts`` and ``expenditure_parts`` (name -> series, in the units of revenue) each with its
      elasticity in ``elasticities`` (required: no defaults are shipped); the rest of revenue and of primary
      expenditure take ``elasticities["revenue"]`` and ``["expenditure"]`` (0 unless given);
    - ``"eu"``: ``semi_elasticity`` (a number, or ``"ec2014:XX"`` for the Commission's 2014 value for country XX,
      ``EC2014_SEMI_ELASTICITIES``): CAB = b - semi_elasticity x gap.

    ``scaling`` (``"imf"`` and ``"oecd"``): ``"potential"`` (default) puts the balance over potential GDP before taking
    the CAB from it, so all the parts are ratios to potential GDP (the technical note's Method 2); ``"actual"`` leaves
    the balance over GDP (Method 1). ``span`` limits the periods shown (the gap is filtered on the whole sample).
    ``source`` says where user-supplied elasticities came from (kept with the result)."""
    if method not in METHODS:
        raise SpecificationError(f"method is 'imf', 'oecd' or 'eu', not {method!r}")
    frame_all = getattr(data, "frame", data)
    if not isinstance(frame_all.index, pd.PeriodIndex):
        raise DataError("cyclical adjustment needs time-series data (a dataset with periods)")
    if scaling is None:
        scaling = "actual" if method == "eu" else "potential"
    if scaling not in ("potential", "actual"):
        raise SpecificationError(f"scaling is 'potential' or 'actual', not {scaling!r}")
    if method == "eu" and scaling != "actual":
        raise SpecificationError("the semi-elasticity method works on the balance in per cent of GDP: scaling='actual'")
    user = source.strip() or "user-supplied"
    elasticities = {str(k): float(v) for k, v in (elasticities or {}).items()}
    revenue_parts = dict(revenue_parts or {})
    expenditure_parts = dict(expenditure_parts or {})
    notes: list[str] = []

    # the inputs, in per cent of GDP
    u_all, pot_all, gap_source, gap_notes = _gap(frame_all, gap, gap_form, real_gdp, potential, filter)
    notes += gap_notes
    scale = None if gdp is None else _column(frame_all, gdp, "nominal GDP")

    def ratio(name: str | None, what: str) -> pd.Series | None:
        if name is None:
            return None
        x = _column(frame_all, name, what)
        return x if scale is None else 100 * x / scale

    rev, exp, bal = ratio(revenue, "revenue"), ratio(expenditure, "expenditure"), ratio(balance, "the balance")
    intr, oo = ratio(interest, "interest"), ratio(one_offs, "one-offs")
    parts_r = {k: ratio(v, k) for k, v in revenue_parts.items()}
    parts_g = {k: ratio(v, k) for k, v in expenditure_parts.items()}
    if method in ("imf", "oecd") and (rev is None or exp is None):
        raise SpecificationError(f"the {method} method needs revenue and expenditure")
    if method != "oecd" and (parts_r or parts_g):
        raise SpecificationError("revenue and expenditure parts are for method='oecd'")
    if method != "eu" and semi_elasticity is not None:
        raise SpecificationError("a semi-elasticity is for method='eu'")
    if method == "eu" and elasticities:
        raise SpecificationError("the eu method takes the semi-elasticity, not elasticities")
    if method == "oecd" and not (parts_r or parts_g):
        raise SpecificationError("the oecd method needs revenue_parts or expenditure_parts, each with its elasticity")
    if method == "eu" and bal is None and (rev is None or exp is None):
        raise SpecificationError("the eu method needs the balance, or revenue and expenditure")
    if bal is not None and rev is not None and exp is not None:
        raise SpecificationError("give the balance, or revenue and expenditure, not both")
    if bal is None:
        bal = rev - exp

    cols = {"u": u_all, "balance": bal, **({"interest": intr} if intr is not None else {}),
            **({"one_offs": oo} if oo is not None else {})}
    if method != "eu":
        cols.update(revenue=rev, expenditure=exp, **{f"r:{k}": v for k, v in parts_r.items()},
                    **{f"g:{k}": v for k, v in parts_g.items()})
    inputs = pd.DataFrame(cols)
    if span is not None:
        first, last = (None if s is None or not str(s).strip() else str(s) for s in span)
        inputs = inputs.loc[first:last]
    usable = inputs.notna().all(axis=1)
    if not usable.any():
        raise DataError("no period has the output gap and every fiscal series")
    dropped = [str(p) for p in inputs.index[~usable]]
    inputs = inputs.loc[usable]
    if dropped:
        notes.append(f"periods left out for missing values (the gap or a series): {', '.join(dropped)}")
    idx = inputs.index
    u = inputs["u"].to_numpy(dtype=float)
    k = 1 + u
    b = inputs["balance"].to_numpy(dtype=float)
    it = inputs["interest"].to_numpy(dtype=float) if "interest" in inputs else np.zeros(len(idx))
    one = inputs["one_offs"].to_numpy(dtype=float) if "one_offs" in inputs else np.zeros(len(idx))
    if interest is None:
        notes.append("no interest given: the primary balances equal the overall ones")

    used: dict[str, float] = {}
    sources: dict[str, str] = {}
    adjusted = None
    implied = None
    if method == "eu":
        if semi_elasticity is None:
            raise SpecificationError("the eu method needs the semi-elasticity (a number, or 'ec2014:XX')")
        if isinstance(semi_elasticity, str):
            key = semi_elasticity.strip()
            country = key.split(":", 1)[1].upper() if key.lower().startswith("ec2014:") else None
            if country not in EC2014_SEMI_ELASTICITIES:
                raise SpecificationError(f"semi_elasticity is a number or 'ec2014:XX' with XX one of "
                                         f"{', '.join(EC2014_SEMI_ELASTICITIES)}, not {semi_elasticity!r}")
            used["semi_elasticity"] = EC2014_SEMI_ELASTICITIES[country]
            sources["semi_elasticity"] = f"{EC2014_SOURCE}, {country}"
            notes.append("the Commission's 2014 semi-elasticities were updated in 2019 (European Economy Discussion "
                         "Paper 114): pass the value you use when it matters")
        else:
            used["semi_elasticity"] = float(semi_elasticity)
            sources["semi_elasticity"] = user
        eps = used["semi_elasticity"]
        cyc = eps * 100 * u
        cab = b - cyc
        b_s, it_s, one_s = b, it, one
        capb = cab + it_s
        cyc_p = cyc
    else:
        if method == "imf":
            defaults = {"revenue": 1.0, "expenditure": 0.0}
            unknown = set(elasticities) - set(defaults)
            if unknown:
                raise SpecificationError(f"the imf method's elasticities are 'revenue' and 'expenditure', not {sorted(unknown)}")
            for key, value in defaults.items():
                used[key] = elasticities.get(key, value)
                sources[key] = user if key in elasticities else IMF_SOURCE
        else:
            names = [*parts_r, *parts_g]
            if len(set(names)) != len(names) or {"revenue", "expenditure"} & set(names):
                raise SpecificationError("the parts need distinct names, other than 'revenue' and 'expenditure'")
            missing = [n for n in names if n not in elasticities]
            if missing:
                raise SpecificationError(f"give the elasticity of {', '.join(missing)} (elasticities=...): the OECD's "
                                         "published values are not shipped")
            unknown = set(elasticities) - {*names, "revenue", "expenditure"}
            if unknown:
                raise SpecificationError(f"elasticities for items that are not given: {sorted(unknown)}")
            for n in names:
                used[n] = elasticities[n]
                sources[n] = user
            for key, what in (("revenue", "revenue"), ("expenditure", "primary expenditure")):
                used[key] = elasticities.get(key, 0.0)
                sources[key] = user if key in elasticities else "PyMetrix's default: acyclical (0)"
                if key not in elasticities:
                    notes.append(f"the rest of {what} (beyond the parts) taken as acyclical, elasticity 0: "
                                 f"PyMetrix's default; give elasticities['{key}']")
        rest_r = inputs["revenue"].to_numpy(dtype=float) - sum((inputs[f"r:{n}"].to_numpy(dtype=float) for n in parts_r),
                                                               np.zeros(len(idx)))
        rest_g = (inputs["expenditure"].to_numpy(dtype=float) - it
                  - sum((inputs[f"g:{n}"].to_numpy(dtype=float) for n in parts_g), np.zeros(len(idx))))
        items: dict[str, tuple[int, np.ndarray, float]] = {}
        for n in parts_r:
            items[n] = (1, inputs[f"r:{n}"].to_numpy(dtype=float), used[n])
        items["revenue" if method == "imf" else "other revenue"] = (1, rest_r, used["revenue"])
        for n in parts_g:
            items[n] = (-1, inputs[f"g:{n}"].to_numpy(dtype=float), used[n])
        items["expenditure" if method == "imf" else "other expenditure"] = (-1, rest_g, used["expenditure"])
        adj = adjust_items(items, u)
        capb = sum((items[n][0] * adj[n] for n in items), np.zeros(len(idx)))
        it_s, one_s = it * k, one * k
        cab = capb - it_s
        b_s = b * k if scaling == "potential" else b
        it_s_bal = it if scaling == "actual" else it_s
        cyc = b_s - cab
        cyc_p = (b_s + it_s_bal) - capb
        implied = implied_semi_elasticity({n: (s, x / 100, e) for n, (s, x, e) in items.items()})
        adjusted = pd.DataFrame({**{f"{n} (% of GDP)": items[n][1] for n in items},
                                 **{f"{n}, adjusted": adj[n] for n in items}}, index=idx)
        if scaling == "actual":
            notes.append("scaling 'actual' (TNM Method 1): the cyclical component is the balance in per cent of GDP "
                         "less the CAB in per cent of potential GDP, so it mixes the two scales")
    structural = cab - one_s
    if one_offs is None:
        notes.append("no one-off or temporary measures were given, so the structural balance is the cyclically adjusted "
                     "balance")
    spb = structural + it_s
    spb_by_period = pd.Series(spb, index=idx)
    if isinstance(idx, pd.PeriodIndex) and len(idx):  # the change on the period before: none after a missing period
        spb_by_period = spb_by_period.reindex(pd.period_range(idx.min(), idx.max(), freq=idx.freq))
    stance = spb_by_period.diff().reindex(idx).to_numpy()
    out = pd.DataFrame({"gap": 100 * u, "balance": b, "primary_balance": b + it, "balance_scaled": b_s,
                        "cyclical": cyc, "cab": cab, "cyclical_primary": cyc_p, "capb": capb, "interest": it_s,
                        "one_offs": one_s, "structural": structural, "structural_primary": spb, "stance": stance,
                        "fiscal_impulse": -stance}, index=idx)
    if pot_all is not None:
        out.insert(1, "potential", pot_all.reindex(idx).to_numpy(dtype=float))
    if implied is not None:
        out["semi_elasticity"] = implied
    if not np.all(np.isfinite(out.drop(columns=["stance", "fiscal_impulse"]).to_numpy(dtype=float))):
        raise DataError("the adjustment is not finite: check the gap (above -100 per cent) and the series")

    spec = {"type": "cyclically adjusted balance", "method": method, "scaling": scaling,
            "series": {k: v for k, v in (("revenue", revenue), ("expenditure", expenditure), ("balance", balance),
                                         ("interest", interest), ("one_offs", one_offs), ("gdp", gdp), ("gap", gap),
                                         ("real_gdp", real_gdp), ("potential", potential)) if v is not None},
            "revenue_parts": revenue_parts, "expenditure_parts": expenditure_parts, "gap_form": gap_form,
            "filter": None if filter is None else repr(filter),
            "span": None if span is None else [None if s is None else str(s) for s in span]}
    formula = {"imf": "R* = R (Y*/Y)^eR, G* = G (Y*/Y)^eG on primary items, CAPB = (R* - G*)/Y* (Fedelino, Ivanova "
                      "and Horton 2009, IMF TNM 09/05, eqs. (4)-(10), pp. 3-4)",
               "oecd": "each revenue and spending item X* = X (Y*/Y)^e with its own elasticity, CAPB = sum/Y* (the "
                       "disaggregated approach; Mourre, Astarita and Princen 2014, eq. (5), p. 11, in levels)",
               "eu": "CAB = b - e x gap (Mourre, Astarita and Princen 2014, European Economy Economic Papers 536, "
                     "eqs. (1), (3), pp. 9-10)"}[method]
    meta = {"type": f"cyclically adjusted balance ({method})", "plugin": f"pymetrix-fiscal {_plugin_version()}",
            "formula": formula,
            "scaling": ("the balance over potential GDP (TNM Method 2, eq. (15), p. 5)" if scaling == "potential" and method != "eu"
                        else "the balance over GDP (TNM Method 1, eq. (12), p. 4)" if method != "eu"
                        else "ratios to GDP, as the Commission"),
            "label": f"{LABEL}; not an IMF, OECD or European Commission product"}
    resolved = {"elasticities": dict(used), "sources": dict(sources), "gap": gap_source, "periods": [str(idx[0]), str(idx[-1])]}
    if notes:
        resolved["defaults_used"] = list(notes)
    names = [v for v in spec["series"].values() if v in frame_all.columns]
    names += [v for v in (*revenue_parts.values(), *expenditure_parts.values()) if v in frame_all.columns]
    from pymetrix.metadata import Provenance

    if hasattr(data, "variables"):
        prov = Provenance.from_data(spec, data, names, idx, meta, resolved=resolved,
                                    wraps="pymetrix_fiscal.cyclically_adjusted_balance")
    else:
        prov = Provenance.from_inputs(spec, meta, resolved=resolved, wraps="pymetrix_fiscal.cyclically_adjusted_balance")
    return CyclicalAdjustment(name, method, scaling, out, used, sources, adjusted, gap_source, tuple(notes), prov)


def _plugin_version() -> str:
    from ._version import __version__

    return __version__
