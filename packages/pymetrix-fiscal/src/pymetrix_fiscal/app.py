"""The fiscal plugin in the app: the help topics, the recorded calls the dialogs write, the dialogs (the Fiscal menu),
the results' views, the Fiscal workspace and menu, and the DSA brief report template; all through the extension
API. The cyclical adjustment's recorded call is ``pymetrix_fiscal.cab.cyclically_adjusted_balance`` itself."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from pymetrix.extension import Command, Widget, add_help_topic, api, command, plugin_context, register, register_view

from . import PLUGIN, cab
from .assumptions import Assumptions
from .dsa import DSA
from .profile import DebtProfile
from .results import DebtPath, StressTestResult
from .stress import Custom, StressTests

if TYPE_CHECKING:
    from pymetrix.commands import Session

REFERENCES = (
    "Acosta-Ormaechea, S. and Martinez, L. (2021). A guide and tool for projecting public debt and fiscal adjustment "
    "paths with local- and foreign-currency debt. IMF Technical Notes and Manuals 2021/005. International Monetary Fund.",
    "Escolano, J. (2010). A practical guide to public debt dynamics, fiscal sustainability, and cyclical adjustment of "
    "budgetary aggregates. IMF Technical Notes and Manuals 2010/002. International Monetary Fund.",
    "International Monetary Fund (2013). Staff guidance note for public debt sustainability analysis in market-access "
    "countries. IMF Policy Paper, May 2013.",
    "International Monetary Fund (2022). Staff guidance note on the sovereign risk and debt sustainability framework "
    "for market access countries. IMF Policy Paper 2022/039.",
)

add_help_topic("debt-sustainability", "Debt sustainability analysis (pymetrix-fiscal)", """
    A debt sustainability analysis (DSA) projects the ratio of public debt to GDP from assumptions about growth,
    inflation, interest rates, the exchange rate and the primary balance, explains each year's change, and asks how
    the path changes under stress. The pymetrix-fiscal plugin does the deterministic DSA: the debt-dynamics identity
    with local- and foreign-currency debt, two standard decompositions of its changes, gross financing needs, the
    debt-stabilising primary balance and stress tests. Install it in a clone with
    `pip install -e packages/pymetrix-fiscal`.

    **PyMetrix's implementation.** The method follows the published guidance: the IMF's Debt Dynamics Tool manual
    (Acosta-Ormaechea and Martinez 2021), the SRDSF guidance note (IMF 2022) and the 2013 MAC DSA guidance note
    (IMF 2013). It is reimplemented from those documents, with no content from the institutions' Excel templates.
    Every result says it is PyMetrix's implementation; none is an IMF or World Bank product.

    **The identity.** Debt at the end of year t, to GDP, is last year's debt grown by the effective interest rate and
    revalued for depreciation (its foreign-currency part), divided by one plus nominal growth, less the primary
    balance, plus other debt-creating flows. Flows in foreign currency are valued at the year's average exchange rate
    and the stock at the end-of-year rate; the gap is a stock-flow adjustment (the manual's equations (1), (7) and
    (8)). Interest is given as one effective rate on all debt (interest paid over last year's debt), or as rates on
    local- and foreign-currency debt.

    **Two decompositions**, each adding up exactly to the change in debt:
    - *srdsf* (the SRDSF guidance note's Box 3): the real interest rate, real growth, the real exchange rate and
      relative inflation (domestic against foreign), then the primary deficit, other flows and the intra-year
      exchange-rate term;
    - *mac2013* (the 2013 guidance note's Figure 2, as the manual's equation (3) writes it): the real interest rate,
      real growth and the exchange rate, then the same three terms.
    On history a *residual* is what the identity leaves unexplained: flows not recorded in the balance, valuation of
    debt in other currencies, accrual against cash, coverage. The profile's check lists the years where it is large.

    **Also each year:** gross financing needs (the primary deficit, interest, amortisation of medium- and long-term
    debt, short-term debt at original maturity and other flows) and the debt-stabilising primary balance (the balance
    that would hold debt at last year's ratio: the manual's Appendix IV.A; the SRDSF's version, with an unchanged real
    exchange rate, beside it). The SRDSF's Box 3 writes that balance two ways. Its last form leaves out a factor
    1/(1 + foreign inflation) on the inflation term, so PyMetrix uses the box's middle form, which follows from the
    identity.

    **Stress tests.** `StressTests.ddt2021()` gives the Debt Dynamics Tool's deterministic scenarios (section VI):
    - the historical scenario: the drivers at their 10-year averages from the second projection year, the identity's
      average residual added to other flows;
    - the constant primary balance;
    - four single-driver shocks of a multiple of the historical standard deviation, in the second and third
      projection years by default: the primary balance, growth, the interest rates and depreciation.
    Your own scenarios are `Shock` (any driver, in standard deviations or points) and `Custom` (set or add to inputs
    in given years, such as a one-off rise in debt). The LIC DSF's 2018 tests come next, as a further preset.

    **The data.** One CSV or Excel file holds history and assumptions, as the Debt Dynamics Tool's input sheet does.
    It has a `year` column and the layout's columns by name: `debt`, `fx_share`, `short_term_share`, `growth`,
    `inflation`, `interest` (or `interest_domestic` and `interest_foreign`), `exchange_rate`,
    `exchange_rate_avg`, `primary_balance`, `other_flows`, `amortisation`, `foreign_inflation`, `revenue` and
    `creditor_<group>` (shares of the debt by creditor group). Percentages are written as 5 for 5 per cent. Years
    with `debt` are history; the years after them are the assumptions. `pymetrix_fiscal.layout.layout_table()` lists
    the columns with their units and defaults. `pymetrix_fiscal.layout.example_file()` is an example (a fictional
    country, also `Dataset.example("dsa_example")`).

    **In the app:** load the data (File → Examples → Load example data…, `dsa_example`, or your own file).
    - Fiscal → Debt profile… names the series and checks the identity on history (History to: the last year of
      history, when the data's later years are a forecast).
    - Fiscal → Debt history… splits each year's change in debt on history into its drivers and the residual.
    - Fiscal → Debt sustainability… projects the baseline from the projection years of a dataset, or from
      historical averages.
    - Fiscal → Stress tests… runs the Debt Dynamics Tool's scenarios and your own.
    Each is a recorded step.

    **In Python:**
    ```
    from pymetrix import Dataset
    from pymetrix_fiscal import DSA, Assumptions, DebtProfile, StressTests
    data = Dataset.example("dsa_example")
    profile = DebtProfile.from_data(data, "debt", fx_share="fx_share", growth="growth", inflation="inflation",
                                    interest_domestic="interest_domestic", interest_foreign="interest_foreign",
                                    exchange_rate="exchange_rate", exchange_rate_avg="exchange_rate_avg",
                                    primary_balance="primary_balance", amortisation="amortisation")
    profile.check()                                 # the identity on history
    dsa = DSA(profile, Assumptions.from_data(data))
    path = dsa.project()                            # path.decomposition(), path.gfn, path.stabilising_balance
    tests = dsa.stress(StressTests.ddt2021())       # tests.summary(), tests.plot()
    ```
    `DebtProfile.read(path)` and `Assumptions.read(path)` read a file in the layout directly;
    `Assumptions.from_round(round, growth="dly", ...)` takes the paths of a forecast round.

    **Results.** A `DebtPath` holds the path by year with both decompositions, gross financing needs and the
    debt-stabilising balance. A `StressTestResult` holds each scenario's `DebtPath`, the baseline first. Each has
    `provenance`: the data's series and vintages, every assumption with its source and note, the defaults used for
    anything left out, the tests' settings and the historical moments they used.

    **Checks.** The identity holds exactly in projections. Both decompositions add up to the change in debt (1e-12).
    Hand-worked examples and the special cases (no foreign-currency debt; no growth or inflation; a pure
    depreciation) match closed forms. The Debt Dynamics Tool manual's own example (its input table, p. 15, and its
    output table, p. 22) is reproduced to the printed decimals. An independent calculation in levels (local- and
    foreign-currency stocks, interest and flows at their exchange rates) gives the same ratios to 1e-12.

    **Not yet.** The stochastic DSA (fan charts) is phase 2. The LIC DSF (2018) and the MAC SRDSF modules are phases
    3a and 3b. The 2013 MAC DSA's macro-fiscal stress tests need judgement on their sizes and interactions, so they
    are not a preset (docs/known-gaps.md).
    """, REFERENCES, ("howto-run-a-forecast-round",))

add_help_topic("cyclically-adjusted-balance", "Cyclically adjusted and structural balances (pymetrix-fiscal)", """
    The budget balance moves with the economy: revenue falls and some spending rises when output is below potential.
    The cyclically adjusted balance (CAB) is the balance with that part taken out, the balance there would be with
    output at potential. Less one-off and temporary measures it is the structural balance; with interest added back,
    the structural primary balance, whose change is the fiscal stance. `cyclically_adjusted_balance` in the
    pymetrix-fiscal plugin computes them three ways.

    **PyMetrix's implementation.** Each method is reimplemented from its published description; results say so, and
    none is an IMF, OECD or European Commission product.

    **The IMF's aggregate elasticities** (`method="imf"`; Fedelino, Ivanova and Horton 2009, IMF Technical Notes and
    Manuals 09/05). Primary revenue and primary expenditure are adjusted with one elasticity each to output:
    R* = R (Y*/Y)^eR and G* = G (Y*/Y)^eG (their equations (4) and (6), p. 3), and CAPB = (R* - G*)/Y*. Interest is
    not adjusted. The defaults are a revenue elasticity of 1 and an expenditure elasticity of 0, which the note uses
    as close to the OECD's estimates (p. 6). In ratios to GDP each item becomes x (1 + gap)^(1 - e), a ratio to
    potential GDP (equation (10), p. 4).

    **Elasticities by item** (`method="oecd"`). The same for each revenue category (personal and corporate income
    tax, social contributions, indirect taxes) and for unemployment-related spending, each with its own elasticity,
    as the OECD and the Commission estimate them. You give the elasticities: the OECD's published values (Price, Dang
    and Guillemette 2014; Price, Dang and Botev 2015) are not shipped, as they could not be checked against the
    OECD's papers here. The rest of revenue and of primary spending is acyclical unless you give its elasticity.

    **The Commission's semi-elasticity** (`method="eu"`; Mourre, Astarita and Princen 2014, European Economy
    Economic Papers 536). CAB = b - e x gap, with the balance b in per cent of GDP and the gap in per cent of
    potential output (their equations (1) and (3), pp. 9-10). Give e as a number, or `"ec2014:DE"` for the paper's
    value for a country (Table 4.1, p. 21: 0.55 for Germany, 0.50 on average). The Commission updated the values in
    2019; that update is not included, so pass the value you use when it matters.

    **Which GDP to divide by.** The CAB is a ratio to potential GDP. Its cyclical part is the actual balance less the
    CAB, and the technical note gives two conventions (pp. 4-5). With `scaling="potential"` (the default, its Method
    2) the balance is put over potential GDP first, so every part shares one denominator. With `scaling="actual"`
    (Method 1) the balance stays over GDP, as headline figures are, and the cyclical part mixes the two. Either way
    the balance equals its cyclical part plus the CAB exactly. The Commission's method works in ratios to GDP.

    **The output gap**, in per cent of potential output:
    - a series (`gap=`), such as an institution's estimate, or the `y_gap` of a QPM filtered on your data
      (`templates.qpm().system().filter(data)`, as the How do I page *Build a QPM forecast* does): `y_gap` is
      100 log(Y/Y*), so pass `gap_form="log"` (for annual balances, average the quarterly gap to years first);
    - real GDP and potential output (`real_gdp=`, `potential=`);
    - real GDP and a trend filter on its log (`real_gdp=` with `filter=`): `pymetrix.HP()` by default (lambda 100 for
      annual data, 1600 for quarterly), or `Hamilton()`. Filtered gaps are revised as data arrive, the last ones most.

    **Other inputs.** `revenue` and `expenditure` (interest included) in per cent of GDP, or levels with `gdp=`
    (nominal GDP). `interest` gives the primary balances. `one_offs` is the effect of one-off and temporary measures
    on the balance (positive when they improve it).

    **Results.** A `CyclicalAdjustment` has, by year, the gap, potential output (when real GDP is given), the
    balance, its cyclical and cyclically adjusted parts, the structural and structural primary balances, the stance
    (the change in the structural primary balance: positive is a tightening) and the fiscal impulse (its negative),
    with each elasticity and its source, and the semi-elasticity the elasticities imply. Views: the balance against
    the CAB, the components, the stance, the elasticities and the provenance. `to_frame()` gives the numbers.

    **In the app:** Fiscal → Cyclically adjusted balance… (try it on `Dataset.example("cab_example")`, a simulated
    country). It is a recorded step.

    **In Python:**
    ```
    from pymetrix import Dataset
    from pymetrix_fiscal import cyclically_adjusted_balance
    data = Dataset.example("cab_example")
    cab = cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", interest="interest",
                                      one_offs="one_offs", real_gdp="real_gdp")   # IMF method, HP gap
    cab.summary()
    eu = cyclically_adjusted_balance(data, method="eu", balance="balance", gap="output_gap", semi_elasticity=0.5)
    ```

    **Checks.** The technical note's five worked examples (Tables 1-5, pp. 7-11) are reproduced to their printed
    decimals; hand-worked cases match to 1e-12; the balance equals its cyclical part plus the CAB; with zero
    elasticities the CAB is the balance over potential GDP; with a zero gap, it is the balance.

    **With the DSA.** A structural primary balance path is not yet an input of the DSA's assumptions: project the
    primary balance from it yourself (pymetrix's docs/known-gaps.md).
    """, cab.REFERENCES, ("debt-sustainability", "trend-cycle-filters"))


# the recorded calls the dialogs write ----------------------------------------------------------------------------------

_SCENARIO = re.compile(r"^\s*([a-z_]+)\s*\[\s*(\d{4})\s*\]\s*(\+=|=)\s*([-+]?\d+(?:\.\d*)?(?:[eE][-+]?\d+)?)\s*$")


def parse_scenario(text: str) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    """``"growth[2027] = -3, other_flows[2027] += 5"`` as ``(values, changes)``: ``=`` sets an input in a year, ``+=``
    adds to it."""
    from pymetrix.errors import SpecificationError

    values: dict[str, dict[str, float]] = {}
    changes: dict[str, dict[str, float]] = {}
    for part in (p for p in re.split(r"[;,\n]", text or "") if p.strip()):
        m = _SCENARIO.match(part)
        if not m:
            raise SpecificationError(f"a scenario's changes are input[year] = value or input[year] += value, not {part.strip()!r}")
        name, year, op, value = m.groups()
        (changes if op == "+=" else values).setdefault(name, {})[year] = float(value)
    return values, changes


def _assumptions(profile: DebtProfile, data: Any, years: int, window: int) -> Assumptions:
    if data is not None:
        return Assumptions.from_data(data, after=str(profile.last))
    return Assumptions.historical(profile, int(years), window=int(window))


@api("fiscal:debt_profile")
def debt_profile(data: Any, debt: str, *, growth: str | None = None, inflation: str | None = None,
                 primary_balance: str | None = None, interest: str | None = None, interest_domestic: str | None = None,
                 interest_foreign: str | None = None, fx_share: str | None = None, exchange_rate: str | None = None,
                 exchange_rate_avg: str | None = None, other_flows: str | None = None, amortisation: str | None = None,
                 short_term_share: str | None = None, foreign_inflation: str | None = None,
                 coverage: str = "general government", span: Any = None, name: str = "") -> DebtProfile:
    """A debt profile from an annual dataset's series (the Debt profile dialog's call): ``DebtProfile.from_data``
    with each part of the layout named, in per cent; ``span`` limits the history (first and last year, either
    ``None``), as when the data's later years are a forecast."""
    if span is not None:
        frame = data.frame
        years = frame[debt].dropna().index if debt in frame.columns else frame.index
        if len(years):
            span = (span[0] or str(years.min()), span[1] or str(years.max()))
    return DebtProfile.from_data(data, debt, growth=growth, inflation=inflation, primary_balance=primary_balance,
                                 interest=interest, interest_domestic=interest_domestic, interest_foreign=interest_foreign,
                                 fx_share=fx_share, exchange_rate=exchange_rate, exchange_rate_avg=exchange_rate_avg,
                                 other_flows=other_flows, amortisation=amortisation, short_term_share=short_term_share,
                                 foreign_inflation=foreign_inflation, coverage=coverage, span=span, name=name)


@api("fiscal:decompose_debt")
def decompose_debt(profile: DebtProfile, *, span: Any = None, style: str = "srdsf", exchange: str = "average") -> DebtPath:
    """The debt-dynamics identity on the profile's history (the Debt history dialog's call): ``DSA.decompose``,
    each year's change in debt by component with the residual the identity leaves; ``span`` limits the years."""
    return DSA(profile, style=style, exchange=exchange).decompose(tuple(span) if span is not None else None)


@api("fiscal:project_debt")
def project_debt(profile: DebtProfile, data: Any = None, *, years: int = 6, span: Any = None, style: str = "srdsf",
                 exchange: str = "average", window: int = 10, name: str = "baseline") -> DebtPath:
    """The baseline debt path (the Debt sustainability dialog's call): ``profile``'s history projected with the
    assumptions in ``data``'s years after the history (the layout's columns), or, without ``data``, ``years`` years
    at the history's averages over ``window`` years."""
    return DSA(profile, _assumptions(profile, data, years, window), span, style, exchange, name).project()


@api("fiscal:stress_debt")
def stress_debt(profile: DebtProfile, data: Any = None, *, years: int = 6, span: Any = None, style: str = "srdsf",
                exchange: str = "average", preset: str = "ddt2021", primary_balance: float = -1.0, growth: float = -1.0,
                interest: float = 1.0, depreciation: float = 1.0, shock_years: tuple[int, int] = (2, 3), window: int = 10,
                historical: bool = True, constant_primary_balance: bool = True, scenario: str = "",
                scenario_name: str = "Custom") -> StressTestResult:
    """Stress tests (the Stress tests dialog's call): the baseline as ``project_debt`` makes it, and the preset's
    tests (``"ddt2021"``, with its shock sizes in standard deviations, ``shock_years`` and the history ``window``;
    ``""`` for none), plus a custom scenario written as ``input[year] = value`` or ``input[year] += value``."""
    from pymetrix.errors import SpecificationError

    if preset == "ddt2021":
        tests = StressTests.ddt2021(primary_balance=primary_balance, growth=growth, interest=interest,
                                    depreciation=depreciation, years=tuple(shock_years), window=window,
                                    historical=historical, constant_primary_balance=constant_primary_balance)
    elif preset in ("", "none"):
        tests = StressTests.custom(window=window)
    else:
        raise SpecificationError(f"preset is 'ddt2021' or '' (none), not {preset!r}; {', '.join(StressTests.PLANNED)} are planned")
    if scenario.strip():
        values, changes = parse_scenario(scenario)
        tests = tests.add(Custom(scenario_name or "Custom", values, changes))
    if not tests.tests:
        raise SpecificationError("no stress test to run: choose a preset or write a scenario")
    return DSA(profile, _assumptions(profile, data, years, window), span, style, exchange).stress(tests)


# the dialogs ---------------------------------------------------------------------------------------------------------------

_STYLES = {"SRDSF (real terms)": "srdsf", "2013 MAC DSA": "mac2013"}
_EXCHANGE = {"Average for flows, end of year for the stock": "average", "End of year throughout": "end"}
_SOURCE = {"Projection years of a dataset": "data", "Historical averages": "historical"}
_STYLE_HELP = ("how each year's change in debt is split: SRDSF guidance note, Box 3 (real interest rate, real growth, "
               "real exchange rate, relative inflation) or 2013 MAC DSA, Figure 2 (real interest rate, real growth, "
               "exchange rate); results hold both")
_EXCHANGE_HELP = ("value foreign-currency interest and the year's flows at the average exchange rate (with the "
                  "stock-flow adjustment intra-year changes make, as the Debt Dynamics Tool does), or at the end-of-year "
                  "rate; the average is used only where the data give it")


_BY_ITEM = ("method", ("Elasticities by item (OECD)",))  # the Cyclically adjusted balance dialog's item fields


def _span(start: str, end: str) -> Any:
    return (start, end) if start.strip() and end.strip() else None


with plugin_context(PLUGIN):  # the module is imported under it already (register()); stated for the reader
    @command(menu="Fiscal/Debt profile...", id="fiscal:debt_profile_dialog")
    @dataclass(frozen=True)
    class DebtProfileDialog(Command):
        """Build a debt profile: the debt and its composition by year, from a dataset's series.

        Name the series that hold each part of the layout: the debt ratio, the foreign-currency and short-term
        shares, growth, inflation, the interest rates, the exchange rate, the primary balance, other flows and
        amortisation, all in per cent (5 for 5 per cent) and annual. Years with the debt ratio are the history.
        The window checks the debt-dynamics identity on that history and lists the years whose residual is large:
        flows missing from other flows, debt in other currencies, or a balance whose coverage differs from the
        debt's.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("debt-sustainability",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_fiscal import DebtProfile

            data = Dataset.example("dsa_example")
            profile = DebtProfile.from_data(data, "debt", fx_share="fx_share", growth="growth", inflation="inflation",
                                            interest_domestic="interest_domestic", interest_foreign="interest_foreign",
                                            exchange_rate="exchange_rate", primary_balance="primary_balance")
            profile.check()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the years, coverage, the last year's debt and composition, the identity's largest residual"),
            ("Identity check", "each year's change in debt, what the identity explains and the residual"),
        )

        debt: Annotated[str, Widget("series", depends_on="data", help="gross public debt at the end of the year, per cent of GDP")]
        data: Annotated[str, Widget("object", source="Dataset", help="an annual dataset of the debt and its drivers")] = "data"
        growth: Annotated[str, Widget("series", depends_on="data", help="real GDP growth, per cent")] = ""
        inflation: Annotated[str, Widget("series", depends_on="data", help="GDP deflator inflation, per cent")] = ""
        primary_balance: Annotated[str, Widget("series", depends_on="data", label="Primary balance",
                                               help="the primary balance, surplus positive, per cent of GDP")] = ""
        interest: Annotated[str, Widget("series", depends_on="data", label="Effective interest rate",
                                        help="interest paid over last year's debt, per cent; or give the next two")] = ""
        interest_domestic: Annotated[str, Widget("series", depends_on="data", label="Interest rate, local-currency debt",
                                                 help="the effective rate on local-currency debt, per cent")] = ""
        interest_foreign: Annotated[str, Widget("series", depends_on="data", label="Interest rate, foreign-currency debt",
                                                help="the effective rate on foreign-currency debt, in foreign currency, per cent")] = ""
        fx_share: Annotated[str, Widget("series", depends_on="data", label="Foreign-currency share",
                                        help="debt in foreign currency, per cent of the debt (empty: none)")] = ""
        exchange_rate: Annotated[str, Widget("series", depends_on="data", label="Exchange rate, end of year",
                                             help="local currency per unit of foreign currency")] = ""
        exchange_rate_avg: Annotated[str, Widget("series", depends_on="data", label="Exchange rate, average",
                                                 help="the year's average rate (empty: the end-of-year rate)")] = ""
        other_flows: Annotated[str, Widget("series", depends_on="data", label="Other debt-creating flows",
                                           help="per cent of GDP (empty: none)")] = ""
        amortisation: Annotated[str, Widget("series", depends_on="data", advanced=True,
                                            help="principal of medium- and long-term debt falling due, per cent of GDP, for gross financing needs")] = ""
        short_term_share: Annotated[str, Widget("series", depends_on="data", advanced=True, label="Short-term share",
                                                help="debt of original maturity up to a year, per cent of the debt")] = ""
        foreign_inflation: Annotated[str, Widget("series", depends_on="data", advanced=True,
                                                 help="foreign GDP deflator inflation, per cent (the real exchange rate)")] = ""
        coverage: Annotated[str, Widget("text", help="which public sector the debt covers")] = "general government"
        start: Annotated[str, Widget("period", advanced=True, label="History from",
                                     help="the first year of history (empty: the first with the debt ratio)")] = ""
        end: Annotated[str, Widget("period", label="History to",
                                   help="the last year of history (empty: the last with the debt ratio); set it when "
                                        "the data's later years are a forecast, such as the WEO's")] = ""
        name: str = "profile"

        def validate(self, session: Session) -> list[str]:
            problems = []
            if self.interest and (self.interest_domestic or self.interest_foreign):
                problems.append("give the effective interest rate, or the two rates by currency, not both")
            return problems

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            named = {k: getattr(self, k) for k in ("growth", "inflation", "primary_balance", "interest", "interest_domestic",
                                                   "interest_foreign", "fx_share", "exchange_rate", "exchange_rate_avg",
                                                   "other_flows", "amortisation", "short_term_share", "foreign_inflation")
                     if getattr(self, k)}
            if self.start.strip() or self.end.strip():
                named["span"] = (self.start.strip() or None, self.end.strip() or None)
            return make_call("fiscal:debt_profile", output=self.name, recorded_by=self.command_id,
                             data=Ref(self.data), debt=self.debt, coverage=self.coverage, **named)

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Fiscal/Debt history...", id="fiscal:debt_history")
    @dataclass(frozen=True)
    class DebtHistory(Command):
        """Explain the debt's history: each year's change in the debt ratio by its drivers, and the residual.

        Each year's change is split into the real interest rate, growth, inflation, the exchange rate, the primary
        deficit and other flows. The debt-dynamics identity applied to the profile's own history (DSA.decompose). The residual is the part
        of each year's change the drivers do not explain: flows outside the balance (bank support, privatisation,
        arrears), the revaluation of debt in other currencies when the profile has no currency composition, or a
        balance whose coverage differs from the debt's. A large residual is a question to ask of the data.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("debt-sustainability",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_fiscal import DSA, DebtProfile

            data = Dataset.example("dsa_example")
            profile = DebtProfile.from_data(data, "debt", fx_share="fx_share", growth="growth", inflation="inflation",
                                            interest_domestic="interest_domestic", interest_foreign="interest_foreign",
                                            exchange_rate="exchange_rate", primary_balance="primary_balance")
            history = DSA(profile).decompose()
            history.decomposition()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Decomposition", "each year's change in debt by component, the residual included, as stacked bars"),
            ("Contributions", "the same as a table"),
            ("Identity check", "each year's change, what the identity explains and the residual"),
        )

        profile: Annotated[str, Widget("object", source="DebtProfile", help="the debt profile: the history")] = "profile"
        start: Annotated[str, Widget("period", help="the first year explained (empty: the second year of history)")] = ""
        end: Annotated[str, Widget("period", help="the last year explained (empty: the last year of history)")] = ""
        style: Annotated[Literal["SRDSF (real terms)", "2013 MAC DSA"],
                         Widget("choice", label="Decomposition", help=_STYLE_HELP)] = "SRDSF (real terms)"
        exchange: Annotated[Literal["Average for flows, end of year for the stock", "End of year throughout"],
                            Widget("choice", advanced=True, label="Exchange rate", help=_EXCHANGE_HELP)] = \
            "Average for flows, end of year for the stock"
        name: str = "history"

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            return make_call("fiscal:decompose_debt", output=self.name, recorded_by=self.command_id,
                             profile=Ref(self.profile), span=_span(self.start, self.end), style=_STYLES[self.style],
                             exchange=_EXCHANGE[self.exchange])

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Fiscal/Debt sustainability...", id="fiscal:debt_sustainability")
    @dataclass(frozen=True)
    class DebtSustainability(Command):
        """Project the debt ratio: the baseline, its decomposition, gross financing needs and the debt-stabilising
        primary balance.

        The assumptions come from the projection years of a dataset (its years after the profile's history, in the
        layout's columns: growth, inflation, interest, exchange_rate, primary_balance, ...) or, as a first look, from
        the history's averages. The window shows the debt path with the primary balance against the balance that
        would stabilise debt, each year's change split into the real interest rate, growth, the exchange rate, the
        primary deficit and other flows, and gross financing needs.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("debt-sustainability",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_fiscal import DSA, Assumptions, DebtProfile

            data = Dataset.example("dsa_example")
            profile = DebtProfile.from_data(data, "debt", fx_share="fx_share", growth="growth", inflation="inflation",
                                            interest_domestic="interest_domestic", interest_foreign="interest_foreign",
                                            exchange_rate="exchange_rate", primary_balance="primary_balance")
            path = DSA(profile, Assumptions.from_data(data)).project()
            path.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Debt path", "the debt ratio, history and projection, and the primary balance against the debt-stabilising balance"),
            ("Decomposition", "each year's change in debt by component, as stacked bars with the change as a line"),
            ("Gross financing needs", "the primary deficit, interest, amortisation and short-term debt, by year"),
        )

        profile: Annotated[str, Widget("object", source="DebtProfile", help="the debt profile: the history")] = "profile"
        assumptions: Annotated[Literal["Projection years of a dataset", "Historical averages"],
                               Widget("choice", label="Assumptions from",
                                      help="the years after the history in a dataset (the layout's columns), or the "
                                           "history's averages")] = "Projection years of a dataset"
        data: Annotated[str, Widget("object", source="Dataset", label="Assumptions data",
                                    show_if=("assumptions", ("Projection years of a dataset",)),
                                    help="the dataset whose years after the history hold the assumptions")] = "data"
        years: Annotated[int, Widget("number", min=1, max=50, label="Projection years",
                                     show_if=("assumptions", ("Historical averages",)),
                                     help="how many years to project at the history's averages")] = 6
        start: Annotated[str, Widget("period", help="the first projection year (empty: the year after the history)")] = ""
        end: Annotated[str, Widget("period", help="the last projection year (empty: the assumptions' last)")] = ""
        style: Annotated[Literal["SRDSF (real terms)", "2013 MAC DSA"],
                         Widget("choice", label="Decomposition", help=_STYLE_HELP)] = "SRDSF (real terms)"
        exchange: Annotated[Literal["Average for flows, end of year for the stock", "End of year throughout"],
                            Widget("choice", advanced=True, label="Exchange rate", help=_EXCHANGE_HELP)] = \
            "Average for flows, end of year for the stock"
        window: Annotated[int, Widget("number", min=3, max=50, advanced=True, label="History window (years)",
                                      help="the years of history the averages are taken over")] = 10
        name: str = "dsa"

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            data = Ref(self.data) if _SOURCE[self.assumptions] == "data" else None
            return make_call("fiscal:project_debt", output=self.name, recorded_by=self.command_id, profile=Ref(self.profile),
                             data=data, years=int(self.years), span=_span(self.start, self.end), style=_STYLES[self.style],
                             exchange=_EXCHANGE[self.exchange], window=int(self.window))

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Fiscal/Stress tests...", id="fiscal:stress_tests")
    @dataclass(frozen=True)
    class DebtStressTests(Command):
        """Stress tests: the baseline debt path against standard shocks and scenarios of your own.

        The Debt Dynamics Tool's scenarios: the historical scenario (the drivers at their averages from the second
        projection year), the constant primary balance, and four shocks, one driver at a time, of a number of
        historical standard deviations (the primary balance, growth, the interest rates, depreciation) in the
        projection years chosen. A scenario of your own sets or changes inputs in given years: growth[2027] = -3
        sets growth in 2027; other_flows[2027] += 5 adds 5 points of GDP of debt-creating flows, such as a
        contingent liability called.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("debt-sustainability",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_fiscal import DSA, Assumptions, Custom, DebtProfile, StressTests

            data = Dataset.example("dsa_example")
            profile = DebtProfile.from_data(data, "debt", fx_share="fx_share", growth="growth", inflation="inflation",
                                            interest_domestic="interest_domestic", interest_foreign="interest_foreign",
                                            exchange_rate="exchange_rate", primary_balance="primary_balance")
            tests = StressTests.ddt2021().add(Custom("Bank bail-out", changes={"other_flows": {"2027": 5.0}}))
            DSA(profile, Assumptions.from_data(data)).stress(tests).summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Stress tests", "each scenario's debt and gross financing needs, the baseline drawn heavier"),
            ("Heat map", "each scenario's debt above the baseline, by year"),
        )

        profile: Annotated[str, Widget("object", source="DebtProfile", help="the debt profile: the history")] = "profile"
        assumptions: Annotated[Literal["Projection years of a dataset", "Historical averages"],
                               Widget("choice", label="Assumptions from",
                                      help="the baseline's assumptions: the years after the history in a dataset, or "
                                           "the history's averages")] = "Projection years of a dataset"
        data: Annotated[str, Widget("object", source="Dataset", label="Assumptions data",
                                    show_if=("assumptions", ("Projection years of a dataset",)),
                                    help="the dataset whose years after the history hold the assumptions")] = "data"
        years: Annotated[int, Widget("number", min=1, max=50, label="Projection years",
                                     show_if=("assumptions", ("Historical averages",)),
                                     help="how many years to project at the history's averages")] = 6
        preset: Annotated[Literal["Debt Dynamics Tool (2021)", "None"],
                          Widget("choice", label="Standard tests",
                                 help="the Debt Dynamics Tool's deterministic scenarios (its manual, section VI), or none")] = \
            "Debt Dynamics Tool (2021)"
        historical: Annotated[bool, Widget("checkbox", label="Historical scenario",
                                           help="the drivers at their historical averages from the second projection year")] = True
        constant_primary_balance: Annotated[bool, Widget("checkbox", label="Constant primary balance",
                                                         help="the primary balance held at the first projection year's")] = True
        primary_balance: Annotated[float, Widget("number", min=-5.0, max=5.0, step=0.5, label="Primary balance shock",
                                                 help="in historical standard deviations (negative: a worse balance)")] = -1.0
        growth: Annotated[float, Widget("number", min=-5.0, max=5.0, step=0.5, label="Growth shock",
                                        help="in historical standard deviations")] = -1.0
        interest: Annotated[float, Widget("number", min=-5.0, max=5.0, step=0.5, label="Interest rate shock",
                                          help="in historical standard deviations, each rate by its own")] = 1.0
        depreciation: Annotated[float, Widget("number", min=-5.0, max=5.0, step=0.5, label="Depreciation shock",
                                              help="in historical standard deviations of the depreciation rate")] = 1.0
        first: Annotated[int, Widget("number", min=1, max=50, label="Shocks from projection year",
                                     help="the first projection year shocked, counted from 1")] = 2
        last: Annotated[int, Widget("number", min=1, max=50, label="Shocks to projection year",
                                    help="the last projection year shocked")] = 3
        scenario: Annotated[str, Widget("text", label="Scenario of your own",
                                        help="input[year] = value or input[year] += value, separated by commas, such "
                                             "as other_flows[2027] += 5 (empty: none)")] = ""
        scenario_name: Annotated[str, Widget("text", label="Scenario name", help="its name in the results")] = "Custom"
        style: Annotated[Literal["SRDSF (real terms)", "2013 MAC DSA"],
                         Widget("choice", label="Decomposition", advanced=True, help=_STYLE_HELP)] = "SRDSF (real terms)"
        exchange: Annotated[Literal["Average for flows, end of year for the stock", "End of year throughout"],
                            Widget("choice", advanced=True, label="Exchange rate", help=_EXCHANGE_HELP)] = \
            "Average for flows, end of year for the stock"
        window: Annotated[int, Widget("number", min=3, max=50, advanced=True, label="History window (years)",
                                      help="the years of history the averages and standard deviations come from")] = 10
        name: str = "stress"

        def validate(self, session: Session) -> list[str]:
            from pymetrix.errors import SpecificationError

            problems = []
            if self.last < self.first:
                problems.append("the shocks' last projection year comes before their first")
            try:
                parse_scenario(self.scenario)
            except SpecificationError as exc:
                problems.append(str(exc))
            if self.preset == "None" and not self.scenario.strip():
                problems.append("choose the standard tests or write a scenario of your own")
            return problems

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            data = Ref(self.data) if _SOURCE[self.assumptions] == "data" else None
            return make_call("fiscal:stress_debt", output=self.name, recorded_by=self.command_id, profile=Ref(self.profile),
                             data=data, years=int(self.years), style=_STYLES[self.style], exchange=_EXCHANGE[self.exchange],
                             preset="ddt2021" if self.preset.startswith("Debt") else "",
                             primary_balance=float(self.primary_balance), growth=float(self.growth),
                             interest=float(self.interest), depreciation=float(self.depreciation),
                             shock_years=(int(self.first), int(self.last)), window=int(self.window),
                             historical=bool(self.historical), constant_primary_balance=bool(self.constant_primary_balance),
                             scenario=self.scenario.strip(), scenario_name=self.scenario_name.strip() or "Custom")

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()

    @command(menu="Fiscal/Cyclically adjusted balance...", id="fiscal:cyclical_adjustment")
    @dataclass(frozen=True)
    class CyclicallyAdjustedBalance(Command):
        """Adjust the budget balance for the cycle: the cyclically adjusted, structural and structural primary
        balances, and the fiscal stance.

        Three methods. The IMF's aggregate elasticities adjust primary revenue and primary spending, each with one
        elasticity to output (1 and 0 by default). Elasticities by item adjust revenue categories and unemployment
        spending, each with the elasticity you give. The Commission's semi-elasticity takes e times the output gap
        from the balance. The gap is a series, or comes from real GDP: over potential output, or from a trend filter
        on its log (Hodrick-Prescott or Hamilton). One-offs give the structural balance, interest the primary
        balances; the stance is the change in the structural primary balance.
        """

        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("cyclically-adjusted-balance",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_fiscal import cyclically_adjusted_balance

            data = Dataset.example("cab_example")
            cab = cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", interest="interest",
                                              one_offs="one_offs", gap="output_gap")
            cab.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Balance", "the balance against the cyclically adjusted and structural balances, with the output gap"),
            ("Components", "by year: the balance, its cyclical and cyclically adjusted parts, one-offs, the structural "
                           "and structural primary balances and the stance"),
            ("Fiscal stance", "the change in the structural primary balance against the output gap"),
            ("Elasticities", "each elasticity used and its source"),
        )

        data: Annotated[str, Widget("object", source="Dataset", help="a dataset of the budget and of output")] = "data"
        method: Annotated[Literal["IMF: aggregate elasticities", "Elasticities by item (OECD)", "EU: semi-elasticity"],
                          Widget("choice", help="aggregate elasticities of revenue and spending (IMF TNM 09/05), an "
                                                "elasticity for each revenue category and unemployment spending, or the "
                                                "European Commission's semi-elasticity of the balance")] = \
            "IMF: aggregate elasticities"
        revenue: Annotated[str, Widget("series", depends_on="data", help="total revenue, per cent of GDP (or a level, with nominal GDP)")] = ""
        expenditure: Annotated[str, Widget("series", depends_on="data",
                                           help="total expenditure, interest included, per cent of GDP")] = ""
        balance: Annotated[str, Widget("series", depends_on="data", label="Overall balance",
                                       show_if=("method", ("EU: semi-elasticity",)),
                                       help="the overall balance, per cent of GDP (empty: revenue less expenditure)")] = ""
        interest: Annotated[str, Widget("series", depends_on="data", label="Interest paid",
                                        help="interest paid, part of expenditure, never adjusted (empty: none)")] = ""
        one_offs: Annotated[str, Widget("series", depends_on="data", label="One-offs",
                                        help="the effect of one-off and temporary measures on the balance, positive when "
                                             "they improve it (empty: none)")] = ""
        gap_from: Annotated[Literal["Output gap series", "Real GDP and potential output", "Real GDP, HP filter",
                                    "Real GDP, Hamilton filter"],
                            Widget("choice", label="Output gap from",
                                   help="a series of the gap, or real GDP over potential output, or a trend filter on "
                                        "log real GDP")] = "Output gap series"
        gap: Annotated[str, Widget("series", depends_on="data", label="Output gap",
                                   show_if=("gap_from", ("Output gap series",)),
                                   help="the output gap, per cent of potential output")] = ""
        log_gap: Annotated[bool, Widget("checkbox", label="Gap as a log deviation",
                                        show_if=("gap_from", ("Output gap series",)),
                                        help="the gap is 100 log(Y/Y*), as a QPM's y_gap, rather than per cent of potential")] = False
        real_gdp: Annotated[str, Widget("series", depends_on="data", label="Real GDP",
                                        show_if=("gap_from", ("Real GDP and potential output", "Real GDP, HP filter",
                                                              "Real GDP, Hamilton filter")),
                                        help="real GDP, a level")] = ""
        potential: Annotated[str, Widget("series", depends_on="data", label="Potential output",
                                         show_if=("gap_from", ("Real GDP and potential output",)),
                                         help="potential real GDP, a level")] = ""
        smoothing: Annotated[str, Widget("text", label="HP lambda", show_if=("gap_from", ("Real GDP, HP filter",)),
                                         help="the HP filter's lambda (empty: by frequency, 100 for annual data)")] = ""
        revenue_elasticity: Annotated[float, Widget("number", min=-5.0, max=5.0, step=0.1,
                                                    show_if=("method", ("IMF: aggregate elasticities",)),
                                                    help="elasticity of primary revenue to output (1: the IMF note's)")] = 1.0
        expenditure_elasticity: Annotated[float, Widget("number", min=-5.0, max=5.0, step=0.1,
                                                        show_if=("method", ("IMF: aggregate elasticities",)),
                                                        help="elasticity of primary spending to output (0: the IMF note's)")] = 0.0
        pit: Annotated[str, Widget("series", depends_on="data", label="Personal income tax", show_if=_BY_ITEM,
                                   help="per cent of GDP (empty: not separated)")] = ""
        pit_elasticity: Annotated[str, Widget("text", label="Elasticity of personal income tax", show_if=_BY_ITEM,
                                              help="elasticity of personal income tax to output")] = ""
        cit: Annotated[str, Widget("series", depends_on="data", label="Corporate income tax", show_if=_BY_ITEM,
                                   help="per cent of GDP (empty: not separated)")] = ""
        cit_elasticity: Annotated[str, Widget("text", label="Elasticity of corporate income tax", show_if=_BY_ITEM,
                                              help="elasticity of corporate income tax to output")] = ""
        social: Annotated[str, Widget("series", depends_on="data", label="Social contributions", show_if=_BY_ITEM,
                                      help="per cent of GDP (empty: not separated)")] = ""
        social_elasticity: Annotated[str, Widget("text", label="Elasticity of social contributions", show_if=_BY_ITEM,
                                                 help="elasticity of social contributions to output")] = ""
        indirect: Annotated[str, Widget("series", depends_on="data", label="Indirect taxes", show_if=_BY_ITEM,
                                        help="per cent of GDP (empty: not separated)")] = ""
        indirect_elasticity: Annotated[str, Widget("text", label="Elasticity of indirect taxes", show_if=_BY_ITEM,
                                                   help="elasticity of indirect taxes to output")] = ""
        unemployment: Annotated[str, Widget("series", depends_on="data", label="Unemployment spending", show_if=_BY_ITEM,
                                            help="unemployment-related spending, per cent of GDP (empty: not separated)")] = ""
        unemployment_elasticity: Annotated[str, Widget("text", label="Elasticity of unemployment spending",
                                                       show_if=_BY_ITEM,
                                                       help="elasticity of unemployment spending to output (negative)")] = ""
        semi_elasticity: Annotated[str, Widget("text", label="Semi-elasticity", show_if=("method", ("EU: semi-elasticity",)),
                                               help="of the balance to the gap: a number, or ec2014:XX for the Commission's "
                                                    "2014 value for country XX (ec2014:DE is 0.55)")] = ""
        scaling: Annotated[Literal["Potential GDP (Method 2)", "GDP (Method 1)"],
                           Widget("choice", advanced=True, label="Balance over",
                                  show_if=("method", ("IMF: aggregate elasticities", "Elasticities by item (OECD)")),
                                  help="divide the balance by potential GDP before taking the cyclically adjusted "
                                       "balance from it (all parts on one scale), or keep it over GDP (IMF TNM 09/05, "
                                       "pp. 4-5)")] = "Potential GDP (Method 2)"
        gdp: Annotated[str, Widget("series", depends_on="data", advanced=True, label="Nominal GDP",
                                   help="when the fiscal series are levels: nominal GDP, in the same units (empty: they "
                                        "are per cent of GDP)")] = ""
        start: Annotated[str, Widget("period", help="the first period shown (empty: the first with data)")] = ""
        end: Annotated[str, Widget("period", help="the last period shown (empty: the last with data)")] = ""
        source: Annotated[str, Widget("text", advanced=True, label="Elasticities' source",
                                      help="where the elasticities you give come from, kept with the result")] = ""
        name: str = "cab"

        _PARTS: ClassVar[tuple[tuple[str, str], ...]] = (("pit", "revenue"), ("cit", "revenue"), ("social", "revenue"),
                                                         ("indirect", "revenue"), ("unemployment", "expenditure"))

        def _method(self) -> str:
            return {"IMF": "imf", "Ela": "oecd", "EU:": "eu"}[self.method[:3]]

        def validate(self, session: Session) -> list[str]:
            problems = []
            method = self._method()
            if method != "eu" and not (self.revenue and self.expenditure):
                problems.append("give revenue and expenditure")
            if method == "eu" and not (self.balance or (self.revenue and self.expenditure)):
                problems.append("give the balance, or revenue and expenditure")
            if method == "oecd":
                named = [p for p, _ in self._PARTS if getattr(self, p)]
                if not named:
                    problems.append("name at least one revenue category or unemployment spending")
                for p in named:
                    if not _number(getattr(self, f"{p}_elasticity")):
                        problems.append(f"give the elasticity of {p} (a number)")
            if method == "eu" and not (_number(self.semi_elasticity) or self.semi_elasticity.strip().lower().startswith("ec2014:")):
                problems.append("give the semi-elasticity: a number, or ec2014:XX")
            needs = {"Output gap series": ("gap",), "Real GDP and potential output": ("real_gdp", "potential"),
                     "Real GDP, HP filter": ("real_gdp",), "Real GDP, Hamilton filter": ("real_gdp",)}[self.gap_from]
            problems += [f"give {f.replace('_', ' ')}" for f in needs if not getattr(self, f)]
            if self.smoothing.strip() and not _number(self.smoothing):
                problems.append("HP lambda is a number")
            return problems

        def to_call(self) -> Any:
            from pymetrix import HP, Hamilton
            from pymetrix.extension import Ref, make_call

            method = self._method()
            args: dict[str, Any] = {"method": method}
            for key in ("revenue", "expenditure", "interest", "one_offs", "gdp"):
                if getattr(self, key):
                    args[key] = getattr(self, key)
            if method == "eu" and self.balance:
                args.pop("revenue", None)
                args.pop("expenditure", None)
                args["balance"] = self.balance
            if self.gap_from == "Output gap series":
                args["gap"] = self.gap
                if self.log_gap:
                    args["gap_form"] = "log"
            else:
                args["real_gdp"] = self.real_gdp
                if self.gap_from == "Real GDP and potential output":
                    args["potential"] = self.potential
                elif self.gap_from == "Real GDP, HP filter":
                    args["filter"] = HP(lamb=float(self.smoothing)) if self.smoothing.strip() else HP()
                else:
                    args["filter"] = Hamilton()
            if method == "imf" and (self.revenue_elasticity != 1.0 or self.expenditure_elasticity != 0.0):
                args["elasticities"] = {"revenue": float(self.revenue_elasticity),
                                        "expenditure": float(self.expenditure_elasticity)}
            if method == "oecd":
                for p, side in self._PARTS:
                    if getattr(self, p):
                        args.setdefault(f"{side}_parts", {})[p] = getattr(self, p)
                        args.setdefault("elasticities", {})[p] = float(getattr(self, f"{p}_elasticity"))
            if method == "eu":
                text = self.semi_elasticity.strip()
                args["semi_elasticity"] = float(text) if _number(text) else text
            if method != "eu" and self.scaling.startswith("GDP"):
                args["scaling"] = "actual"
            if self.start.strip() or self.end.strip():
                args["span"] = (self.start.strip() or None, self.end.strip() or None)
            if self.source.strip():
                args["source"] = self.source.strip()
            return make_call("fiscal:cyclically_adjusted_balance", output=self.name, recorded_by=self.command_id,
                             data=Ref(self.data), **args)

        def run(self, session: Session) -> Any:
            return self.to_call().run(session)

        def to_code(self) -> str:
            return self.to_call().to_code()


def _number(text: str) -> bool:
    try:
        float(text)
    except (TypeError, ValueError):
        return False
    return True


# views -----------------------------------------------------------------------------------------------------------------------

def _provenance_view(obj: Any) -> list[Any]:
    prov = getattr(obj, "provenance", None)
    return [("Provenance", prov.table())] if prov is not None else []


def _graphs(title: str, make: Any) -> list[Any]:
    from pymetrix.extension import figure_views

    return [(title, f) for _, f in figure_views(make)]


def _profile_views(obj: DebtProfile) -> list[Any]:
    from pymetrix.extension import frame_table

    out: list[Any] = [("Summary", obj.summary()), ("Profile", obj.table()), *_graphs("Graph", obj.plot),
                      ("Composition", frame_table(obj.composition(), "The debt by currency, maturity and creditor group, % of GDP"))]
    try:
        out.append(("Identity check", obj.check()))
    except Exception as exc:  # noqa: BLE001 - a profile without the drivers still shows its data
        from pymetrix.output import Table

        out.append(("Identity check", Table(["note"], [[str(exc)]], title="The identity was not checked")))
    return [*out, *_provenance_view(obj)]


def _path_views(obj: DebtPath) -> list[Any]:
    other = "mac2013" if obj.style == "srdsf" else "srdsf"
    out: list[Any] = [("Summary", obj.summary()), *_graphs("Debt path", obj.plot), ("Table", obj.table()),
                      *_graphs("Decomposition", obj.plot_decomposition), ("Contributions", obj.decomposition_table()),
                      (f"Contributions ({'2013 MAC DSA' if other == 'mac2013' else 'SRDSF'})", obj.decomposition_table(other)),
                      *_graphs("Gross financing needs", obj.plot_financing), ("Financing needs", obj.financing_table()),
                      ("Identity check", obj.residual_table())]
    assumptions = obj.assumptions_table()
    if assumptions is not None:
        out.append(("Assumptions", assumptions))
    return [*out, *_provenance_view(obj)]


def _stress_views(obj: StressTestResult) -> list[Any]:
    from pymetrix.extension import frame_table

    out: list[Any] = [("Summary", obj.summary()), *_graphs("Stress tests", obj.plot), ("Debt", obj.table("debt")),
                      ("Financing needs", obj.table("gfn")), *_graphs("Heat map", obj.heatmap)]
    largest = obj.largest()
    if len(largest):
        out.append(("Largest deviations", frame_table(largest, "The test that raises each indicator most above the baseline")))
    if getattr(obj.tests, "tests", ()):
        out.append(("Tests", obj.tests_table()))
    return [*out, *_provenance_view(obj)]


def _cab_views(obj: cab.CyclicalAdjustment) -> list[Any]:
    out: list[Any] = [("Summary", obj.summary()), *_graphs("Balance", obj.plot), ("Components", obj.components_table()),
                      *_graphs("Cyclical and adjusted", obj.plot_components)]
    if len(obj.frame) > 1:
        out += _graphs("Fiscal stance", obj.plot_stance)
    out.append(("Elasticities", obj.elasticities_table()))
    adjusted = obj.adjusted_table()
    if adjusted is not None:
        out.append(("Items", adjusted))
    return [*out, *_provenance_view(obj)]


register_view(DebtProfile, _profile_views, plugin=PLUGIN)
register_view(DebtPath, _path_views, plugin=PLUGIN)
register_view(StressTestResult, _stress_views, plugin=PLUGIN)
register_view(cab.CyclicalAdjustment, _cab_views, plugin=PLUGIN)


def _workspace_menu_and_report() -> None:
    from pymetrix.extension import MenuLayout, ReportTemplate, Workspace

    register("workspaces", Workspace("fiscal", "Fiscal", ("Fiscal",), ("Objects", "History", "Problems"),
                                     ("DebtProfileDialog", "DebtHistory", "DebtSustainability", "DebtStressTests",
                                      "CyclicallyAdjustedBalance"),
                                     "debt profiles, their history, debt sustainability, stress tests and cyclically adjusted balances"),
             name="fiscal", plugin=PLUGIN)
    register("menus", MenuLayout("Fiscal", ["DebtProfileDialog", "DebtHistory", "DebtSustainability", "DebtStressTests", None,
                                            "CyclicallyAdjustedBalance"]),
             name="fiscal", plugin=PLUGIN)
    register("report_templates", ReportTemplate(
        "dsa_brief", "A debt sustainability brief: the debt path, its decomposition, gross financing needs, the stress "
                     "tests and the assumptions, with the provenance appendix.",
        ("Summary", "Debt path", "Decomposition", "Contributions", "Gross financing needs", "Stress tests", "Debt",
         "Assumptions")), name="dsa_brief", plugin=PLUGIN)


_workspace_menu_and_report()
