"""Quarterly national accounts in the app: the help topic, the recorded call the round dialog writes, the dialogs
(Compile → QNA round…, QNA compilation…, QNA revisions…) and the results' views; all through the extension API.
``app`` registers the Compile menu, the workspace and the report templates with these dialogs in them."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import pandas as pd
from pymetrix.errors import SpecificationError
from pymetrix.extension import Command, Widget, add_help_topic, api, command, plugin_context, register_view

from . import PLUGIN
from .qna import QNAResult, QNARound, parse_qna_aggregates
from .revisions import QNARevisions

if TYPE_CHECKING:
    from pymetrix.commands import Session

REFERENCES = (
    "International Monetary Fund (2017). Quarterly National Accounts Manual, 2017 edition. International Monetary Fund.",
    "Eurostat (2024). ESS Guidelines on Seasonal Adjustment, 2024 edition. Publications Office of the European Union.",
)

add_help_topic("quarterly-national-accounts", "Compiling quarterly national accounts (pymetrix-official-stats)", """
    The pymetrix-official-stats plugin compiles quarterly national accounts (QNA) as a statistics office does each
    quarter: each aggregate's quarterly indicator benchmarked to its annual values, deflated, chain-linked and added
    into its totals, seasonally adjusted, and compared with earlier releases. Install it with
    `pip install "pymetrix[official-stats]"` (in a clone, `pip install -e packages/pymetrix-official-stats`).

    **PyMetrix's implementation.** The steps follow the IMF *Quarterly National Accounts Manual* (2017), reimplemented
    from the document, and use pymetrix's own benchmarking (`TemporalDisaggregation`), chain-linking (`chain_link`),
    contributions (`contributions_to_growth`), seasonal adjustment and vintages (`VintageTable`). Results say so;
    none is an IMF product.

    **The inputs**, each a dataset in the session (File → Load data…, or File → Examples → Load example data… for the
    `qna_annual_example` and `qna_quarterly_example` of a fictional country):
    - *annual data*: a row per year, a column per aggregate, at current prices (the annual national accounts);
    - *indicators*: a row per quarter, a column per indicator (retail sales, construction output, customs data...);
    - *deflators*: a row per quarter, a column per price index (in the indicators' dataset, or a dataset of their
      own). A price index is either continuous (any reference: only its changes matter) or, as the Manual's Example
      8.2 gives them, each year's quarters on the previous year's average = 100.

    **The steps**, each a recorded step in the Compile menu:
    - Compile → QNA round… says what to do with each aggregate, one a line: its indicator, annual and deflator
      columns, the benchmarking method (proportional Denton by default, the Manual's Example 6.2; Chow-Lin, Fernández,
      Litterman; or none, the indicator taken as the value), whether the indicator moves like the value or the volume,
      the seasonal-adjustment method (stl, classical; x13 and tramoseats with pymetrix-seasonal), the totals it adds
      into, and `minus` for one that is subtracted (imports):
      `imports: indicator=customs_imports deflator=import_prices seasonal=stl minus`. It also says how volumes are
      chain-linked: by the *annual overlap* (Example 8.6; the quarters add up to the annual chain-linked volume) or the
      *one-quarter overlap* (Example 8.7; smoother from the fourth quarter to the first), to which reference year,
      whether totals are seasonally adjusted directly, indirectly (from their adjusted components) or both, and whether
      the components of a total are *reconciled* with an independent quarterly estimate of it (its control total):
      two-step (each benchmarked, then balanced so each value moves by about the same percentage; Examples 6.7 and
      6.8) or multivariate Denton in one step (Example 6.6; the indicators must be on the scale of the values);
    - Compile → QNA compilation… compiles the round on the data: the current-price values, chain-linked volumes and
      implicit deflators of every aggregate and total. Tick *Flash estimate* for a round made before every
      indicator is in: a missing last quarter is extrapolated at the indicator's growth of the year before. For a
      round that reconciles, give *Control totals*: a dataset with a column named after each total to meet;
    - Compile → QNA revisions… makes the revisions triangle of successive rounds (each with its release date), and
      the mean revision and mean absolute revision of the second estimate, the estimate a year later and the latest
      against the first (the Manual's Examples 12.1 and 12.2), and each flash estimate against the release after it.

    **Chain-linked volumes do not add up.** A total's chain-linked volume is not the sum of its components' except in
    the reference year and the year after; the *Discrepancy* view shows the components' sum less the total, as the
    Manual's Example 8.6 prints it, and contributions to growth are computed so that they add up to the total's change.

    **The result** has these views: *Summary*; *Levels* (each total's current prices, volume and deflator);
    *Growth* (quarter on quarter and on a year before); *Contributions* to the total's change (stacked bars, and a
    table); *Discrepancy*; *Benchmarking* (each year's annual value, quarterly sum and benchmark-to-indicator ratio); *Reconciliation* (what reconciling
    changed in each component, when the round reconciles);
    *Seasonal adjustment* (each total adjusted directly and indirectly, side by side) and *Residual seasonality* (an F
    test for seasonality left in each adjusted total's changes, as Eurostat's guidelines ask for an indirectly
    adjusted total). The revisions have the *Revision triangle* (a row per release), a heat map by estimate, the
    *Revisions indicators* and the *Flash estimates*.

    **In Python:**
    ```
    from pymetrix import Dataset
    from pymetrix_official_stats import compile_qna, qna_revisions
    from pymetrix_official_stats.datasets import example_qna_round
    annual, quarterly = Dataset.example("qna_annual_example"), Dataset.example("qna_quarterly_example")
    qna = compile_qna(example_qna_round(), annual, quarterly, release="2026-02-15")
    qna.levels(); qna.contributions("GDP"); qna.direct_indirect("GDP")
    ```

    **Benchmarking methods:** proportional Denton (the default; the Manual's Example 6.2) or Cholette-Dagum
    (`cholette-dagum`: proportional, with an AR(1) error whose parameter is the Manual's 0.84 for quarterly data, fixed
    rather than estimated, and the historical BI ratio as the bias; Example 6.3), and the regression methods of core's
    Temporal disaggregation (Chow-Lin, Fernández, Litterman).

    **Not yet.** Contributions for the one-quarter overlap, reconciling components that add into two totals with
    controls at once, and a QNA release template's revision policy text.
    """, REFERENCES, ())


_CHAIN = {"Annual overlap (quarters add up to the year)": "annual-overlap",
          "One-quarter overlap (smoother across years)": "one-quarter-overlap"}
_DEFLATORS = {"Price indices (any reference period)": "index",
              "Previous year's average = 100": "previous-year"}
_TOTALS = {"Directly and indirectly": "both", "Directly (the total adjusted)": "direct",
           "Indirectly (the sum of adjusted components)": "indirect"}
_RECONCILE = {"None": "none", "Two-step: benchmark, then balance (Examples 6.7 and 6.8)": "two-step",
              "Multivariate Denton, in one step (Example 6.6)": "denton"}
_MEASURES = {"Change on the quarter before (%)": "growth", "Change on a year before (%)": "growth-year",
             "Level": "level"}
_PRICES = {"Volume (chain-linked)": "volume", "Current prices": "current", "Deflator": "deflator"}
EXAMPLE_AGGREGATES = ("consumption: indicator=retail_sales deflator=cpi seasonal=stl\n"
                      "government: indicator=public_employment deflator=government_prices volume\n"
                      "investment: indicator=construction deflator=capital_prices seasonal=stl\n"
                      "exports: indicator=customs_exports deflator=export_prices seasonal=stl\n"
                      "imports: indicator=customs_imports deflator=import_prices seasonal=stl minus")


@api("officialstats:qna_round")
def qna_round(aggregates: str, *, aggregation: str = "total", chain: str = "annual-overlap", reference: int | None = None,
              deflators: str = "index", totals: str = "both", total_seasonal: str = "", name: str = "",
              reconcile: str = "none") -> QNARound:
    """A QNA round from its aggregates written as text (the QNA round dialog's call): ``parse_qna_aggregates``, each
    aggregate that names no total adding into ``aggregation``, then ``QNARound``."""
    return QNARound(parse_qna_aggregates(aggregates), chain=chain, reference=reference, deflators=deflators,
                    totals=totals, total_seasonal=total_seasonal, name=name, aggregation=aggregation.strip() or "total",
                    reconcile=reconcile)


def _names(text: str) -> tuple[str, ...]:
    return tuple(c for c in (s.strip() for s in re.split(r"[,;\s]+", text or "")) if c)


def _run(self: Command, session: Session) -> Any:
    return self.to_call().run(session)


def _code(self: Command) -> str:
    return self.to_call().to_code()


with plugin_context(PLUGIN):
    @command(menu="Compile/QNA round...", id="officialstats:qna_round_dialog")
    @dataclass(frozen=True)
    class DefineQNARound(Command):
        """Say what a quarterly national accounts round does with each aggregate: indicator, benchmarking, deflator,
        seasonal adjustment and the totals it adds into.

        Write one aggregate a line: its name, a colon, then its settings. indicator=, annual= and deflator= name the
        columns of the indicators, the annual data and the deflators (the aggregate's name when left out); a
        benchmarking method (denton, the default; cholette-dagum; chow-lin, fernandez, litterman; none); volume for an indicator that
        moves like the volume rather than the value; seasonal= a seasonal-adjustment method; total= the totals it adds
        into; minus for an aggregate that is subtracted, as imports are. Then compile the round on the data with
        Compile → QNA compilation….
        """

        dialog_title: ClassVar[str] = "Define a quarterly national accounts round"
        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("quarterly-national-accounts",)
        example: ClassVar[str] = """
            from pymetrix_official_stats import QNAAggregate, QNARound

            round = QNARound([QNAAggregate("consumption", indicator="retail_sales", deflator="cpi", seasonal="stl"),
                              QNAAggregate("imports", indicator="customs_imports", deflator="import_prices", sign=-1)],
                             aggregation="GDP", chain="annual-overlap")
            round.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the aggregates, how each total adds up, the benchmarking, deflators, chain-linking and seasonal adjustment"),
            ("Aggregates", "each aggregate's indicator, annual and deflator columns, benchmarking, seasonal adjustment and totals"),
        )

        aggregates: Annotated[str, Widget("multiline", label="Aggregates and their indicators",
                                          help="one a line: name: indicator=column deflator=column [method] [volume] "
                                               "[seasonal=stl] [total=GDP] [minus]")] = EXAMPLE_AGGREGATES
        aggregation: Annotated[str, Widget("text", label="Total", help="the total the aggregates add into when a line "
                                                                       "names none, e.g. GDP")] = "GDP"
        chain: Annotated[Literal["Annual overlap (quarters add up to the year)", "One-quarter overlap (smoother across years)"],
                         Widget("choice", label="Chain-linking", group="Volumes",
                                help="how each year's volumes at the previous year's prices are linked (QNA Manual 2017, "
                                     "Examples 8.6 and 8.7)")] = "Annual overlap (quarters add up to the year)"
        reference: Annotated[int | None, Widget("number", label="Reference year", group="Volumes", min=1900, max=2200,
                                                help="the year whose chain-linked volume equals its current-price value; "
                                                     "empty = the first complete year")] = None
        deflators: Annotated[Literal["Price indices (any reference period)", "Previous year's average = 100"],
                             Widget("choice", label="Deflator basis", group="Volumes",
                                    help="continuous price indices, or each year's quarters on the previous year's "
                                         "average = 100 (as the Manual's Example 8.2 gives them)")] = "Price indices (any reference period)"
        totals: Annotated[Literal["Directly and indirectly", "Directly (the total adjusted)",
                                  "Indirectly (the sum of adjusted components)"],
                          Widget("choice", label="Adjust the totals", group="Seasonal adjustment", advanced=True,
                                 help="when aggregates are seasonally adjusted: adjust each total itself, build it from "
                                      "its adjusted components, or both, to compare")] = "Directly and indirectly"
        total_seasonal: Annotated[str, Widget("text", label="Method for the totals", group="Seasonal adjustment", advanced=True,
                                              help="the method a total is adjusted directly by, e.g. stl or x13 (empty = "
                                                   "the first adjusted aggregate's)")] = ""
        reconcile: Annotated[Literal["None", "Two-step: benchmark, then balance (Examples 6.7 and 6.8)",
                                     "Multivariate Denton, in one step (Example 6.6)"],
                             Widget("choice", label="Reconcile with control totals", group="Reconciliation", advanced=True,
                                    help="make the components of a total add up to an independent quarterly estimate of "
                                         "it (the compilation's control totals) while keeping their annual values; "
                                         "two-step moves each value by about the same percentage; multivariate Denton "
                                         "needs indicators on the scale of the values")] = "None"
        title: Annotated[str, Widget("text", label="Round name", help="e.g. expenditure GDP")] = ""
        name: str = "qna_spec"

        def validate(self, session: Session) -> list[str]:
            try:
                parse_qna_aggregates(self.aggregates)
            except SpecificationError as exc:
                return [str(exc)]
            return []

        def to_call(self) -> Any:
            from pymetrix.extension import make_call

            options: dict[str, Any] = {}
            if _CHAIN[self.chain] != "annual-overlap":
                options["chain"] = _CHAIN[self.chain]
            if self.reference is not None:
                options["reference"] = int(self.reference)
            if _DEFLATORS[self.deflators] != "index":
                options["deflators"] = _DEFLATORS[self.deflators]
            if _TOTALS[self.totals] != "both":
                options["totals"] = _TOTALS[self.totals]
            if self.total_seasonal.strip():
                options["total_seasonal"] = self.total_seasonal.strip()
            if self.title.strip():
                options["name"] = self.title.strip()
            if _RECONCILE[self.reconcile] != "none":
                options["reconcile"] = _RECONCILE[self.reconcile]
            return make_call("officialstats:qna_round", output=self.name, recorded_by=self.command_id,
                             aggregates=self.aggregates.strip(), aggregation=self.aggregation.strip() or "total", **options)

        run = _run
        to_code = _code

    @command(menu="Compile/QNA compilation...", id="officialstats:compile_qna_dialog")
    @dataclass(frozen=True)
    class CompileQNA(Command):
        """Compile quarterly national accounts: benchmark each indicator to the annual data, deflate, chain-link,
        add up the totals and seasonally adjust, as the round says.

        Each aggregate's indicator is benchmarked to its annual current-price values (quarters after the last annual
        value are extrapolated), divided by its price index for its volume at the previous year's prices, and
        chain-linked; a total is the sum of its components at current prices and is chain-linked from them, so its
        deflator is implicit. A flash estimate may lack an indicator's last quarter: it is extrapolated at the
        indicator's growth of the year before. The window shows the levels, growth, contributions to growth, the chain
        discrepancy, the benchmarking and the seasonal adjustment.
        """

        dialog_title: ClassVar[str] = "Compile quarterly national accounts"
        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("quarterly-national-accounts",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_official_stats import compile_qna
            from pymetrix_official_stats.datasets import example_qna_round

            annual, quarterly = Dataset.example("qna_annual_example"), Dataset.example("qna_quarterly_example")
            qna = compile_qna(example_qna_round(), annual, quarterly, release="2026-02-15")
            qna.contributions("GDP")
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the release, the steps, and each total's latest level, growth and chain discrepancy"),
            ("Levels", "each total's current prices, chain-linked volume and implicit deflator"),
            ("Growth", "every aggregate's and total's volume change on the quarter before and a year before"),
            ("Contributions", "each aggregate's contribution to the total's volume change, adding up to it"),
            ("Discrepancy", "the chain-linked components' sum less the chain-linked total"),
            ("Seasonal adjustment", "each total adjusted directly and indirectly, and seasonality left in each"),
        )

        round: Annotated[str, Widget("object", label="QNA round", source="QNARound",
                                     help="what to do with each aggregate (Compile → QNA round…)")] = "qna_spec"
        annual: Annotated[str, Widget("object", label="Annual data", source="Dataset",
                                      help="annual current-price values, a column per aggregate")] = "qna_annual"
        indicators: Annotated[str, Widget("object", label="Quarterly indicators", source="Dataset",
                                          help="the quarterly indicators, a column each (and the deflators, unless "
                                               "given below)")] = "qna_quarterly"
        deflators: Annotated[str, Widget("object", label="Deflator series", source="Dataset", advanced=True,
                                         help="quarterly price indices, a column each (empty = in the indicators' "
                                              "dataset)")] = ""
        release: Annotated[str, Widget("text", label="Release date", help="the day the round is published, e.g. "
                                                                          "2026-03-15 (for the revisions triangle)")] = ""
        controls: Annotated[str, Widget("object", label="Control totals", source="Dataset", advanced=True, empty="none",
                                        help="when the round reconciles: quarterly current-price values of its totals, "
                                             "a column named after each (e.g. GDP)")] = ""
        flash: Annotated[bool, Widget("checkbox", label="Flash estimate",
                                      help="an early round: an indicator that stops before the last quarter is "
                                           "extrapolated")] = False
        name: str = "qna"

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            options: dict[str, Any] = {}
            if self.deflators:
                options["deflators"] = Ref(self.deflators)
            if self.release.strip():
                options["release"] = self.release.strip()
            if self.flash:
                options["flash"] = True
            if self.controls:
                options["controls"] = Ref(self.controls)
            return make_call("officialstats:compile_qna", output=self.name, recorded_by=self.command_id,
                             round=Ref(self.round), annual=Ref(self.annual), indicators=Ref(self.indicators),
                             name=self.name, **options)

        run = _run
        to_code = _code

    @command(menu="Compile/QNA revisions...", id="officialstats:qna_revisions_dialog")
    @dataclass(frozen=True)
    class CompareQNARounds(Command):
        """Compare successive quarterly national accounts rounds: the revisions triangle, the mean and mean absolute
        revisions, and the flash estimates against the release after them.

        Name the rounds (results of Compile → QNA compilation…, each with its release date), in any order: they are
        ordered by release. The triangle has a row per release and a column per quarter, as the QNA Manual's Example
        12.1. A revision is a later estimate less the first; the indicators compare the second estimate, the estimate
        a year after the first and the latest with the first (Example 12.2).
        """

        dialog_title: ClassVar[str] = "Revisions of quarterly national accounts"
        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("quarterly-national-accounts",)
        example: ClassVar[str] = """
            import pandas as pd
            from pymetrix_official_stats import qna_revisions

            published = {"2025-06-15": pd.Series([0.5], index=["2025Q1"]),
                         "2025-09-15": pd.Series([0.6, 0.3], index=["2025Q1", "2025Q2"]),
                         "2025-12-15": pd.Series([0.4, 0.4, 0.7], index=["2025Q1", "2025Q2", "2025Q3"])}
            revisions = qna_revisions(published)
            revisions.triangle(); revisions.indicators()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the releases, quarters and the mean and mean absolute revisions"),
            ("Revision triangle", "a row per release, a column per quarter (the QNA Manual's Example 12.1)"),
            ("Revisions indicators", "mean revision, mean absolute revision, standard deviation and range (Example 12.2)"),
            ("Flash estimates", "each flash estimate against the release after it"),
        )

        rounds: Annotated[str, Widget("text", label="QNA rounds to compare", help="the QNA results to compare, comma separated, e.g. "
                                                                   "qna_2025q4, qna_2026q1")] = ""
        series: Annotated[str, Widget("text", label="Series", help="an aggregate or total, e.g. GDP (empty = the first "
                                                                   "total)")] = ""
        measure: Annotated[Literal["Change on the quarter before (%)", "Change on a year before (%)", "Level"],
                           Widget("choice", label="Compare", help="what is compared across releases")] = "Change on the quarter before (%)"
        prices: Annotated[Literal["Volume (chain-linked)", "Current prices", "Deflator"],
                          Widget("choice", label="Prices", help="the series' volume, current-price value or "
                                                                "deflator")] = "Volume (chain-linked)"
        adjusted: Annotated[bool, Widget("checkbox", label="Seasonally adjusted",
                                         help="the adjusted series (a total adjusted indirectly)")] = False
        name: str = "qna_revisions"

        def validate(self, session: Session) -> list[str]:
            return [] if len(_names(self.rounds)) >= 2 else ["name two rounds or more"]

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            options: dict[str, Any] = {}
            if self.series.strip():
                options["series"] = self.series.strip()
            if _MEASURES[self.measure] != "growth":
                options["measure"] = _MEASURES[self.measure]
            if _PRICES[self.prices] != "volume":
                options["prices"] = _PRICES[self.prices]
            if self.adjusted:
                options["adjusted"] = True
            return make_call("officialstats:qna_revisions", output=self.name, recorded_by=self.command_id,
                             rounds=tuple(Ref(n) for n in _names(self.rounds)), name=self.name, **options)

        run = _run
        to_code = _code


# views -----------------------------------------------------------------------------------------------------------------------

def _flat(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [": ".join(str(c) for c in col) for col in out.columns]
    out.index = [str(i) for i in out.index]
    return out


def _table(frame: pd.DataFrame, title: str, decimals: int = 3) -> Any:
    from pymetrix.extension import frame_table

    return frame_table(_flat(frame).round(decimals), title)


def _graphs(title: str, make: Any) -> list[Any]:
    from pymetrix.extension import figure_views

    return [(title, f) for _, f in figure_views(make)]


def _provenance(obj: Any) -> list[Any]:
    prov = getattr(obj, "provenance", None)
    return [("Provenance", prov.table())] if prov is not None else []


def _round_views(obj: QNARound) -> list[Any]:
    return [("Summary", obj.summary()), ("Aggregates", _table(obj.table(), "The round's aggregates")), *_provenance(obj)]


def _result_views(obj: QNAResult) -> list[Any]:
    out: list[Any] = [("Summary", obj.summary()),
                      ("Levels", _table(obj.levels(), "Each total's current prices, chain-linked volume (reference year "
                                                      f"{obj.reference}) and implicit deflator", 2))]
    out += _graphs("Graph", obj.plot)
    growth = pd.concat({"on the quarter before": obj.growth(), "on a year before": obj.growth(over=4)}, axis=1)
    out.append(("Growth", _table(growth, "Volume changes, per cent", 2)))
    if obj.round.chain == "annual-overlap":
        out += _graphs("Contributions", obj.plot_contributions)
        tables = [obj.contributions(t) for t in obj.totals]
        both = pd.concat({t: c for t, c in zip(obj.totals, tables)}, axis=1) if len(tables) > 1 else tables[0]
        out.append(("Contributions table", _table(both, "Contributions to the volume change on the quarter before, "
                                                        "percentage points (the totals' changes in per cent)", 2)))
    out += [("Discrepancy", _table(obj.discrepancy, "Chain discrepancy: the chain-linked components' sum less the "
                                                    "chain-linked total (they add up only in the reference year and the "
                                                    "year after)", 2)),
            ("Current prices", _table(obj.current, "Current prices", 2)),
            ("Volumes", _table(obj.volume, f"Chain-linked volumes, reference year {obj.reference}", 2)),
            ("Deflators", _table(obj.deflator, "Implicit deflators (current prices over volume, times 100)", 2)),
            ("Annual", _table(pd.concat({"current prices": obj.annual("current"), "volume": obj.annual("volume")}, axis=1),
                              "The complete years: sums of the quarters", 2)),
            ("Benchmarking", _table(obj.benchmarks, "Each aggregate's annual value, the benchmarked quarters' sum and "
                                                    "the annual benchmark-to-indicator ratio", 4))]
    for t, rec in obj.reconciliation.items():
        out.append((f"Reconciliation ({t})" if len(obj.reconciliation) > 1 else "Reconciliation",
                    _table(rec.adjustments * pd.Series({a.name: a.sign for a in obj.round.components(t)}),
                           f"What reconciling to {t}'s control changed in each component, current prices "
                           f"({obj.round.reconcile})", 3)))
    if obj.adjusted:
        parts = {t: obj.direct_indirect(t) for t in obj.totals}
        frame = pd.concat(parts, axis=1) if len(parts) > 1 else next(iter(parts.values()))
        out.append(("Seasonal adjustment", _table(frame, "Totals' volumes adjusted directly and indirectly", 2)))
        out.append(("Residual seasonality", _table(obj.residual_seasonality(),
                                                   "Seasonality left in the quarter-on-quarter changes: an F test of "
                                                   "quarter dummies (small p-value: seasonality left)", 4)))
        out.append(("Adjusted volumes", _table(obj.adjusted["volume"], "Seasonally adjusted chain-linked volumes", 2)))
    return [*out, *_provenance(obj)]


def _revisions_views(obj: QNARevisions) -> list[Any]:
    out: list[Any] = [("Summary", obj.summary()),
                      ("Revision triangle", _table(obj.triangle(), f"{obj.series} by release (rows) and quarter "
                                                                   "(columns): the real-time database", 3))]
    out += _graphs("Revisions by estimate", obj.plot)
    out += [("By estimate", _table(obj.by_release(), "Each quarter's first, second... estimate", 3)),
            ("Revisions", _table(obj.revisions(), "Each estimate against the first (later less first)", 3)),
            ("Revisions indicators", _table(obj.indicators(), "Mean revision, mean absolute revision, standard "
                                                              "deviation and range of revisions", 3))]
    flash = obj.flash()
    if len(flash):
        out.append(("Flash estimates", _table(flash.set_index("flash release"), "Each flash estimate against the "
                                                                                "release after it", 3)))
    return [*out, *_provenance(obj)]


register_view(QNARound, _round_views, plugin=PLUGIN)
register_view(QNAResult, _result_views, plugin=PLUGIN)
register_view(QNARevisions, _revisions_views, plugin=PLUGIN)

DIALOGS = ("DefineQNARound", "CompileQNA", "CompareQNARounds")

__all__ = ["DIALOGS", "EXAMPLE_AGGREGATES", "CompareQNARounds", "CompileQNA", "DefineQNARound", "qna_round"]
