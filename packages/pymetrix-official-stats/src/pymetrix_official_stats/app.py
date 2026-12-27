"""The official-statistics plugin in the app: the help topic, the recorded calls the dialogs write, the dialogs (the
Compile menu: Classification, Weights, Price index, Link price indices; the QNA dialogs are in ``qna_app``), the
results' views, the Official statistics workspace and menu, and the CPI and QNA release report templates; all through
the extension API.

Every input is an object in the session (a dataset loaded from a file, or an earlier step's result), so a project
holds what each step read and replays it without reading files again."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

import pandas as pd
from pymetrix.errors import SpecificationError
from pymetrix.extension import Command, Widget, add_help_topic, api, command, plugin_context, register, register_view

from . import PLUGIN
from .classification import Classification
from .elementary import ELEMENTARY_FORMULAS, IMPUTATIONS, ElementaryAggregate
from .priceindex import PriceIndex, price_index
from .quality import FALLBACKS as QUALITY_FALLBACKS
from .quality import QUALITY_METHODS, QualityAdjustment
from .spec import PriceIndexSpec
from .weights import WeightSet

if TYPE_CHECKING:
    from pymetrix.commands import Session

REFERENCES = (
    "ILO, IMF, OECD, Eurostat, UNECE and World Bank (2020). Consumer Price Index Manual: Concepts and Methods. "
    "International Monetary Fund.",
    "Eurostat (2024). Harmonised Index of Consumer Prices (HICP) Methodological Manual, 2024 edition. Publications "
    "Office of the European Union.",
)

add_help_topic("price-index-compilation", "Compiling a consumer price index (pymetrix-official-stats)", """
    The pymetrix-official-stats plugin compiles a consumer price index from price quotes, as a statistics office
    does: elementary aggregates from the prices of the products in each, then the higher levels of the
    classification by expenditure weights. Install it with `pip install "pymetrix[official-stats]"` (in a clone,
    `pip install -e packages/pymetrix-official-stats`).

    **PyMetrix's implementation.** The methods follow the ILO/IMF *Consumer Price Index Manual* (2020) and, with the
    HICP rule set, Eurostat's *HICP Methodological Manual* (2024), reimplemented from the documents. Results say so;
    none is an ILO, IMF or Eurostat product.

    **The inputs**, each a dataset in the session (File → Load data…, or File → Examples → Load example data… for the
    `cpi_classification_example`, `cpi_weights_example` and `cpi_quotes_example` of a fictional country):
    - a *classification*: a table with a `code` column, and optionally `label` and `parent`. Without a parent
      column, a code's parent is the longest other code it starts with (`01.1` is under `01`). Keep codes as text
      in the file: `01` read as a number loses its zero.
    - *weights*: a table of `code` and `weight` (expenditure, any units) at the elementary aggregates, with the
      period they describe (the weight reference period: the survey year).
    - *price quotes*: one row per product and period, with columns `period`, `aggregate` (an elementary
      aggregate's code), `product` and `price`, and optionally `stratum` (an outlet type or region). A replacement
      product's rows name the product it replaces (gone for good) in a `replaces` column, and may name a method for
      it in a `quality` column; the explicit methods read `size`, `option_value` and the hedonic characteristics
      from columns of those names.

    **The steps**, each a recorded step in the Compile menu:
    - Compile → Classification… reads the classification;
    - Compile → Weights… reads a weight set and, for a Lowe index, price-updates it to the price reference period
      with an earlier index or the elementary indices (the Manual's Table 9.2);
    - Compile → Quality adjustment… says how replacements are linked in: implicitly by the *overlap* (the two
      products' prices when both were sold), *bridged overlap* (the replaced product's price imputed by the
      aggregate's mean change), *class mean* (by the change of comparable or explicitly adjusted replacements),
      as *comparable*, or *linked to show no change* (which the Manual advises against); or explicitly by an
      *option cost*, the *quantity* (ratio of sizes) or a *hedonic* regression of log price on characteristics, from
      a fitted equation or fitted on a table of products or on the quotes themselves (the Manual's chapter 6);
    - Compile → Price index… compiles the index: the elementary formula (Jevons by default, Dutot, Carli,
      Laspeyres, geometric Laspeyres; chained month to month or direct), the imputation of missing prices (the mean
      change of the aggregate's other prices; of all prices; carried forward; or left out), seasonal items (in the
      basket part of the year) and regulated prices, strata and their weights, and the higher-level aggregation:
      *Lowe* (the weight period's quantities at the price reference period's prices: price-updated weights) or
      *Young* (the weight period's expenditure shares as they are);
    - Compile → Link price indices… links a re-weighted index onto an earlier one at the link month;
    - Compile → Write SDMX… writes the index as SDMX for transmission (below).
    Different settings for some aggregates go in *Settings by aggregate*, one aggregate a line or separated by
    semicolons: `01.1.3: carli direct seasonal; 07.1.2: regulated carry-forward max=6; 01.1.2: urban=60 rural=40`;
    `replace=bridged-overlap` (or another method) changes how an aggregate's replacements are linked in.

    **Rule sets.** A rule set claims a standard and refuses the choices it excludes, citing the page:
    `cpi-manual-2020` (no chained Carli; prices carried forward only for regulated prices; no linking a replacement
    in to show no change) and `hicp-2024` (no Carli or weighted arithmetic form, estimated prices for two months at
    most except for seasonal items, after which the result reports a replacement due until one is linked in, linked
    in December, Laspeyres-type aggregation).

    **The result**, a price index, has these views:
    - *Summary*: the standard claimed, the formulas, the reference periods, the prices used and imputed, the latest
      changes;
    - *Index tree*: the classification with each code's index, weight, monthly and 12-month change, contribution and
      the share of prices imputed;
    - *Contributions*: each division's contribution to the 12-month change, period by period, as stacked bars with the
      all-items change as a line (they add up to it, across a link too);
    - *Elementary aggregates*: each aggregate's formula and settings and the counts of prices priced, matched,
      imputed and left out, of replacements linked in and quality-adjusted, and of replacements due;
    - *Replacements*: the replacements by aggregate and method. Counts, never prices or products: no quote reaches
      a result, its provenance or a message.

    **In Python:**
    ```
    from pymetrix import Dataset
    from pymetrix_official_stats import PriceIndexSpec, price_index
    from pymetrix_official_stats.datasets import example_classification, example_weights
    spec = PriceIndexSpec(example_classification(), aggregation="young", rules="cpi-manual-2020")
    cpi = price_index(spec, Dataset.example("cpi_quotes_example"), example_weights())
    cpi.tree(); cpi.contributions("2026-12", over=12); cpi.plot_contributions()
    ```

    **SDMX output.** Compile → Write SDMX… writes a compiled index (or a dataset with a column per code) for
    transmission. It needs the plugin's `[sdmx]` extra (`pip install "pymetrix-official-stats[sdmx]"`, which brings
    pysdmx); without it the dialog says so and writes nothing. Give the office's own structure message (SDMX-ML or
    SDMX-JSON, with the data structure and its code lists; pymetrix never makes one up), the dimension the table's
    columns are codes of (COMMODITY), the other dimensions' values as `ID=code` (`FREQ=M, GEO_PICT=FJ,
    INDICATOR=IDX`), any codes that differ from the code list's (`all=_T`), the format (SDMX-CSV 1.0 or 2.0, SDMX-ML
    2.1 or 3.0) and the file. The data are checked against the structure first (codes in their code lists, mandatory
    values, numbers, periods against the frequency, duplicate keys): each problem is listed and nothing is written
    until it is fixed. Content constraints are not checked, and nothing is sent to a registry. The step writes a
    file, so opening a project does not run it again: it is kept as held until you run it. In Python,
    `pymetrix_official_stats.sdmx` has the same steps: `read_structure`, `sdmx_frame`, `validate` and `write_sdmx`.

    **Not yet.** The seasonal-item methods (the Manual's chapter 11), and the recorded-output checks against other
    implementations, come next.
    """, REFERENCES, ())


# the recorded calls the dialogs write ----------------------------------------------------------------------------------------

def _table(data: Any) -> pd.DataFrame:
    """A dataset's rows as a table with its axes as columns (a classification or weight file, loaded)."""
    frame = getattr(data, "frame", None)
    if not isinstance(frame, pd.DataFrame):
        raise SpecificationError(f"a dataset (a table loaded with File → Load data…), not {type(data).__name__}")
    if all(n is None for n in frame.index.names):
        return frame.reset_index(drop=True)
    return frame.reset_index()


def _codes(text: str) -> tuple[str, ...]:
    return tuple(c for c in (s.strip() for s in re.split(r"[,;\s]+", text or "")) if c)


@api("officialstats:classification")
def classification(data: Any, *, code: str = "code", label: str = "label", parent: str = "", name: str = "",
                   level_names: tuple[str, ...] = ()) -> Classification:
    """A classification from a dataset's ``code`` column, with its ``label`` and ``parent`` columns when it has
    them (the Classification dialog's call): ``Classification.read`` on the dataset's rows."""
    frame = _table(data)
    return Classification.read(frame, code=code, label=label or None, parent=parent or None, name=name,
                               level_names=tuple(level_names))


@api("officialstats:weight_set")
def weight_set(data: Any, *, weight_period: str, code: str = "code", weight: str = "weight", source: str = "",
               prices: Any = None, price_reference: str = "") -> WeightSet:
    """A weight set from a dataset's ``code`` and ``weight`` columns, describing ``weight_period`` (the Weights
    dialog's call), price-updated to ``price_reference`` by ``prices`` (a price index, or a dataset of prices or
    indices with a column per code) when both are given."""
    out = WeightSet.read(_table(data), code=code, weight=weight, weight_period=weight_period, source=source)
    if price_reference.strip() or prices is not None:
        if prices is None or not price_reference.strip():
            raise SpecificationError("to price-update the weights, give both the prices and the price reference period")
        frame = prices if isinstance(prices, PriceIndex) else getattr(prices, "frame", prices)
        out = out.price_updated(frame, to=price_reference.strip())
    return out


_TOKEN = re.compile(r"^(?P<key>[\w.-]+)=(?P<value>[^\s]+)$")


def parse_aggregates(text: str, default: ElementaryAggregate | None = None) -> tuple[ElementaryAggregate, ...]:
    """Settings by aggregate written as text, as the Price index dialog takes them: ``code: word word ...``, one
    aggregate a line or separated by semicolons. Words: a formula (``ELEMENTARY_FORMULAS``), ``direct`` or
    ``chained``, an imputation (``IMPUTATIONS``), ``seasonal``, ``regulated``, ``max=<periods>`` (how long an imputed
    price may be used), ``fallback=<rule>`` (``FALLBACKS``), ``replace=<method>`` (how replacements are linked in,
    ``QUALITY_METHODS``) and ``<stratum>=<weight>``. What a line does not say is the default aggregate's, its
    seasonal and regulated marks and its quality adjustment included."""
    base = default or ElementaryAggregate()
    out = []
    for part in (p.strip() for p in re.split(r"[;\n]+", text or "")):
        if not part:
            continue
        if ":" not in part:
            raise SpecificationError(f"write each aggregate's settings as 'code: words', not {part!r}")
        code, words = (s.strip() for s in part.split(":", 1))
        fields: dict[str, Any] = {"formula": base.formula, "chained": base.chained, "imputation": base.imputation,
                                  "fallback": base.fallback, "max_imputed": base.max_imputed, "seasonal": base.seasonal,
                                  "regulated": base.regulated, "strata": dict(base.strata), "quality": base.quality}
        strata: dict[str, float] = {}
        for word in words.split():
            low = word.lower()
            match = _TOKEN.match(word)
            if low in ELEMENTARY_FORMULAS:
                fields["formula"] = low
            elif low in ("direct", "chained"):
                fields["chained"] = low == "chained"
            elif low in IMPUTATIONS:
                fields["imputation"] = low
            elif low in ("seasonal", "regulated"):
                fields[low] = True
            elif match and match["key"].lower() == "max":
                fields["max_imputed"] = _whole(match["value"], f"{code}: max")
            elif match and match["key"].lower() == "fallback":
                fields["fallback"] = match["value"].lower()
            elif match and match["key"].lower() == "replace":
                method = match["value"].lower()
                if method not in QUALITY_METHODS:
                    raise SpecificationError(f"{code}: replace= is one of {', '.join(QUALITY_METHODS)}, not {method!r}")
                fields["quality"] = replace(fields["quality"], method=method)
            elif match:
                strata[match["key"]] = _positive(match["value"], f"{code}: {match['key']}")
            else:
                raise SpecificationError(f"{code}: {word!r} is not a setting (a formula, direct or chained, an imputation, "
                                         "seasonal, regulated, max=, fallback=, replace= or stratum=weight)")
        if strata:
            fields["strata"] = strata
        out.append(ElementaryAggregate(code, **fields))
    return tuple(out)


def _whole(text: str, what: str) -> int:
    try:
        value = int(text)
    except ValueError as exc:
        raise SpecificationError(f"{what} is a whole number of periods, not {text!r}") from exc
    if value < 0:
        raise SpecificationError(f"{what} is 0 or more")
    return value


def _positive(text: str, what: str) -> float:
    try:
        value = float(text)
    except ValueError as exc:
        raise SpecificationError(f"{what} is a positive number, not {text!r}") from exc
    if not value > 0:
        raise SpecificationError(f"{what} is a positive number")
    return value


def _strata(text: str) -> dict[str, float]:
    out = {}
    for word in (w for w in re.split(r"[,;\s]+", text or "") if w):
        match = _TOKEN.match(word)
        if not match:
            raise SpecificationError(f"write the strata as name=weight, not {word!r}")
        out[match["key"]] = _positive(match["value"], f"stratum {match['key']}")
    return out


@api("officialstats:compile_price_index")
def compile_price_index(prices: Any, classification: Classification, weights: WeightSet, *, formula: str = "jevons",
                        chained: bool = True, imputation: str = "class-mean", fallback: str = "higher-level",
                        max_imputed: int | None = None, strata: str = "", seasonal: tuple[str, ...] = (),
                        regulated: tuple[str, ...] = (), aggregates: str = "", aggregation: str = "lowe",
                        link_month: int | None = None, price_reference: str = "", index_reference: str = "",
                        rules: str = "", quality: QualityAdjustment | None = None, name: str = "") -> PriceIndex:
    """Compile a price index from price quotes (the Price index dialog's call): a ``PriceIndexSpec`` built from the
    settings, every elementary aggregate by ``formula`` and the rest unless ``aggregates`` says otherwise (see
    ``parse_aggregates``), ``seasonal`` and ``regulated`` naming aggregates, replacements linked in by ``quality``
    (a ``QualityAdjustment``; the overlap method by default), then ``price_index``."""
    if quality is not None and not isinstance(quality, QualityAdjustment):
        raise SpecificationError(f"quality is a quality adjustment (Compile → Quality adjustment…), not {type(quality).__name__}")
    default = ElementaryAggregate(formula=formula, chained=chained, imputation=imputation, fallback=fallback,  # type: ignore[arg-type]
                                  max_imputed=max_imputed, strata=_strata(strata), quality=quality or QualityAdjustment())
    named = {ea.code: ea for ea in parse_aggregates(aggregates, default)}
    for code in seasonal:
        named[code] = _with(named.get(code), default, code, seasonal=True)
    for code in regulated:
        named[code] = _with(named.get(code), default, code, regulated=True)
    spec = PriceIndexSpec(classification, aggregates=tuple(named.values()), default=default, aggregation=aggregation,  # type: ignore[arg-type]
                          link_month=link_month or None, price_reference=price_reference.strip() or None,
                          index_reference=index_reference.strip() or None, rules=rules.strip() or None)
    return price_index(spec, prices=prices, weights=weights, name=name)


def _with(ea: ElementaryAggregate | None, default: ElementaryAggregate, code: str, **changes: Any) -> ElementaryAggregate:
    return replace(ea if ea is not None else replace(default, code=code), **changes)


@api("officialstats:quality_adjustment")
def quality_adjustment(*, method: str = "overlap", fallback: str = "bridged-overlap", size: str = "size",
                       option: str = "option_value", characteristics: tuple[str, ...] = (), equation: Any = None,
                       data: Any = None, price: str = "price", form: str = "log",
                       hedonic: str = "imputation") -> QualityAdjustment:
    """How replacements are linked in (the Quality adjustment dialog's call): a ``QualityAdjustment``. For the hedonic
    method, ``equation`` is a fitted equation, or ``data`` a dataset of products (a row each, with their ``price``
    and ``characteristics``) to fit log price (``form="log"``) or price on, by least squares; with neither, the
    equation is fitted on each aggregate's quotes in the month before a replacement."""
    from .quality import fit_hedonic

    chars = tuple(characteristics)
    if method == "hedonic" and equation is None and data is not None:
        table = _table(data)
        missing = [c for c in (price, *chars) if c not in table.columns]
        if missing:
            raise SpecificationError(f"the hedonic data have no column {', '.join(missing)}")
        if not chars:
            raise SpecificationError("name the characteristics to fit the hedonic equation on")
        equation = fit_hedonic(table.rename(columns={price: "price"}), chars, form)
    return QualityAdjustment(method, fallback, size, option, chars, equation, form, hedonic)  # type: ignore[arg-type]


@api("officialstats:link_price_index")
def link_price_index(old: PriceIndex, new: PriceIndex, *, at: str = "") -> PriceIndex:
    """``new`` (an index on new weights) linked onto ``old`` at ``at`` (the link period; by default the first
    period of ``new``): ``PriceIndex.link``."""
    if not isinstance(old, PriceIndex) or not isinstance(new, PriceIndex):
        raise SpecificationError("link two price indices (results of Compile → Price index…)")
    return old.link(new, at=at.strip() or None)


# the dialogs ---------------------------------------------------------------------------------------------------------------

_FORMULAS = {"Jevons (geometric mean of price relatives)": "jevons", "Dutot (ratio of average prices)": "dutot",
             "Carli (arithmetic mean of price relatives)": "carli", "Laspeyres (weighted, arithmetic)": "laspeyres",
             "Geometric Laspeyres (weighted, geometric)": "geometric_laspeyres"}
_IMPUTE = {"Mean change of the aggregate's other prices": "class-mean", "Mean change of all prices": "overall-mean",
           "Carry the last price forward": "carry-forward", "Leave the product out": "exclude"}
_FALLBACK = {"Move with the level above": "higher-level", "Carry the index forward": "carry-forward",
             "Stop with an error": "error"}
_AGGREGATION = {"Lowe (price-updated weights)": "lowe", "Young (the weight period's shares)": "young",
                "Weighted geometric mean": "geometric"}
_RULES = {"None": "", "CPI Manual 2020": "cpi-manual-2020", "HICP 2024": "hicp-2024"}
_QUALITY = {"Overlap (the prices' difference when both were sold)": "overlap",
            "Bridged overlap (the aggregate's mean price change)": "bridged-overlap",
            "Class mean (the change of comparable or adjusted replacements)": "class-mean",
            "Comparable (no adjustment)": "comparable",
            "Link to show no change (not recommended)": "link-to-show-no-change",
            "Option cost (the option's value added)": "option-cost",
            "Quantity (by the ratio of sizes)": "quantity",
            "Hedonic (a regression on characteristics)": "hedonic"}
_NO_OVERLAP = {"Bridged overlap": "bridged-overlap", "Class mean": "class-mean", "Comparable": "comparable",
               "Link to show no change": "link-to-show-no-change"}
_HEDONIC = {"Predict the replacement's price (imputation)": "imputation",
            "Scale the replaced product's price (adjustment)": "adjustment"}
_FORM = {"Log price": "log", "Price": "linear"}
assert set(_QUALITY.values()) == set(QUALITY_METHODS) and set(_NO_OVERLAP.values()) == set(QUALITY_FALLBACKS)


def _run(self: Command, session: Session) -> Any:
    return self.to_call().run(session)


def _code(self: Command) -> str:
    return self.to_call().to_code()


with plugin_context(PLUGIN):  # the module is imported under it already (register()); stated for the reader
    @command(menu="Compile/Classification...", id="officialstats:classification_dialog")
    @dataclass(frozen=True)
    class ReadClassification(Command):
        """Read a classification: the tree of codes a price index is compiled along (COICOP, or a national version).

        Load the table first (File → Load data…): a code column, and optionally a label and a parent column. Without
        a parent column, each code's parent is the longest other code it starts with, so 01.1 sits under 01. The
        codes at the bottom of the tree are the elementary aggregates: the price quotes name them and the weights
        are given for them.
        """

        dialog_title: ClassVar[str] = "Read a classification"
        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("price-index-compilation",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_official_stats import Classification

            table = Dataset.example("cpi_classification_example")
            coicop = Classification.read(table.frame.reset_index(), level_names=("division", "group", "class"))
            coicop.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the codes by level, the elementary aggregates and the tree's depth"),
            ("Codes", "each code with its label, parent and level"),
        )

        data: Annotated[str, Widget("object", label="Classification table", source="Dataset", help="the classification table, loaded")] = "classification_table"
        code: Annotated[str, Widget("text", label="Code column", help="the column of codes")] = "code"
        label: Annotated[str, Widget("text", label="Label column", help="the column of labels (empty: none)")] = "label"
        parent: Annotated[str, Widget("text", label="Parent column", help="the column of each code's parent (empty: from the codes themselves)")] = ""
        level_names: Annotated[str, Widget("text", label="Names of the levels",
                                           help="the levels' names from the top, comma separated, e.g. division, group, class")] = ""
        title: Annotated[str, Widget("text", label="Classification name", help="e.g. COICOP 2018 (national)")] = ""
        name: str = "coicop"

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            return make_call("officialstats:classification", output=self.name, recorded_by=self.command_id,
                             data=Ref(self.data), code=self.code, label=self.label, parent=self.parent, name=self.title,
                             level_names=tuple(s.strip() for s in self.level_names.split(",") if s.strip()))

        run = _run
        to_code = _code

    @command(menu="Compile/Weights...", id="officialstats:weights_dialog")
    @dataclass(frozen=True)
    class ReadWeights(Command):
        """Read the expenditure weights of the elementary aggregates and, for a Lowe index, price-update them.

        Load the table first (File → Load data…): a code and a weight column, the weights in any units (they are
        normalised). The weight reference period is the period they describe, the household budget survey's year.
        A Lowe index uses the weight period's quantities at the price reference period's prices: give an earlier
        index (or a dataset of prices with a column per code) and the price reference period, and each weight is
        multiplied by its price change between the two (the CPI Manual's Table 9.2). A Young index uses the weights
        as they are.
        """

        dialog_title: ClassVar[str] = "Read expenditure weights"
        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("price-index-compilation",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_official_stats import WeightSet

            table = Dataset.example("cpi_weights_example")
            weights = WeightSet.read(table.frame.reset_index(), weight_period="2023", source="household budget survey 2023")
            weights.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the weight and price reference periods, the source and the total"),
            ("Weights", "each code's weight and, once price-updated, its original weight and price-update factor"),
        )

        data: Annotated[str, Widget("object", label="Weights table", source="Dataset", help="the weights table, loaded")] = "weights_table"
        weight_period: Annotated[str, Widget("text", label="Weight reference period",
                                             help="the period the weights describe, e.g. 2023")] = ""
        code: Annotated[str, Widget("text", label="Code column", help="the column of codes")] = "code"
        weight: Annotated[str, Widget("text", label="Weight column", help="the column of weights")] = "weight"
        source: Annotated[str, Widget("text", label="Source", help="where the weights come from, e.g. household budget survey 2023")] = ""
        prices: Annotated[str, Widget("object", label="Prices for price-updating", source="PriceIndex,Dataset", group="Price-update", advanced=True,
                                      help="an earlier price index, or a dataset of prices or indices with a column per "
                                           "code (empty: not price-updated)")] = ""
        price_reference: Annotated[str, Widget("text", label="Price reference period", group="Price-update", advanced=True,
                                               help="the period the weights are updated to, e.g. 2024-12 (the month "
                                                    "before the index starts)")] = ""
        name: str = "weights"

        def validate(self, session: Session) -> list[str]:
            problems = [] if self.weight_period.strip() else ["give the weight reference period"]
            if bool(self.prices) != bool(self.price_reference.strip()):
                problems.append("to price-update, give both the prices and the price reference period")
            return problems

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            extra = {"prices": Ref(self.prices), "price_reference": self.price_reference.strip()} if self.prices else {}
            return make_call("officialstats:weight_set", output=self.name, recorded_by=self.command_id,
                             data=Ref(self.data), weight_period=self.weight_period.strip(), code=self.code,
                             weight=self.weight, source=self.source, **extra)

        run = _run
        to_code = _code

    @command(menu="Compile/Price index...", id="officialstats:price_index_dialog")
    @dataclass(frozen=True)
    class CompilePriceIndex(Command):
        """Compile a consumer price index from price quotes: elementary aggregates, then the classification's higher
        levels by expenditure weights.

        The quotes are one row per product and period (columns period, aggregate, product, price, and optionally
        stratum). Each elementary aggregate's index is the formula's average of its products' price changes, chained
        month to month or direct from the price reference period; a missing price is imputed, and an aggregate with
        no prices moves with the level above. The higher levels are a Lowe index (price-updated weights) or a Young
        index (the weight period's shares). A rule set refuses the choices its standard excludes. The window shows
        the index tree, the contributions to the 12-month change and what was done to each aggregate's prices.
        """

        dialog_title: ClassVar[str] = "Compile a price index"
        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("price-index-compilation",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_official_stats import ElementaryAggregate, PriceIndexSpec, price_index
            from pymetrix_official_stats.datasets import example_classification, example_weights

            spec = PriceIndexSpec(example_classification(), aggregation="young", rules="cpi-manual-2020",
                                  aggregates=[ElementaryAggregate("01.1.3", seasonal=True),
                                              ElementaryAggregate("07.1.2", regulated=True, imputation="carry-forward")])
            cpi = price_index(spec, Dataset.example("cpi_quotes_example"), example_weights())
            cpi.tree()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the standard claimed, formulas, reference periods, prices used and imputed, the latest changes"),
            ("Index tree", "each code's index, weight, monthly and 12-month change, contribution and imputed share"),
            ("Contributions", "each division's contribution to the 12-month change, period by period"),
            ("Elementary aggregates", "each aggregate's settings and its prices priced, matched, imputed and left out"),
        )

        prices: Annotated[str, Widget("object", label="Price quotes", source="Dataset", help="the price quotes: period, aggregate, product, "
                                                                       "price and optionally stratum")] = "quotes"
        classification: Annotated[str, Widget("object", label="Product classification", source="Classification",
                                              help="the classification (Compile → Classification…)")] = "coicop"
        weights: Annotated[str, Widget("object", label="Weights", source="WeightSet", help="the weights (Compile → Weights…)")] = "weights"
        formula: Annotated[Literal["Jevons (geometric mean of price relatives)", "Dutot (ratio of average prices)",
                                   "Carli (arithmetic mean of price relatives)", "Laspeyres (weighted, arithmetic)",
                                   "Geometric Laspeyres (weighted, geometric)"],
                           Widget("choice", label="Elementary formula", group="Elementary aggregates",
                                  help="for every aggregate not set otherwise below; the weighted forms need a weight "
                                       "column in the quotes")] = "Jevons (geometric mean of price relatives)"
        chained: Annotated[bool, Widget("checkbox", label="Chained month to month", group="Elementary aggregates",
                                        help="untick for a direct index from the price reference period")] = True
        imputation: Annotated[Literal["Mean change of the aggregate's other prices", "Mean change of all prices",
                                      "Carry the last price forward", "Leave the product out"],
                              Widget("choice", label="Missing prices", group="Elementary aggregates",
                                     help="how a product's missing price is filled")] = "Mean change of the aggregate's other prices"
        seasonal: Annotated[str, Widget("text", label="Seasonal items", group="Elementary aggregates",
                                        help="aggregates in the basket for part of the year, e.g. 01.1.3")] = ""
        regulated: Annotated[str, Widget("text", label="Regulated prices", group="Elementary aggregates",
                                         help="aggregates with fixed or regulated prices (carrying forward is accepted)")] = ""
        strata: Annotated[str, Widget("text", label="Strata weights", group="Elementary aggregates", advanced=True,
                                      help="weights of the quotes' strata within each aggregate, e.g. urban=60 rural=40 "
                                           "(empty: strata not weighted)")] = ""
        fallback: Annotated[Literal["Move with the level above", "Carry the index forward", "Stop with an error"],
                            Widget("choice", label="An aggregate with no prices", group="Elementary aggregates",
                                   advanced=True, help="a period in which none of an aggregate's products is priced "
                                                       "(a seasonal item out of season)")] = "Move with the level above"
        max_imputed: Annotated[int | None, Widget("number", label="Longest imputation", group="Elementary aggregates",
                                                  advanced=True, min=0, max=60,
                                                  help="periods an imputed price may be used; empty = the rule set's "
                                                       "limit, or none")] = None
        aggregates: Annotated[str, Widget("text", label="Settings by aggregate", group="Elementary aggregates", advanced=True,
                                          help="e.g. 01.1.3: carli direct seasonal; 07.1.2: regulated carry-forward max=6; "
                                               "01.1.2: urban=60 rural=40")] = ""
        aggregation: Annotated[Literal["Lowe (price-updated weights)", "Young (the weight period's shares)",
                                       "Weighted geometric mean"],
                               Widget("choice", label="Higher levels", group="Aggregation",
                                      help="Lowe needs weights price-updated to the price reference period "
                                           "(Compile → Weights…, Price-update)")] = "Lowe (price-updated weights)"
        rules: Annotated[Literal["None", "CPI Manual 2020", "HICP 2024"],
                         Widget("choice", label="Rule set", group="Aggregation",
                                help="claim a standard: choices it excludes are refused")] = "None"
        price_reference: Annotated[str, Widget("text", label="Price reference period", group="Reference periods",
                                               help="the period the index starts from (= 100); empty = the first period "
                                                    "of the quotes")] = ""
        index_reference: Annotated[str, Widget("text", label="Index reference period", group="Reference periods",
                                               help="the period (or year) where the published index is 100, e.g. 2025; "
                                                    "empty = the price reference period")] = ""
        link_month: Annotated[int | None, Widget("number", label="Month of the link", group="Reference periods", min=1, max=12,
                                                 advanced=True, help="the month new weights are introduced, e.g. 12; "
                                                                     "empty = none")] = None
        quality: Annotated[str, Widget("object", label="Quality adjustment", source="QualityAdjustment",
                                       group="Replacements", advanced=True,
                                       help="how replacements (a replaces column in the quotes) are linked in "
                                            "(Compile → Quality adjustment…); empty = by the overlap, else bridged "
                                            "overlap")] = ""
        name: str = "cpi"

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            options: dict[str, Any] = {"formula": _FORMULAS[self.formula], "chained": self.chained,
                                       "imputation": _IMPUTE[self.imputation], "fallback": _FALLBACK[self.fallback],
                                       "aggregation": _AGGREGATION[self.aggregation]}
            for key, value in (("max_imputed", self.max_imputed), ("link_month", self.link_month)):
                if value is not None:
                    options[key] = int(value)
            for key in ("strata", "aggregates", "price_reference", "index_reference"):
                if getattr(self, key).strip():
                    options[key] = getattr(self, key).strip()
            for key in ("seasonal", "regulated"):
                if _codes(getattr(self, key)):
                    options[key] = _codes(getattr(self, key))
            if _RULES[self.rules]:
                options["rules"] = _RULES[self.rules]
            if self.quality:
                options["quality"] = Ref(self.quality)
            return make_call("officialstats:compile_price_index", output=self.name, recorded_by=self.command_id,
                             prices=Ref(self.prices), classification=Ref(self.classification), weights=Ref(self.weights),
                             name=self.name, **options)

        run = _run
        to_code = _code

    @command(menu="Compile/Quality adjustment...", id="officialstats:quality_dialog")
    @dataclass(frozen=True)
    class SetQualityAdjustment(Command):
        """Say how replacement products are linked into the index when the products they replace have gone for good.

        In the quotes, a replacement's rows name the product it replaces in a replaces column. Implicit methods take
        the quality difference from prices: the two products' prices when both were sold (overlap), or the replaced
        product's price imputed by the aggregate's mean change (bridged overlap) or by the change of comparable
        replacements (class mean). Explicit methods value it: an option's price, the ratio of sizes, or a hedonic
        regression of log price on characteristics, from a fitted equation or fitted here on a table of products.
        Use the result in Compile → Price index…, Replacements.
        """

        dialog_title: ClassVar[str] = "Quality adjustment of replacements"
        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("price-index-compilation",)
        example: ClassVar[str] = """
            from pymetrix_official_stats import ElementaryAggregate, QualityAdjustment

            qa = QualityAdjustment("hedonic", equation={"const": 4.776, "capacity": 0.174})
            ea = ElementaryAggregate(quality=qa)
            qa.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the method and what it reads: sizes, option values, or the hedonic equation's coefficients"),
        )

        method: Annotated[Literal["Overlap (the prices' difference when both were sold)",
                                  "Bridged overlap (the aggregate's mean price change)",
                                  "Class mean (the change of comparable or adjusted replacements)",
                                  "Comparable (no adjustment)", "Link to show no change (not recommended)",
                                  "Option cost (the option's value added)", "Quantity (by the ratio of sizes)",
                                  "Hedonic (a regression on characteristics)"],
                          Widget("choice", label="Method", help="how a replacement's quality difference is valued")
                          ] = "Overlap (the prices' difference when both were sold)"
        fallback: Annotated[Literal["Bridged overlap", "Class mean", "Comparable", "Link to show no change"],
                            Widget("choice", label="Without an overlap price",
                                   show_if=("method", ("Overlap (the prices' difference when both were sold)",)),
                                   help="the method for a replacement never sold alongside the product it replaces")
                            ] = "Bridged overlap"
        size: Annotated[str, Widget("text", label="Size column", show_if=("method", ("Quantity (by the ratio of sizes)",)),
                                    help="the quotes' column of each product's size or quantity")] = "size"
        option: Annotated[str, Widget("text", label="Option value column",
                                      show_if=("method", ("Option cost (the option's value added)",)),
                                      help="the quotes' column of the option's value, on the replacement's rows")] = "option_value"
        characteristics: Annotated[str, Widget("text", label="Product characteristics",
                                               show_if=("method", ("Hedonic (a regression on characteristics)",)),
                                               help="the quotes' columns of characteristics, e.g. capacity, steel")] = ""
        equation: Annotated[str, Widget("object", label="Fitted equation", source="FittedEquation",
                                        show_if=("method", ("Hedonic (a regression on characteristics)",)), group="Hedonic",
                                        help="a fitted equation of log(price) or price on the characteristics (empty: "
                                             "fitted on the data below, or on the quotes)")] = ""
        data: Annotated[str, Widget("object", label="Products to fit on", source="Dataset", group="Hedonic", advanced=True,
                                    show_if=("method", ("Hedonic (a regression on characteristics)",)),
                                    help="a table of products with a price and the characteristics (empty: each "
                                         "aggregate's quotes in the month before a replacement)")] = ""
        price: Annotated[str, Widget("text", label="Price column", group="Hedonic", advanced=True,
                                     show_if=("method", ("Hedonic (a regression on characteristics)",)),
                                     help="the price column of the table of products")] = "price"
        form: Annotated[Literal["Log price", "Price"], Widget("choice", label="Dependent variable", group="Hedonic",
                                                              advanced=True,
                                                              show_if=("method", ("Hedonic (a regression on characteristics)",)),
                                                              help="log price (semilogarithmic, as the Manual advises) or price, when fitted here")] = "Log price"
        hedonic: Annotated[Literal["Predict the replacement's price (imputation)",
                                   "Scale the replaced product's price (adjustment)"],
                           Widget("choice", label="Use of the equation", group="Hedonic",
                                  show_if=("method", ("Hedonic (a regression on characteristics)",)),
                                  help="predict the replacement's price in the month before it is used (the Manual's "
                                       "backward imputation), or scale the old price by the predicted ratio")
                           ] = "Predict the replacement's price (imputation)"
        name: str = "quality"

        def validate(self, session: Session) -> list[str]:
            if _QUALITY[self.method] == "hedonic" and not (self.equation or _codes(self.characteristics)):
                return ["give a fitted equation, or the characteristics to fit one on"]
            return []

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            method = _QUALITY[self.method]
            options: dict[str, Any] = {"method": method}
            if method == "overlap" and _NO_OVERLAP[self.fallback] != "bridged-overlap":
                options["fallback"] = _NO_OVERLAP[self.fallback]
            if method == "quantity" and self.size.strip() != "size":
                options["size"] = self.size.strip()
            if method == "option-cost" and self.option.strip() != "option_value":
                options["option"] = self.option.strip()
            if method == "hedonic":
                if _codes(self.characteristics):
                    options["characteristics"] = _codes(self.characteristics)
                if self.equation:
                    options["equation"] = Ref(self.equation)
                elif self.data:
                    options["data"] = Ref(self.data)
                    if self.price.strip() != "price":
                        options["price"] = self.price.strip()
                if _FORM[self.form] != "log":
                    options["form"] = _FORM[self.form]
                if _HEDONIC[self.hedonic] != "imputation":
                    options["hedonic"] = _HEDONIC[self.hedonic]
            return make_call("officialstats:quality_adjustment", output=self.name, recorded_by=self.command_id, **options)

        run = _run
        to_code = _code

    @command(menu="Compile/Link price indices...", id="officialstats:link_dialog")
    @dataclass(frozen=True)
    class LinkPriceIndices(Command):
        """Link a price index compiled on new weights onto the earlier index, so the series runs on through the
        change of weights.

        Compile the new index from the link period (its price reference period) with the new weights, then link it
        here at that period: the new index's changes continue the old index's level. Contributions add up across the
        link.
        """

        dialog_title: ClassVar[str] = "Link price indices"
        maturity: ClassVar[str] = "experimental"
        topics: ClassVar[tuple[str, ...]] = ("price-index-compilation",)
        example: ClassVar[str] = """
            from pymetrix import Dataset
            from pymetrix_official_stats import PriceIndexSpec, WeightSet, price_index
            from pymetrix_official_stats.datasets import example_classification, example_weights

            quotes, coicop = Dataset.example("cpi_quotes_example"), example_classification()
            old = price_index(PriceIndexSpec(coicop, aggregation="young"), quotes, example_weights())
            weights = WeightSet(example_weights().weights, weight_period="2024-12").price_updated(old, to="2025-12")
            new = price_index(PriceIndexSpec(coicop, price_reference="2025-12"), quotes, weights)
            linked = old.link(new, at="2025-12")
            linked.summary()
        """
        results: ClassVar[tuple[tuple[str, str], ...]] = (
            ("Summary", "the periods, the link period and the latest changes"),
        )

        old: Annotated[str, Widget("object", label="Earlier index", source="PriceIndex", help="the earlier index")] = "cpi"
        new: Annotated[str, Widget("object", label="Index on the new weights", source="PriceIndex", help="the index on the new weights")] = "cpi_new"
        at: Annotated[str, Widget("text", label="Link period", help="e.g. 2025-12; empty = the new index's first period")] = ""
        name: str = "cpi_linked"

        def validate(self, session: Session) -> list[str]:
            return ["link two different indices"] if self.old == self.new else []

        def to_call(self) -> Any:
            from pymetrix.extension import Ref, make_call

            extra = {"at": self.at.strip()} if self.at.strip() else {}
            return make_call("officialstats:link_price_index", output=self.name, recorded_by=self.command_id,
                             old=Ref(self.old), new=Ref(self.new), **extra)

        run = _run
        to_code = _code


# views -----------------------------------------------------------------------------------------------------------------------

def _provenance_view(obj: Any) -> list[Any]:
    prov = getattr(obj, "provenance", None)
    return [("Provenance", prov.table())] if prov is not None else []


def _graphs(title: str, make: Any) -> list[Any]:
    from pymetrix.extension import figure_views

    return [(title, f) for _, f in figure_views(make)]


def _price_index_views(obj: PriceIndex) -> list[Any]:
    from pymetrix.extension import frame_table

    tree = obj.tree()
    over = tree.attrs["over"]
    out: list[Any] = [("Summary", obj.summary()),
                      ("Index tree", frame_table(tree.round(3), f"The index tree, {tree.attrs['period']}: weights in per "
                                                                f"cent, changes in per cent, contributions in percentage "
                                                                f"points to the change over {over} periods"))]
    if len(obj.periods) > over:
        out += _graphs("Contributions", obj.plot_contributions)
        latest = obj.contributions(obj.periods[-1], over=over)
        out.append(("Contributions table", frame_table(latest.round(3), f"Contributions to the change over {over} "
                                                                        f"periods to {obj.periods[-1]}, percentage points")))
    out += [*_graphs("Graph", obj.plot), ("Indices", frame_table(obj.levels.round(3), "The indices by period")),
            ("Elementary aggregates", frame_table(obj.aggregates(), "Each elementary aggregate's settings, and its "
                                                                    "prices counted over the whole span")),
            ("Weights", frame_table(obj.weights_used.round(3), "The weights used, per cent of all items"))]
    imputed = obj.imputed()
    if len(imputed):
        out.append(("Imputed", frame_table(imputed, "Prices imputed and aggregate indices filled, by aggregate and method")))
    replaced = obj.replacements()
    if len(replaced):
        out.append(("Replacements", frame_table(replaced, "Replacements linked in, by aggregate and quality-adjustment "
                                                          "method (counts, not products)")))
    return [*out, *_provenance_view(obj)]


def _classification_views(obj: Classification) -> list[Any]:
    from pymetrix.extension import frame_table

    return [("Summary", obj.summary()), ("Codes", frame_table(obj.to_frame(), "The codes, their labels, parents and levels"))]


def _weights_views(obj: WeightSet) -> list[Any]:
    from pymetrix.extension import frame_table

    return [("Summary", obj.summary()), ("Weights", frame_table(obj.to_frame(), "The weights by code"))]


register_view(PriceIndex, _price_index_views, plugin=PLUGIN)
register_view(Classification, _classification_views, plugin=PLUGIN)
register_view(WeightSet, _weights_views, plugin=PLUGIN)
register_view(QualityAdjustment, lambda obj: [("Summary", obj.summary())], plugin=PLUGIN)


from . import qna_app, sdmx_app  # noqa: E402 - the QNA dialogs and views, and SDMX output: the same menu and workspace


def _workspace_menu_and_report() -> None:
    from pymetrix.extension import MenuLayout, ReportTemplate, Workspace

    dialogs = ("ReadClassification", "ReadWeights", "SetQualityAdjustment", "CompilePriceIndex", "LinkPriceIndices",
               *qna_app.DIALOGS, *sdmx_app.DIALOGS)
    register("workspaces", Workspace("official_statistics", "Official statistics", ("Compile",),
                                     ("Objects", "History", "Problems"), dialogs,
                                     "compiling a consumer price index (classification, weights, quality adjustment, "
                                     "the index and linking), quarterly national accounts (a round, its "
                                     "compilation and revisions) and SDMX output for transmission"),
             name="official_statistics", plugin=PLUGIN)
    register("menus", MenuLayout("Compile", ["ReadClassification", "ReadWeights", None, "SetQualityAdjustment",
                                             "CompilePriceIndex", "LinkPriceIndices", None, *qna_app.DIALOGS, None,
                                             *sdmx_app.DIALOGS]),
             name="official_statistics", plugin=PLUGIN)
    register("report_templates", ReportTemplate(
        "qna_release", "A QNA release: the summary, each total's levels and growth, contributions to growth, the chain "
                       "discrepancy and the seasonal adjustment, with the provenance appendix.",
        ("Summary", "Levels", "Growth", "Contributions", "Contributions table", "Discrepancy", "Seasonal adjustment")),
        name="qna_release", plugin=PLUGIN)
    register("report_templates", ReportTemplate(
        "cpi_release", "A CPI release: the headline changes, the index tree, contributions to the 12-month change, the "
                       "elementary aggregates' methods and imputations, and the weights, with the provenance appendix.",
        ("Summary", "Index tree", "Contributions", "Contributions table", "Elementary aggregates", "Imputed",
         "Replacements", "Weights")),
        name="cpi_release", plugin=PLUGIN)


_workspace_menu_and_report()

__all__ = ["CompilePriceIndex", "LinkPriceIndices", "ReadClassification", "ReadWeights", "SetQualityAdjustment",
           "classification", "compile_price_index", "link_price_index", "parse_aggregates", "quality_adjustment",
           "weight_set"]
