"""Principal components and factor analysis dialogs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session

_TOPICS: tuple[str, ...] = ("factor-analysis",)


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


def _span(start: str, end: str) -> tuple[str | None, str | None] | None:
    return (start or None, end or None) if start or end else None


def _checks(session: Session, data: str, variables: str, at_least: int) -> list[str]:
    from ..data import Dataset

    obj = session.objects.get(data)
    if not isinstance(obj, Dataset):
        return [f"no dataset named {data!r}"]
    names = _names(variables)
    errors = [f"no series {n!r} in {data}" for n in names if n not in obj.names]
    if len(names) < at_least:
        errors.append(f"choose at least {at_least} series")
    return errors


@positional()
@command(menu="Estimate/Principal components...")
@dataclass(frozen=True)
class FitPCA(Command):
    """Principal components: the weighted averages of a set of series that explain most of their variance.

    The first component is the combination that varies most; each later one varies most among those uncorrelated
    with the ones before. Standardized (the default), each series counts equally whatever its units (the
    correlation matrix); otherwise series with larger variances dominate (the covariance matrix). The window shows
    the loadings, the variance each component explains, Bai and Ng's criteria for the number of factors, and the
    components period by period; Next ▸ adds them to a dataset, for a regression or a bridge equation on factors.
    Only periods where every series is observed are used: for missing values and mixed frequencies, use the
    dynamic factor model (Estimate → Mixed frequency).
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _TOPICS

    variables: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the series to summarise (two or more)")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    n: Annotated[int, Widget("number", min=0, max=100, label="Components kept",
                             help="how many components to keep; 0 = all (the window's criteria help choose)")] = 0
    standardize: Annotated[bool, Widget("checkbox", help="scale each series to unit variance first (the correlation matrix): "
                                                         "do so unless the series share units")] = True
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    name: str = "pca"

    def _spec(self) -> Any:
        from ..factors import PCA

        return PCA(tuple(_names(self.variables)), n=None if not self.n else self.n, standardize=self.standardize)

    def validate(self, session: Session) -> list[str]:
        errors = _checks(session, self.data, self.variables, 2)
        if self.n > len(_names(self.variables)):
            errors.append(f"at most {len(_names(self.variables))} components: one per series")
        return errors

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:pca.fit", self._spec(), output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         span=_span(self.start, self.end))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Estimate/Factor analysis...")
@dataclass(frozen=True)
class FitFactorModel(Command):
    """Maximum-likelihood factor analysis: each series a combination of a few common factors plus a part of its own.

    Unlike principal components, the model separates what the series share (their communalities) from what is
    particular to each (its uniqueness), and tests whether the number of factors is enough: a small p-value says
    more are needed. Rotation makes the loadings easier to read without changing the fit: varimax keeps the
    factors uncorrelated, promax lets them correlate (their correlations are shown). The window shows the
    loadings, uniquenesses, the test and regression scores; Next ▸ adds regression or Bartlett scores to a
    dataset. A uniqueness at its lower bound (0.005) is a Heywood case: a series the factors explain entirely,
    often a sign of too many factors. The results match R's factanal.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _TOPICS

    variables: Annotated[str, Widget("series", depends_on="data", multiple=True, help="the series to analyse (three or more)")]
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    factors: Annotated[int, Widget("number", min=1, max=50, help="number of common factors; the test in the window says whether it is enough")] = 1
    rotation: Annotated[Literal["none", "varimax", "promax"],
                        Widget("choice", help="varimax: uncorrelated factors, loadings near 0 or large; promax: correlated factors (oblique)")] = "none"
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    name: str = "fa"

    def _spec(self) -> Any:
        from ..factors import FactorModel

        return FactorModel(tuple(_names(self.variables)), self.factors, rotation=self.rotation)

    def validate(self, session: Session) -> list[str]:
        errors = _checks(session, self.data, self.variables, 3)
        p, q = len(_names(self.variables)), self.factors
        if p >= 3 and (p - q) ** 2 < p + q:
            errors.append(f"{q} factors are too many for {p} series: a model is identified only when (series - factors)² ≥ "
                          "series + factors")
        return errors

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:factor_model.fit", self._spec(), output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         span=_span(self.start, self.end))

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


def _pairs(text: str, what: str) -> dict[str, str]:
    """"a: x, y; b: z" -> {"a": "x, y", "b": "z"}."""
    from ..errors import SpecificationError

    out: dict[str, str] = {}
    for part in text.split(";"):
        if not part.strip():
            continue
        name, sep, rest = part.partition(":")
        if not sep or not name.strip() or not rest.strip():
            raise SpecificationError(f"{what} are written name: ...; separated by semicolons, not {part.strip()!r}")
        out[name.strip()] = rest.strip()
    return out


@positional()
@command(menu="Estimate/Financial conditions indices...")
@dataclass(frozen=True)
class BuildPartitions(Command):
    """Financial conditions indices, one per group of indicators: each group's first principal component, as the IMF's
    growth-at-risk methodology builds its partitions (the price of risk, leverage, external conditions).

    Write the groups as name: series, series; separated by semicolons. Each index is scaled to mean 0 and standard
    deviation 1. Series that start late or end early are filled by the EM algorithm for principal components, so an
    index covers every period with at least one of its series; the Observed tab shows how many series lie behind each
    period, and early periods resting on one or two series deserve less weight. Set each index's sign with a series
    it should rise with (a spread, say; -name: fall with it), so that higher always means tighter. On a panel, each
    entity's indices are built from its own data. Next ▸ adds an index to the dataset, ready as a regressor in Estimate
    → VARs and local projections → At risk….

    Method LDA (linear discriminant analysis, the IMF's supervised reduction) weighs each group's series to separate
    low-growth periods from the rest instead: low when the outcome's (GDP, in levels) annualized growth over the next
    horizon periods is below its cutoff quantile, 0.3 by default as in the IMF's tool. The outcome chose the weights,
    so such an index fits it better in sample than it will out of sample.
    """

    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("financial-conditions", "factor-analysis")

    groups: Annotated[str, Widget("text", help="e.g. price_of_risk: vix, hy_spread; leverage: credit_gap, house_gap")]
    data: Annotated[str, Widget("object", source="Dataset", help="a time series, or a panel of entities over time")] = "data"
    sign: Annotated[str, Widget("text", help="the series each index rises with, e.g. price_of_risk: hy_spread; leverage: -equity (empty: the largest loading)")] = ""
    standardize: Annotated[bool, Widget("checkbox", help="scale each series to unit variance first, so each counts equally whatever its units")] = True
    fill: Annotated[Literal["em", "balanced"], Widget("choice", advanced=True, help="em: fill missing values by EM for principal components; balanced: only periods with every series")] = "em"
    method: Annotated[Literal["pca", "lda"], Widget("choice", help="pca: each group's first principal component; lda: the weights that best separate low-growth periods from the rest")] = "pca"
    outcome: Annotated[str, Widget("series", depends_on="data", help="LDA: the outcome in levels, e.g. real GDP, whose low growth the indices separate; empty for PCA")] = ""
    horizon: Annotated[int, Widget("number", min=1, max=40, advanced=True, help="LDA: the periods ahead over which the outcome's growth is measured (4: a year of quarters)")] = 4
    cutoff: Annotated[float, Widget("number", min=0.01, max=0.99, step=0.05, advanced=True, help="LDA: growth below this quantile counts as low (the IMF's tool: 0.3)")] = 0.3
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    name: str = "fci"

    def _groups(self) -> dict[str, list[str]]:
        return {g: _names(members) for g, members in _pairs(self.groups, "groups").items()}

    def validate(self, session: Session) -> list[str]:
        from ..data import Dataset

        obj = session.objects.get(self.data)
        if not isinstance(obj, Dataset):
            return [f"no dataset named {self.data!r}"]
        try:
            groups, signs = self._groups(), _pairs(self.sign, "signs")
        except Exception as exc:
            return [str(exc)]
        if not groups:
            return ["give at least one group: name: series, series"]
        errors = [f"no series {n!r} in {self.data}" for members in groups.values() for n in members if n not in obj.names]
        errors += [f"{g!r} cannot name a series: use letters, digits and underscores" for g in groups if not g.isidentifier()]
        errors += [f"the sign names {g!r}, which is not a group" for g in signs if g not in groups]
        if self.method == "lda" and not self.outcome:
            errors.append("LDA needs an outcome: the series, in levels, whose low growth the indices separate")
        elif self.method == "lda" and self.outcome not in obj.names:
            errors.append(f"no series {self.outcome!r} in {self.data}")
        if not 0 < self.cutoff < 1:
            errors.append("the cutoff is a quantile between 0 and 1")
        return errors

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        signs = _pairs(self.sign, "signs")
        if signs:
            extra["sign"] = signs
        if not self.standardize:
            extra["standardize"] = False
        if self.fill != "em":
            extra["fill"] = self.fill
        if self.method == "lda":
            extra.update(method="lda", outcome=self.outcome)
            if self.horizon != 4:
                extra["horizon"] = self.horizon
            if self.cutoff != 0.3:
                extra["cutoff"] = self.cutoff
        return make_call("pymetrix:partitions", output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         groups=self._groups(), span=_span(self.start, self.end), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Estimate/Global index...")
@dataclass(frozen=True)
class BuildGlobalIndex(Command):
    """A global index from a panel: the first principal component of one series across its entities, as the IMF's
    Global FCI is built from its countries' financial conditions indices.

    Entities whose data start late or end early are filled by EM, as partitions are. The index rises when the
    entities' series do (the loadings' sum is positive), or with a named entity. It is a series by period: add it to a
    time series, or to a panel (the same in every entity) with ``add_to`` in code.
    """

    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("financial-conditions",)

    variable: Annotated[str, Widget("series", depends_on="data", help="the series to combine across entities, e.g. each country's fci")]
    data: Annotated[str, Widget("object", source="Dataset", help="a panel of entities over time")] = "data"
    sign: Annotated[str, Widget("text", help="mean: rises when the entities' series do; or an entity it rises with (-name: falls)")] = "mean"
    series_name: Annotated[str, Widget("text", help="the index's name as a series")] = "global"
    start: Annotated[str, Widget("period", group="Sample")] = ""
    end: Annotated[str, Widget("period", group="Sample")] = ""
    name: str = "global_fci"

    def validate(self, session: Session) -> list[str]:
        from ..data import Dataset

        obj = session.objects.get(self.data)
        if not isinstance(obj, Dataset):
            return [f"no dataset named {self.data!r}"]
        errors = [] if obj.kind == "panel" else [f"{self.data} is not a panel: a global index combines a series across entities"]
        if self.variable not in obj.names:
            errors.append(f"no series {self.variable!r} in {self.data}")
        if not self.series_name.isidentifier():
            errors.append(f"{self.series_name!r} is not a valid series name")
        return errors

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if (self.sign or "mean") != "mean":
            extra["sign"] = self.sign
        if self.series_name != "global":
            extra["name"] = self.series_name
        return make_call("pymetrix:global_index", output=self.name, recorded_by=self.command_id, data=Ref(self.data),
                         variable=self.variable, span=_span(self.start, self.end), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
