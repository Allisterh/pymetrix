"""Dialogs for inequality and mobility in survey data (Data → Statistics)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar

from ..errors import SpecificationError
from .registry import Command, Widget, command

if TYPE_CHECKING:
    from .session import Session


def _numbers(text: str) -> list[float]:
    return [float(s) for s in str(text or "").replace(";", ",").split(",") if s.strip()]


def _ratios(text: str) -> list[tuple[float, float]]:
    """"90/10, 50/10" as [(90, 10), (50, 10)]."""
    out = []
    for part in str(text or "").replace(";", ",").split(","):
        if not part.strip():
            continue
        hi, slash, lo = part.partition("/")
        if not slash:
            raise SpecificationError(f"a ratio is upper/lower percentiles, as 90/10; got {part.strip()!r}")
        out.append((float(hi), float(lo)))
    return out


class _Call(Command):
    call_id: ClassVar[str] = ""

    def _arguments(self) -> dict[str, Any]:
        raise NotImplementedError

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call(self.call_id, output=self.name, recorded_by=self.command_id, data=Ref(self.data),  # type: ignore[attr-defined]
                         **self._arguments())

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()

    def validate(self, session: Session) -> list[str]:
        if self.data not in session.objects:  # type: ignore[attr-defined]
            return [f"no dataset named {self.data!r}"]  # type: ignore[attr-defined]
        try:
            self._arguments()
        except ValueError as exc:  # SpecificationError, or text that is not a number
            return [str(exc)]
        return []


@command(menu="Data/Inequality...")
@dataclass(frozen=True)
class MeasureInequality(_Call):
    """Inequality: the Gini coefficient, Theil's and Atkinson's indices, top shares and percentile ratios of a series,
    weighted by survey weights, with bootstrap standard errors.

    The Gini coefficient is one less twice the area under the Lorenz curve (0: everyone has the same; 1: one unit has
    everything). Theil's T and L (the mean log deviation) are generalised-entropy indices that can be split between
    and within groups; T is more sensitive to the top, L to the bottom. Atkinson's index with aversion epsilon is the
    share of the total that could be given up, if the rest were shared equally, without losing welfare; a higher
    epsilon weighs the bottom more. Top shares give the share of the total held by the richest fractions, and
    percentile ratios compare points of the distribution (P90/P10).

    The Gini coefficient, the Lorenz curve and top shares need values of zero or more; Theil's L and Atkinson's index
    with epsilon of 1 or more need positive values, and are left missing otherwise. Standard errors come from
    resampling: the observations, or with Clusters the survey's primary sampling units, within Strata if given.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, inequality

        rng = np.random.default_rng(0)            # a survey of 2,000 households with unequal weights
        survey = Dataset.from_frame(pd.DataFrame({"income": rng.lognormal(10, 0.7, 2000), "weight": rng.uniform(0.5, 3, 2000),
                                                  "household": range(2000)}), entity="household")
        ineq = inequality(survey, "income", weights="weight", draws=200)
        print(ineq.summary())        # each measure with its bootstrap standard error and interval
        ineq.lorenz(11)              # the Lorenz curve at every tenth of the population
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "each measure with its bootstrap standard error and percentile interval"),
        ("Lorenz curve, Graph", "the cumulative share of the total held by each cumulative share of the population"),
    )
    topics: ClassVar[tuple[str, ...]] = ("inequality-and-mobility",)
    call_id: ClassVar[str] = "pymetrix:inequality"

    series: Annotated[str, Widget("series", depends_on="data", help="the series whose distribution is measured (income, wealth, consumption)")]
    data: Annotated[str, Widget("object", source="Dataset", help="one row per unit (household, person)")] = "data"
    weights: Annotated[str, Widget("series", depends_on="data", help="survey weights; empty: equal")] = ""
    epsilon: Annotated[str, Widget("text", help="Atkinson's inequality aversion, one or more values separated by commas")] = "0.5, 1, 2"
    top: Annotated[str, Widget("text", help="top shares, as fractions of the population separated by commas (0.1: the top 10%)")] = "0.1, 0.01"
    ratios: Annotated[str, Widget("text", help="percentile ratios as upper/lower, separated by commas")] = "90/10, 90/50, 50/10"
    draws: Annotated[int, Widget("number", min=0, max=100_000, step=100, group="Bootstrap", help="bootstrap resamples; 0: no standard errors")] = 500
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, group="Bootstrap", help="seed of the resamples")] = 0
    cluster: Annotated[str, Widget("series", depends_on="data", advanced=True, group="Bootstrap",
                                   help="the survey's primary sampling units, resampled whole; empty: the observations")] = ""
    strata: Annotated[str, Widget("series", depends_on="data", advanced=True, group="Bootstrap",
                                  help="the survey's strata: clusters resampled within each (needs Clusters)")] = ""
    name: str = "ineq"

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"series": self.series}
        if self.weights:
            out["weights"] = self.weights
        for key, default, parse in (("epsilon", "0.5, 1, 2", _numbers), ("top", "0.1, 0.01", _numbers),
                                    ("ratios", "90/10, 90/50, 50/10", _ratios)):
            text = getattr(self, key)
            if parse(text) != parse(default):
                out[key] = parse(text)
        if self.draws != 500:
            out["draws"] = int(self.draws)
        if self.seed:
            out["seed"] = int(self.seed)
        if self.cluster:
            out["cluster"] = self.cluster
        if self.strata:
            out["strata"] = self.strata
        return out


@command(menu="Data/Mobility...")
@dataclass(frozen=True)
class MeasureMobility(_Call):
    """Mobility: how far units move in the distribution from one outcome to another (parents' and children's incomes,
    a worker's earnings in two years), with bootstrap standard errors.

    Each unit is ranked in both distributions (weighted percentile ranks). The rank-rank slope regresses the
    destination's rank on the origin's: 1 means ranks persist, 0 that the destination is unrelated to the origin
    (1 - slope is relative mobility). The rank at the 25th percentile is the expected destination rank of a unit that
    starts a quarter of the way up (absolute upward mobility). The matrix of moves between quantile groups (quintiles by
    default) is summarised by Shorrocks' trace index and the determinant index (0: no one changes group; 1: the
    destination group is independent of the origin's), the eigenvalue index and Bartholomew's mean number of groups
    crossed.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        import numpy as np
        import pandas as pd
        from pymetrix import Dataset, mobility

        rng = np.random.default_rng(0)            # 3,000 families: log incomes correlated 0.4 across generations
        z = rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], size=3000)
        families = Dataset.from_frame(pd.DataFrame({"parent": np.exp(z[:, 0]), "child": np.exp(z[:, 1]), "family": range(3000)}),
                                      entity="family")
        mob = mobility(families, "parent", "child", draws=200)
        print(mob.summary())      # rank-rank slope, the rank at the 25th percentile, the quintile matrix's indices
        mob.matrix                # the quintile transition matrix
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the rank-rank slope, the rank at the 25th percentile and the mobility indices, with bootstrap standard errors"),
        ("Matrix, Graph", "the probabilities of moving from each origin quantile group to each destination group"),
    )
    topics: ClassVar[tuple[str, ...]] = ("inequality-and-mobility",)
    call_id: ClassVar[str] = "pymetrix:mobility"

    origin: Annotated[str, Widget("series", depends_on="data", help="the outcome moved from (parents' income, earnings in the first year)")]
    destination: Annotated[str, Widget("series", depends_on="data", help="the outcome moved to (children's income, earnings later)")]
    data: Annotated[str, Widget("object", source="Dataset", help="one row per unit (family, worker)")] = "data"
    weights: Annotated[str, Widget("series", depends_on="data", help="survey weights; empty: equal")] = ""
    groups: Annotated[int, Widget("number", min=2, max=100, help="quantile groups of the transition matrix: 5 for quintiles, 10 for deciles")] = 5
    draws: Annotated[int, Widget("number", min=0, max=100_000, step=100, group="Bootstrap", help="bootstrap resamples; 0: no standard errors")] = 500
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, group="Bootstrap", help="seed of the resamples")] = 0
    name: str = "mob"

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {"origin": self.origin, "destination": self.destination}
        if self.weights:
            out["weights"] = self.weights
        if self.groups != 5:
            out["groups"] = int(self.groups)
        if self.draws != 500:
            out["draws"] = int(self.draws)
        if self.seed:
            out["seed"] = int(self.seed)
        return out
