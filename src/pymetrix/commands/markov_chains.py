"""Dialogs for finite Markov chains: a transition matrix estimated from observed states, and an AR(1) discretised on a
grid of states (Estimate → Time series)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command

if TYPE_CHECKING:
    from .session import Session


def _names(text: str) -> list[str]:
    return [s.strip() for s in str(text or "").replace("\n", ",").split(",") if s.strip()]


@command(menu="Estimate/Transition matrix...")
@dataclass(frozen=True)
class FitTransitionMatrix(Command):
    """Transition matrix: the probabilities of moving between states, estimated from observed sequences of states.

    Each entity of a panel (a firm's credit rating, a worker's labour-market status) is a sequence of states over
    its periods; a time series is one sequence. Every move between consecutive periods is counted, and the estimated
    probability of moving from i to j is the share of moves from i that go to j (maximum likelihood), with its
    standard error. A gap in an entity's periods, or a missing state, breaks its sequence: no move is counted across
    it. States lists the states in the order wanted (and can add one never observed, such as default); empty, they are
    sorted.

    Homogeneity tests that the probabilities are the same throughout (Anderson and Goodman's likelihood ratio):
    period compares each period's moves with the pooled matrix; a number compares that many blocks of consecutive
    periods; a series name compares the groups it defines (by the period moved from). The estimated chain (``.chain``)
    gives the long-run distribution across states and how quickly it is reached.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        import pandas as pd
        from pymetrix import Dataset, MarkovChain, transition_matrix

        truth = MarkovChain([[0.90, 0.08, 0.02], [0.10, 0.80, 0.10], [0.0, 0.0, 1.0]], states=["A", "B", "D"])
        firms = pd.concat([truth.simulate(10, initial="A", seed=f).assign(firm=f, year=range(2010, 2020)) for f in range(200)])
        ratings = Dataset.from_frame(firms[["firm", "year", "state"]], time="year", entity="firm", freq="Y")
        tm = transition_matrix(ratings, "state", homogeneity="period")
        print(tm.summary())                  # each move's probability, standard error and count; the homogeneity test
        tm.chain.recurrent_classes()         # default (D) absorbs: [('D',)]
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "each observed move's estimated probability, standard error and count; the homogeneity test in the notes"),
        ("Matrix", "the estimated probabilities, from the row's state to the column's"),
        ("Counts", "the moves observed between each pair of states"),
        ("Graph", "the estimated probabilities as a heatmap"),
    )
    topics: ClassVar[tuple[str, ...]] = ("markov-chains",)

    state: Annotated[str, Widget("series", depends_on="data", help="the series of states (ratings, statuses); numbers or labels")]
    data: Annotated[str, Widget("object", source="Dataset", help="a panel (one sequence per entity) or a time series (one sequence)")] = "data"
    states: Annotated[str, Widget("text", help="the states in order, separated by commas (may add some never observed); empty: sorted")] = ""
    homogeneity: Annotated[str, Widget("text", advanced=True,
                                       help="test that the matrix is the same throughout: period, a number of blocks of periods, "
                                            "or a series grouping the moves; empty: no test")] = ""
    name: str = "transitions"

    def _homogeneity(self) -> str | int | None:
        text = self.homogeneity.strip()
        if not text:
            return None
        return int(text) if text.isdigit() else text

    def validate(self, session: Session) -> list[str]:
        if self.data not in session.objects:
            return [f"no dataset named {self.data!r}"]
        if not self.state:
            return ["choose the series of states"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        args: dict[str, Any] = {"state": self.state}
        if _names(self.states):
            args["states"] = _names(self.states)
        if self._homogeneity() is not None:
            args["homogeneity"] = self._homogeneity()
        return make_call("pymetrix:transition_matrix", output=self.name, recorded_by=self.command_id, data=Ref(self.data), **args)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


_METHODS = {"rouwenhorst": "pymetrix:rouwenhorst", "tauchen": "pymetrix:tauchen", "tauchen_hussey": "pymetrix:tauchen_hussey"}


@command(menu="Estimate/Discretise AR(1)...")
@dataclass(frozen=True)
class DiscretiseAR(Command):
    """Discretise AR(1): a Markov chain on a grid of states that approximates y' = (1 - rho) mean + rho y + e.

    Sigma is the standard deviation of the innovation e (the process's own is sigma / sqrt(1 - rho^2)). Rouwenhorst's
    method matches the mean, variance and first-order autocorrelation exactly whatever rho, and is the one to use for a
    persistent process such as log income. Tauchen's spreads the states evenly over Width unconditional standard
    deviations and takes each move's probability from the normal distribution; it needs many states when rho is near
    one. Tauchen and Hussey's places the states at Gauss-Hermite quadrature nodes; Flodén's base standard deviation
    improves it for persistent processes.

    The result is a Markov chain: its states' values, stationary distribution and moments (to compare with the
    process's), and how quickly it mixes.
    """

    maturity: ClassVar[str] = "experimental"
    example: ClassVar[str] = """
        from pymetrix import rouwenhorst, tauchen

        income = rouwenhorst(7, rho=0.966, sigma=0.13)    # log income on 7 states
        print(income.summary())       # each state's value and stationary probability; moments in the notes
        income.moments()              # mean 0, s.d. 0.13 / sqrt(1 - 0.966^2), autocorrelation 0.966, exactly
        tauchen(15, rho=0.9, sigma=0.1).moments()
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "each state's value and stationary probability; the chain's mean, standard deviation and autocorrelation"),
        ("Properties", "irreducible, aperiodic, ergodic; the spectral gap and the mixing time"),
        ("Matrix", "the transition probabilities, from the row's state to the column's"),
        ("Graph", "the transition probabilities as a heatmap"),
    )
    topics: ClassVar[tuple[str, ...]] = ("markov-chains",)

    rho: Annotated[float, Widget("number", min=-0.9999, max=0.9999, step=0.01, help="the autoregressive coefficient, between -1 and 1")] = 0.9
    sigma: Annotated[float, Widget("number", min=0.0, step=0.01, help="the standard deviation of the innovation")] = 0.1
    n: Annotated[int, Widget("number", min=2, max=201, help="the number of states")] = 7
    method: Annotated[Literal["rouwenhorst", "tauchen", "tauchen_hussey"],
                      Widget("choice", help="rouwenhorst: exact moments, best for persistent processes; tauchen: normal "
                                            "probabilities of intervals; tauchen_hussey: quadrature nodes")] = "rouwenhorst"
    mean: Annotated[float, Widget("number", step=0.1, help="the process's unconditional mean")] = 0.0
    width: Annotated[float, Widget("number", min=0.5, max=10.0, step=0.5, advanced=True,
                                   help="Tauchen only: the grid spans this many unconditional standard deviations either side of the mean")] = 3.0
    floden: Annotated[bool, Widget("checkbox", advanced=True, label="Base standard deviation (Flodén)",
                                   help="Tauchen-Hussey only: Flodén's base, better for persistent processes")] = False
    name: str = "chain"

    def validate(self, session: Session) -> list[str]:
        if not -1 < self.rho < 1:
            return ["rho is between -1 and 1"]
        if not self.sigma > 0:
            return ["sigma is positive"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call

        args: dict[str, Any] = {"n": int(self.n), "rho": float(self.rho), "sigma": float(self.sigma)}
        if self.mean:
            args["mean"] = float(self.mean)
        if self.method == "tauchen" and self.width != 3.0:
            args["width"] = float(self.width)
        if self.method == "tauchen_hussey" and self.floden:
            args["floden"] = True
        return make_call(_METHODS[self.method], output=self.name, recorded_by=self.command_id, **args)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
