"""Solution: a Dataset that also records how it was produced."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ..data import Dataset
from ..errors import SpecificationError
from ..metadata import Provenance


@dataclass(frozen=True, eq=False, repr=False)
class Solution(Dataset):
    maturity: ClassVar[str] = "beta"
    model: Any = None
    scenario: Any = None
    converged: bool = True
    iterations: int = 0
    provenance: Provenance | None = None
    simulation: Any = None  # a stochastic simulation's draws (``Simulations``), if one was asked for
    # by period (Newton, Gauss-Seidel, perfect foresight): iterations, the largest absolute residual at the end and its
    # equation, whether it converged; a first-order solution's periods are "solved", without iterations; None for
    # solutions saved before it was recorded
    # period by period, its .attrs["seconds"] gives the seconds each period's solve took (not a column)
    convergence: pd.DataFrame | None = None

    plot_kinds: ClassVar[Mapping[str, str]] = {"fan": "fan"}  # the charts plot_data gives the numbers of (with draws)

    @property
    def span(self) -> tuple[str, str] | None:
        return self.provenance.sample if self.provenance else None

    @property
    def status(self) -> str:
        """How the solve went, from its convergence table: ``failed`` when any period's status is; ``solved`` when every
        period was solved without iterating (a first-order solution, which passed the Blanchard-Kahn check);
        ``converged`` when every period converged; and ``unknown`` otherwise, also when there is no table (a solution
        saved before it was recorded): a missing diagnostic never reads as success."""
        from .model import standard_convergence

        table = standard_convergence(getattr(self, "convergence", None))
        if table is None or not len(table):
            return "unknown"
        status = set(table["status"])
        if "failed" in status:
            return "failed"
        return "solved" if status == {"solved"} else "converged" if status <= {"converged", "solved"} else "unknown"

    def solved(self) -> Dataset:
        """The simulated periods only: a ``Forecast`` (a ``Dataset``) keeping the solution's provenance, so a round made
        from it records the data's cutoff, release dates and tunes as one made from the solution does."""
        if not self.span:
            return self
        out = self.select(span=self.span)
        if self.provenance is None:
            return out
        from .._lineage import Forecast

        return Forecast(out.frame, out.axes, out.variables, out.flags, out.meta, provenance=self.provenance)

    def __repr__(self) -> str:
        span = f"{self.span[0]} to {self.span[1]}" if self.span else "?"
        name = getattr(self.scenario, "name", "baseline")
        sims = self._simulations(required=False)
        drawn = f", {sims.values.shape[0]} draws" if sims is not None else ""
        return f"<Solution {span}, scenario {name!r}, {self.iterations} iterations{drawn}>"

    # a stochastic simulation's draws, summarised

    def _simulations(self, required: bool = True) -> Any:
        sims = getattr(self, "simulation", None)  # a Solution saved before simulations has no such attribute
        if sims is None and required:
            raise SpecificationError("this solution has no draws: solve with draws=..., e.g. model.solve(data, span, draws=1000)")
        return sims

    def _summary(self, values: np.ndarray, names: Sequence[str]) -> Dataset:
        sims = self._simulations()
        frame = pd.DataFrame(values, index=sims.periods, columns=list(names))
        frame.index.name = self.frame.index.name or "time"
        return Dataset.from_frame(frame)

    @staticmethod
    def _label(q: float) -> str:
        return f"q{q * 100:g}".replace(".", "_")

    def quantiles(self, qs: Sequence[float] = (0.05, 0.5, 0.95), variables: Sequence[str] | None = None) -> Dataset:
        """The draws' quantiles in each period of the span: ``{variable}_q5``, ``{variable}_q50``, ... (``q2_5`` for 2.5%).

        Draws given weights (``innovations=`` with weights) are weighted; failed draws are left out."""
        from .._weighted import weighted_quantile

        sims = self._simulations()
        names = list(variables) if variables else list(sims.names)
        if any(not 0 <= q <= 1 for q in qs):
            raise SpecificationError("quantiles are between 0 and 1")
        cols, values = [], []
        for v in names:
            j = sims.names.index(v)
            for q in qs:
                cols.append(f"{v}_{self._label(q)}")
                values.append(weighted_quantile(sims.values[:, :, j], q, _weights(sims), skipna=True))
        return self._summary(np.column_stack(values), cols)

    def mean(self) -> Dataset:
        """The draws' mean in each period (for a nonlinear model, not the deterministic solution)."""
        from .._weighted import weighted_mean

        sims = self._simulations()
        return self._summary(weighted_mean(sims.values, _weights(sims), skipna=True), sims.names)

    def sd(self) -> Dataset:
        """The draws' standard deviation in each period."""
        from .._weighted import weighted_sd

        sims = self._simulations()
        return self._summary(weighted_sd(sims.values, _weights(sims), skipna=True), sims.names)

    def bands(self, coverages: Sequence[float] = (0.3, 0.6, 0.9), variables: Sequence[str] | None = None) -> pd.DataFrame:
        """The median of the draws and central bands holding each share of them: ``{variable}``, ``{variable}_lo90``,
        ``{variable}_hi90``, ..., as forecast rounds and fan charts take them."""
        from .._api import check_coverages

        from .._weighted import weighted_quantile

        check_coverages(coverages)
        sims = self._simulations()
        w = _weights(sims)
        out = {}
        for v in (list(variables) if variables else list(sims.names)):
            draws = sims.values[:, :, sims.names.index(v)]
            out[v] = np.nanmedian(draws, axis=0) if w is None else weighted_quantile(draws, 0.5, w, skipna=True)
            for c in coverages:
                pct = int(round(c * 100))
                out[f"{v}_lo{pct}"] = weighted_quantile(draws, (1 - c) / 2, w, skipna=True)
                out[f"{v}_hi{pct}"] = weighted_quantile(draws, (1 + c) / 2, w, skipna=True)
        return pd.DataFrame(out, index=sims.periods)

    def fan(self, variables: Sequence[str] | None = None, coverages: Sequence[float] = (0.3, 0.6, 0.9), history: int = 16) -> Any:
        """Fan charts of the draws: the median and bands at each coverage, after the recent history in the data."""
        from .._api import check_coverages

        check_coverages(coverages)
        from ..forecasting import fan_figure

        sims = self._simulations()
        names = list(variables) if variables else list(sims.names)
        title = f"Stochastic simulation, {sims.values.shape[0]} draws"
        return fan_figure(self.bands(coverages, names), self, names, coverages, history, title=title)

    def plot_data(self, kind: str | None = None, **options: Any) -> Any:
        """The fan charts' numbers as drawn, unrounded (``pymetrix.plot_data``; ``fan``'s options): the history, the
        draws' median and the central bands (``bands``), joined at the last actual value, and where the forecast
        starts."""
        from ..chart_data import plot_data

        return plot_data(self, kind, **options)

    def _plot_meta(self, kind: str, coverages: Sequence[float] = (0.3, 0.6, 0.9), **_: Any) -> dict[str, Any]:
        quantiles: dict[str, float] = {"forecast": 0.5}
        for c in coverages:
            pct = f"{int(round(100 * c))}%"
            quantiles[f"{pct} lower"], quantiles[f"{pct} upper"] = (1 - c) / 2, (1 + c) / 2
        return {"roles": {"actual": "history", "forecast": "central"}, "quantiles": quantiles,
                "transformations": {"actual": "", "*": "quantiles of the simulated draws"}}


@dataclass(frozen=True, eq=False, repr=False)
class PanelSolution(Dataset):
    """A model solved for each entity of a panel (``Model(..., over="country")``): a panel of every entity's
    solution, with each entity's own ``Solution`` (its scenario, convergence and any draws) in ``solutions``."""

    solutions: Mapping[Any, Solution] = field(default_factory=dict)
    over: str = ""
    links: tuple[str, ...] = ()  # variables each entity took from the others (Model links), solved jointly
    rounds: int = 0  # rounds of entity solutions until the links settled

    def solution(self, entity: Any) -> Solution:
        """One entity's solution."""
        if entity not in self.solutions:
            raise SpecificationError(f"no {self.over} {entity!r}; the solution has {', '.join(map(str, self.solutions))}")
        return self.solutions[entity]

    @property
    def span(self) -> tuple[str, str] | None:
        first = next(iter(self.solutions.values()), None)
        return first.span if first is not None else None

    @property
    def converged(self) -> bool:
        return all(s.converged for s in self.solutions.values())

    @property
    def status(self) -> str:
        """``failed`` if any entity's solve failed, ``unknown`` if any entity's diagnostics are missing, else as each says."""
        each = {s.status for s in self.solutions.values()}
        if "failed" in each:
            return "failed"
        return "solved" if each == {"solved"} else "converged" if each <= {"converged", "solved"} else "unknown"

    def solved(self) -> Dataset:
        """The simulated periods only, for every entity."""
        return self.select(span=self.span) if self.span else self

    def __repr__(self) -> str:
        span = f"{self.span[0]} to {self.span[1]}" if self.span else "?"
        linked = f", linked by {', '.join(self.links)} in {self.rounds} rounds" if self.links else ""
        return f"<PanelSolution {span} for {len(self.solutions)} {self.over} values{linked}>"


def _weights(sims: Any) -> Any:
    """A simulation's draw weights (None: equal, or saved before weights were kept)."""
    return getattr(sims, "weights", None)
