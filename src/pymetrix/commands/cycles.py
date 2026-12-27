"""The Date business cycles dialog (Data → Statistics): peaks, troughs and the statistics of the phases between them."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from .registry import Command, Widget, command
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session


@positional()
@command(menu="Data/Date business cycles...")
@dataclass(frozen=True)
class DateBusinessCycles(Command):
    """Date the business cycle of a series: its peaks and troughs, when its recessions began and ended, and how long
    and deep its expansions and recessions were.

    Quarterly series are dated by Harding and Pagan's BBQ: a peak is higher than the two quarters on either side of
    it, a trough lower; peaks and troughs alternate, phases last at least 2 quarters and cycles at least 5. Monthly
    series are dated by Bry and Boschan's procedure, which finds the turning points in smoothed versions of the
    series and traces them back to the series itself, with phases of at least 5 months and cycles of at least 15. Date
    the level of a series (100 times its log, so that amplitudes are per cent) for the classical cycle, or choose a
    filter under Detrend to date the growth cycle, the deviation from trend. A recession runs from the period after a
    peak through the trough. The phases are saved as a 0/1 recession series, which can shade a graph or be the events
    of Evaluate early-warning signals. In a panel each entity is dated on its own.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, date_cycles

        data = Dataset.example("sample_macro").derive(ly="100*log(y)")
        dating = date_cycles(data, "ly", detrend="hp")   # the growth cycle of output: BBQ on its HP gap
        dating.turns                                     # each peak and trough, with its value
        dating.summary()                                 # mean durations, amplitudes, cumulative movements and excess
        data = data.with_series(recession=dating.phases) # 1 in recession: for shading or as early-warning events
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Turning points", "each peak and trough: its period, its value and the periods since the one before"),
        ("Graph", "the series, its recessions shaded and its peaks and troughs marked"),
        ("Phases", "each complete expansion and recession: duration, amplitude, cumulative movement, excess and steepness"),
        ("Statistics", "Harding and Pagan's averages of these for expansions and for recessions"),
        ("{series}_recession", "with Add phases ticked: 1 in recession, 0 in expansion, added to the dataset"),
    )
    topics: ClassVar[tuple[str, ...]] = ("business-cycle-dating", "trend-cycle-filters")

    series: Annotated[str, Widget("series", depends_on="data", help="the series to date: a level (100*log of GDP) or a gap")]
    data: Annotated[str, Widget("object", source="Dataset", help="the dataset holding it (a panel: each entity dated on its own)")] = "data"
    method: Annotated[Literal["auto", "bbq", "bry_boschan"],
                      Widget("choice", help="BBQ (Harding and Pagan, quarterly) or Bry and Boschan (monthly); automatic: Bry-Boschan "
                                            "for monthly data, BBQ otherwise")] = "auto"
    detrend: Annotated[Literal["none", "hp", "hamilton", "baxter_king", "christiano_fitzgerald"],
                       Widget("choice", help="none: the classical cycle of the level; a filter: the growth cycle, the deviation "
                                             "from its trend")] = "none"
    add_phases: Annotated[bool, Widget("checkbox", label="Add phases to the dataset",
                                       help="add {series}_recession, 1 in recession and 0 in expansion")] = False
    name: str = "cycle_dating"
    k: Annotated[int, Widget("number", min=0, max=24, advanced=True, label="Window (k)",
                             help="a peak is higher than the k periods on either side; 0 = the published rule (2 quarters, "
                                  "5 months)")] = 0
    min_phase: Annotated[int, Widget("number", min=0, max=60, advanced=True, label="Shortest phase",
                                     help="periods from peak to trough or trough to peak; 0 = the published rule (2 quarters, "
                                          "5 months)")] = 0
    min_cycle: Annotated[int, Widget("number", min=0, max=120, advanced=True, label="Shortest cycle",
                                     help="periods from peak to peak or trough to trough; 0 = the published rule (5 quarters, "
                                          "15 months)")] = 0

    def validate(self, session: Session) -> list[str]:
        data = session.objects.get(self.data)
        if data is None:
            return [f"no object named {self.data!r}"]
        if not self.series:
            return ["choose the series to date"]
        if self.series not in set(getattr(data, "names", ())):
            return [f"{self.data} has no series {self.series!r}"]
        return []

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        if self.method != "auto":
            extra["method"] = self.method
        if self.detrend != "none":
            extra["detrend"] = self.detrend
        for field in ("k", "min_phase", "min_cycle"):
            if getattr(self, field):
                extra[field] = int(getattr(self, field))
        return make_call("pymetrix:date_cycles", output=self.name, recorded_by=self.command_id, data=Ref(self.data), series=self.series,
                         **extra)

    def run(self, session: Session) -> Any:
        result = self.to_call().run(session)
        if self.add_phases:
            data = session.objects[self.data]
            session.objects[self.data] = data.with_series(**{f"{self.series}_recession": result.phases})
        return result

    def to_code(self) -> str:
        code = self.to_call().to_code()
        if self.add_phases:
            code += f"\n{self.data} = {self.data}.with_series({self.series}_recession={self.name}.phases)"
        return code


_REAL_TIME_MODELS = "UnobservedComponents,FittedStateSpace,Template,FittedModel,StateSpaceSystem"


@positional()
@command(menu="Data/Real-time output gaps...")
@dataclass(frozen=True)
class RealTimeGaps(Command):
    """How much the latest estimate of the output gap is revised: a filter (or a model) run at each end period on the
    data as they were then, against the same method on the full latest data.

    For each end period from First to Last, the method is run on the data up to that period and its gap there is kept:
    the real-time estimate. Without vintages the latest data are cut at each end (quasi-real time), which shows the
    method's own end-point revisions; with Vintages (tables from Vintages from ALFRED… or Import vintages…) each
    vintaged series is as it was published when that period's figures first came out (real time), which adds the
    revisions of the data. Only the vintaged series are dated: a model's other inputs come from the latest data cut
    at each end, so a later revision of theirs can enter, and the study is then partial real time; the Estimates
    table's coverage column, the summary and the provenance say which inputs were vintaged and which were not. (In
    code, ``real_time(..., strict=True)`` refuses such a study.) The final estimate is the method on the full latest
    data. The summary gives Orphanides
    and van Norden's revision statistics: the mean and standard deviation of final less real time, the correlation of
    the two, the noise-to-signal ratio and the share of periods where they have opposite signs.

    Choose a filter (its settings appear below it) and the series it filters, or a model instead: an unobserved
    components model, a fitted state-space model, a model template such as the multivariate filter, or a model
    estimated from one. Its parameters are held (an unobserved-components specification is estimated once on the full
    data), unless Re-estimate at each end is ticked. Run it for two methods and compare the results with
    ``compare``.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import HP, Dataset, Hamilton, real_time

        data = Dataset.example("sample_macro").derive(ly="100*log(y)")
        hp = real_time(HP(), data, ("2010Q1", "2024Q4"), variable="ly")      # the latest data cut at each end
        hp.statistics()                     # final less real time: mean, standard deviation, noise to signal, ...
        hp.compare(real_time(Hamilton(), data, ("2010Q1", "2024Q4"), variable="ly"))
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "the revision statistics of Orphanides and van Norden, with their definitions"),
        ("Graph", "the real-time estimates against the final ones, by end period"),
        ("Revisions", "final less real time, by end period"),
        ("Estimates", "each end period's real-time and final estimate, the revision and the observations used"),
    )
    topics: ClassVar[tuple[str, ...]] = ("real-time-gaps", "trend-cycle-filters")

    data: Annotated[str, Widget("object", source="Dataset", help="the latest data")] = "data"
    variable: Annotated[str, Widget("series", depends_on="data", help="the series a filter splits, e.g. 100*log of real GDP; "
                                                                      "a model takes its own observed series")] = ""
    method: Annotated[str, Widget("extension", source="filters",
                                  help="the filter: HP, Hamilton, Christiano-Fitzgerald, a trailing moving average (two-sided "
                                       "Baxter-King and centred averages give no estimate at the end)")] = "HP"
    settings: Annotated[str, Widget("options", depends_on="method", source="filters", group="Filter settings",
                                    help="the chosen filter's settings; empty = its defaults for the data's frequency")] = ""
    model: Annotated[str, Widget("object", source=_REAL_TIME_MODELS, empty="the filter above", label="Model instead of a filter",
                                 help="an unobserved-components model, a fitted state-space model, a model template (the "
                                      "multivariate filter) or a model estimated from one")] = ""
    first: Annotated[str, Widget("period", label="First end period", help="the first period at which the gap is estimated in real time, e.g. 2010Q1")] = ""
    last: Annotated[str, Widget("period", label="Last end period", help="the last one, e.g. 2024Q4 (at most the data's last period)")] = ""
    reestimate: Annotated[bool, Widget("checkbox", label="Re-estimate at each end",
                                       help="estimate the model's parameters again on each end's data; otherwise they are held")] = False
    name: str = "real_time_gaps"
    vintages: Annotated[str, Widget("object", source="VintageTable,VintageArchive", multiple=True, advanced=True,
                                    help="tables of vintages, one per series: each end uses the data as published when its "
                                         "figures first came out (real time); empty = the latest data cut at each end")] = ""
    gap: Annotated[str, Widget("text", advanced=True, label="Gap variable",
                               help="the model variable or state that is the gap; empty = y_gap for a model, cycle for a "
                                    "state-space model")] = ""
    workers: Annotated[int, Widget("number", min=1, max=64, advanced=True, help="processes to run the end periods in at once")] = 1

    def _method(self) -> Any:
        from ..forms import build
        from ..plugins import registry

        return build(registry("filters").get(self.method), self.settings)

    def validate(self, session: Session) -> list[str]:
        from ..data import Dataset

        errors = []
        data = session.objects.get(self.data)
        if not isinstance(data, Dataset):
            errors.append(f"no dataset named {self.data!r}")
        if self.model:
            if self.model not in session.objects:
                errors.append(f"no object named {self.model!r}")
        else:
            try:
                self._method()
            except (KeyError, TypeError, ValueError) as exc:
                errors.append(str(exc))
            if not self.variable:
                errors.append("choose the series to filter")
            elif isinstance(data, Dataset) and self.variable not in data.names:
                errors.append(f"{self.data} has no series {self.variable!r}")
        for field, value in (("First end period", self.first), ("Last end period", self.last)):
            if not str(value).strip():
                errors.append(f"{field}: a period, e.g. 2010Q1")
        for name in [n.strip() for n in self.vintages.replace(";", ",").split(",") if n.strip()]:
            if name not in session.objects:
                errors.append(f"no vintages named {name!r}")
        return errors

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra: dict[str, Any] = {}
        names = [n.strip() for n in self.vintages.replace(";", ",").split(",") if n.strip()]
        if names:
            extra["vintages"] = Ref(names[0]) if len(names) == 1 else [Ref(n) for n in names]
        if self.reestimate:
            extra["reestimate"] = True
        if int(self.workers) > 1:
            extra["workers"] = int(self.workers)
        if self.variable:
            extra["variable"] = self.variable
        if self.gap.strip():
            extra["gap"] = self.gap.strip()
        method = Ref(self.model) if self.model else self._method()
        return make_call("pymetrix:real_time", output=self.name, recorded_by=self.command_id, method=method, data=Ref(self.data),
                         ends=(self.first.strip(), self.last.strip()), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()
