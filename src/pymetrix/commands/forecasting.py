"""The Forecast menu: rounds, judgement, the store of rounds, and backtests."""

from __future__ import annotations

from dataclasses import dataclass
import contextlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Annotated, Any, ClassVar, Literal

from ..errors import SpecificationError
from .registry import Command, Widget, command, renamed_fields
from .._positional import positional

if TYPE_CHECKING:
    from .session import Session

_TOPICS: tuple[str, ...] = ("forecast-workflow",)
_LOSS = Literal["squared", "absolute", "lin-lin", "linex", "quantile", "crps", "log score", "crps left", "crps right", "crps centre", "crps tails"]
_TAU = Widget("number", min=0.01, max=0.99, step=0.05, advanced=True, help="lin-lin loss: the weight on under-forecasts (0.5 is symmetric); quantile score: the level (0.05: the 5% quantile)")
_LINEX = Widget("number", min=-10, max=10, step=0.5, advanced=True, help="linex loss: a > 0 makes under-forecasts costlier, a < 0 over-forecasts")


def _names(text: str) -> list[str]:
    return [s.strip() for s in text.split(",") if s.strip()]


def _cells(text: str) -> dict[str, float]:
    """``"2026Q4=-0.3, 2027Q1=-0.1"`` -> {"2026Q4": -0.3, "2027Q1": -0.1}."""
    out = {}
    for part in _names(text):
        period, sep, value = part.partition("=")
        if not sep:
            raise SpecificationError(f"write each change as period=value, e.g. 2026Q4=-0.3 (not {part!r})")
        out[period.strip()] = float(value)
    return out


def _is_forecast(obj: Any) -> bool:
    """A forecast a round or a fan chart can be made from: a ``Forecast``, a model ``Solution``, or data with forecast
    intervals."""
    kinds = {c.__name__ for c in type(obj).__mro__}
    if kinds & {"Forecast", "Solution", "ForecastRound"}:
        return True
    cols = [str(c) for c in getattr(getattr(obj, "frame", None), "columns", [])]
    return any(c.endswith("_lower") for c in cols) and any(c.endswith("_upper") for c in cols)


def _target(session: Session, forecast: str) -> str | None:
    """The variable an equation's forecast forecasts (its single ``forecast`` column): what its metadata says, else
    the dependent variable of the fit that made it, as the session recorded it. None for other forecasts."""
    fc = session.objects.get(forecast)
    frame = getattr(fc, "frame", None)
    if frame is None or "forecast" not in frame.columns:
        return None
    said = (getattr(getattr(fc, "meta", None), "extra", None) or {}).get("target")
    if isinstance(said, str) and said:
        return said
    record = session.producer(forecast)
    fit = session.objects.get(getattr(getattr(record, "command", None), "fit", None) or "")
    found = getattr(getattr(fit, "equation", None), "dependent", None) or getattr(fit, "dependent", None)
    return found if isinstance(found, str) and found else None


def saved_rounds(folder: str) -> list[dict[str, Any]]:
    """The rounds saved in the forecast store ``folder``, oldest first: each round's name, when it was made and its last
    observed period ({"name", "made", "data_end"}), read from their records. Empty when there is no such store."""
    import json
    from pathlib import Path

    if not folder or not str(folder).strip():
        return []
    try:
        files = sorted(Path(str(folder).strip()).expanduser().glob("*.json"))
    except OSError:
        return []
    out = []
    for path in files:
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(record, dict) and isinstance(record.get("name"), str):
            out.append({"name": record["name"], "made": str(record.get("made") or ""), "data_end": record.get("data_end")})
    return sorted(out, key=lambda r: r["made"])


def round_label(entry: Mapping[str, Any]) -> str:
    """How a saved round reads in a list: "Committee sign-off · made 2026-02-20 09:00 · data to 2024Q4"."""
    made = str(entry.get("made") or "").replace("T", " ")[:16]
    parts = [str(entry["name"])] + ([f"made {made}"] if made else []) + [f"data to {entry.get('data_end') or 'not known'}"]
    return " · ".join(parts)


@positional()
@command(menu="Forecast/Make round...")
@dataclass(frozen=True)
class MakeRound(Command):
    """Make a forecast round from a forecast: an equation's, a VAR's or a model solution's.

    A round records the forecast paths with when they were made, the last period of data used, and notes. For an
    equation's forecast, name the variable it forecasts. For a model solution, list the variables to keep. A
    simulated, Bayesian or bounded forecast's own interval quantiles are kept, and the round's fan chart draws them.

    Data used for this forecast starts on the dataset the forecast was made from, which sets the round's last observed
    period (the preview's Last observed row). Where that is not recorded (a model solution, a forecast imported or
    typed in), it starts empty: choose the data, or the round records its cutoff as not known.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = _TOPICS
    # the dialog: the forecast and the data it used (beside each other, as the preview's cutoff comes from them), its
    # variable, the round's name; the notes last, under their own heading, so the preview stays in view
    form_order: ClassVar[tuple[str, ...]] = ("forecast", "data", "as_name", "round_name", "variables", "name", "notes")
    note_fields: ClassVar[tuple[str, ...]] = ("data",)

    forecast: Annotated[str, Widget("object", source="Dataset,Solution", help="a forecast (from Estimate > Forecast) or a model solution")]
    round_name: Annotated[str, Widget("text", help="how the round is known in the store, e.g. 2026Q3 baseline; one name per round")]
    data: Annotated[str, Widget("object", source="Dataset", empty="not recorded",
                                help="the data the forecast used: it sets the round's last observed period; empty = not "
                                     "known (the round records no cutoff)")] = "data"
    variables: Annotated[str, Widget("text", help="variables to keep; empty = all the forecast's")] = ""
    as_name: Annotated[str, Widget("text", help="for an equation's forecast: the variable it forecasts")] = ""
    notes: Annotated[str, Widget("multiline", group="Notes and sign-off", lines=3, help="assumptions, story, sign-off")] = ""
    name: str = "forecast_round"
    made: Annotated[str, Widget("hidden", help="when the round was made (set when the step first runs, so opening a project "
                                                "or running its script keeps it)")] = ""

    def as_recorded(self) -> MakeRound:
        """The step as recorded: with the time the round is made, fixed when it first runs."""
        from dataclasses import replace

        from ..forecasting import _now

        return self if self.made else replace(self, made=_now())

    @staticmethod
    def preferred(session: Session, values: Mapping[str, Any]) -> dict[str, Any]:
        """Start on the newest forecast (not the data it was made from): a ``Forecast``, a model solution, or data with
        forecast intervals (``<v>_lower`` and ``<v>_upper``)."""
        names = [n for n, o in session.objects.items() if _is_forecast(o)]
        return {"forecast": names[-1]} if names else {}

    @staticmethod
    def follows(session: Session, values: Mapping[str, Any]) -> dict[str, Any]:
        """Data and Forecast variable follow the forecast chosen: the dataset it was made from, as the session recorded
        it (none when that is not known: a model solution, an imported forecast), and an equation's forecast's target."""
        from .sources import made_from

        forecast = values.get("forecast") or ""
        if forecast not in session.objects:
            return {}
        out: dict[str, Any] = {"data": made_from(session, forecast) or ""}
        target = _target(session, forecast)
        if target:
            out["as_name"] = target
        return out

    @staticmethod
    def form_notes(session: Session, values: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
        """Under Data: other data chosen than the forecast was made from, or, that not being known, what leaving it
        empty means."""
        from .sources import made_from

        forecast, data = values.get("forecast") or "", values.get("data") or ""
        if forecast not in session.objects:
            return {}
        source = made_from(session, forecast)
        if source and data and data != source:
            return {"data": (f"{forecast} was made from {source}; the round's last observed period will come from {data}.", "warning")}
        if not source and not data:
            return {"data": (f"The data {forecast} used is not recorded: choose it, or the round records its last observed "
                             "period as not known.", "note")}
        if not source:
            return {"data": (f"The data {forecast} used is not recorded: check {data} is what it used.", "warning")}
        return {}

    def _target_label(self, session: Session) -> str:
        """What the preview's cutoff is of: the forecast variable, or the one variable kept ("Last observed gdp")."""
        if self.as_name:
            return self.as_name
        found = self._periods(session)
        fc = session.objects.get(self.forecast)
        frame = getattr(fc, "frame", None)
        keep = _names(self.variables) or ([c for c in frame.columns if not str(c).endswith(("_se", "_lower", "_upper", "_sd", "_median"))]
                                         if frame is not None else [])
        return keep[0] if found is not None and len(keep) == 1 else "data"

    def _periods(self, session: Session) -> tuple[Any, Any] | None:
        """The forecast's periods with values, and the data's last period before them (as the round records it)."""
        fc, data = session.objects.get(self.forecast), session.objects.get(self.data)
        frame = getattr(fc, "frame", None)
        if frame is None or not len(frame.index):
            return None
        keep = _names(self.variables) or [c for c in frame.columns if not str(c).endswith(("_se", "_lower", "_upper", "_sd", "_median"))]
        have = frame[[c for c in keep if c in frame.columns]].dropna(how="all").index if keep else frame.index
        last = None
        if data is not None and getattr(data, "time_axis", None) is not None and len(have):
            present = [v for v in keep if v in data.names] or ([self.as_name] if self.as_name in data.names else [])
            if present:
                observed = data.frame[present].dropna(how="all").index
                with contextlib.suppress(TypeError):
                    before = observed[observed < have[0]]
                    last = before[-1] if len(before) else None
        return have, last

    def _is_the_data(self, session: Session) -> bool:
        fc = session.objects.get(self.forecast)
        return fc is not None and (self.forecast == self.data or fc is session.objects.get(self.data))

    def preview_rows(self, session: Session) -> dict[str, Any] | None:
        """The round the dialog would make: its periods and the data's last period before them; it cannot be made from
        the data the forecast used (its history is not a forecast)."""
        if self.forecast not in session.objects:
            return None
        found = self._periods(session)
        if found is None or not len(found[0]):
            return {"headings": ["", ""], "rows": [], "marks": [], "summary": f"{self.forecast} has no periods", "ok": False}
        have, last = found
        unknown = "not known (no data chosen)" if not self.data else f"not known ({self.data} has no observations of it before {have[0]})"
        rows = [["periods in the round", f"{have[0]} to {have[-1]} ({len(have)})"],
                [f"Last observed {self._target_label(session)}", str(last) if last is not None else unknown]]
        if self._is_the_data(session):
            return {"headings": ["", ""], "rows": rows, "marks": ["error", ""], "ok": False,
                    "summary": f"{self.forecast} is the data, not a forecast of it: choose the forecast (Estimate > Forecast)."}
        looks = _is_forecast(session.objects[self.forecast]) or "forecast" in getattr(session.objects[self.forecast], "names", ())
        summary = f"The round will hold {len(have)} period{'s' if len(have) != 1 else ''}, {have[0]} to {have[-1]}."
        if not looks:
            summary += f" {self.forecast} has no forecast record or intervals: check it is a forecast, not data."
        return {"headings": ["", ""], "rows": rows, "marks": ["" if looks else "warning", ""], "summary": summary, "ok": True}

    def validate(self, session: Session) -> list[str]:
        missing = [n for n in (self.forecast, self.data) if n and n not in session.objects]
        problems = [f"no object named {n!r}" for n in missing] + ([] if self.round_name.strip() else ["give the round a name"])
        if not missing and self._is_the_data(session):
            problems.append(f"{self.forecast} is the data the forecast used, not a forecast: choose the forecast itself")
        elif not missing and getattr(session.objects[self.forecast], "frame", None) is not None \
                and ((found := self._periods(session)) is None or not len(found[0])):
            problems.append(f"{self.forecast} has no forecast values: every period is missing. An equation's forecast is missing "
                            "where its regressors are: check that the exogenous variables reach the forecast periods, or "
                            "forecast only the periods they cover")
        return problems

    def to_call(self, session: Session) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        data = Ref(self.data) if self.data in session.objects else None  # sets the last data period, when there is one
        return make_call("pymetrix:forecast_round.from_forecast", output=self.name, recorded_by=self.command_id, name=self.round_name,
                         forecast=Ref(self.forecast), variables=_names(self.variables) or None, data=data, notes=self.notes,
                         as_name=self.as_name or None, made=self.made or None)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        args = [repr(self.round_name), self.forecast]
        if _names(self.variables):
            args.append(f"variables={_names(self.variables)!r}")
        if self.data:
            args.append(f"data={self.data}")
        if self.notes:
            args.append(f"notes={self.notes!r}")
        if self.as_name:
            args.append(f"as_name={self.as_name!r}")
        if self.made:
            args.append(f"made={self.made!r}")
        return f"{self.name} = ForecastRound.from_forecast({', '.join(args)})"


@positional()
@command(menu="Forecast/Adjust round...")
@dataclass(frozen=True)
class AdjustRound(Command):
    """Judgement: change a round's path of one variable in some periods, with the reason.

    Write the changes as period=value, separated by commas (2026Q4=-0.3, 2027Q1=-0.1). Add adds them to the path;
    Set replaces it. Every change is logged with the path before it. Judgement recentres the fan chart on the
    adjusted path. Its width still comes from the model's forecast: the forecast's own bands, where the round keeps
    them, move with the path. Judgement does not recondition the model: changing a value the forecast was conditioned
    on overrides the condition in the issued path, which the round's views say (rerun the conditional forecast to
    condition on the new value).
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = _TOPICS

    round: Annotated[str, Widget("object", source="ForecastRound", help="the round to adjust; the path before judgement is kept")]
    variable: Annotated[str, Widget("text", help="one of the round's variables; only its path changes, not others linked to it")]
    changes: Annotated[str, Widget("text", help="period=value, ... e.g. 2026Q4=-0.3, 2027Q1=-0.1")]
    reason: Annotated[str, Widget("text", help="why: part of the forecast's record")]
    how: Annotated[Literal["add", "set"], Widget("choice", help="add to the path, or set it")] = "add"

    def validate(self, session: Session) -> list[str]:
        try:
            _cells(self.changes)
        except ValueError as exc:
            return [str(exc)]
        return [] if self.reason.strip() else ["give the reason for the adjustment"]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:forecast_round.adjust", Ref(self.round), output=self.round, recorded_by=self.command_id,
                         variable=self.variable, values=_cells(self.changes), reason=self.reason, how=self.how)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


def _numbers_or_cells(text: str, what: str) -> Any:
    """``"0.2"`` -> 0.2; ``"0, 0.1, 0.2"`` -> [0, 0.1, 0.2] (one per period); ``"2026Q4=0.2, 2027Q1=0.3"`` -> a mapping."""
    if "=" in text:
        return _cells(text)
    try:
        values = [float(x) for x in _names(text)]
    except ValueError:
        raise SpecificationError(f"the {what} is a number, one number per period separated by commas, or period=value, ... "
                                 f"(not {text!r})") from None
    return values[0] if len(values) == 1 else values


@positional()
@command(menu="Forecast/Fan chart...")
@dataclass(frozen=True)
class MakeFanChart(Command):
    """A fan chart with a balance of risks, as the Bank of England publishes it: around the forecast path, each
    period's two-piece normal, with an uncertainty and a skew.

    The path (a round's, or a forecast's) is each period's mode, the single most likely value. The uncertainty is
    the standard deviation there would be without skew: from a backtest of the model, the root mean squared error of
    its past forecasts at each horizon (as the Bank sets it from its own past errors); given, one number or one per
    period; or the forecast's own standard errors (a model's forecast with draws: the standard deviation of its
    stochastic simulation in each period). The skew is the judgement of the balance of risks: the mean less
    the mode, positive for upside risks (or the Bank's gamma, between -1 and 1). It moves probability to one side of
    the mode without moving the mode: the path stays the central projection, and the mean and the probabilities
    change.

    The chart has nine bands of 10% each, the darkest the 10% around the mode, 90% in all; Thresholds adds the
    probability of being below and above each (inflation above 3%, below 1%). The window's Quantiles tab has the 5%,
    15%, ..., 95% quantiles by period.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = ("fan-charts", "forecast-workflow")

    forecast: Annotated[str, Widget("object", source="ForecastRound,Dataset", help="a forecast round, or a forecast (from Estimate > Forecast): its path is the mode")]
    variable: Annotated[str, Widget("text", help="the variable to chart; empty when the forecast has only one")] = ""
    uncertainty_from: Annotated[Literal["backtest", "given", "forecast"],
                                Widget("choice", help="backtest: its RMSE at each horizon; given: the numbers below; "
                                                      "forecast: the forecast's own standard errors (a model's "
                                                      "stochastic simulation: its draws' standard deviation)")] = "backtest"
    backtest: Annotated[str, Widget("object", source="Backtest", show_if=("uncertainty_from", ("backtest",)), required=True,
                                    help="a backtest of the model, run far enough ahead to cover every period of the fan")] = ""
    uncertainty: Annotated[str, Widget("text", show_if=("uncertainty_from", ("given",)),
                                       help="one number for every period, or one per period separated by commas, or period=value, ...")] = ""
    skew: Annotated[str, Widget("text", help="the balance of risks: one number, one per period, or period=value, ... "
                                             "(0 elsewhere); positive for upside risks")] = "0"
    skew_measure: Annotated[Literal["mean-mode", "gamma"], Widget("choice", help="mean-mode: the skew is the mean less the mode, "
                                                                                 "in the variable's units (the Bank's); gamma: between -1 and 1")] = "mean-mode"
    thresholds: Annotated[str, Widget("text", help="levels to give the probability of being below and above, e.g. 1, 3")] = ""
    data: Annotated[str, Widget("object", source="Dataset", help="the data, for the history the fan starts from and the "
                                                                 "last period of data; empty = the round's own")] = "data"
    note: Annotated[str, Widget("text", help="a line under the chart: how the fan was made, e.g. model-based uncertainty "
                                             "with a judgemental skew")] = ""
    bands: Annotated[Literal["highest-density", "equal-tailed"],
                     Widget("choice", advanced=True, help="highest-density: the narrowest bands, around the mode (the Bank's); "
                                                          "equal-tailed: between quantiles, the same probability in each tail")] = "highest-density"
    name: str = "fan"

    @staticmethod
    def preferred(session: Session, values: Mapping[str, Any]) -> dict[str, Any]:
        """Start on the newest forecast or round, and on its own standard errors when it has them (a backtest only when
        it has none and there is one to choose)."""
        names = [n for n, o in session.objects.items() if _is_forecast(o)]
        out: dict[str, Any] = {"forecast": names[-1]} if names else {}  # (a field the Next menu filled in is kept)
        chosen = session.objects.get(values.get("forecast") if values.get("forecast") in names else out.get("forecast", ""))
        paths = getattr(chosen, "paths", None)
        frame = paths if paths is not None else getattr(chosen, "frame", None)
        if (frame is not None and any(str(c).endswith("_se") for c in frame.columns)) or getattr(chosen, "simulation", None) is not None:
            out["uncertainty_from"] = "forecast"
        return out

    def validate(self, session: Session) -> list[str]:
        problems = [f"no object named {n!r}" for n in (self.forecast,) if n not in session.objects]
        if self.uncertainty_from == "backtest" and self.backtest not in session.objects:
            problems.append("choose the backtest whose errors set the uncertainty" if not self.backtest else f"no object named {self.backtest!r}")
        if self.uncertainty_from == "given" and not self.uncertainty.strip():
            problems.append("give the uncertainty: one number, or one per period")
        try:
            self._arguments()
        except (SpecificationError, ValueError) as exc:
            problems.append(str(exc))
        return problems

    def _arguments(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        if self.variable.strip():
            out["variable"] = self.variable.strip()
        if self.uncertainty_from == "given":
            out["uncertainty"] = _numbers_or_cells(self.uncertainty, "uncertainty")
        skew = _numbers_or_cells(self.skew or "0", "skew")
        if skew != 0:
            out["skew"] = skew
        if self.skew_measure != "mean-mode":
            out["skew_measure"] = self.skew_measure
        thresholds = [float(t) for t in _names(self.thresholds)]
        if thresholds:
            out["thresholds"] = thresholds
        if self.bands != "highest-density":
            out["bands"] = self.bands
        if self.note.strip():
            out["note"] = self.note.strip()
        return out

    def to_call(self, session: Session | None = None) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        extra = self._arguments()
        if self.uncertainty_from == "backtest":
            extra["backtest"] = Ref(self.backtest)
        if self.data and (session is None or self.data in session.objects):
            extra["data"] = Ref(self.data)
        return make_call("pymetrix:fan_chart", output=self.name, recorded_by=self.command_id, forecast=Ref(self.forecast), **extra)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Forecast/Save round...")
@dataclass(frozen=True)
class SaveRound(Command):
    """Save a round in a forecast store: a folder that keeps every round, for comparison and evaluation.

    Each round is written as a Parquet file of its paths and a JSON record of when it was made, the last period of
    data used, its notes and every judgemental adjustment. Keeping each round unchanged is what lets you later compare
    rounds, chart how forecasts of a variable evolved, and judge the forecasts against what happened. Saving the same
    round again does nothing; a different round under an existing name is refused unless Overwrite is ticked, which
    loses the earlier record.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = _TOPICS
    writes_files: ClassVar[bool] = True  # the store's files: never written while a project opens
    destination_field: ClassVar[str] = "folder"

    round: Annotated[str, Widget("object", source="ForecastRound", help="the round to save, under its own name")]
    folder: Annotated[str, Widget("text", help="the store's folder, e.g. forecasts; keep one per forecast process so rounds stay comparable")] = "forecasts"
    overwrite: Annotated[bool, Widget("checkbox", help="replace a different round saved under the same name; its earlier record is lost")] = False

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        from ..forecasting import ForecastStore

        return make_call("pymetrix:forecast_store.save", ForecastStore(self.folder), recorded_by=self.command_id,
                         rnd=Ref(self.round), overwrite=self.overwrite)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Forecast/Compare rounds...")
@dataclass(frozen=True)
class CompareRounds(Command):
    """Two rounds from a store side by side, with the revisions between them.

    For each variable the table shows both rounds' paths and the revision (new less old), period by period. Revisions
    are the record of how the forecast changed: separate those that come from new data (the later round's last data
    period is later) from those that come from judgement or a changed model, which the rounds' notes and adjustment
    logs explain. Persistent revisions in one direction can be a sign that a model or assumption is biased.

    The table's notes say what changed between the rounds besides the numbers: the data they started from (the last
    period, the data asked for, a fingerprint of the data used), the model (its specification and estimation sample),
    the forecast's periods and settings, the conditions, and each judgement added, removed or changed with its reason.
    In code, ``store.changes(old, new)`` lists them item by item.

    Choose the Round store first: Earlier round and Later round list the rounds saved in it, each with when it was made
    and its last observed period. On a saved round, Next > Compare with a saved round… opens this with its store and
    the round filled in.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = _TOPICS
    form_order: ClassVar[tuple[str, ...]] = ("folder", "old", "new")  # the store first: the rounds are picked from it

    old: Annotated[str, Widget("round", depends_on="folder", help="the earlier round in the store; revisions are measured from it")]
    new: Annotated[str, Widget("round", depends_on="folder", help="the later round; each revision is this round's value less the earlier one's")]
    folder: Annotated[str, Widget("text", help="the forecast store holding both rounds, as given when they were saved")] = "forecasts"
    variables: Annotated[str, Widget("text", help="variables; empty = all both rounds have")] = ""
    name: str = "revisions"

    @staticmethod
    def preferred(session: Session, values: Mapping[str, Any]) -> dict[str, Any]:
        """Start on the store the last round was saved to (Save round), with its two latest rounds."""
        folder = next((r.command.folder for r in reversed(session.history)
                       if r.ok and type(r.command).__name__ == "SaveRound"), None) or values.get("folder") or ""
        names = [r["name"] for r in saved_rounds(folder)]
        out: dict[str, Any] = {"folder": folder} if folder else {}
        if len(names) >= 2:
            out |= {"old": names[-2], "new": names[-1]}
        return out

    @staticmethod
    def next_from(session: Session, name: str) -> dict[str, Any] | None:
        """Next > Compare with a saved round… on a round saved to a store (Save round): that store, the round as the
        later one and the round saved before it as the earlier one. None for a round not saved."""
        rnd = session.objects.get(name)
        folder = next((r.command.folder for r in reversed(session.history) if r.ok and type(r.command).__name__ == "SaveRound"
                       and getattr(r.command, "round", None) == name), None)
        if folder is None or not hasattr(rnd, "name"):
            return None
        names = [r["name"] for r in saved_rounds(folder)]
        others = [n for n in names if n != rnd.name]
        earlier = names[:names.index(rnd.name)] if rnd.name in names else others
        return {"folder": folder, "new": rnd.name, "old": (earlier or others or [""])[-1]}

    def to_call(self) -> Any:
        from ..calls import make_call

        from ..forecasting import ForecastStore

        return make_call("pymetrix:forecast_store.compare", ForecastStore(self.folder), output=self.name, recorded_by=self.command_id,
                         old=self.old, new=self.new, variables=_names(self.variables) or None)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Forecast/Revisions to a round...")
@dataclass(frozen=True)
class RoundRevisions(Command):
    """Two rounds in the session side by side, with the revisions between them: no store needed.

    For each variable the table shows both rounds' paths and the revision (the later round less the earlier), period by
    period, over the periods either has. Its notes say what changed between the rounds besides the numbers: the data
    they started from, the model and its sample, the forecast's settings and periods, the conditions, and each judgement
    added, removed or changed with its reason. Compare rounds does the same for rounds saved in a store.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = _TOPICS

    old: Annotated[str, Widget("object", source="ForecastRound", help="the earlier round; revisions are measured from it")]
    new: Annotated[str, Widget("object", source="ForecastRound", help="the later round; each revision is its value less the earlier one's")]
    variables: Annotated[str, Widget("text", help="variables; empty = all both rounds have")] = ""
    name: str = "revisions"

    def validate(self, session: Session) -> list[str]:
        problems = [f"no object named {n!r}" for n in (self.old, self.new) if n not in session.objects]
        if not problems and self.old == self.new:
            problems.append("choose two different rounds")
        return problems

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:forecast_round.compare", Ref(self.new), output=self.name, recorded_by=self.command_id,
                         earlier=Ref(self.old), variables=_names(self.variables) or None)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Forecast/Score round...")
@dataclass(frozen=True)
class ScoreRound(Command):
    """A round's forecasts against what happened: each forecast period with an outturn in the data, its horizon, the
    issued forecast, the model's before judgement, the outturn and the error (outturn less forecast).

    The notes give each variable's RMSE, MAE and mean error, for the issued paths and, where judgement changed them,
    for the model's, so the judgement is scored too. The outturns are the data as they are now: revised figures, not
    the first releases the round would have been judged on at the time (load a vintage to score against those). A
    handful of outturns is a record, not a test: Backtest gives a model's track record over many origins.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = _TOPICS

    round: Annotated[str, Widget("object", source="ForecastRound", help="the round to score, made before the outturns came in")]
    data: Annotated[str, Widget("object", source="Dataset", help="the data with the outturns")] = "data"
    variables: Annotated[str, Widget("text", help="variables; empty = all the round's that the data have")] = ""
    name: str = "scores"

    def validate(self, session: Session) -> list[str]:
        return [f"no object named {n!r}" for n in (self.round, self.data) if n not in session.objects]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:forecast_round.score", Ref(self.round), output=self.name, recorded_by=self.command_id,
                         data=Ref(self.data), variables=_names(self.variables) or None)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Forecast/Backtest...")
@dataclass(frozen=True)
class RunBacktest(Command):
    """Evaluate a forecasting model out of sample: re-estimate it at each origin and forecast ahead.

    Choose a fitted equation, VAR or exponential smoothing model: it is re-estimated on the data up to each origin
    (Start to End) and forecast Horizon periods ahead, and the forecasts are compared with what happened.

    This pseudo out-of-sample exercise mimics real-time forecasting, so it is a fairer guide to forecast accuracy than
    the in-sample fit; but it uses the latest data release throughout, not the data as first published, and so tends
    to flatter them. Forecasts at every horizon from 1 to Horizon are kept, and the accuracy table gives the RMSE, MAE and
    mean error by variable and horizon; a mean error far from zero signals bias. An expanding window uses all data to
    each origin; a rolling window adapts to structural change at the cost of noisier estimates. Use enough origins
    (a few dozen) for the comparisons and tests to mean much.

    For a real-time backtest, give Vintages: for each origin, the dataset as it was then (origin=dataset, separated by
    commas, one for every origin from Start to End). The model is then re-estimated and forecast from the data
    available at each origin, while the errors are measured against the latest release (Data), or, with Score against,
    against each period's first or k-th release in the Vintages (a period whose release is not among them, such as a
    target after the last origin, is not scored).

    A logit or probit equation's forecasts are probabilities of the event, from its regressors in each target period
    (lag them for genuine forecasts): the result adds their Brier and log scores with Murphy's decomposition, the hit
    and false-alarm rates and Kuipers score of forecasting the event at a probability of 0.5 with Pesaran and
    Timmermann's test, the ROC curve, a calibration table and a reliability diagram; Evaluate probability forecasts
    scores one horizon at another threshold.
    """
    maturity: ClassVar[str] = "stable"

    topics: ClassVar[tuple[str, ...]] = _TOPICS

    fit: Annotated[str, Widget("object", source="FittedEquation,FittedVAR,FittedExponentialSmoothing,FittedSARIMA,FittedTheta,FittedSTLForecast,FittedBMA,FittedThresholdAR,FittedLearner", help="the estimate to re-estimate at each origin")]
    start: Annotated[str, Widget("period", help="first period at which the model is re-estimated and forecasts made; leave enough data before it")]
    end: Annotated[str, Widget("period", help="last forecast origin; forecasts whose targets lie beyond the data have no error")]
    data: Annotated[str, Widget("object", source="Dataset", empty="estimation data",
                                help="the data the model is re-estimated on and its forecasts scored against: the data it was "
                                     "estimated on, unless you choose other data (said beside the field); empty = the estimation "
                                     "data")] = "data"
    horizon: Annotated[int, Widget("number", min=1, max=40, help="longest horizon forecast at each origin; every horizon from 1 up to it is kept")] = 8
    window: Annotated[int, Widget("number", min=0, max=1000, advanced=True,
                                  help="estimate on the last N periods to each origin (a rolling window); 0 = all of them (expanding)")] = 0
    name: str = "backtest_result"
    vintages: Annotated[str, Widget("text", advanced=True, help="real time: origin=dataset for every origin, e.g. 2015Q1=v2015q1, 2015Q2=v2015q2 "
                                                 "(the data as they were then); empty = the latest data throughout")] = ""
    outturn: Annotated[Literal["latest", "first", "release"], Widget("choice", advanced=True,
                                                                      help="what the forecasts are scored against: the latest data "
                                                                           "(Data), each period's first release, or its k-th release; a "
                                                                           "release is read from the Vintages, in the order of the origins")] = "latest"
    release: Annotated[int, Widget("number", min=1, max=40, advanced=True, show_if=("outturn", ("release",)),
                                   help="which release to score against: 1 the first, 2 the second...")] = 2

    note_fields: ClassVar[tuple[str, ...]] = ("fit", "data")  # the dialog's lines under these fields (form_notes)

    def as_recorded(self, session: Session) -> RunBacktest:
        """The step as recorded: Data left empty is the data the model was estimated on, named (as Forecast's)."""
        from dataclasses import replace

        from .sources import made_from

        source = made_from(session, self.fit) if not self.data else None
        return replace(self, data=source) if source else self

    @staticmethod
    def follows(session: Session, values: Mapping[str, Any]) -> dict[str, Any]:
        """Data follows the model chosen, as Forecast's: the dataset it was estimated on, as the session recorded it;
        when that is not recorded, the one dataset with the series it reads, or (several have them) none, for a choice."""
        from .builtin import _data_of_fit

        return _data_of_fit(session, values)

    @staticmethod
    def form_notes(session: Session, values: Mapping[str, Any]) -> dict[str, tuple[str, str]]:
        """"Estimated on: release" under the model; other data chosen than that, said under Data ("Backtest uses data;
        model estimated on release"); or (not recorded, several datasets with its series) the choice to make, which
        holds OK."""
        from .builtin import _fit_data_notes

        return _fit_data_notes(session, values, allow_empty=True, what="Backtest")

    def validate(self, session: Session) -> list[str]:
        missing = [n for n in (self.fit, *([self.data] if self.data else [])) if n not in session.objects]
        problems = [f"no object named {n!r}" for n in missing] + ([] if self.data else [f"choose the data to backtest on: the data {self.fit} was estimated on is not recorded"])
        problems += [] if self.start and self.end else ["give the first and last origins"]
        try:
            vintages = _vintages(self.vintages)
        except SpecificationError as exc:
            return problems + [f"vintages: {exc}"]
        if self.outturn != "latest" and not vintages:
            problems.append("score against a release only with Vintages: the releases are read from them")
        if self.outturn == "release" and int(self.release) < 1:
            problems.append("the release number is 1 or more")
        return problems + [f"vintages: no object named {n!r}" for n in dict.fromkeys(vintages.values()) if n not in session.objects]

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        outcomes = None if self.outturn == "latest" else "first" if self.outturn == "first" else int(self.release)
        return make_call("pymetrix:backtest", output=self.name, recorded_by=self.command_id, fitted=Ref(self.fit),
                         data=Ref(self.data), origins=(self.start, self.end), horizon=self.horizon, label=self.fit,
                         window=self.window or None, vintages={k: Ref(v) for k, v in _vintages(self.vintages).items()} or None,
                         outcomes=outcomes)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Forecast/Plot forecasts and outturns...")
@dataclass(frozen=True)
class PlotBacktests(Command):
    """Plot backtests' forecasts against the outturns: at one horizon, each forecast drawn at the period it forecasts,
    beside what happened. Tick several backtests to compare them in one chart, each model's forecasts a line of its
    own beside the outturn's.

    The chart shows where the errors that Accuracy summarises came from: a forecast that lags the turning points, a
    run of misses on one side (a bias), or a few large misses in one episode that dominate the RMSE. Its footnote gives
    each backtest's RMSE over the periods drawn and the outturn they were scored against; the backtests must be scored
    against the same one. One backtest whose forecasts have normal densities also shows its central 90% interval.
    Probability forecasts (a logit or probit equation's backtest) are drawn between 0 and 1, with the periods in which
    the event happened shaded.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _TOPICS

    backtests: Annotated[str, Widget("object", source="Backtest,NowcastBacktest", multiple=True,
                                     help="one backtest, or several over the same targets to compare in one chart (nowcast backtests too)")]
    variable: Annotated[str, Widget("text", help="the variable forecast; empty = the first backtest's first")] = ""
    horizon: Annotated[int, Widget("number", min=1, max=400, help="how far ahead: the forecasts made this many periods before the "
                                                                     "period they forecast" + _NOWCAST_HORIZON)] = 1
    title: Annotated[str, Widget("text", help="a title for the chart; empty = what it shows")] = ""
    name: str = "backtest_chart"

    def validate(self, session: Session) -> list[str]:
        problems = _backtests(session, self.backtests, least=1)
        if problems:
            return problems
        try:
            self._figure(session)
        except Exception as exc:  # noqa: BLE001 - said in the dialog: no such variable or horizon, outturns that differ
            return [str(exc)]
        return []

    def _figure(self, session: Session) -> Any:
        from ..forecasting import backtest_figure

        names = _names(self.backtests)
        target = _backtest_of(session, names[0]) if len(names) == 1 else {n: _backtest_of(session, n) for n in names}
        return backtest_figure(target, self.variable or None, horizon=self.horizon, title=self.title)

    def to_call(self, session: Session | None = None) -> Any:
        from ..calls import make_call

        names = _names(self.backtests)
        return make_call("pymetrix:backtest_figure", output=self.name, recorded_by=self.command_id,
                         backtests=_backtest_ref(session, names[0]) if len(names) == 1 else {n: _backtest_ref(session, n) for n in names},
                         variable=self.variable or None, horizon=self.horizon, title=self.title)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


def _vintages(text: str) -> dict[str, str]:
    """``"2015Q1=v1, 2015Q2=v2"`` -> {"2015Q1": "v1", "2015Q2": "v2"}: each origin's dataset, by name."""
    out = {}
    for part in _names(text):
        origin, sep, name = part.partition("=")
        if not sep or not origin.strip() or not name.strip():
            raise SpecificationError(f"write each vintage as origin=dataset, e.g. 2015Q1=v2015q1 (not {part!r})")
        out[origin.strip()] = name.strip()
    return out


def _backtests(session: Session, text: str, least: int = 2) -> list[str]:
    from ..forecasting import Backtest

    names = _names(text)
    problems = [f"no object named {n!r}" for n in names if n not in session.objects]
    problems += [f"{n} is not a backtest" for n in names
                 if n in session.objects and not isinstance(session.objects[n], Backtest) and not _is_nowcast_backtest(session.objects[n])]
    if len(names) >= least:
        return problems
    return [*problems, "name a backtest" if least == 1 else f"name at least {least} backtests, separated by commas"]


def _is_nowcast_backtest(obj: Any) -> bool:
    return type(obj).__name__ == "NowcastBacktest"


def _has_day_origins(obj: Any) -> bool:
    """A nowcast backtest, or a backtest made from one (``as_backtest``): its origins are days, not periods."""
    from ..forecasting import Backtest, _origin_days

    if _is_nowcast_backtest(obj):
        return True
    return isinstance(obj, Backtest) and len(obj.errors) > 0 and _origin_days(obj.errors["origin"]) is not None


def _backtest_ref(session: Session | None, name: str) -> Any:
    """A backtest by name, for a call: a nowcast backtest as a backtest (``nb.as_backtest()``: origin the day, horizon the
    days from the quarter's end), so the forecast-evaluation dialogs compare, combine and plot nowcasts too."""
    from ..codec import Ref

    obj = session.objects.get(name) if session is not None else None
    if _is_nowcast_backtest(obj):
        from ..calls import method_call

        return method_call(type(obj), "as_backtest", Ref(name))
    return Ref(name)


def _backtest_of(session: Session, name: str) -> Any:
    obj = session[name]
    return obj.as_backtest() if _is_nowcast_backtest(obj) else obj


_NOWCAST_HORIZON = "; for a nowcast backtest, the days after the quarter's end"


def _outturn_problems(session: Session, name: str) -> list[str]:
    from ..data import Dataset

    if not name:
        return []
    if name not in session.objects:
        return [f"outturn: no object named {name!r}"]
    return [] if isinstance(session.objects[name], Dataset) else [f"outturn: {name} is not a dataset"]


@positional()
@command(menu="Forecast/Combine forecasts...")
@dataclass(frozen=True)
class CombineForecasts(Command):
    """Combine the forecasts of several backtests, and evaluate the combination as a backtest of its own.

    Equal weights (the simple average, hard to beat), weights in proportion to 1 / MSE, or regression weights that
    sum to one. Weights are estimated in real time: at each origin only from the outcomes known by then.

    With an Anchor (one of the backtests, typically a simple autoregression), the other backtests are combined and
    the combination is shrunk towards the anchor by the weight, on a grid from 0 to 1, that did best on the outcomes
    known by then (none until enough are known).

    Guards (advanced; 0 is off) leave a member out of the combination when its error so far is more than k times the
    members' median (Loss guard), or when its forecast is more than k times the range of past outcomes from the
    members' median forecast (Spread guard): only among three or more members, and only a minority of them.

    The backtests must score each target against the same outturn; if they were scored against different releases,
    choose an Outturn dataset to rescore every member against it before combining.

    For nowcast backtests (origins that are days), Publication lag (advanced) says when a target's outcome is known:
    from the end of the period that many periods after it (1: a quarter's once the next quarter has ended).
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _TOPICS

    backtests: Annotated[str, Widget("object", source="Backtest,NowcastBacktest", multiple=True,
                                     help="two or more backtests over the same origins and variables (nowcast backtests too); only "
                                          "common forecasts are combined")]
    method: Annotated[Literal["equal", "inverse_mse", "regression"], Widget("choice", help="equal (robust, hard to beat), inverse MSE, or regression weights (can be negative; noisy if few outcomes)")] = "equal"
    min_history: Annotated[int, Widget("number", min=1, max=200, advanced=True, help="equal weights until this many outcomes are known")] = 4
    name: str = "combination"
    outturn: Annotated[str, Widget("object", source="Dataset", advanced=True, empty="each backtest's own outturns (they must agree)",
                                   help="a dataset of the outturns to score every member against, when the backtests were scored against different releases")] = ""
    anchor: Annotated[str, Widget("object", source="Backtest,NowcastBacktest", empty="no anchor",
                                  help="one of the backtests (typically an AR model's) to shrink the combination of the others towards, "
                                       "by the weight that did best on the outcomes known at each origin")] = ""
    anchor_history: Annotated[int, Widget("number", min=1, max=200, advanced=True,
                                          help="no shrinkage towards the anchor until this many outcomes of the combination are known")] = 8
    guard_loss: Annotated[float, Widget("number", min=0, max=100, step=0.5, advanced=True,
                                        help="leave out a member whose mean squared error so far is more than this many times the members' median "
                                             "(0: no guard; at least 1)")] = 0.0
    guard_spread: Annotated[float, Widget("number", min=0, max=100, step=0.5, advanced=True,
                                          help="leave out a forecast more than this many times the range of past outcomes from the members' median "
                                               "forecast (0: no guard)")] = 0.0
    publication_lag: Annotated[int, Widget("number", min=0, max=12, advanced=True, label="Publication lag",
                                           help="nowcast backtests: a target's outcome is known from the end of the period this many "
                                                "periods after it (1: a quarter's once the next quarter has ended)")] = 1

    @classmethod
    def inactive_fields(cls, values: dict[str, Any], session: Session) -> set[str]:
        """Publication lag applies only when a backtest chosen has days as origins (a nowcast backtest)."""
        chosen = [session.objects.get(n) for n in _names(values.get("backtests") or "")]
        return set() if any(_has_day_origins(obj) for obj in chosen if obj is not None) else {"publication_lag"}

    def validate(self, session: Session) -> list[str]:
        problems = _backtests(session, self.backtests) + _outturn_problems(session, self.outturn)
        if self.anchor and self.anchor not in _names(self.backtests):
            problems.append(f"the anchor {self.anchor} is not one of the backtests combined")
        if 0 < self.guard_loss < 1:
            problems.append("the loss guard is at least 1 (or 0 for none): the member with the smallest error is never left out")
        return problems

    def to_call(self, session: Session | None = None) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        return make_call("pymetrix:combine_forecasts", output=self.name, recorded_by=self.command_id,
                         backtests={n: _backtest_ref(session, n) for n in _names(self.backtests)}, method=self.method,
                         min_history=self.min_history, **({"outturn": Ref(self.outturn)} if self.outturn else {}),
                         **({"anchor": self.anchor, "anchor_history": self.anchor_history} if self.anchor else {}),
                         **({"guard_loss": self.guard_loss} if self.guard_loss else {}),
                         **({"guard_spread": self.guard_spread} if self.guard_spread else {}),
                         **({"publication_lag": int(self.publication_lag)} if int(self.publication_lag) != 1 else {}))

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


_RACE_METHODS = ("OLS", "Ridge", "Lasso", "ElasticNet", "RandomForest", "ExtraTrees", "DecisionTree", "GradientBoosting", "LightGBM",
                 "XGBoost", "NeuralNetwork", "NearestNeighbours", "SupportVectorMachine", "PLS", "BART", "AR(1)")
_RACE_DEFAULT = ("ols: OLS; elastic net: ElasticNet; random forest: RandomForest; boosted trees: GradientBoosting; "
                 "nearest neighbours: NearestNeighbours")


def _split_settings(settings: str) -> tuple[dict[str, Any], dict[str, list[Any]]]:
    """A learner's settings text split into the fixed settings and those given as a list of values to search."""
    from ..forms import parse_options

    args, kw = parse_options(settings)
    if args:
        raise SpecificationError(f"settings are name=value: {', '.join(map(str, args))}")
    fixed = {k: v for k, v in kw.items() if not isinstance(v, list)}
    return fixed, {k: v for k, v in kw.items() if isinstance(v, list)}


@positional()
@command(menu="Forecast/Learner race...", id="pymetrix:learner_race")
@dataclass(frozen=True)
class RaceLearners(Command):
    """Race several learners on one equation: fit each, backtest each over the same origins, rank them, and pool them.

    Each row of Learners names a learner, its method and, optionally, its settings (e.g. trees=200, seed=1); least
    squares (OLS) with no settings is the plain fit. A setting given a list of values (alpha=[0.01, 0.1, 1],
    l1_ratio=[0.2, 0.8]) is searched instead: at every origin the learner's settings are chosen again by
    cross-validation on the periods up to it (Tune by: expanding windows, the circular block bootstrap, or IMFNow's
    held-out blocks, with Block, Automatic block, Held out and Draws as in Estimate → Machine learning → Settings search…; a penalised
    regression is still tuned on expanding windows), so the record never uses settings chosen with later data; Re-tune every searches at
    every k-th origin only, keeping the latest choice in between, and Parallel processes runs the searches at once. Every learner is re-estimated at each origin from First origin to
    Last origin and forecasts up to Horizon periods ahead; they are ranked at Horizon on the targets all of them
    forecast (Ranked by: the RMSE, or the mean CRPS or log score of the forecast densities, with both shown), beside the MAE, the RMSE relative to the Benchmark, near ties (within one standard error of the
    best) and, with the arch package, the model confidence set at Alpha. The learners are pooled as in Forecast →
    Evaluate → Combine forecasts… (weights estimated in real time, an optional Anchor and guards), and the pool is ranked with
    them. A learner that fails to fit or to backtest is reported and left out. The method AR(1) is the outcome's own
    first-order autoregression with a constant, by exact maximum likelihood (Estimate → Time series → Seasonal ARIMA… with order
    1, 0, 0), backtested on the same origins: the usual benchmark, and the usual anchor.

    The scores are pseudo-real-time forecast errors on the data as they are now.
    """

    maturity: ClassVar[str] = "beta"
    example: ClassVar[str] = """
        from pymetrix import Dataset, RandomForest, learner_race

        data = Dataset.example("sample_macro").derive(gc="400*dlog(c)", gy="400*dlog(y)", gi="400*dlog(i)")
        race = learner_race("gc ~ gc[-1] + gy[-1] + gi[-1]", data, ("2016Q1", "2022Q4"),
                            learners={"ols": None, "forest": RandomForest(trees=200, seed=1)})
        print(race.summary())               # RMSE, MAE, relative RMSE, rank, near ties, the confidence set
        race.best; race.combination         # the best learner; the pooled backtest
    """
    results: ClassVar[tuple[tuple[str, str], ...]] = (
        ("Summary", "each learner's and the pool's RMSE, MAE, relative RMSE, rank, near tie and confidence-set p-value"),
        ("Graph", "the best learner's, the benchmark's and the pool's forecasts against the outturns"),
        ("Backtest", "each learner's forecasts and errors by origin"),
        ("Weights", "the pool's weights by origin"),
        ("Settings", "each tuned learner's settings chosen at each origin"),
    )
    topics: ClassVar[tuple[str, ...]] = (*_TOPICS, "learner-tuning")

    formula: Annotated[str, Widget("formula", help="the equation, as for Estimate → Equation…: the outcome ~ the regressors")]
    start: Annotated[str, Widget("period", help="the first origin: each learner is re-estimated on the data up to it", required=True)] = ""
    end: Annotated[str, Widget("period", help="the last origin", required=True)] = ""
    data: Annotated[str, Widget("object", source="Dataset")] = "data"
    learners: Annotated[str, Widget("table", columns=(("learner", "text"), ("method", _RACE_METHODS), ("settings", "text")),
                                    help="one row per learner: its name, its method and its settings (e.g. trees=200, seed=1; "
                                         "empty: the method's defaults)")] = _RACE_DEFAULT
    horizon: Annotated[int, Widget("number", min=1, max=40, help="periods ahead forecast; the ranking is at this horizon")] = 1
    benchmark: Annotated[str, Widget("text", help="the learner the RMSE is relative to; empty: ols if there is one, else the first")] = ""
    score: Annotated[Literal["rmse", "crps", "log_score"], Widget(
        "choice", help="what ranks them: the RMSE of the point forecasts, or the mean CRPS or log score of the forecast "
                       "densities (each learner's normal, BART's draws, the pool's mixture)")] = "rmse"
    combine: Annotated[Literal["inverse_mse", "equal", "regression"], Widget("choice", help="the pool's weights, as in Combine forecasts")] = "inverse_mse"
    anchor: Annotated[str, Widget("text", help="a learner to shrink the pool towards (typically ols); empty: none")] = ""
    window: Annotated[int, Widget("number", min=0, max=1000, advanced=True, help="a rolling estimation window of this many periods; 0: expanding")] = 0
    min_history: Annotated[int, Widget("number", min=1, max=200, advanced=True, help="equal weights until this many outcomes are known")] = 4
    guard_loss: Annotated[float, Widget("number", min=0, max=100, step=0.5, advanced=True,
                                        help="leave out of the pool a learner whose MSE so far is more than this many times the median (0: none; at least 1)")] = 0.0
    guard_spread: Annotated[float, Widget("number", min=0, max=100, step=0.5, advanced=True,
                                          help="leave out a forecast more than this many times the range of past outcomes from the median forecast (0: none)")] = 0.0
    alpha: Annotated[float, Widget("number", min=0.01, max=0.5, step=0.01, advanced=True, help="the model confidence set's level")] = 0.1
    mcs: Annotated[bool, Widget("checkbox", advanced=True, help="run the model confidence set (needs the arch package)")] = True
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True,
                                help="the seed of the confidence set's bootstrap and of the settings searches")] = 0
    tune_cv: Annotated[Literal["expanding", "block_bootstrap", "block_holdout"], Widget("choice", advanced=True,
                       help="how learners with settings given as lists are judged at each origin: expanding windows, the "
                            "circular block bootstrap, or IMFNow's held-out blocks (the last two for learners only)")] = "expanding"
    tune_block: Annotated[int, Widget("number", min=0, max=1000, advanced=True, show_if=("tune_cv", ("block_bootstrap", "block_holdout")),
                                      empty="Automatic", help="periods in each block; 0: chosen by Automatic block")] = 0
    tune_block_rule: Annotated[Literal["cube_root", "politis_white", "imfnow"], Widget(
        "choice", advanced=True, show_if=("tune_cv", ("block_bootstrap", "block_holdout")),
        help="with Block 0: about the cube root of each search's periods, the Politis-White length of the outcome over them, "
             "or that kept at least 4 and at most a quarter of the periods, as IMFNow")] = "cube_root"
    tune_held_out: Annotated[int, Widget("number", min=1, max=100, advanced=True, show_if=("tune_cv", ("block_holdout",)),
                                         help="periods held out at the start of the drawn block (at most a block)")] = 4
    tune_draws: Annotated[int, Widget("number", min=2, max=1000, advanced=True, show_if=("tune_cv", ("block_bootstrap", "block_holdout")),
                                      help="the bootstrap samples each combination of settings is judged on")] = 50
    retune_every: Annotated[int, Widget("number", min=1, max=100, advanced=True,
                                        help="search the listed settings at every this-many origins, keeping the latest choice in "
                                             "between (1: at every origin)")] = 1
    workers: Annotated[int, Widget("number", min=1, max=64, advanced=True,
                                   help="run the settings searches in this many processes (the same results, sooner)")] = 1
    name: str = "race"

    def _rows(self) -> list[tuple[str, str, str]]:
        from ..forms import table_rows

        rows = []
        for cells in table_rows(self.learners, 50):  # settings may hold commas: the cells after the method are one text
            settings = ", ".join(c for c in cells[2:] if c)
            rows.append((cells[0], cells[1], settings))
        return rows

    def _learners(self) -> dict[str, Any]:
        from ..plugins import registry

        out: dict[str, Any] = {}
        for label, method, settings in self._rows():
            fixed, _ = _split_settings(settings)
            if method == "AR(1)":
                from ..arima import SARIMA

                if settings:
                    raise SpecificationError(f"{label}: the AR(1) takes no settings (a constant and one lag, by maximum likelihood)")
                out[label] = SARIMA(series=self._outcome(), order=(1, 0, 0))
            else:
                out[label] = None if method == "OLS" and not settings else registry("methods").get(method).build(**fixed)
        return out

    def _outcome(self) -> str:
        """The series the equation explains, for an AR(1) row: its left-hand side, which must be a plain series."""
        from ..estimation import Equation

        lhs = Equation(self.formula).lhs
        if getattr(lhs, "lag", None) != 0 or not getattr(lhs, "id", None):
            raise SpecificationError("an AR(1) row needs the equation's outcome to be a series (derive a transformed one first)")
        return str(lhs.id)

    def _tune(self) -> dict[str, dict[str, list[Any]]]:
        """The learners with settings given as lists: those settings, searched at every origin."""
        return {label: grid for label, _, settings in self._rows() for grid in [_split_settings(settings)[1]] if grid}

    def validate(self, session: Session) -> list[str]:
        from ..plugins import registry

        errors = [] if self.data in session.objects else [f"no dataset named {self.data!r}"]
        if not self.formula.strip():
            errors.append("give the equation")
        rows = self._rows()
        labels = [r[0] for r in rows]
        if len(rows) < 2:
            errors.append("give at least two learners")
        if len(set(labels)) < len(labels) or "" in labels or "combination" in labels:
            errors.append("give each learner its own name (not 'combination')")
        for label, method, _ in rows:
            if method == "AR(1)":
                continue
            entry = registry("methods").find(method) if method else None
            if entry is None:
                errors.append(f"{label}: unknown method {method!r}")
            elif not entry.available:
                errors.append(f"{label}: {entry.problem}")
        if not errors:
            try:
                self._learners()
            except Exception as exc:  # noqa: BLE001 - shown in the dialog
                errors.append(f"settings: {exc}")
        for field_name in ("benchmark", "anchor"):
            value = getattr(self, field_name).strip()
            if value and value not in labels:
                errors.append(f"the {field_name} {value} is not one of the learners")
        if 0 < self.guard_loss < 1:
            errors.append("the loss guard is at least 1 (or 0 for none)")
        if not errors:
            for label, method, settings in self._rows():
                if _split_settings(settings)[1] and method == "OLS":
                    errors.append(f"{label}: least squares has no settings to search")
        return errors

    def to_call(self) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        more: dict[str, Any] = {}
        for key, default in (("horizon", 1), ("combine", "inverse_mse"), ("min_history", 4), ("alpha", 0.1), ("mcs", True), ("seed", 0)):
            if getattr(self, key) != default:
                more[key] = getattr(self, key)
        if self.score != "rmse":
            more["score"] = self.score
        for key in ("benchmark", "anchor"):
            if getattr(self, key).strip():
                more[key] = getattr(self, key).strip()
        if self.window:
            more["window"] = self.window
        if self.guard_loss:
            more["guard_loss"] = self.guard_loss
        if self.guard_spread:
            more["guard_spread"] = self.guard_spread
        if self._tune():
            more["tune"] = self._tune()
            if self.tune_cv != "expanding":
                more["tune_cv"] = self.tune_cv
                if self.tune_block:
                    more["tune_block"] = self.tune_block
                elif self.tune_block_rule != "cube_root":
                    more["tune_block"] = "auto" if self.tune_block_rule == "politis_white" else "imfnow"
                if self.tune_cv == "block_holdout" and self.tune_held_out != 4:
                    more["tune_held_out"] = self.tune_held_out
                if self.tune_draws != 50:
                    more["tune_draws"] = self.tune_draws
            if self.retune_every != 1:
                more["retune_every"] = self.retune_every
            if self.workers != 1:
                more["workers"] = self.workers
        return make_call("pymetrix:learner_race", output=self.name, recorded_by=self.command_id, formula=self.formula.strip(),
                         data=Ref(self.data), origins=(self.start, self.end), learners=self._learners(), **more)

    def run(self, session: Session) -> Any:
        return self.to_call().run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Forecast/Compare backtests...")
@dataclass(frozen=True)
class CompareBacktests(Command):
    """Test whether two backtests' forecasts of a variable are equally accurate at one horizon.

    Diebold-Mariano (equal expected loss), Giacomini-White (equal predictive ability given what was known when
    forecasting), Clark-West (the first model is nested in the second: does the larger model forecast better?), or
    encompassing (does the first forecast hold all the information in the second?). Losses: squared or absolute
    errors, or for density forecasts the CRPS or the log score.

    The tests use the forecasts of both backtests for the same targets, so run them over the same origins. For
    Diebold-Mariano the loss differential is the first backtest's loss less the second's: a negative statistic
    favours the first. It treats the forecasts as given, which suits comparing forecasts, not population models; for
    nested models it is undersized, which is what Clark-West corrects. Long-horizon forecasts overlap, so their
    losses are serially correlated; the tests allow for this, but with few origins they have little power, and failing
    to reject is not evidence that the forecasts are equally good. Lags count calendar periods, so a gap in the common
    targets is not taken as adjacency.

    Both backtests must score each target against the same outturn. If one was scored against the first release and
    the other against the latest data, the comparison is refused, naming the first period that differs; choose an
    Outturn dataset to score both against it.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _TOPICS

    first: Annotated[str, Widget("object", source="Backtest,NowcastBacktest", help="the first backtest (for Clark-West, the smaller, nested model)")]
    second: Annotated[str, Widget("object", source="Backtest,NowcastBacktest", help="the backtest to compare it with")]
    variable: Annotated[str, Widget("text", help="the variable both forecast")]
    horizon: Annotated[int, Widget("number", min=1, max=400, help="which horizon to compare; both backtests must have forecast this "
                                                                     "far ahead" + _NOWCAST_HORIZON)] = 1
    test: Annotated[Literal["diebold-mariano", "giacomini-white", "clark-west", "encompassing"],
                    Widget("choice", help="equal accuracy, conditional ability, nested models, or does the first encompass the second")] = "diebold-mariano"
    loss: Annotated[_LOSS, Widget("choice", help="not used by Clark-West and encompassing; the CRPS (and its tail-weighted versions) and log score need density forecasts")] = "squared"
    tau: Annotated[float, _TAU] = 0.5
    linex_a: Annotated[float, _LINEX] = 1.0
    name: str = "comparison"
    outturn: Annotated[str, Widget("object", source="Dataset", advanced=True, empty="each backtest's own outturns (they must agree)",
                                   help="a dataset of the outturns to score both backtests against, when they were scored against different releases")] = ""

    def validate(self, session: Session) -> list[str]:
        return (_backtests(session, f"{self.first}, {self.second}") + ([] if self.variable else ["name the variable to compare"])
                + _outturn_problems(session, self.outturn))

    def to_call(self, session: Session | None = None) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        record = {"output": self.name, "recorded_by": self.command_id, **({"outturn": Ref(self.outturn)} if self.outturn else {})}
        first, second = _backtest_ref(session, self.first), _backtest_ref(session, self.second)
        if self.test == "encompassing":
            return make_call("pymetrix:backtest.encompasses", first, other=second, variable=self.variable,
                             horizon=self.horizon, **record)
        return make_call("pymetrix:backtest.compare", first, other=second, variable=self.variable,
                         horizon=self.horizon, loss=self.loss, test=self.test, tau=self.tau, a=self.linex_a, **record)

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


@positional()
@command(menu="Forecast/Compare many forecasts...")
@dataclass(frozen=True)
class CompareManyForecasts(Command):
    """The model confidence set (Hansen, Lunde and Nason): which of several backtests' forecasts could be the best,
    at one horizon, with a stationary bootstrap. Needs the arch package.

    Starting from all the models, the procedure drops the worst until the remaining ones cannot be told apart, so the
    set contains the best model with probability 1 - alpha (it uses the range statistic). A large set means the data
    cannot separate the forecasts, not that they are equally good; a model outside the set is significantly worse.
    The table gives each model's average loss and its MCS p-value: a model is in the set when its p-value exceeds
    alpha. Losses are serially correlated at longer horizons, which the block bootstrap allows for; the default mean
    block length is the larger of the horizon and n^(1/3).

    All the backtests must score each target against the same outturn. If one was scored against the first release
    and another against the latest data, the comparison is refused, naming the first period that differs; choose an
    Outturn dataset to score them all against it. The table's notes say which outturn the losses use and how many
    common targets they cover.
    """
    maturity: ClassVar[str] = "beta"

    topics: ClassVar[tuple[str, ...]] = _TOPICS

    schema_version: ClassVar[int] = 2  # 2: reps became draws

    backtests: Annotated[str, Widget("object", source="Backtest,NowcastBacktest", multiple=True,
                                     help="the competing backtests (nowcast backtests too); their common forecast targets are compared")]
    variable: Annotated[str, Widget("text", help="the variable they all forecast")]
    horizon: Annotated[int, Widget("number", min=1, max=400, help="which horizon to compare; also the shortest default bootstrap block"
                                                                     + _NOWCAST_HORIZON)] = 1
    loss: Annotated[_LOSS, Widget("choice", help="the loss to compare; the CRPS (and its tail-weighted versions) and log score need density forecasts")] = "squared"
    tau: Annotated[float, _TAU] = 0.5
    linex_a: Annotated[float, _LINEX] = 1.0
    alpha: Annotated[float, Widget("number", min=0.01, max=0.5, step=0.05, help="the set holds the best model with probability 1 - alpha")] = 0.1
    name: str = "confidence_set"
    draws: Annotated[int, Widget("number", min=100, max=100_000, step=100, advanced=True, help="bootstrap resamples for the p-values; 1000 is usual, more steadies p-values near alpha")] = 1000
    block: Annotated[int | None, Widget("number", min=1, max=200, advanced=True,
                                        help="the stationary bootstrap's mean block length; empty = automatic")] = None
    seed: Annotated[int, Widget("number", min=0, max=2**31 - 1, advanced=True, help="random seed for the bootstrap")] = 0
    outturn: Annotated[str, Widget("object", source="Dataset", advanced=True, empty="each backtest's own outturns (they must agree)",
                                   help="a dataset of the outturns to score every backtest against, when they were scored against different releases")] = ""

    def validate(self, session: Session) -> list[str]:
        return (_backtests(session, self.backtests) + ([] if self.variable else ["name the variable to compare"])
                + _outturn_problems(session, self.outturn))

    def to_call(self, session: Session | None = None) -> Any:
        from ..calls import make_call
        from ..codec import Ref

        options = {"tau": self.tau} if self.loss in ("lin-lin", "quantile") else {"a": self.linex_a} if self.loss == "linex" else {}
        bootstrap = {k: getattr(self, k) for k, d in (("draws", 1000), ("block", None), ("seed", 0)) if getattr(self, k) != d}
        return make_call("pymetrix:forecast_confidence_set", output=self.name, recorded_by=self.command_id,
                         backtests={n: _backtest_ref(session, n) for n in _names(self.backtests)}, variable=self.variable,
                         horizon=self.horizon, loss=self.loss, **options, alpha=self.alpha, **bootstrap,
                         **({"outturn": Ref(self.outturn)} if self.outturn else {}))

    def run(self, session: Session) -> Any:
        return self.to_call(session).run(session)

    def to_code(self) -> str:
        return self.to_call().to_code()


renamed_fields("pymetrix:compare_many_forecasts", 1, reps="draws")
