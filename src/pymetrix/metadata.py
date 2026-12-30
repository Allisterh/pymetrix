"""Metadata for variables, datasets, parameters and results.

Fields that drive behaviour are typed; anything else goes in ``extra``.
Every field has a default and ``from_dict`` ignores keys it does not
recognise, so fields can be added later without breaking stored files.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from datetime import date, datetime
from enum import Enum
from math import inf
from typing import Any, Literal

from ._serial import to_jsonable

__all__ = ["Adjustment", "DATA_CAUTION", "DatasetMeta", "Measure", "NEWS_UNAVAILABLE", "NOT_CONVERGED", "Param", "Prices",
           "Provenance", "Role", "Status", "Variable", "Vintage", "is_result_caution", "labels_of", "normalised_labels",
           "result_cautions", "series_labels"]


class Measure(str, Enum):
    """What a series measures; sets default aggregation."""

    STOCK = "stock"
    FLOW = "flow"
    RATE = "rate"
    INDEX = "index"
    RATIO = "ratio"
    COUNT = "count"


class Adjustment(str, Enum):
    NSA = "nsa"
    SA = "sa"
    SWDA = "swda"
    TREND = "trend"


class Prices(str, Enum):
    CURRENT = "current"
    CONSTANT = "constant"
    CHAINED = "chained"
    NONE = "none"


class Status(str, Enum):
    """Observation status, stored in ``Dataset.flags``."""

    NORMAL = "normal"
    ESTIMATED = "estimated"
    PROVISIONAL = "provisional"
    FORECAST = "forecast"
    BREAK = "break"
    MISSING = "missing"
    EDITED = "edited"  # changed by hand (the series' vintage is unchanged)


class Role(str, Enum):
    """A variable's role in a model."""

    ENDOGENOUS = "endogenous"
    EXOGENOUS = "exogenous"
    INSTRUMENT = "instrument"
    SHOCK = "shock"
    ADD_FACTOR = "add_factor"


@dataclass(frozen=True)
class Vintage:
    """When data was released. ``released`` is the release date, never the load date."""

    released: date
    retrieved: datetime | None = None
    revision: int | None = None

    def to_dict(self) -> dict[str, Any]:
        out = to_jsonable(self)
        out.pop("type")
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Vintage:
        retrieved = d.get("retrieved")
        return cls(
            released=date.fromisoformat(d["released"]),
            retrieved=datetime.fromisoformat(retrieved) if retrieved else None,
            revision=d.get("revision"),
        )


@dataclass(frozen=True)
class Variable:
    """Metadata for one series (one column of a ``Dataset``).

    Where a series came from, the minimum pymetrix keeps itself: ``source`` (the provider or file, in words),
    ``source_key`` (the series' ID there, also ``source_id``), ``vintage`` (when the provider released the data;
    never when they were loaded), ``retrieved`` (when pymetrix fetched or imported them, ISO 8601), and the units,
    frequency and recipe (derived or not). ``external_ref`` is for a plugin with a richer source system (e.g. a
    statistical data management system): an opaque reference to its own record of the series, which pymetrix keeps,
    saves and shows but does not interpret.
    """

    name: str
    label: str = ""
    description: str = ""
    units: str = ""
    scale: int = 0
    measure: Measure | None = None
    prices: Prices = Prices.NONE
    base_period: str | None = None
    adjustment: Adjustment = Adjustment.NSA
    source: str = ""
    source_key: str = ""  # the series' ID at its source, e.g. GDPC1 at FRED
    vintage: Vintage | None = None
    release_lag: int | None = None  # days after the end of a period until its value is published (nowcasting, as_of)
    derived_from: str | None = None
    symbol: str | None = None
    extra: Mapping[str, Any] = field(default_factory=dict)
    recipe: Any = None  # a Formula or Filtered (pymetrix.data.derived): the series is recomputed when its inputs change
    retrieved: str = ""  # when pymetrix fetched or imported the values (ISO 8601); not a release date
    external_ref: str = ""  # a plugin's own reference for the series (e.g. "tsdesk://..."): kept, saved and shown

    @property
    def source_id(self) -> str:
        """The series' ID at its source (``source_key``)."""
        return self.source_key

    def to_dict(self) -> dict[str, Any]:
        out = to_jsonable(self)
        out.pop("type")
        out["vintage"] = self.vintage.to_dict() if self.vintage else None
        return out

    @classmethod
    def from_dict(cls, d: Mapping[str, Any]) -> Variable:
        known = {f.name for f in fields(cls)}
        kw = {k: v for k, v in d.items() if k in known}
        if kw.get("measure") is not None:
            kw["measure"] = Measure(kw["measure"])
        if "prices" in kw:
            kw["prices"] = Prices(kw["prices"])
        if "adjustment" in kw:
            kw["adjustment"] = Adjustment(kw["adjustment"])
        if kw.get("vintage"):
            kw["vintage"] = Vintage.from_dict(kw["vintage"])
        if kw.get("recipe"):
            from .data.derived import recipe_from_dict

            kw["recipe"] = recipe_from_dict(kw["recipe"])
        return cls(**kw)


@dataclass(frozen=True)
class DatasetMeta:
    title: str = ""
    description: str = ""
    license: str = ""
    contact: str = ""
    extra: Mapping[str, Any] = field(default_factory=dict)
    sample: Mapping[str, Any] | None = None  # the active sample (Sample.to_dict()); None: all rows
    # which data was asked for: {"policy": "latest", "retrieved": ...}, {"policy": "as_of", "date": ...},
    # {"policy": "file", "modified": ...}, {"policy": "example", ...} or {"policy": "user"}; None: not known
    vintage: Mapping[str, Any] | None = None
    # the rows are confidential (outlets, households, enterprises): results' provenance records how many rows were used
    # and dropped and why, not which, and its warnings do not name them (``Dataset.mark_confidential``; pymetrix._capture)
    confidential: bool = False


@dataclass(frozen=True)
class Param:
    """Metadata for a model or equation parameter, or a model's shock size (``sd_<shock>``) or measurement error
    (``sd_<series>``): its description (``label``), its symbol in algebraic notation (``"φ_π"``), bounds, the
    transform estimation works on (``"log"``: positive; ``"logit"``: between 0 and 1, when no bounds are given), a
    starting value for estimation, a prior, and whether it is ``fixed`` (held at its value when the model is
    estimated)."""

    name: str
    label: str = ""
    symbol: str | None = None
    bounds: tuple[float, float] = (-inf, inf)
    transform: Literal["none", "log", "logit"] = "none"
    start: float | None = None
    prior: Any = None
    fixed: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "bounds", tuple(self.bounds))  # a list from recorded code: the same parameter
        if self.transform not in ("none", "log", "logit"):
            from .errors import SpecificationError

            raise SpecificationError(f"a parameter's transform is 'none', 'log' or 'logit', not {self.transform!r}")

    @property
    def limits(self) -> tuple[float, float]:
        """The bounds, or those the transform implies when none are given: (0, inf) for log, (0, 1) for logit."""
        low, high = self.bounds
        if low == -inf and high == inf:
            return {"log": (0.0, inf), "logit": (0.0, 1.0)}.get(self.transform, (low, high))
        return low, high

    def merged(self, other: Param | None) -> Param:
        """This spec, with ``other``'s fields where this one leaves them at their defaults (a model's spec over an
        equation's)."""
        if other is None:
            return self
        out = {}
        for f in fields(self):
            mine = getattr(self, f.name)
            out[f.name] = getattr(other, f.name) if mine == f.default else mine
        return Param(**out)


NOT_CONVERGED = "Optimizer did not converge. Treat estimates and inference as provisional."
NEWS_UNAVAILABLE = "News breakdown unavailable"  # how a nowcast's news says its impacts did not add up (nowcast.News.note)
# a forecast made from other data than its model was estimated on, as the Forecast dialog records it in the result's
# metadata (``meta.extra["data_caution"]``): "Forecast uses data; model estimated on release" (commands.sources)
DATA_CAUTION = "Forecast uses "
_RESULT_CAUTIONS = (NOT_CONVERGED, "Not imported: ", "Weak instruments: ", NEWS_UNAVAILABLE, DATA_CAUTION)


def result_cautions(obj: Any) -> tuple[str, ...]:
    """What a result says about itself that whoever uses it should know: ``NOT_CONVERGED`` when its provenance says
    the optimiser did not converge (``Provenance.converged`` is False), and, for an imported model, what the import
    could not carry over (``import_notes``, each as "Not imported: ..."), and what the result itself says
    (its ``_result_cautions()``: an instrumental-variables fit's weak instruments, "Weak instruments: ...", a nowcast's
    news whose breakdown did not add up, "News breakdown unavailable ..."). One mechanism for every result: the
    session records them on the step that made the result (``CommandRecord.cautions``, as "name: ..."), the
    desktop's Problems lists them by result, the result's views add them to the notes of its first table, and
    reports say them at the top. A forecast made from other data than its model was estimated on says that too
    ("Forecast uses data; model estimated on release")."""
    out: list[str] = []
    try:
        prov = getattr(obj, "provenance", None)
    except Exception:  # noqa: BLE001 - a provenance worked out on demand that cannot be: nothing to say
        prov = None
    if isinstance(prov, Provenance) and prov.converged is False:
        out.append(NOT_CONVERGED)
    notes = getattr(obj, "import_notes", None) if type(obj).__name__ == "DynareModel" else None
    if isinstance(notes, tuple):
        out += [f"Not imported: {n}" for n in notes]
    extra = getattr(getattr(obj, "meta", None), "extra", None)
    said = extra.get("data_caution") if isinstance(extra, Mapping) else None
    if isinstance(said, str) and said.startswith(DATA_CAUTION):  # made from other data than its model's
        out.append(said)
    own = getattr(type(obj), "_result_cautions", None)
    if callable(own):
        try:
            out += [str(c) for c in own(obj)]
        except Exception:  # noqa: BLE001 - a result that cannot say: nothing to add
            pass
    return tuple(out)


def is_result_caution(text: str) -> bool:
    """Whether a step's caution ("name: ...") is one of ``result_cautions`` (what a result it made says about itself),
    not one about the results it used (out of date, frozen, not computed)."""
    _, sep, rest = str(text).partition(": ")
    return bool(sep) and rest.startswith(_RESULT_CAUTIONS)


def series_labels(data: Any, names: Any) -> dict[str, dict[str, str]]:
    """What ``data`` (a ``Dataset``, or a mapping of name to ``Variable``) says each of ``names`` is, for charts:
    ``{name: {"label", "units"}}`` for those with a label or units, so a chart can name them ("Log of GDP (ly)");
    series it does not describe are left out (never a label made up)."""
    variables = getattr(data, "variables", data)
    out: dict[str, dict[str, str]] = {}
    if not isinstance(variables, Mapping):
        return out
    for name in dict.fromkeys(names or ()):
        found = variables.get(name) if isinstance(name, str) else None
        label, units = str(getattr(found, "label", "") or ""), str(getattr(found, "units", "") or "")
        if label or units:
            out[name] = {"label": label, "units": units}
    return out


def normalised_labels(labels: Any) -> dict[str, dict[str, str]]:
    """``{name: {"label", "units"}}`` from labels given as descriptions (``{"y": "Output gap"}``, as models, templates
    and imported Dynare and IRIS files keep them) or already so; names with neither label nor units left out."""
    out: dict[str, dict[str, str]] = {}
    for name, value in dict(labels or {}).items():
        if isinstance(value, Mapping):
            label, units = str(value.get("label", "") or "").strip(), str(value.get("units", "") or "").strip()
        else:
            label, units = str(value or "").strip(), ""
        if label or units:
            out[str(name)] = {"label": label, "units": units}
    return out


def labels_of(obj: Any) -> dict[str, dict[str, str]]:
    """The series labels a result keeps (``series_labels``): its own ``labels``, else its provenance's; {} if none."""
    own = getattr(obj, "labels", None)
    if isinstance(own, Mapping) and own and all(isinstance(v, Mapping) for v in own.values()):
        return {k: dict(v) for k, v in own.items()}
    kept = getattr(getattr(obj, "provenance", None), "labels", None)
    return {k: dict(v) for k, v in kept.items()} if isinstance(kept, Mapping) else {}


@dataclass(frozen=True)
class Provenance:
    """Where a result came from: data vintages, specification, method and sample."""

    data_vintages: Mapping[str, Vintage | None]
    spec: Mapping[str, Any]
    method: Mapping[str, Any]
    sample: tuple[str, str] | None
    nobs: int
    dropped: int
    seed: int | None = None
    package_version: str = ""
    created: datetime = field(default_factory=datetime.now)
    data_fingerprint: str = ""  # a hash of the data used: the same inputs give the same fingerprint
    warnings: tuple[str, ...] = ()  # warnings raised while making the result ("Category: message")
    # whether the optimiser converged: True or False whenever one was run (an iterative estimator: maximum likelihood,
    # EM, nonlinear least squares, iterated GMM...); None when nothing was optimised (a fixed calibration, a closed form)
    # or the library did not say. False puts NOT_CONVERGED on the result (result_cautions): its summary, the step's
    # History record, Problems and reports
    converged: bool | None = None
    # what was used, where it was chosen automatically or inherited (plain defaults, so results saved before load):
    resolved: Mapping[str, Any] | None = None  # automatic choices as made, e.g. {"hac_lags": 4}
    sample_source: str = ""  # which rule chose the rows: "explicit", "active sample of the dataset" or "all observations"
    sample_definition: Mapping[str, Any] | None = None  # that rule in full (a Sample's dict, or the span and condition)
    # the library that did the numbers (pymetrix.adapters), when one did:
    backend: Mapping[str, Any] | None = None  # {"name": "linearmodels", "version": "7.1", "wraps": "linearmodels.iv.IVLIML"}
    options: Mapping[str, Any] | None = None  # the arguments each stage of the library call was given, and the user's backend_options
    messages: tuple[str, ...] = ()  # convergence and optimiser messages the library returned (warnings are in ``warnings``)
    # the rows actually used, after missing values, lags and any presample the library took (pymetrix._capture.effective_sample):
    rows: Any = None  # runs of consecutive periods used: [["1990Q2", "2007Q4"], ...]; for panels {entity: runs}; None without a time axis
    presample: tuple[str, ...] = ()  # rows of the sample used only for lags or initial values by the library (VECM, ARDL, first differences)
    dropped_rows: Mapping[str, Any] | None = None  # {"by_reason": {"missing": 3, "lag": 1}, "rows": [[row, reason], ...] (first 50)}
    vintage_request: Mapping[str, Any] | None = None  # which data was asked for (the dataset's meta.vintage); {"policy": "unknown"} if not said
    # the bit generator the seed drove ("pcg64", "mt19937", "philox", "sfc64": pymetrix.set_random_generator), when there is a seed
    random_generator: str | None = None
    # the pymetrix that made it, beside package_version (pymetrix.build): {"commit": sha, "dirty": bool} from a git
    # checkout, {"commit": None, "note": ...} from an installed package; None: not recorded (made before it was)
    build: Mapping[str, Any] | None = None
    # what the data said each series used is, for charts: {name: {"label": "Log of GDP", "units": "log of currency units"}},
    # for those the data describe (series_labels); None: none described, or made before labels were kept
    labels: Mapping[str, Mapping[str, str]] | None = None
    # the observation weights of a weighted fit (pymetrix.estimation.fitted.weight_record): {"name": "w", "kind":
    # "relative inverse variance" | "sampling" | "frequency" | "likelihood", "rows": 160, "total": 528.0}; None unweighted
    weights: Mapping[str, Any] | None = None
    # made from confidential data (DatasetMeta.confidential): ``dropped_rows`` gives counts by reason without the rows,
    # ``rows`` and ``presample`` are not recorded, and the rows' labels are withheld from ``warnings`` and ``messages``;
    # the data fingerprint is kept (it identifies the data without revealing a value)
    confidential: bool = False
    # the maturity of the code that made it, as it was then (docs/stability.md): {"tier": "experimental", "of":
    # "pymetrix.TVPVAR"}, the least mature recorded call in the making (pymetrix._maturity.stamp); None: not recorded
    # (made by code with no tier, or before tiers were recorded)
    maturity: Mapping[str, str] | None = None

    def __post_init__(self) -> None:
        if self.seed is not None and self.random_generator is None:  # the draws were made with the generator in use now
            from ._random import get_random_generator

            object.__setattr__(self, "random_generator", get_random_generator())
        if self.build is None and self.package_version:  # made now, by the pymetrix running now
            from .build import build_info

            object.__setattr__(self, "build", build_info())

    def table(self) -> Any:
        """The standard Provenance view of a result (its window's Provenance tab), as a ``Table``."""
        from .views import provenance_table

        return provenance_table(self)

    @classmethod
    def from_data(cls, spec: Any, data: Any, names: Any, index: Any, method: Mapping[str, Any], *, span: Any = None,
                  before: int = 0, seed: int | None = None, converged: bool | None = None, resolved: Any = None,
                  wraps: str = "") -> Provenance:
        """The provenance of an estimate made from the columns ``names`` of the dataset ``data``, over the rows
        ``index`` (with the ``before`` rows preceding them for lags): the data's vintages, the sample and how it was
        chosen (``span``), the rows used and dropped, ``method``, a fingerprint of the data, the ``seed`` and whether
        an optimiser ``converged``. ``wraps`` names the estimator (the spec's type by default). For plugins' results,
        as pymetrix's own estimators make theirs.

        Data marked confidential (``Dataset.mark_confidential``) give a provenance that is too (``confidential``):
        the rows dropped are counted by reason, not listed, the runs of rows used and the presample are not recorded,
        and ``warnings`` do not name the rows (their labels are withheld); the fingerprint is kept."""
        from ._capture import fit_provenance

        return fit_provenance(spec, data, names, index, method, span=span, before=before, seed=seed, converged=converged,
                              resolved=resolved, wraps=wraps)

    @classmethod
    def from_inputs(cls, spec: Any, method: Mapping[str, Any], *, seed: int | None = None, converged: bool | None = None,
                    resolved: Any = None, wraps: str = "", inputs: Any = (), confidential: bool = False) -> Provenance:
        """The provenance of a result computed from numbers given directly rather than a dataset (an option's spot,
        strike and volatility; CDS spreads): ``spec`` records the inputs, ``method`` how the result was computed. No
        data vintages, sample or fingerprint. For plugins' results, as ``from_data`` for those made from data.

        ``inputs``: the datasets (or results) the numbers were taken from, if any. When one is confidential (or
        ``confidential=True``), so is the provenance: record in ``spec`` which aggregates and how many cells were
        used, never values or the rows' labels."""
        from ._capture import input_provenance, is_confidential

        made = input_provenance(spec, method, seed=seed, converged=converged, resolved=resolved, wraps=wraps)
        given = list(inputs) if isinstance(inputs, (list, tuple, set)) else [] if inputs is None else [inputs]
        if confidential or any(is_confidential(x) for x in given):
            from dataclasses import replace

            made = replace(made, confidential=True)
        return made

    @classmethod
    def _saved_fields(cls, fields: dict[str, Any]) -> dict[str, Any]:
        """A provenance saved before a field existed, as it was then: a seeded result saved before the random
        generator was recorded was drawn with PCG64 (the only generator then); one saved before the commit was
        recorded does not say it (rather than taking the running pymetrix's)."""
        if fields.get("seed") is not None and "random_generator" not in fields:
            fields = {**fields, "random_generator": "pcg64"}
        if "build" not in fields and fields.get("package_version"):
            fields = {**fields, "build": {"commit": None, "note": "not recorded (saved before pymetrix recorded its commit)"}}
        return fields
