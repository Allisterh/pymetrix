"""What a result keeps about how it was made: the warnings raised while making it, and a fingerprint of its data.

    with capture() as caught:          # warnings raised inside are recorded, and still shown as usual
        result = estimate(...)
    caught                             # ["ConvergenceWarning: Maximum Likelihood optimization failed to converge", ...]
    fingerprint(frame)                 # "3f9a...": the same data give the same fingerprint, on any machine

Warnings about the libraries themselves (deprecations, future changes) are not recorded: they say nothing about
the result. Everything is re-issued after recording, so filters set by the user still apply.
"""

from __future__ import annotations

import contextlib
import hashlib
import warnings
from collections.abc import Iterator
from typing import Any

import numpy as np
import pandas as pd

__all__ = ["capture", "data_fingerprint", "effective_sample", "fingerprint", "input_provenance", "is_confidential", "provenance_for",
           "records_warnings", "status_notes", "withhold_labels", "with_effective_sample", "with_status"]

NO_DATA = "none (no data)"  # a provenance's sample_source when the result was made without a dataset (input_provenance)
_ABOUT_LIBRARIES = (DeprecationWarning, PendingDeprecationWarning, FutureWarning)


# public as pymetrix.extension.capture (supported: keep its parameters)
@contextlib.contextmanager
def capture() -> Iterator[list[str]]:
    """Record the warnings raised inside the block (as ``"Category: message"``), then re-issue them."""
    caught: list[str] = []
    with warnings.catch_warnings(record=True) as records:
        warnings.simplefilter("always")
        yield caught
    seen: set[str] = set()
    for w in records:
        text = f"{w.category.__name__}: {w.message}"
        if not issubclass(w.category, _ABOUT_LIBRARIES) and text not in seen:
            caught.append(text)
            seen.add(text)
        warnings.warn_explicit(w.message, w.category, w.filename, w.lineno, source=w.source)


# public as pymetrix.extension.fingerprint (provisional: may change in a minor version)
def fingerprint(frame: pd.DataFrame | pd.Series) -> str:
    """A short hash of the values, labels and order of the data a result used."""
    if isinstance(frame, pd.Series):
        frame = frame.to_frame()
    digest = hashlib.sha256()
    digest.update("|".join(map(str, frame.columns)).encode())
    digest.update("|".join(map(str, frame.index)).encode())
    digest.update(np.ascontiguousarray(frame.to_numpy(dtype=float, na_value=np.nan)).tobytes())
    return digest.hexdigest()[:16]


def data_fingerprint(data: Any, names: Any = None, index: Any = None, before: int = 0) -> str | None:
    """The fingerprint of the columns ``names`` of a dataset (all, without names) over the rows ``index`` (all, without
    it) and the ``before`` rows preceding them (the periods lags reached back to): the data a result used."""
    if data is None:
        return None
    frame = data.frame
    cols = [c for c in (frame.columns if names is None else names) if c in frame.columns]
    if index is not None and len(index):
        pos = frame.index.get_indexer(index)
        pos = pos[pos >= 0]
        if len(pos):
            frame = frame.iloc[max(0, int(pos.min()) - before):int(pos.max()) + 1]
    return fingerprint(frame[cols])


def provenance_for(spec: Any, data: Any, names: Any, index: Any, used: Any, caught: list[str], method: Any,
                converged: bool | None = None, seed: int | None = None, span: Any = None, resolved: Any = None,
                presample: Any = (), where: str | None = None) -> Any:
    """Provenance for results estimated outside ``Equation.fit``: data vintages, sample (and how it was chosen, from
    ``span``), the rows actually used (``index``; ``presample``: rows the library used only for lags or initial
    values), method, fingerprint, warnings, and any choices made automatically (``resolved``)."""
    from ._serial import to_jsonable
    from ._version import __version__
    from .adapters.native import backend_record
    from .metadata import Provenance

    prov = Provenance(data_vintages={n: data.variables[n].vintage for n in names if n in data.variables}, spec=to_jsonable(spec),
                      method=method, sample=None, nobs=len(index), dropped=0,
                      seed=seed, package_version=__version__, data_fingerprint=fingerprint(used), warnings=tuple(caught),
                      converged=converged, resolved=dict(resolved) if resolved else None, backend=backend_record(type(spec).__name__),
                      **_sample_fields(data, span))
    return with_effective_sample(prov, data, index, span=span, where=where, variables=names, presample=presample)


# public as pymetrix.extension.fit_provenance (provisional: may change in a minor version)
def fit_provenance(spec: Any, data: Any, names: Any, index: Any, method: Any, *, span: Any = None, before: int = 0,
                   presample: Any = (), seed: int | None = None, converged: bool | None = None, resolved: Any = None,
                   caught: Any = (), wraps: str = "", where: str | None = None) -> Any:
    """Provenance for an estimator that works on the columns ``names`` of ``data`` over the rows ``index`` (with the
    ``before`` rows preceding them for lags; ``presample``: those rows by label): data vintages, the sample and how
    it was chosen, the rows used, the method, a fingerprint of the data, the seed and any warnings. ``wraps`` names
    the estimator in the backend record (the spec's type by default)."""
    from ._serial import to_jsonable
    from ._version import __version__
    from .adapters.native import backend_record
    from .metadata import Provenance

    names = [n for n in dict.fromkeys(names)]
    try:
        spec_record = to_jsonable(spec)
    except Exception:  # noqa: BLE001 - a spec the codec cannot write is named instead
        spec_record = {"type": type(spec).__name__}
    vintages = {n: data.variables[n].vintage for n in names if n in getattr(data, "variables", {})}
    prov = Provenance(data_vintages=vintages, spec=spec_record, method=dict(method), sample=None,
                      nobs=len(index) if index is not None else 0, dropped=0, seed=seed, package_version=__version__,
                      data_fingerprint=data_fingerprint(data, names, index, before) or "", warnings=tuple(caught),
                      converged=converged, resolved=dict(resolved) if resolved else None,
                      backend=backend_record(wraps or f"pymetrix.{type(spec).__name__}"), **_sample_fields(data, span))
    if index is None:
        return _confidential(prov, data)
    return with_effective_sample(prov, data, index, span=span, where=where, variables=names, presample=presample)


# public as pymetrix.extension.input_provenance (supported: keep its parameters)
def input_provenance(spec: Any, method: Any, *, wraps: str = "", seed: int | None = None, converged: bool | None = None,
                     resolved: Any = None, caught: Any = (), base: Any = None) -> Any:
    """Provenance for a result made without a dataset: from numbers given directly (an option's inputs, CDS spreads) or
    from a model alone (its solution, moments, optimal policy). ``spec`` records the inputs (a model's parameter values),
    ``method`` how the result was computed; no data vintages, sample or fingerprint. With ``base`` (the provenance of
    the estimate the model or inputs came from), that provenance with ``method``'s entries added instead."""
    from ._serial import to_jsonable
    from ._version import __version__
    from .adapters.native import backend_record
    from .metadata import Provenance

    if base is not None:
        out = derived_provenance(base, **dict(method))
        return out if seed is None else replace_seed(out, seed)
    try:
        spec_record = to_jsonable(spec)
    except Exception:  # noqa: BLE001 - a spec the codec cannot write is named instead
        spec_record = {"type": type(spec).__name__}
    return Provenance(data_vintages={}, spec=spec_record, method=dict(method), sample=None, nobs=0, dropped=0, seed=seed,
                      package_version=__version__, warnings=tuple(caught), converged=converged,
                      resolved=dict(resolved) if resolved else None, backend=backend_record(wraps or f"pymetrix.{type(spec).__name__}"),
                      sample_source=NO_DATA)


def replace_seed(prov: Any, seed: int | None) -> Any:
    """``prov`` with the ``seed`` of the draws a derived result made (and the generator in use now)."""
    from dataclasses import replace

    return replace(prov, seed=seed, random_generator=None) if prov is not None and seed is not None else prov


# public as pymetrix.extension.model_record (provisional: may change in a minor version)
def model_record(model: Any) -> dict[str, Any]:
    """What a result made from a model alone records of it: its equations' names and its parameters' values."""
    out: dict[str, Any] = {}
    target = getattr(model, "steady", None)
    target = getattr(target, "model", None) if target is not None and not hasattr(model, "model_equations") else model
    eqs = getattr(target, "model_equations", None)
    if eqs is not None:
        try:
            out["equations"] = [e.name for e in eqs]
        except Exception:  # noqa: BLE001 - a model without named equations
            pass
    try:
        params = target.parameters if target is not None else None
        values = {n: float(v) for n, v in params.values().items()} if params is not None else {}
        if values:
            out["parameters"] = values
    except Exception:  # noqa: BLE001 - parameters that are not numbers
        pass
    return out


# public as pymetrix.extension.names_in (provisional: may change in a minor version)
def names_in(data: Any, *texts: Any) -> list[str]:
    """The data's variables that the expressions or names ``texts`` mention (``"100*log(gdp)"``: gdp), in order."""
    import re

    known = set(getattr(data, "names", ()) or ())
    out: list[str] = []
    for text in texts:
        for item in ([text] if isinstance(text, str) else list(text or ())):
            out += [w for w in re.findall(r"[A-Za-z_][A-Za-z0-9_.]*", str(item)) if w in known]
    return list(dict.fromkeys(out))


# public as pymetrix.extension.derived_provenance (supported: keep its parameters)
def derived_provenance(base: Any, **method: Any) -> Any:
    """A derived result's provenance (a band, a decomposition, an effect): the estimate's ``base``, with ``method``'s
    entries added under its method (``band=``, ``bootstrap=``, ...). None without a base."""
    from dataclasses import replace

    if base is None:
        return None
    return replace(base, method={**dict(base.method), **{k: v for k, v in method.items() if v is not None}})


# -- the rows actually used ---------------------------------------------------------------------------------------------

_LISTED = 50  # dropped rows listed one by one; beyond that, only counted


def _runs(periods: Any) -> list[list[str]]:
    """Consecutive periods as [first, last] runs."""
    out: list[list[str]] = []
    prev = None
    for p in sorted(periods):
        if prev is not None and isinstance(p, pd.Period) and p.freq == prev.freq and (p - prev).n == 1:
            out[-1][1] = str(p)
        else:
            out.append([str(p), str(p)])
        prev = p
    return out


def _row_runs(data: Any, used: pd.Index) -> Any:
    t = data.time_axis
    if t is None or not len(used):
        return None
    if not isinstance(used, pd.MultiIndex):
        return _runs(used) if used.name in (t.name, None) and isinstance(used, pd.PeriodIndex) else None
    names = list(used.names)
    if t.name not in names:
        return None
    others = [n for n in names if n != t.name]
    frame = used.to_frame(index=False)
    out = {}
    for key, part in frame.groupby(others, sort=True):
        label = key[0] if isinstance(key, tuple) and len(key) == 1 else key
        out[str(label)] = _runs(pd.PeriodIndex(part[t.name]))
    return out


def effective_sample(data: Any, used: Any, *, span: Any = None, where: str | None = None, variables: Any = (),
                     presample: Any = (), zero_weight: Any = ()) -> dict[str, Any]:
    """The provenance fields that describe the rows a result used: ``sample`` (first and last period), ``nobs``,
    ``dropped`` (rows of the requested sample not used), ``rows`` (runs of consecutive periods), ``presample`` and
    ``dropped_rows`` with a reason for each: ``"presample"`` (taken by the library for lags or initial values),
    ``"missing"`` (a variable of the result is missing there), ``"zero weight"`` (its weight is 0, ``zero_weight``
    the rows so weighted) or ``"lag"`` (its variables are observed, but a lag, lead or difference reaches outside the
    data)."""
    used = used if isinstance(used, pd.Index) else pd.Index(used)  # (pd.Index of a MultiIndex flattens it to tuples)
    out: dict[str, Any] = {"nobs": len(used)}
    t = data.time_axis
    if t is not None and len(used):
        level = used.get_level_values(t.name) if isinstance(used, pd.MultiIndex) and t.name in used.names else used
        if not isinstance(used, pd.MultiIndex) or t.name in used.names:
            out["sample"] = (str(level.min()), str(level.max()))
    out["rows"] = _row_runs(data, used)
    frame = data.frame
    same_shape = used.nlevels == frame.index.nlevels and (used.nlevels == 1 or list(used.names) == list(frame.index.names))
    if not same_shape:  # results by entity (between estimators): rows are not comparable with the data's
        out["dropped"], out["dropped_rows"] = 0, None
        return out
    requested = frame.index[np.asarray(data.sample_mask(span, where))]
    unused = requested.difference(used, sort=False) if len(requested) else requested
    pre = presample if isinstance(presample, pd.Index) else (pd.Index(presample) if len(presample) else pd.Index([]))
    names = [n for n in dict.fromkeys(variables) if n in frame.columns]
    observed = frame.loc[unused, names].notna().all(axis=1) if names and len(unused) else pd.Series(True, index=unused)
    zeros = set(zero_weight)
    secret = is_confidential(data)  # counts by reason only: no row is named
    reasons: dict[str, int] = {}
    listed = []
    for row in unused:
        reason = ("presample" if row in pre else "missing" if not bool(observed.get(row, True)) else
                  "zero weight" if row in zeros else "lag")
        reasons[reason] = reasons.get(reason, 0) + 1
        if len(listed) < _LISTED and not secret:
            listed.append([_label(row), reason])
    out["dropped"] = len(unused)
    out["presample"] = () if secret else tuple(_label(r) for r in pre if r in requested)
    out["dropped_rows"] = ({"by_reason": reasons, "rows": listed, "more": 0 if secret else max(0, len(unused) - _LISTED),
                            **({"confidential": True} if secret else {})} if len(unused) else None)
    if secret:
        out["rows"] = None  # runs of rows name them (by entity in a panel)
        out["confidential"] = True
    return out


def _label(row: Any) -> str:
    return "/".join(map(str, row)) if isinstance(row, tuple) else str(row)


def with_effective_sample(provenance: Any, data: Any, used: Any, **kw: Any) -> Any:
    """``provenance`` with the fields of ``effective_sample``."""
    from dataclasses import replace

    if provenance is None or data is None or not hasattr(data, "sample_mask"):
        return provenance
    from .metadata import series_labels

    request = getattr(getattr(data, "meta", None), "vintage", None)
    added = (getattr(getattr(data, "meta", None), "extra", None) or {}).get("added_from")
    if added:  # series added from other data (Dataset.add_from): every source asked for
        request = {"policy": "combined", "parts": [dict(request) if request else {"policy": "unknown"}, *map(dict, added)]}
    labels = series_labels(data, kw.get("variables") or ())  # what the data say the series are, for charts
    out = replace(provenance, **effective_sample(data, used, **kw), vintage_request=dict(request) if request else {"policy": "unknown"},
                  **({"labels": labels} if labels else {}))
    return _confidential(out, data)


# -- confidential data ------------------------------------------------------------------------------------------------

WITHHELD = "[withheld]"  # in place of a confidential row's label in a warning or message


# public as pymetrix.extension.is_confidential (supported: keep its parameters)
def is_confidential(obj: Any) -> bool:
    """True for a dataset marked confidential (``DatasetMeta.confidential``), a provenance made from one, or a result
    whose provenance was."""
    if obj is None:
        return False
    meta = getattr(obj, "meta", None)
    if meta is not None and bool(getattr(meta, "confidential", False)):
        return True
    if bool(getattr(obj, "confidential", False) is True):
        return True
    prov = getattr(obj, "provenance", None)
    return prov is not None and bool(getattr(prov, "confidential", False))


def _unit_labels(data: Any) -> list[str]:
    """The labels that name a dataset's units: its entity axes' values (a cross section's row labels), not periods."""
    frame = getattr(data, "frame", None)
    if frame is None:
        return []
    index = frame.index
    t = getattr(data, "time_axis", None)
    names = [n for n in index.names if t is None or n != t.name]
    out: set[str] = set()
    for name in names:
        values = index.get_level_values(name) if isinstance(index, pd.MultiIndex) else index
        out.update(str(v) for v in pd.unique(values) if str(v))
    return sorted(out, key=len, reverse=True)  # the longest first: "Shop 12" before "Shop 1"


# public as pymetrix.extension.withhold_row_labels (supported: keep its parameters)
def withhold_labels(texts: Any, data: Any) -> tuple[str, ...]:
    """``texts`` (warnings, messages) with every label of ``data``'s units written as ``WITHHELD``: for a confidential
    dataset's results. A label is matched as a whole word, so short numeric labels may withhold numbers that only
    look like them; cautious, as it should be."""
    import re

    texts = tuple(str(t) for t in texts)
    labels = _unit_labels(data) if texts else []
    if not labels:
        return texts
    out = []
    for text in texts:
        found = [label for label in labels if label in text]
        for label in found:
            text = re.sub(rf"(?<![\w]){re.escape(label)}(?![\w])", WITHHELD, text)
        out.append(text)
    return tuple(out)


def _confidential(provenance: Any, data: Any) -> Any:
    """``provenance`` marked confidential, its warnings and messages with ``data``'s units withheld, when ``data`` is
    confidential; as it was otherwise."""
    from dataclasses import replace

    if provenance is None or not is_confidential(data):
        return provenance
    return replace(provenance, confidential=True, warnings=withhold_labels(provenance.warnings, data),
                   messages=withhold_labels(getattr(provenance, "messages", ()) or (), data))


def records_warnings(fit: Any) -> Any:
    """For an estimator's ``fit``: the warnings raised while it runs are kept on the result's provenance (and still
    shown), as ``Equation.fit`` keeps them."""
    import functools
    from dataclasses import replace

    @functools.wraps(fit)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        with capture() as caught:
            result = fit(*args, **kwargs)
        prov = getattr(result, "provenance", None)
        if caught and prov is not None:
            secret = next((a for a in (*args, *kwargs.values()) if hasattr(a, "frame") and is_confidential(a)), None)
            if secret is not None:  # a confidential dataset's rows are not named in its results' warnings
                caught = list(withhold_labels(caught, secret))
            new = tuple(w for w in caught if w not in prov.warnings)
            object.__setattr__(result, "provenance", replace(prov, warnings=(*prov.warnings, *new)))
        return result

    return wrapper


def _sample_fields(data: Any, span: Any) -> dict[str, Any]:
    if not hasattr(data, "sample_record"):
        return {}
    source, rule = data.sample_record(span)
    return {"sample_source": source, "sample_definition": rule}


def status_notes(provenance: Any) -> tuple[list[str], list[str]]:
    """How a fit ended, for its printed summary: ``metadata.NOT_CONVERGED`` when its provenance says the optimiser
    did not converge (the first note, as the result window and reports put it), and the warnings raised while making
    it ("Warnings: ..."), so ``summary()`` says what the window and a report say."""
    from .metadata import NOT_CONVERGED

    if provenance is None:
        return [], []
    caution = [NOT_CONVERGED] if getattr(provenance, "converged", None) is False else []
    warned = tuple(getattr(provenance, "warnings", ()) or ())
    return caution, (["Warnings: " + "; ".join(warned)] if warned else [])


def with_status(notes: Any, provenance: Any) -> list[str]:
    """A summary's ``notes`` with the fit's status (``status_notes``): the caution first, the warnings last."""
    caution, warned = status_notes(provenance)
    return [*caution, *notes, *warned]
