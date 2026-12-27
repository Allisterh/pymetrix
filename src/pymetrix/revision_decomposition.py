"""How much each group of changed inputs moved a forecast: counterfactual reruns that replace the inputs of an earlier
forecast with a later one's, a group at a time.

    result = decompose_revision(before, after, evaluate=run, groups={"data": ["gdp", "cpi"], "assumptions": ["oil"],
                                                                     "model": ["spec"]})
    result.contributions        # each group's contribution to each output, in the order replaced
    result.steps                # each rerun: the groups replaced so far, its status and its outputs
    result.residual             # the later forecast less the last rerun (zero when it reproduces it)

``before`` and ``after`` are the two forecasts' inputs, each a mapping of input name to value (data, assumptions,
settings, a specification: anything ``evaluate`` reads). ``evaluate(inputs)`` reruns the forecast from such a mapping
and returns its outputs: a number, or a series labelled by period (or by variable and period). The caller says which
inputs move together (``groups``, economically meaningful: the new data, the oil assumption, the re-estimated
model) and which mixtures make sense (``feasible``, a function of the inputs that returns True, or False or a reason).

**Ordered replacement.** Starting from ``before``, the groups are replaced one at a time in ``order`` (the groups'
order by default); each group's contribution is the change in the outputs when it is replaced. The contributions add
up to the change from the first rerun (``before`` itself) to the last (every group replaced); the ``residual`` is the
later forecast as evaluated (or as given in ``after_outputs``) less that last rerun, zero when the reruns reproduce
it. With interactions the contributions depend on the order (both orders end at the same place); ``shapley=True``
also averages each group's contribution over every order (the Shapley value; 2^k reruns for k groups, at most
``SHAPLEY_MAX`` groups).

**What is refused or flagged, never set to zero.** An input that changed but is in no group, a group naming an input
that neither forecast has, outputs whose labels (periods) differ between reruns, outputs whose units (``attrs["units"]``)
differ, an endpoint that does not reproduce the outputs given for it (``before_outputs``, ``after_outputs``) and a
rerun that fails or is infeasible. A failed rerun's contribution, and the next group's, are missing (NaN); the two
groups' joint contribution, from the last rerun that worked to the next one that did, is in ``joint``. A Shapley
value averages over every order, so it needs every mixture of groups: one that is infeasible or fails leaves the
Shapley value of every group whose orders pass through it missing (with three groups and one mixture of two
infeasible, that is all three), never a partial average. ``flags`` names each such mixture and the groups left
missing, and ``provenance.method["shapley unavailable"]`` lists the mixtures with their reasons; the ordered
contributions along an order that avoids them are unaffected.

**Draws.** For a stochastic forecast give ``seed``: every rerun is called as ``evaluate(inputs, seed=seed)``, so each
uses the same draws (common random numbers, as matched draws do) and the comparison is not drowned in simulation
noise. The same seed and inputs give the same result.

Not a recorded call: ``evaluate`` is a Python function, which a session cannot write as a step. The result keeps the
inputs' fingerprints, the groups, the order and the seed in its provenance.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import pickle
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ._maturity import maturity
from .errors import SpecificationError
from .output import Table

__all__ = ["SHAPLEY_MAX", "RevisionDecomposition", "decompose_revision"]

SHAPLEY_MAX = 10  # groups: the Shapley average reruns the forecast for each of the 2^k sets of groups


def _same(a: Any, b: Any) -> bool:
    """Whether two input values are the same (data frames and arrays by value and labels)."""
    if a is b:
        return True
    try:
        if isinstance(a, (pd.Series, pd.DataFrame)) or isinstance(b, (pd.Series, pd.DataFrame)):
            return type(a) is type(b) and a.equals(b)
        if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
            return np.array_equal(np.asarray(a), np.asarray(b), equal_nan=True)
        frame = getattr(a, "frame", None)
        if isinstance(frame, pd.DataFrame) and isinstance(getattr(b, "frame", None), pd.DataFrame):
            return frame.equals(b.frame)
        return bool(a == b)
    except (TypeError, ValueError):
        return False


def _fingerprint(value: Any) -> str:
    """A short hash of an input, for the provenance (its pickled bytes; its type name when it cannot be pickled)."""
    try:
        raw = pickle.dumps(value, protocol=4)
    except Exception:  # noqa: BLE001 - an input that cannot be pickled is recorded by its type
        return f"({type(value).__name__})"
    return hashlib.sha256(raw).hexdigest()[:16]


def _outputs(value: Any) -> pd.Series:
    """An evaluation's outputs as a float series with labels (a number: one output, "value")."""
    if isinstance(value, pd.DataFrame):
        stacked = value.stack()
        stacked.attrs = dict(value.attrs)
        value = stacked
    if isinstance(value, pd.Series):
        out = value.astype(float)
        out.attrs = dict(value.attrs)
        return out
    if np.ndim(value) == 0:
        return pd.Series([float(value)], index=["value"])
    raise SpecificationError(f"evaluate returns a number, a Series or a DataFrame of outputs, not {type(value).__name__}")


@dataclass(frozen=True, eq=False)
class RevisionDecomposition:
    """A forecast revision split by groups of inputs (see ``pymetrix.revision_decomposition``): ``before`` and ``after``
    (the endpoints' outputs, aligned), ``steps`` (each rerun's groups, status and outputs), ``contributions`` (outputs
    by group, in the order replaced; NaN where a rerun failed), ``joint`` (the combined contribution of groups whose
    reruns failed between two that worked), ``residual``, ``order``, ``failed`` (each failed rerun and why), ``flags``
    (what does not line up) and, when asked for, ``shapley`` (each group's contribution averaged over every order)."""

    before: pd.Series
    after: pd.Series
    steps: pd.DataFrame
    contributions: pd.DataFrame
    residual: pd.Series
    order: tuple[str, ...]
    failed: pd.DataFrame
    joint: pd.DataFrame
    flags: tuple[str, ...] = ()  # each also names a Shapley subset that could not be rerun, and the groups it leaves missing
    shapley: pd.DataFrame | None = None
    provenance: Any = field(default=None, repr=False)

    @property
    def change(self) -> pd.Series:
        """The revision: the later endpoint less the earlier."""
        return (self.after - self.before).rename("change")

    @property
    def complete(self) -> bool:
        """True when every rerun worked and nothing was flagged."""
        return not len(self.failed) and not self.flags

    def check(self) -> pd.DataFrame:
        """For each output: the change, the sum of the known contributions, the joint ones and the residual, and the gap
        between the change and those parts (zero up to rounding when the decomposition closes)."""
        known = self.contributions.sum(axis=1, min_count=1).fillna(0.0)
        joint = self.joint.groupby("output")["contribution"].sum().reindex(self.change.index).fillna(0.0) if len(self.joint) else 0.0 * known
        out = pd.DataFrame({"change": self.change, "contributions": known, "joint": joint, "residual": self.residual})
        out["gap"] = out["change"] - out["contributions"] - out["joint"] - out["residual"]
        return out

    def summary(self) -> Table:
        frame = self.contributions.copy()
        frame["residual"] = self.residual
        frame["change"] = self.change
        notes = [f"Order replaced: {', '.join(self.order)}" + ("; with interactions, another order gives other contributions"
                                                                if len(self.order) > 1 else "")]
        if len(self.failed):
            notes.append("Failed: " + "; ".join(f"{r.group} ({r.reason})" for r in self.failed.itertuples(index=False))
                         + ": their contributions are missing, not zero (see joint)")
        notes += list(self.flags)
        seed = (getattr(self.provenance, "spec", None) or {}).get("seed")
        if seed is not None:
            notes.append(f"Each rerun drew with seed {seed} (the same draws throughout)")
        return Table.from_frame(frame, title="Revision decomposition", notes=notes)

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The contributions with the residual and the change, outputs down the side."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        frame = self.contributions.copy()
        frame["residual"] = self.residual
        frame["change"] = self.change
        return frame

    def __repr__(self) -> str:
        state = "complete" if self.complete else f"{len(self.failed)} failed, {len(self.flags)} flag(s)"
        return f"<RevisionDecomposition: {len(self.order)} groups, {len(self.before)} output(s), {state}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@maturity("experimental")
def decompose_revision(before: Mapping[str, Any], after: Mapping[str, Any], *, evaluate: Callable[..., Any],
                       groups: Mapping[str, Sequence[str]], order: Sequence[str] | None = None, seed: int | None = None,
                       feasible: Callable[[Mapping[str, Any]], Any] | None = None, before_outputs: Any = None,
                       after_outputs: Any = None, shapley: bool = False, tol: float = 1e-8) -> RevisionDecomposition:
    """Split the revision from the forecast made from ``before`` (inputs by name) to the one made from ``after`` into
    the contributions of ``groups`` of inputs, replaced one group at a time in ``order``, each rerun by
    ``evaluate(inputs)`` (``evaluate(inputs, seed=seed)`` with a seed). ``feasible(inputs)`` may refuse a mixture (False,
    or a reason); ``before_outputs`` and ``after_outputs``, the outputs recorded for the endpoints, are checked against
    their reruns (within ``tol``). ``shapley=True`` adds each group's average over every order. See
    ``pymetrix.revision_decomposition``."""
    from ._version import __version__
    from .metadata import Provenance

    if not callable(evaluate):
        raise SpecificationError("evaluate is a function of the inputs that returns the forecast's outputs")
    before, after = dict(before), dict(after)
    groups = {str(g): [str(n) for n in ([v] if isinstance(v, str) else v)] for g, v in dict(groups).items()}
    if not groups:
        raise SpecificationError("give the groups of inputs to replace")
    named = [n for members in groups.values() for n in members]
    twice = sorted({n for n in named if named.count(n) > 1})
    if twice:
        raise SpecificationError(f"an input belongs to one group: {', '.join(twice)} are in several")
    unknown = [n for n in named if n not in before and n not in after]
    if unknown:
        raise SpecificationError(f"the groups name {', '.join(unknown)}, an input of neither forecast")
    changed = [n for n in dict.fromkeys([*before, *after]) if not (n in before and n in after and _same(before[n], after[n]))]
    loose = [n for n in changed if n not in named]
    if loose:
        raise SpecificationError(f"{', '.join(loose)} changed between the forecasts but {'is' if len(loose) == 1 else 'are'} in no "
                                 "group: put each changed input in a group")
    order = tuple(str(g) for g in (order if order is not None else groups))
    if sorted(order) != sorted(groups):
        raise SpecificationError(f"order lists each group once: {', '.join(groups)}")
    if shapley and len(groups) > SHAPLEY_MAX:
        raise SpecificationError(f"the Shapley average reruns the forecast 2^k times: at most {SHAPLEY_MAX} groups, not {len(groups)}")

    def mixture(replaced: Sequence[str]) -> dict[str, Any]:
        inputs = dict(before)
        for g in replaced:
            for n in groups[g]:
                if n in after:
                    inputs[n] = after[n]
                else:
                    inputs.pop(n, None)
        return inputs

    cache: dict[frozenset[str], tuple[pd.Series | None, str]] = {}

    def run(replaced: Sequence[str]) -> tuple[pd.Series | None, str]:
        key = frozenset(replaced)
        if key in cache:
            return cache[key]
        inputs = mixture(replaced)
        reason = ""
        if feasible is not None and 0 < len(key) < len(groups):  # the endpoints are what was forecast
            verdict = feasible(inputs)
            if verdict is not True and verdict is not None:
                reason = "infeasible" + (f": {verdict}" if isinstance(verdict, str) and verdict else "")
        out = None
        if not reason:
            try:
                out = _outputs(evaluate(inputs, seed=seed) if seed is not None else evaluate(inputs))
            except Exception as exc:  # noqa: BLE001 - a rerun that fails is reported, not raised
                reason = f"failed: {type(exc).__name__}: {exc}"
        cache[key] = (out, reason)
        return cache[key]

    flags: list[str] = []
    first, why = run([])
    if first is None:
        raise SpecificationError(f"the earlier forecast cannot be rerun ({why})")
    labels = first.index
    units = first.attrs.get("units")

    def aligned(out: pd.Series | None, what: str) -> pd.Series | None:
        if out is None:
            return None
        if not out.index.equals(labels):
            flags.append(f"{what}: its outputs' labels differ from the earlier forecast's ({len(out)} against {len(labels)}); "
                         "aligned on the labels both have")
        if out.attrs.get("units") != units:
            flags.append(f"{what}: its units ({out.attrs.get('units')}) differ from the earlier forecast's ({units})")
        return out.reindex(labels)

    steps, values = [], [first]
    failed = []
    for k, g in enumerate(order):
        out, reason = run(order[:k + 1])
        out = aligned(out, f"step {k + 1} ({g})")
        values.append(out)
        steps.append({"step": k + 1, "group": g, "replaced": ", ".join(order[:k + 1]), "inputs": ", ".join(groups[g]),
                      "status": "ok" if out is not None else reason})
        if out is None:
            failed.append({"step": k + 1, "group": g, "reason": reason})
    last = values[-1]
    for name, given, at in (("the earlier forecast", before_outputs, first), ("the later forecast", after_outputs, last)):
        if given is None or at is None:
            continue
        recorded = _outputs(given).reindex(labels)
        gap = float(np.nanmax(np.abs(recorded.to_numpy(float) - at.to_numpy(float)))) if len(labels) else 0.0
        if not np.isfinite(gap) or gap > tol:
            flags.append(f"{name} is not reproduced: its rerun differs from the outputs given by up to {gap:.3g}")
    end = _outputs(after_outputs).reindex(labels) if after_outputs is not None else last
    if end is None:
        end = pd.Series(np.nan, index=labels)
    contributions = pd.DataFrame({g: (values[k + 1] - values[k]) if values[k + 1] is not None and values[k] is not None
                                  else pd.Series(np.nan, index=labels) for k, g in enumerate(order)}, index=labels)
    joint_rows = []
    k = 0
    while k < len(order):  # each run of failed reruns: the joint contribution from the last good rerun to the next
        if values[k + 1] is None:
            j = k + 1
            while j < len(order) and values[j + 1] is None:
                j += 1
            span = order[k:j + 1]
            if j < len(order) and values[k] is not None:
                for label, v in (values[j + 1] - values[k]).items():
                    joint_rows.append({"groups": ", ".join(span), "output": label, "contribution": float(v)})
            k = j + 1
        else:
            k += 1
    joint = pd.DataFrame(joint_rows, columns=["groups", "output", "contribution"])
    residual = (end - last).rename("residual") if last is not None else pd.Series(np.nan, index=labels, name="residual")
    if after_outputs is None and last is None:
        flags.append("the later forecast's rerun failed: no endpoint and no residual")
    out_free = None
    unavailable: dict[frozenset[str], str] = {}  # the Shapley subsets that could not be rerun, and why
    if shapley:
        k_groups = list(groups)
        n = len(k_groups)
        free = pd.DataFrame(0.0, index=labels, columns=k_groups)
        broken: set[str] = set()
        for g in k_groups:
            others = [o for o in k_groups if o != g]
            for size in range(n):
                weight = math.factorial(size) * math.factorial(n - size - 1) / math.factorial(n)
                for subset in itertools.combinations(others, size):
                    (with_g, why_with), (without, why_without) = run([*subset, g]), run(list(subset))
                    if with_g is None or without is None:
                        broken.add(g)
                        if with_g is None:
                            unavailable[frozenset([*subset, g])] = why_with
                        if without is None:
                            unavailable[frozenset(subset)] = why_without
                        continue
                    free[g] += weight * (with_g.reindex(labels) - without.reindex(labels))
        for g in broken:
            free[g] = np.nan
        out_free = free
        for subset, why in sorted(unavailable.items(), key=lambda kv: (len(kv[0]), sorted(kv[0]))):
            missing = [g for g in k_groups if g in broken]
            flags.append(f"Shapley: the mixture replacing {{{', '.join(sorted(subset))}}} could not be rerun ({why}); "
                         f"every order through it is needed, so the Shapley values of {', '.join(missing)} are missing")
    endpoints = pd.DataFrame({"before": first, "after": end})
    prov = Provenance(data_vintages={}, spec={"groups": groups, "order": list(order), "seed": seed,
                                              "inputs before": {n: _fingerprint(v) for n, v in before.items()},
                                              "inputs after": {n: _fingerprint(v) for n, v in after.items()},
                                              "changed": changed, "evaluate": getattr(evaluate, "__qualname__", repr(evaluate))},
                      method={"type": "revision decomposition by ordered replacement of groups of inputs"
                              + (", with Shapley averages over every order" if shapley else ""),
                              "reruns": len(cache),
                              **({"shapley unavailable": [{"groups": sorted(k), "reason": why} for k, why in
                                                          sorted(unavailable.items(), key=lambda kv: (len(kv[0]), sorted(kv[0])))]}
                                 if unavailable else {})},
                      sample=None, nobs=len(labels), dropped=0, seed=seed, package_version=__version__)
    return RevisionDecomposition(endpoints["before"].rename("before"), endpoints["after"].rename("after"), pd.DataFrame(steps),
                                 contributions, residual, order, pd.DataFrame(failed, columns=["step", "group", "reason"]), joint,
                                 tuple(dict.fromkeys(flags)), out_free, prov)
