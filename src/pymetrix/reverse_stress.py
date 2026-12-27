"""Reverse stress tests: the least severe shocks that bring an outcome to an adverse threshold; and bounded feedback
iteration, for second-round effects an outside model supplies (issue #32).

    def outcome(shocks):                       # any model: shocks by name in, one number out
        return model_loss(shocks["gdp"], shocks["rates"])
    rs = reverse_stress(outcome, threshold=-5.0, instruments=["gdp", "rates"], bounds={"rates": (0, 3)},
                        starts=8, seed=1)
    rs.status                                  # "found", "unreachable" or "failed"
    rs.shocks, rs.outcome, rs.binding          # the shocks, the outcome they give, the bounds that bind
    rs.starts_table                            # every start: where it went, its severity, whether it reached the threshold

    fb = iterate_feedback(step, initial, damping=0.5, tol=1e-8, max_iter=200)
    fb.state, fb.converged, fb.trace           # the fixed point (or where it stopped), the residual at each round

**The problem.** ``evaluate`` maps shocks (``{instrument: value}``) to one number. ``reverse_stress`` finds the shocks
that minimise a severity ``metric`` (how far the shocks are from ``baseline``) subject to the outcome reaching
``threshold``: at most it (``side="below"``, the default: a loss as low as -5), at least it (``"above"``) or equal to it
(``"equal"``), within ``bounds`` (``{instrument: (lower, upper)}``, None for no bound). The severity is
``"norm"``, the weighted sum of squared moves (``weights``, 1 each by default), or ``"mahalanobis"``, the moves'
Mahalanobis distance under ``covariance`` (a plausibility ranking of scenarios), or a callable of the shocks.

**A severity is not a probability.** The Mahalanobis distance ranks scenarios by how unusual the shocks are under a
normal distribution with that covariance; it does not say how likely the adverse outcome is, and the norm does not
either. Nothing here reports one.

**Local, not global.** Each start (``starts``: the baseline, plus random points within the bounds, or a list of
starting shocks) is solved by sequential quadratic programming (SciPy's SLSQP), and the least severe solution that
reaches the threshold is reported, with every start's result beside it (``starts_table``). Different starts can end at
different local solutions; the result says how many starts reached the best one, and never that it is the global
minimum.

**Unreachable or failed.** When no start reaches the threshold, the outcome is pushed as far towards it as the bounds
allow (from each start). If even that stops short, the threshold is *unreachable* within the bounds: the status says
so, with the closest outcome found and the shocks that give it. If the push itself fails (the outcome is not
finite, the optimiser does not converge), the status is *failed*, with the solver's messages: a numerical failure,
not a finding about the threshold.

**Feedback.** ``iterate_feedback(step, initial)`` iterates ``x = (1 - damping) * step(x) + damping * x`` from
``initial`` (a number, an array, a ``{name: value}`` mapping or a Series) until the largest change is at most ``tol``
or ``max_iter`` rounds have run. ``trace`` keeps the residual (the largest absolute change ``step(x) - x``) at each
round; a run that stops at the limit, or whose state is no longer finite, says it did not converge, and keeps the
state it reached. ``feedback=False`` runs the first round only: ``step(initial)``, the first-round effect, which is
what the iteration starts from. An ``evaluate`` that iterates a feedback inside it gives the baseline and the stressed
outcome by the same rule, since ``reverse_stress`` evaluates the baseline with the same function.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from ._api import api
from ._maturity import maturity
from .errors import NotFoundError, SpecificationError
from .output import Table

__all__ = ["FeedbackIteration", "METRICS", "ReverseStress", "SIDES", "iterate_feedback", "reverse_stress"]

SIDES = ("below", "above", "equal")
METRICS = ("norm", "mahalanobis")


@dataclass(frozen=True, eq=False)
class ReverseStress:
    """A reverse stress test's result: see ``pymetrix.reverse_stress``. ``status``: ``"found"`` (``shocks`` reach the
    threshold), ``"unreachable"`` (no shocks within the bounds do: ``shocks`` give the closest outcome found) or
    ``"failed"`` (the optimiser could not tell: ``messages``)."""

    maturity: ClassVar[str] = "experimental"

    status: str
    shocks: pd.Series
    outcome: float
    threshold: float
    side: str
    severity: float
    baseline: pd.Series
    baseline_outcome: float
    binding: tuple[tuple[str, str], ...]
    starts_table: pd.DataFrame
    metric: str
    messages: tuple[str, ...] = ()
    provenance: Any = field(default=None, repr=False)

    @property
    def reached(self) -> bool:
        return self.status == "found"

    @property
    def change(self) -> float:
        """The outcome less the baseline's, both from the same ``evaluate``."""
        return float(self.outcome - self.baseline_outcome)

    @property
    def found_by(self) -> int:
        """How many starts reached the reported solution (to the solver's tolerance)."""
        t = self.starts_table
        if not self.reached:
            return 0
        same = t["reached"] & np.isclose(t["severity"], self.severity, rtol=1e-6, atol=1e-9)
        return int(same.sum())

    def to_frame(self, view: str = "shocks") -> pd.DataFrame:
        """``"shocks"``: by instrument, the baseline, the shock found and the move, and the bound it sits on;
        ``"starts"``: every start's result."""
        if view == "starts":
            return self.starts_table.copy()
        if view == "shocks":
            bound = dict(self.binding)
            return pd.DataFrame({"baseline": self.baseline, "shock": self.shocks, "move": self.shocks - self.baseline,
                                 "binding": [bound.get(k, "") for k in self.shocks.index]})
        raise SpecificationError(f"view is 'shocks' or 'starts', not {view!r}")

    def summary(self) -> Table:
        rows = [[float(self.baseline[k]), float(self.shocks[k]), float(self.shocks[k] - self.baseline[k]),
                 dict(self.binding).get(k, "")] for k in self.shocks.index]
        want = {"below": "at most", "above": "at least", "equal": "equal to"}[self.side]
        notes = [f"Status: {self.status}. Threshold: the outcome {want} {self.threshold:g}; outcome {self.outcome:.6g} "
                 f"(baseline {self.baseline_outcome:.6g})",
                 f"Severity ({self.metric}): {self.severity:.6g}. A severity ranks scenarios; it is not a probability",
                 f"{len(self.starts_table)} starts; {int(self.starts_table['reached'].sum())} reached the threshold"
                 + (f", {self.found_by} at this solution (a local optimum: not shown to be global)" if self.reached else ""),
                 *self.messages]
        return Table(["baseline", "shock", "move", "binding"], rows, index=list(self.shocks.index), title="Reverse stress test",
                     notes=notes)

    def __repr__(self) -> str:
        return f"<ReverseStress {self.status}: outcome {self.outcome:.4g} for threshold {self.threshold:g} ({self.side})>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


@dataclass(frozen=True, eq=False)
class FeedbackIteration:
    """A bounded feedback iteration: see ``pymetrix.reverse_stress``. ``state`` is where it stopped, in the form
    ``initial`` had; ``trace`` the residual by round; ``first_round`` ``step(initial)``."""

    maturity: ClassVar[str] = "experimental"

    state: Any
    first_round: Any
    converged: bool
    iterations: int
    residual: float
    trace: pd.Series
    damping: float
    tol: float
    max_iter: int
    feedback: bool = True
    message: str = ""
    provenance: Any = field(default=None, repr=False)

    @property
    def status(self) -> str:
        return "first round only" if not self.feedback else ("converged" if self.converged else "not converged")

    def summary(self) -> Table:
        rows = [[int(i), float(v)] for i, v in self.trace.items()]
        notes = [f"Status: {self.status} after {self.iterations} rounds; largest change {self.residual:.3g} "
                 f"(tolerance {self.tol:g}, damping {self.damping:g}, at most {self.max_iter} rounds)"]
        if self.message:
            notes.append(self.message)
        return Table(["round", "residual"], rows, title="Feedback iteration", notes=notes)

    def __repr__(self) -> str:
        return f"<FeedbackIteration: {self.status}, {self.iterations} rounds, residual {self.residual:.3g}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


# -- the state as a vector ------------------------------------------------------------------------------------------


def _flatten(x: Any) -> tuple[np.ndarray, Callable[[np.ndarray], Any]]:
    if isinstance(x, pd.Series):
        index, name = x.index, x.name
        return x.to_numpy(dtype=float), lambda v: pd.Series(v, index=index, name=name)
    if isinstance(x, Mapping):
        keys = list(x)
        return np.array([float(x[k]) for k in keys]), lambda v: dict(zip(keys, (float(a) for a in v), strict=True))
    if np.isscalar(x):
        return np.array([float(x)]), lambda v: float(v[0])
    arr = np.asarray(x, dtype=float)
    shape = arr.shape
    return arr.ravel(), lambda v: np.asarray(v, dtype=float).reshape(shape)


@maturity("experimental")
@api("pymetrix:iterate_feedback")
def iterate_feedback(step: Callable[[Any], Any], initial: Any, *, damping: float = 0.0, tol: float = 1e-8,
                     max_iter: int = 100, feedback: bool = True) -> FeedbackIteration:
    """Iterate ``x = (1 - damping) * step(x) + damping * x`` from ``initial`` until the largest change is at most
    ``tol`` or ``max_iter`` rounds have run; ``feedback=False``: the first round, ``step(initial)``, only. See
    ``pymetrix.reverse_stress``."""
    if not callable(step):
        raise SpecificationError("step is a function of the state returning the next state")
    if not 0 <= float(damping) < 1:
        raise SpecificationError(f"damping is from 0 (none) up to, not including, 1; not {damping}")
    if int(max_iter) < 1 or float(tol) <= 0:
        raise SpecificationError("max_iter is at least 1 and tol is positive")
    x, rebuild = _flatten(initial)
    if not np.all(np.isfinite(x)):
        raise SpecificationError("the initial state has missing or infinite values")

    def apply(v: np.ndarray) -> np.ndarray:
        out, _ = _flatten(step(rebuild(v)))
        if out.shape != v.shape:
            raise SpecificationError(f"step returned {out.size} values for a state of {v.size}")
        return out

    first = apply(x)
    trace: list[float] = []
    message = ""
    converged = False
    if not feedback:
        state, iterations, residual = first, 1, float(np.max(np.abs(first - x))) if x.size else 0.0
        trace.append(residual)
    else:
        state, nxt = x, first
        iterations = 0
        residual = np.inf
        while iterations < int(max_iter):
            iterations += 1
            residual = float(np.max(np.abs(nxt - state))) if state.size else 0.0
            trace.append(residual)
            if not np.isfinite(residual) or not np.all(np.isfinite(nxt)):
                message = f"the state stopped being finite in round {iterations}: stopped there, not converged"
                break
            state = (1 - damping) * nxt + damping * state
            if residual <= tol:
                converged = True
                break
            if iterations < int(max_iter):
                nxt = apply(state)
        if not converged and not message:
            growing = len(trace) > 2 and trace[-1] > trace[0]
            message = (f"stopped at the limit of {max_iter} rounds with a change of {residual:.3g} (tolerance {tol:g})"
                       + ("; the changes grow: the iteration diverges" if growing else ""))
    from ._version import __version__
    from .metadata import Provenance

    prov = Provenance({}, {"damping": float(damping), "tol": float(tol), "max_iter": int(max_iter), "feedback": bool(feedback),
                           "step": getattr(step, "__qualname__", type(step).__name__)},
                      {"type": "feedback iteration", "method": "damped fixed-point iteration"}, None, iterations, 0,
                      package_version=__version__, converged=converged if feedback else None,
                      messages=(message,) if message else ())
    return FeedbackIteration(rebuild(state), rebuild(first), converged, iterations, float(residual),
                             pd.Series(trace, index=pd.RangeIndex(1, len(trace) + 1, name="round"), name="residual"),
                             float(damping), float(tol), int(max_iter), bool(feedback), message, prov)


# -- reverse stress ---------------------------------------------------------------------------------------------------


def _vector(value: Any, names: Sequence[str], what: str, default: float) -> np.ndarray:
    if value is None:
        return np.full(len(names), default)
    if isinstance(value, Mapping) or isinstance(value, pd.Series):
        unknown = [k for k in value.keys() if k not in names]
        if unknown:
            raise NotFoundError(f"{what} names {unknown[0]!r}, which is not an instrument ({', '.join(names)})")
        return np.array([float(value.get(k, default)) for k in names])
    if np.isscalar(value):
        return np.full(len(names), float(value))
    arr = np.asarray(value, dtype=float).ravel()
    if arr.size != len(names):
        raise SpecificationError(f"{what} has one value per instrument ({len(names)})")
    return arr


def _bounds(bounds: Any, names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.full(len(names), -np.inf), np.full(len(names), np.inf)
    if bounds is None:
        return lo, hi
    if not isinstance(bounds, Mapping):
        raise SpecificationError("bounds is {instrument: (lower, upper)}, None for no bound on a side")
    for k, pair in bounds.items():
        if k not in names:
            raise NotFoundError(f"bounds name {k!r}, which is not an instrument ({', '.join(names)})")
        a, b = pair
        i = list(names).index(k)
        lo[i] = -np.inf if a is None else float(a)
        hi[i] = np.inf if b is None else float(b)
        if lo[i] > hi[i]:
            raise SpecificationError(f"{k}'s lower bound {lo[i]:g} is above its upper bound {hi[i]:g}")
    return lo, hi


@maturity("experimental")
@api("pymetrix:reverse_stress")
def reverse_stress(evaluate: Callable[[dict[str, float]], float], *, threshold: float, instruments: Sequence[str],
                   side: str = "below", bounds: Mapping[str, Any] | None = None, baseline: Any = None,
                   weights: Any = None, metric: Any = "norm", covariance: Any = None, starts: Any = 1, seed: int = 0,
                   tol: float = 1e-8, max_iter: int = 200) -> ReverseStress:
    """The least severe shocks to ``instruments`` with which ``evaluate`` (``{instrument: value}`` to a number) reaches
    ``threshold`` (``side``: ``"below"``, at most it; ``"above"``; ``"equal"``) within ``bounds``. ``metric``: ``"norm"``
    (weighted squared moves from ``baseline``), ``"mahalanobis"`` (under ``covariance``) or a callable of the shocks.
    ``starts``: how many (the baseline first, then random points within the bounds, drawn with ``seed``) or a list of
    starting shocks. See ``pymetrix.reverse_stress``."""
    from scipy import optimize

    names = [str(n) for n in ([instruments] if isinstance(instruments, str) else instruments)]
    if not names or len(set(names)) != len(names):
        raise SpecificationError("instruments are the names of the shocks to move, each once")
    if not callable(evaluate):
        raise SpecificationError("evaluate is a function of {instrument: value} returning the outcome, a number")
    if side not in SIDES:
        raise SpecificationError(f"side is one of {', '.join(SIDES)}, not {side!r}")
    threshold = float(threshold)
    lo, hi = _bounds(bounds, names)
    base = _vector(baseline, names, "baseline", 0.0)
    if np.any(base < lo) or np.any(base > hi):
        raise SpecificationError("the baseline is outside the bounds")
    n = len(names)
    if callable(metric):
        label = getattr(metric, "__qualname__", "custom")

        def severity(x: np.ndarray) -> float:
            return float(metric(dict(zip(names, x, strict=True))))
    elif metric == "norm":
        w = _vector(weights, names, "weights", 1.0)
        if np.any(w < 0):
            raise SpecificationError("weights are zero or positive")
        label = "norm"

        def severity(x: np.ndarray) -> float:
            return float(np.sum(w * (x - base) ** 2))
    elif metric == "mahalanobis":
        if covariance is None:
            raise SpecificationError("metric='mahalanobis' needs covariance (a matrix or a frame over the instruments)")
        S = covariance.loc[names, names].to_numpy(float) if isinstance(covariance, pd.DataFrame) else np.asarray(covariance, float)
        if S.shape != (n, n):
            raise SpecificationError(f"covariance is {n} by {n}, over the instruments")
        P = np.linalg.pinv(S)
        label = "mahalanobis"

        def severity(x: np.ndarray) -> float:
            d = x - base
            return float(d @ P @ d)
    else:
        raise SpecificationError(f"metric is one of {', '.join(METRICS)} or a function of the shocks, not {metric!r}")

    def outcome(x: np.ndarray) -> float:
        value = evaluate(dict(zip(names, (float(a) for a in x), strict=True)))
        try:
            return float(value)
        except (TypeError, ValueError):
            raise SpecificationError(f"evaluate returned {type(value).__name__}, not a number") from None

    base_out = outcome(base)
    # the starting points: the baseline, then random points within the bounds (or around the baseline where unbounded)
    if isinstance(starts, (int, np.integer)):
        if int(starts) < 1:
            raise SpecificationError("starts is at least 1, or a list of starting shocks")
        from ._random import generator

        rng = generator(seed)
        points = [base]
        spread = np.maximum(np.abs(base), 1.0)
        for _ in range(int(starts) - 1):
            a = np.where(np.isfinite(lo), lo, base - 3 * spread)
            b = np.where(np.isfinite(hi), hi, base + 3 * spread)
            points.append(rng.uniform(a, b))
    else:
        points = [np.clip(_vector(s, names, "a start", np.nan), lo, hi) for s in starts]
        if not points or any(np.isnan(p).any() for p in points):
            raise SpecificationError("each start gives a value for every instrument")
    scale = max(1.0, abs(threshold))
    sign = {"below": 1.0, "above": -1.0, "equal": 0.0}[side]
    if side == "equal":
        cons = [{"type": "eq", "fun": lambda x: outcome(x) - threshold}]
    else:
        cons = [{"type": "ineq", "fun": lambda x: sign * (threshold - outcome(x))}]
    box = [(None if not np.isfinite(a) else a, None if not np.isfinite(b) else b) for a, b in zip(lo, hi, strict=True)]

    def met(value: float) -> bool:
        if not np.isfinite(value):
            return False
        gap = value - threshold
        return bool(abs(gap) <= 1e-6 * scale if side == "equal" else sign * gap <= 1e-6 * scale)

    rows = []
    for k, x0 in enumerate(points):
        try:
            res = optimize.minimize(severity, x0, method="SLSQP", bounds=box, constraints=cons,
                                    options={"maxiter": int(max_iter), "ftol": float(tol)})
            x = np.clip(res.x, lo, hi)
            y = outcome(x)
            rows.append({"start": k + 1, **{f"start {nm}": float(v) for nm, v in zip(names, x0, strict=True)},
                         **{nm: float(v) for nm, v in zip(names, x, strict=True)}, "severity": severity(x), "outcome": y,
                         "reached": met(y), "converged": bool(res.success), "message": str(res.message)})
        except (FloatingPointError, ValueError, ZeroDivisionError, OverflowError) as exc:
            rows.append({"start": k + 1, **{f"start {nm}": float(v) for nm, v in zip(names, x0, strict=True)},
                         **dict.fromkeys(names, np.nan), "severity": np.nan, "outcome": np.nan, "reached": False,
                         "converged": False, "message": f"{type(exc).__name__}: {exc}"})
    table = pd.DataFrame(rows)
    messages: list[str] = []
    if table["reached"].any():
        best = table[table["reached"]].sort_values("severity").iloc[0]
        status = "found"
        x = best[names].to_numpy(float)
    else:
        # how close can the outcome get within the bounds? push it towards the threshold from each start
        direction = 1.0 if side != "above" else -1.0
        if side == "equal":
            push = (lambda v: (outcome(v) - threshold) ** 2)
        else:
            push = (lambda v: direction * outcome(v))
        pushed = []
        for x0 in points:
            try:
                res = optimize.minimize(push, x0, method="L-BFGS-B" if all(b != (None, None) for b in box) else "SLSQP",
                                        bounds=box, options={"maxiter": int(max_iter) * 5, "ftol": 1e-15})
                xv = np.clip(res.x, lo, hi)
                pushed.append((outcome(xv), bool(res.success) and np.isfinite(res.fun), str(res.message), xv))
            except (FloatingPointError, ValueError, ZeroDivisionError, OverflowError) as exc:
                pushed.append((np.nan, False, f"{type(exc).__name__}: {exc}", x0))
        finite = [p for p in pushed if np.isfinite(p[0])]
        if finite and any(met(p[0]) for p in finite):
            status = "failed"  # reachable, but the constrained problem did not solve
            x = next(p[3] for p in finite if met(p[0]))
            messages.append("The threshold can be reached within the bounds, but no start solved the least-severity problem: "
                            "try more starts, other starting shocks or a larger max_iter")
        elif finite and all(p[1] for p in finite):
            status = "unreachable"
            key = (lambda p: abs(p[0] - threshold)) if side == "equal" else (lambda p: direction * p[0])
            closest = min(finite, key=key)
            x = closest[3]
            messages.append(f"No shocks within the bounds reach the threshold: the closest outcome found is {closest[0]:.6g}")
        else:
            status = "failed"
            x = finite[0][3] if finite else base
            messages.append("The optimiser could not tell whether the threshold is reachable: "
                            + "; ".join(sorted({p[2] for p in pushed if not p[1]}))[:300])
    y = outcome(x) if np.all(np.isfinite(x)) else float("nan")
    binding = tuple((nm, side_) for nm, v, a, b in zip(names, x, lo, hi, strict=True)
                    for side_, edge in (("lower", a), ("upper", b))
                    if np.isfinite(edge) and abs(v - edge) <= 1e-6 * max(1.0, abs(edge)))
    from ._version import __version__
    from .metadata import Provenance

    spec = {"threshold": threshold, "side": side, "instruments": names, "bounds": {nm: (None if not np.isfinite(a) else float(a),
                                                                                  None if not np.isfinite(b) else float(b))
                                                                             for nm, a, b in zip(names, lo, hi, strict=True)},
            "baseline": dict(zip(names, map(float, base), strict=True)), "metric": label, "starts": len(points),
            "evaluate": getattr(evaluate, "__qualname__", type(evaluate).__name__)}
    prov = Provenance({}, spec, {"type": "reverse stress test", "method": "SLSQP from several starts"}, None, len(points), 0,
                      seed=seed if isinstance(starts, (int, np.integer)) and int(starts) > 1 else None,
                      package_version=__version__, converged=bool(table["converged"].any()), messages=tuple(messages))
    return ReverseStress(status, pd.Series(x, index=names, name="shock"), float(y), threshold, side,
                         float(severity(x)) if np.all(np.isfinite(x)) else float("nan"),
                         pd.Series(base, index=names, name="baseline"), float(base_out), binding, table, label,
                         tuple(messages), prov)
