"""Supplied innovations: the same dated shocks, draw by draw, replayed in one model or several (issue #24).

    sol = model.solve(data, span, draws=500, seed=1)
    shocks = sol.simulation.to_paths()                                  # Paths, kind="innovations", with draw IDs
    a = model.solve(data, span, innovations=shocks)                     # the same draws again (any number of workers)
    b = model.solve(data, span, scenario=plan, innovations=shocks)      # another scenario, the same draws
    effect = b.simulation.to_paths("variables").difference(a.simulation.to_paths("variables"))

``Model.solve(data, span, scenario=..., innovations=paths)`` adds the innovations ``paths`` holds (a ``Paths`` of kind
``"innovations"``: ``Paths.from_draws(..., kind="innovations")``, ``Paths.from_frame`` or ``Simulations.to_paths()``)
in place of drawing them, draw by draw and period by period, so two models or two scenarios solved with the same
``paths`` see exactly the same shocks, whatever the seed, generator or number of workers. A common seed cannot do
that: another model draws for other equations, in another order.

**Additive shocks, not imposed values.** Each innovation is added: to a backward-looking model's equation as an add
factor (``lhs = rhs + e``, in its left-hand side's units), or to a first-order solution's shock (in the shock's own
units, unanticipated). A scenario's imposed values (``fix``, ``hold``, ``exogenize``) are a different thing and stay in
the scenario: an equation the scenario takes out of the model in some period of the span (a fixed variable's) cannot
take an innovation there, and is refused rather than lost; an equation kept but with its variable held (``hold`` with a
``free`` instrument) takes it, the instrument absorbing it. Paths of the series' own values (``kind="values"``) are
refused as innovations: impose those with a scenario.

**What is kept.** The result's ``Solution.simulation`` holds each draw's ID (the innovations' ``draw_ids``), its status
(``"ok"`` or ``"failed"``: a draw that could not be solved stays in its place, its values missing, so the draws after
it keep their pairing), the shock names, their units, the periods and the innovations as added (``to_paths()``).

**Across models.** One labelled ``paths`` can go to several models that share its shocks (each refuses names that
are not its equations: give it ``paths.select(names=...)``). Results pair by draw ID, never by position: innovations
rebuilt with their draws, periods or shocks in another order give each draw the same results, and
``Paths.paired`` lines two models' results up at a period (a row per draw ID, a column per series, the weight and
the joint status). A draw the innovations mark ``"failed"`` (as a
model's ``to_paths()`` does for a draw it could not solve) stays failed, in place, its values missing, in every model
it is handed on to, so a draw lost anywhere is lost everywhere; its innovations may be missing. When no draw can be
solved the ``ModelError`` has ``code == "draws_failed"``. examples/joint_innovations.py works this through for a
macro block and a fiscal block.

**What the client owns.** Which scenario each model is solved under, which draws and models make up a published set,
and when results are released are the client's: pymetrix replays the innovations it is given and keeps their IDs,
status and weights; it does not choose scenarios or release anything.

**Refused together with innovations**: ``draws`` (other than the innovations' number), ``seed`` (other than its
default), ``errors`` (other than ``"normal"``), ``shock_sd``, ``shock_corr``, ``coefficients`` and ``error_scale``:
each would say how to draw innovations that are given. A ``seed`` left at its default (or given as 0) is accepted and
ignored: nothing is drawn. Innovations may cover more periods than the span, as data may; only the span's periods
are used, and the simulation records which (``info["innovations"]["periods used"]``). Known-date regimes, perfect
foresight and models solved per entity (``over``) do not take supplied innovations yet (docs/known-gaps.md).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..errors import SpecificationError

__all__ = ["check_options", "described", "kept_in_every_period", "supplied"]


def check_options(innovations: Any, *, draws: Any, seed: Any, errors: Any, shock_sd: Any, shock_corr: Any,
                  coefficients: bool, error_scale: Any, regimes: Any, over: Any, solver: Any) -> int:
    """The number of draws the innovations hold, once no option of ``solve`` conflicts with them.

    ``innovations`` must be a ``Paths`` of kind ``"innovations"``; an option that says how to draw innovations is
    refused with a SpecificationError naming it."""
    from ..paths import Paths
    from .solvers import PerfectForesight

    if not isinstance(innovations, Paths):
        raise SpecificationError(f"innovations is a Paths of kind 'innovations' (Simulations.to_paths(), "
                                 f"Paths.from_draws(..., kind='innovations')), not {type(innovations).__name__}")
    if innovations.kind != "innovations":
        raise SpecificationError("these paths hold the series' values (kind='values'), which a scenario imposes "
                                 "(Scenario(fix=...), hold=...); innovations are additive shocks: make them with "
                                 "kind='innovations'")
    n = innovations.draws
    conflicts = [name for name, given in (
        ("draws", draws is not None and int(draws) != n),
        ("seed", seed not in (0, None)),
        ("errors", not (isinstance(errors, str) and errors == "normal")),
        ("shock_sd", bool(shock_sd)),
        ("shock_corr", bool(shock_corr)),
        ("coefficients", bool(coefficients)),
        ("error_scale", bool(error_scale)),
    ) if given]
    if conflicts:
        raise SpecificationError(f"innovations are given, so nothing is drawn: leave out {', '.join(conflicts)} "
                                 f"(the innovations hold {n} draws; scale or select them before passing them)")
    if regimes:
        raise SpecificationError("supplied innovations do not yet work with known-date regimes: solve without "
                                 "regimes=, or draw the shocks (draws=..., shock_sd=...)")
    if isinstance(solver, PerfectForesight):
        raise SpecificationError("supplied innovations do not yet work with perfect foresight: use the first-order "
                                 "solution (solver=FirstOrder()) or a backward-looking model")
    if over:
        raise SpecificationError(f"supplied innovations do not yet work with a model solved per entity (over={over!r}): "
                                 "solve each entity's time series with its own Model")
    if n < 1:
        raise SpecificationError("the innovations hold no draws")
    return n


def supplied(innovations: Any, allowed: list[str], periods: pd.PeriodIndex, what: str, fill: bool = True) -> np.ndarray:
    """The innovations as an array of draws by periods by names.

    The names are in ``allowed``'s order with zeros for those not given (``fill``), or in the innovations' own order.
    Refused when a name is not ``allowed``, a period of the span is
    missing, the frequency differs, or a value is not finite."""
    names = list(innovations.names)
    unknown = [n for n in names if n not in allowed]
    if unknown:
        raise SpecificationError(f"innovations for {', '.join(unknown[:5])}, which are not {what} "
                                 f"({', '.join(allowed[:8])}{', ...' if len(allowed) > 8 else ''})")
    index = innovations.index
    if index.freqstr != periods.freqstr:
        raise SpecificationError(f"the innovations are {index.freqstr}, the span {periods.freqstr}")
    lacking = [str(p) for p in periods if p not in index]
    if lacking:
        raise SpecificationError(f"the innovations have no values for {', '.join(lacking[:4])}"
                                 f"{' ...' if len(lacking) > 4 else ''}: give every period of the span "
                                 f"({periods[0]} to {periods[-1]}); they run {index[0]} to {index[-1]}")
    at = index.get_indexer(periods)
    m = len(index)
    blocks = [innovations.values[:, j * m: (j + 1) * m][:, at] for j in range(len(names))]
    E = np.stack(blocks, axis=2) if blocks else np.zeros((innovations.draws, len(periods), 0))
    before = failed_before(innovations)
    E[before] = np.where(np.isfinite(E[before]), E[before], 0.0)  # a draw failed before may lack values: it is not solved
    if not np.all(np.isfinite(E)):
        bad = sorted({names[j] for j in np.flatnonzero(~np.all(np.isfinite(E), axis=(0, 1)))})
        raise SpecificationError(f"the innovations for {', '.join(bad)} have missing values in the span: give a number "
                                 "(zero for none) in every draw and period")
    if not fill:
        return E.copy()
    out = np.zeros((innovations.draws, len(periods), len(allowed)))
    for j, n in enumerate(names):
        out[:, :, allowed.index(n)] = E[:, :, j]
    return out


def failed_before(innovations: Any) -> np.ndarray:
    """Which draws the innovations mark failed (in the model they came from): they stay failed, in place, their values
    missing, so a chain of models keeps each draw's pairing and a draw lost anywhere is lost everywhere."""
    return np.array([v == "failed" for v in innovations.status], dtype=bool)


def kept_in_every_period(names: list[str], prep: Any, positions: np.ndarray) -> None:
    """Refuse innovations for an equation the scenario takes out of the model in some period of the span.

    Its variable is fixed there, so the innovation would be lost, and an imposed value is not an additive shock."""
    dropped: list[tuple[str, Any]] = []
    for pos in positions:
        kept = {e.name for e in prep.at(int(pos))[0]}
        dropped += [(n, prep.full[pos]) for n in names if n not in kept and n not in {d for d, _ in dropped}]
    if dropped:
        listed = ", ".join(f"{n} in {p}" for n, p in dropped[:4])
        raise SpecificationError(f"the scenario imposes the values of {listed}, so an innovation added there would be "
                                 "lost: leave those equations out of the innovations, or out of the scenario's fixes")


def described(innovations: Any, periods: pd.PeriodIndex) -> dict[str, Any]:
    """What a simulation records about the innovations it was given, and the span's ``periods`` it used."""
    out: dict[str, Any] = {"innovations": {"source": innovations.source, "draws": innovations.draws,
                                           "names": list(innovations.names),
                                           "periods": f"{innovations.index[0]} to {innovations.index[-1]}",
                                           "periods used": f"{periods[0]} to {periods[-1]}"}}
    if innovations.seed is not None:
        out["innovations"]["seed"] = innovations.seed
    failed = innovations.failed
    if failed:
        out["innovations"]["failed before"] = len(failed)
    return out
