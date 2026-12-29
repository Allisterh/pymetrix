"""Generalised impulse responses of nonlinear models (Koop, Pesaran and Potter 1996), by simulation.

    tar = ThresholdAR("g", lags=2).fit(data)
    r = tar.girf(size=(1, -1, 2), periods=12, draws=400)   # each regime's histories: +1, -1 and +2 sd shocks
    r.summary(); r.differences(); r.plot()                   # by history group, and the high regime minus the low
    msvar.girf(shock="pi", history="2008Q4", regime="evolve")   # one date's history, regimes drawn from the chain
    msvar.girf(history=1, regime="fixed")                    # regime 1 held: the within-regime irf(regime=1)

A nonlinear model's response to a shock depends on the state the shock arrives in, on its size and on its sign. The
generalised impulse response at horizon h of a shock delta to the structural shock j, given the history Omega (the
lags of the variables, and for a Markov-switching model the regime probabilities), is

    GI(h, delta, Omega) = E[y_(t+h) | e_(j,t) = delta, Omega] - E[y_(t+h) | Omega],

both expectations by Monte Carlo: ``draws`` paths from each history, the future shocks (and for a Markov-switching
model the future regimes, drawn from the transition matrix) shared between the shocked and the baseline paths, half
of them the mirror images of the other half (antithetic draws), so that for a linear model the generalised response
is the impulse response exactly. The structural shocks are those of the model's own impulse responses: e = P^-1 u,
P the Cholesky factor of the residual covariance (the regime's, for a Markov-switching VAR whose covariance
switches), so ``size`` is in standard deviations of the shock.

Histories are grouped: ``history="regimes"`` (the default) averages the responses over every history of the sample
in each regime (the regime the shock arrives in: for a threshold model the side of the threshold of the switching
variable's lag; for a smooth-transition model whether the transition is below or above one half; for a
Markov-switching model the most likely regime by the smoothed probabilities), ``"all"`` over every history, a regime
(its number or label) over its histories, a period (``"2008Q4"``) is that period's history alone, and a list gives
several groups. The differences between the groups (each against the first) show how much the state matters.

``regime="evolve"`` (the default) lets the regime move after the shock: for threshold and smooth-transition models
through the simulated path of the switching variable (so the shock can push the model into the other regime), for
Markov-switching models by drawing the regimes from the chain (the shock does not change their probabilities: the
chain is exogenous). ``regime="fixed"`` holds the regime the shock arrives in over the whole horizon, which makes the
response the linear response of that regime; for a Markov-switching VAR it is ``irf(regime=...)``.

With ``bands``, bands from parameter uncertainty: the responses recomputed for ``bands`` draws of the parameters
(the estimates' asymptotic normal distribution: each regime's coefficients for a threshold AR or VAR, the threshold
and delay held fixed; all the coefficients with gamma and c for a smooth-transition AR; the Markov-switching VAR's
``parameter_draws``), each from at most 50 histories per group, and their pointwise quantiles.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable

import numpy as np
import pandas as pd

from ._api import renamed_arguments
from ._random import generator as make_rng
from .errors import SpecificationError
from .output import Table

if TYPE_CHECKING:
    from .figures import Figure

__all__ = ["GeneralisedIRF", "generalised_irf"]

_BAND_HISTORIES = 50  # histories per group behind each parameter draw's responses


@dataclass(frozen=True, eq=False)
class _Histories:
    """The sample's histories: their periods, the lags (n, m, K, oldest first), the regime each shock would arrive in
    (n,), and for Markov switching the probabilities of that regime (n, M)."""

    index: pd.Index
    lags: np.ndarray
    regime: np.ndarray
    probs: np.ndarray | None = None


@dataclass(frozen=True, eq=False)
class _Simulator:
    """A model reduced to what the simulation needs. ``step(theta, hist, s, e)`` gives y_t (N, K) from the lags
    ``hist`` (N, m, K), the regimes ``s`` (N,) when they are a state (Markov switching; else None) and the structural
    shocks ``e`` (N, K); ``regime_of(theta, hist)`` the regime the next period is in (threshold models);
    ``transition(theta)`` the Markov chain's matrix (Markov switching)."""

    label: str
    variables: tuple[str, ...]
    regimes: tuple[str, ...]
    histories: _Histories
    theta: Any
    step: Callable[..., np.ndarray]
    regime_of: Callable[..., np.ndarray] | None = None
    transition: Callable[[Any], np.ndarray] | None = None
    draws: Callable[[int, int], list[Any]] | None = None  # parameter draws (n, seed)
    band_source: str = ""
    evolve_note: str = ""
    fixed_ok: bool = True
    evolve_ok: str = ""  # why regime="evolve" cannot be simulated (empty: it can)
    provenance: Any = None  # the fitted model's


@dataclass(frozen=True, eq=False)
class GeneralisedIRF:
    """Generalised impulse responses ``values[group, size, horizon, response, shock]`` of a nonlinear model, by
    history group; ``lower`` and ``upper`` the bands from parameter draws, if asked for. ``differences()`` gives each
    group's responses minus the first group's."""

    values: np.ndarray
    groups: tuple[str, ...]
    sizes: tuple[float, ...]
    responses: tuple[str, ...]
    shocks: tuple[str, ...]
    regime_dynamics: str = "evolve"
    identification: str = ""
    model: str = ""
    histories: tuple[int, ...] = ()  # how many histories each group averages
    draws: int = 0  # Monte Carlo paths from each history
    seed: int = 0
    lower: np.ndarray | None = field(default=None, repr=False)
    upper: np.ndarray | None = field(default=None, repr=False)
    difference_lower: np.ndarray | None = field(default=None, repr=False)
    difference_upper: np.ndarray | None = field(default=None, repr=False)
    coverage: float = 0.68
    band_draws: int = 0
    band_source: str = ""
    notes: tuple[str, ...] = ()
    provenance: Any = field(default=None, repr=False)  # the model's, with the responses' method (and their bands')

    stage = "estimate"

    @property
    def horizons(self) -> int:
        """The last horizon (responses run from 0, impact, to it)."""
        return self.values.shape[2] - 1

    @property
    def difference_labels(self) -> tuple[str, ...]:
        return tuple(f"{g} minus {self.groups[0]}" for g in self.groups[1:])

    def _index(self) -> pd.RangeIndex:
        return pd.RangeIndex(self.values.shape[2], name="horizon")

    def _column(self, group: str, size: float, response: str, shock: str) -> str:
        sized = f", size {size:g}" if len(self.sizes) > 1 or size != 1 else ""
        return f"{group}{sized}: {response} <- {shock}"

    def _frame(self, values: np.ndarray, groups: Sequence[str], lower: np.ndarray | None = None,
               upper: np.ndarray | None = None) -> pd.DataFrame:
        cols: dict[str, np.ndarray] = {}
        for g, group in enumerate(groups):
            for s, size in enumerate(self.sizes):
                for k, shock in enumerate(self.shocks):
                    for i, response in enumerate(self.responses):
                        name = self._column(group, size, response, shock)
                        cols[name] = values[g, s, :, i, k]
                        if lower is not None and upper is not None:
                            cols[f"{name} lower"] = lower[g, s, :, i, k]
                            cols[f"{name} upper"] = upper[g, s, :, i, k]
        return pd.DataFrame(cols, index=self._index())

    def response(self, group: str | int = 0, size: float | None = None, response: str | None = None,
                 shock: str | None = None) -> pd.Series:
        """One response by horizon: of ``response`` (default the first variable) to ``shock`` (default the first) of
        ``size`` (default the first) in ``group`` (a label or its position)."""
        g = group if isinstance(group, int) else list(self.groups).index(group)
        s = 0 if size is None else list(self.sizes).index(size)
        i = 0 if response is None else list(self.responses).index(response)
        k = 0 if shock is None else list(self.shocks).index(shock)
        return pd.Series(self.values[g, s, :, i, k], index=self._index(),
                         name=self._column(self.groups[g], self.sizes[s], self.responses[i], self.shocks[k]))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """Every response by horizon, a column ``"group, size s: response <- shock"`` each (with its lower and upper
        band, if any); or one of the views by name."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self._frame(self.values, self.groups, self.lower, self.upper)

    def differences(self) -> pd.DataFrame:
        """Each group's responses minus the first group's (e.g. recession minus expansion), by horizon, with bands from
        the same parameter draws if there are any. Empty with a single group."""
        if len(self.groups) < 2:
            return pd.DataFrame(index=self._index())
        diff = self.values[1:] - self.values[:1]
        return self._frame(diff, self.difference_labels, self.difference_lower, self.difference_upper)

    def scaled(self) -> pd.DataFrame:
        """The responses divided by the shock's size: for a linear model every size gives the same paths, so
        differences between them are the model's asymmetry (sign) and nonlinearity in size."""
        sizes = np.asarray(self.sizes, float)[None, :, None, None, None]
        return self._frame(self.values / sizes, self.groups)

    def _notes(self) -> list[str]:
        dynamics = ("regimes evolve after the shock" if self.regime_dynamics == "evolve"
                    else "the regime the shock arrives in is held fixed over the horizon")
        notes = [f"Generalised impulse responses (Koop, Pesaran and Potter 1996) of {self.model}: {dynamics}",
                 f"Shocks: {self.identification}; sizes in standard deviations of the shock: "
                 + ", ".join(f"{s:g}" for s in self.sizes),
                 "Histories averaged: " + ", ".join(f"{g} {n}" for g, n in zip(self.groups, self.histories)),
                 f"Monte Carlo: {self.draws} paths from each history (antithetic pairs), seed {self.seed}"]
        if self.band_draws:
            notes.append(f"{self.coverage:.0%} bands from {self.band_draws} {self.band_source}")
        return notes + list(self.notes)

    def table(self) -> Table:
        """The responses at selected horizons."""
        from .var import _horizon_rows

        frame = self._frame(self.values, self.groups).loc[_horizon_rows(self.values.shape[2])]
        return Table.from_frame(frame, title="Generalised impulse responses", notes=self._notes())

    def difference_table(self) -> Table:
        """The differences between groups at selected horizons."""
        from .var import _horizon_rows

        frame = self.differences()
        if len(frame.columns):
            frame = frame.loc[_horizon_rows(self.values.shape[2])]
        return Table.from_frame(frame, title=f"Differences from {self.groups[0]}",
                                notes=["Each group's responses minus the first group's; bands, if any, from the same parameter draws"])

    def summary(self) -> Table:
        """Impact, peak and the last horizon's response for each group, size, response and shock."""
        rows, index = [], []
        for g, group in enumerate(self.groups):
            for s, size in enumerate(self.sizes):
                for k, shock in enumerate(self.shocks):
                    for i, response in enumerate(self.responses):
                        path = self.values[g, s, :, i, k]
                        peak = int(np.argmax(np.abs(path)))
                        index.append(self._column(group, size, response, shock))
                        rows.append([float(path[0]), float(path[peak]), peak, float(path[-1]), float(path.sum())])
        return Table(["impact", "peak", "peak horizon", f"horizon {self.horizons}", "sum"], rows, index=index,
                     index_name="response", title=f"Generalised impulse responses: {self.model}", notes=self._notes())

    def plot(self, response: str | None = None, shock: str | None = None, scaled: bool = True) -> Figure:
        """A panel per response and shock, a line per group and size (divided by the size when ``scaled`` and there are
        several sizes, so the lines of a linear model would coincide), with the bands; then the differences between
        groups."""
        from .figures import PALETTE, Band, Figure, Line, Panel, Rule

        responses = [response] if response else list(self.responses)
        shocks = [shock] if shock else list(self.shocks)
        divide = scaled and len(self.sizes) > 1
        panels = []
        idx = self._index()

        def layers(values: np.ndarray, labels: Sequence[str], lower: Any, upper: Any, i: int, k: int) -> list[Any]:
            out: list[Any] = []
            for g, label in enumerate(labels):
                for s, size in enumerate(self.sizes):
                    scale = size if divide else 1.0
                    color = PALETTE[(g * len(self.sizes) + s) % len(PALETTE)]
                    name = label + (f", size {size:g}" if len(self.sizes) > 1 else "")
                    if lower is not None:
                        out.append(Band(pd.Series(lower[g, s, :, i, k] / scale, index=idx), pd.Series(upper[g, s, :, i, k] / scale, index=idx),
                                        "", color=color))
                    out.append(Line(pd.Series(values[g, s, :, i, k] / scale, index=idx), name, color=color,
                                    style="-" if size > 0 else "--"))
            return [*out, Rule(0.0)]

        per = " per unit of size" if divide else ""
        for k, sh in enumerate(self.shocks):
            if sh not in shocks:
                continue
            for i, r in enumerate(self.responses):
                if r not in responses:
                    continue
                panels.append(Panel(tuple(layers(self.values, self.groups, self.lower, self.upper, i, k)),
                                    title=f"{r} <- {sh}{per}", xlabel="horizon"))
                if len(self.groups) > 1:
                    diff = self.values[1:] - self.values[:1]
                    panels.append(Panel(tuple(layers(diff, self.difference_labels, self.difference_lower, self.difference_upper, i, k)),
                                        title=f"{r} <- {sh}: difference{per}", xlabel="horizon"))
        if not panels:
            raise SpecificationError("no such response or shock")
        return Figure(tuple(panels), title=f"Generalised impulse responses ({self.regime_dynamics} regimes)",
                      columns=2 if len(self.groups) > 1 else 1)

    def __repr__(self) -> str:
        return (f"<GeneralisedIRF {self.model}: {len(self.groups)} history groups, sizes {', '.join(f'{s:g}' for s in self.sizes)}, "
                f"{self.horizons} horizons, regimes {self.regime_dynamics}>")


# --- the simulation ---------------------------------------------------------------------------------------------------


def _paths(sim: _Simulator, theta: Any, hist: np.ndarray, s0: np.ndarray, E: np.ndarray, U: np.ndarray, fixed: bool) -> np.ndarray:
    """Simulated paths (H + 1, N, K) from the lags ``hist`` (N, m, K) with structural shocks E (H + 1, N, K) and the
    uniforms U (H + 1, N) that draw the regimes after the first. Markov switching: the regimes start at ``s0``; held
    there when ``fixed``. Threshold models: when ``fixed``, the state the lags give at impact is held."""
    H1, N, K = E.shape
    out = np.empty((H1, N, K))
    P = sim.transition(theta) if sim.transition is not None else None
    cum = np.cumsum(P, axis=1) if P is not None else None
    if P is not None:
        s = s0.copy()
    elif fixed:  # the state at impact, from the lags (or, for an exogenous threshold variable, the history's own regime)
        s = sim.regime_of(theta, hist) if sim.regime_of is not None else s0.astype(bool)
    else:
        s = None
    lags = hist
    for h in range(H1):
        if P is not None and h and not fixed:  # Markov switching: the next regime from the chain
            s = np.minimum((U[h][:, None] > cum[s]).sum(axis=1), len(P) - 1)
        y = sim.step(theta, lags, s, E[h])
        out[h] = y
        if lags.shape[1]:
            lags = np.concatenate([lags[:, 1:], y[:, None, :]], axis=1)
    return out


def _responses(sim: _Simulator, theta: Any, groups: list[tuple[np.ndarray, np.ndarray]], shocks: list[int], sizes: list[float],
               H: int, draws: int, seed: int, fixed: bool) -> np.ndarray:
    """(G, S, H + 1, K, J) responses averaged over each group's histories: ``groups`` holds the history rows and their
    first regimes. Each history has ``draws`` paths, half of them the mirror images of the other half."""
    K = len(sim.variables)
    lags = sim.histories.lags
    out = np.empty((len(groups), len(sizes), H + 1, K, len(shocks)))
    half = max(draws // 2, 1)
    for g, (rows, s0) in enumerate(groups):
        rng = make_rng([seed, g])
        n = len(rows)
        Z = rng.standard_normal((H + 1, n, half, K))
        E = np.concatenate([Z, -Z], axis=2).reshape(H + 1, n * 2 * half, K)  # antithetic, history by history
        V = rng.uniform(size=(H + 1, n, half))
        U = np.concatenate([V, 1 - V], axis=2).reshape(H + 1, n * 2 * half)
        hist = np.repeat(lags[rows], 2 * half, axis=0)
        start = np.repeat(s0, 2 * half)
        base = _paths(sim, theta, hist, start, E, U, fixed)
        for k, j in enumerate(shocks):
            for si, size in enumerate(sizes):
                Es = E.copy()
                Es[0, :, j] = size  # the shock: e_(j,t) = delta, the other shocks at t as in the baseline
                shocked = _paths(sim, theta, hist, start, Es, U, fixed)
                out[g, si, :, :, k] = (shocked - base).mean(axis=1)
    return out


def _parse_history(sim: _Simulator, history: Any) -> list[tuple[str, np.ndarray]]:
    """The groups asked for, as (label, rows of the histories)."""
    hs = sim.histories
    items = list(history) if isinstance(history, (list, tuple)) else [history]
    groups: list[tuple[str, np.ndarray]] = []
    labels = {r.lower(): j for j, r in enumerate(sim.regimes)}
    for item in items:
        if item is None or (isinstance(item, str) and item.lower() == "regimes"):
            for j, r in enumerate(sim.regimes):
                rows = np.flatnonzero(hs.regime == j)
                if len(rows):
                    groups.append((r, rows))
            continue
        if isinstance(item, str) and item.lower() == "all":
            groups.append(("all histories", np.arange(len(hs.index))))
            continue
        if isinstance(item, (int, np.integer)) and not isinstance(item, bool):
            if not 0 <= int(item) < len(sim.regimes):
                raise SpecificationError(f"regime is 0 to {len(sim.regimes) - 1} ({', '.join(sim.regimes)}); got {item}")
            groups.append((sim.regimes[int(item)], np.flatnonzero(hs.regime == int(item))))
            continue
        if isinstance(item, str) and item.strip().lower() in labels:
            j = labels[item.strip().lower()]
            groups.append((sim.regimes[j], np.flatnonzero(hs.regime == j)))
            continue
        try:
            freq = getattr(hs.index, "freq", None)
            period = pd.Period(str(item).strip(), freq=freq) if freq is not None else item
        except (ValueError, TypeError):
            period = None
        if period is None or period not in hs.index:
            known = ", ".join(sim.regimes)
            raise SpecificationError(f"history {item!r} is not a regime ({known}), 'regimes', 'all' or a period of the sample "
                                     f"({hs.index[0]} to {hs.index[-1]})")
        groups.append((str(period), np.array([hs.index.get_loc(period)])))
    empty = [label for label, rows in groups if not len(rows)]
    if empty:
        raise SpecificationError(f"no history of the sample is in {', '.join(empty)}")
    return groups


def _start_regimes(sim: _Simulator, label: str, rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """The regime each history's shock arrives in: its group's regime when the group is one, else the history's own
    (Markov switching: drawn from that period's predicted regime probabilities)."""
    hs = sim.histories
    if label in sim.regimes:
        return np.full(len(rows), sim.regimes.index(label))
    if hs.probs is None:
        return hs.regime[rows]
    p = hs.probs[rows]
    return np.minimum((rng.uniform(size=len(rows))[:, None] > np.cumsum(p, axis=1)).sum(axis=1), p.shape[1] - 1)


@renamed_arguments(horizons="periods")
def generalised_irf(sim: _Simulator, shock: Any = None, size: Any = 1.0, history: Any = "regimes", periods: int = 20,
                    draws: int = 500, seed: int = 0, regime: str = "evolve", bands: int = 0, coverage: float = 0.68) -> GeneralisedIRF:
    """The generalised responses of the model ``sim`` (see the module's notes)."""
    if regime not in ("evolve", "fixed"):
        raise SpecificationError(f"regime is 'evolve' (regimes move after the shock) or 'fixed' (held), not {regime!r}")
    if regime == "evolve" and sim.evolve_ok:
        raise SpecificationError(sim.evolve_ok)
    if int(periods) < 0 or int(draws) < 2:
        raise SpecificationError("periods must be 0 or more and draws at least 2")
    if bands:
        from ._api import check_coverage

        check_coverage(coverage)
    if bands and sim.draws is None:
        raise SpecificationError(f"{sim.label} has no parameter draws for bands")
    K = len(sim.variables)
    if shock is None:
        shocks = list(range(K))
    else:
        names = [shock] if isinstance(shock, (str, int, np.integer)) else list(shock)
        shocks = []
        for nm in names:
            if isinstance(nm, (int, np.integer)) and not isinstance(nm, bool):
                if not 0 <= int(nm) < K:
                    raise SpecificationError(f"shock is 0 to {K - 1}, or a variable's name")
                shocks.append(int(nm))
            elif nm in sim.variables:
                shocks.append(sim.variables.index(nm))
            else:
                raise SpecificationError(f"shock {nm!r} is not a variable of the model ({', '.join(sim.variables)})")
    sizes = [float(size)] if np.isscalar(size) else [float(s) for s in size]
    if not sizes or any(s == 0 or not np.isfinite(s) for s in sizes):
        raise SpecificationError("shock sizes are nonzero numbers of standard deviations, e.g. 1, -1 or 2")
    fixed = regime == "fixed"
    parsed = _parse_history(sim, history)
    rng = make_rng([seed, 99])
    groups = [(rows, _start_regimes(sim, label, rows, rng)) for label, rows in parsed]
    from .progress import report

    report(0.0, "Generalised impulse responses")
    values = _responses(sim, sim.theta, groups, shocks, sizes, int(periods), int(draws), int(seed), fixed)
    lower = upper = dlo = dhi = None
    if bands:
        subset = []
        for rows, s0 in groups:
            pick = np.unique(np.linspace(0, len(rows) - 1, min(len(rows), _BAND_HISTORIES)).round().astype(int))
            subset.append((rows[pick], s0[pick]))
        thetas = sim.draws(int(bands), int(seed))
        sims = []
        for b, th in enumerate(thetas):
            report((b + 1) / (len(thetas) + 1), "Generalised impulse responses: parameter draws")
            sims.append(_responses(sim, th, subset, shocks, sizes, int(periods), int(draws), int(seed) + 1 + b, fixed))
        stack = np.stack(sims)
        q = [(1 - coverage) / 2, (1 + coverage) / 2]
        lower, upper = np.quantile(stack, q, axis=0)
        if len(groups) > 1:
            dlo, dhi = np.quantile(stack[:, 1:] - stack[:, :1], q, axis=0)
    notes = (sim.evolve_note,) if sim.evolve_note and not fixed else ()
    return GeneralisedIRF(values, tuple(label for label, _ in parsed), tuple(sizes), sim.variables,
                          tuple(sim.variables[j] for j in shocks), regime, "Cholesky, in the model's order" if K > 1 else
                          "the error, in standard deviations", sim.label, tuple(len(rows) for _, rows in parsed), 2 * max(int(draws) // 2, 1),
                          int(seed), lower, upper, dlo, dhi, coverage, int(bands), sim.band_source if bands else "", notes,
                          _girf_provenance(sim, int(draws), int(seed), regime, int(bands), coverage))


def _girf_provenance(sim: _Simulator, draws: int, seed: int, regime: str, bands: int, coverage: float) -> Any:
    """The model's provenance, with the responses (Monte Carlo paths, their seed) and the bands under its method."""
    from dataclasses import replace

    from ._capture import derived_provenance

    band = {"source": sim.band_source, "draws": bands, "coverage": coverage} if bands else None
    out = derived_provenance(getattr(sim, "provenance", None), responses={"type": "generalised impulse responses (Koop, Pesaran and "
                             "Potter 1996)", "paths": draws, "regime": regime}, band=band)
    return replace(out, seed=seed, random_generator=None) if out is not None else None


# --- the models -------------------------------------------------------------------------------------------------------


def _ar_lags(hist: np.ndarray, p: int) -> np.ndarray:
    """[1, y_(t-1), ..., y_(t-p)] (N, 1 + K p), lag 1's variables first."""
    N = hist.shape[0]
    return np.concatenate([np.ones((N, 1))] + [hist[:, -j, :] for j in range(1, p + 1)], axis=1)


def _single_histories(y_all: np.ndarray, rows: np.ndarray, m: int) -> np.ndarray:
    return np.stack([y_all[r - m:r] for r in rows])[:, :, None]


def threshold_ar(fit: Any) -> _Simulator:
    """A fitted ``ThresholdAR`` as a simulator: regime 0 (low) when y_(t-d) is at or below the threshold."""
    from .nonlinear import _series_data

    p, d = fit.spec.lags, fit.delay
    m = max(p, d)
    index, *_ = fit.spec._arrays(_series_data(fit.data), fit.span)
    y_all = fit.data.to_numpy(float)
    rows = np.array([fit.data.index.get_loc(t) for t in index])
    lags = _single_histories(y_all, rows, m)
    regime = (lags[:, -d, 0] > fit.threshold).astype(int)

    def regime_of(theta: Any, hist: np.ndarray) -> np.ndarray:
        return hist[:, -d, 0] > fit.threshold

    def step(theta: Any, hist: np.ndarray, s: np.ndarray | None, e: np.ndarray) -> np.ndarray:
        low, high, sd = theta
        x = _ar_lags(hist, p)
        up = regime_of(theta, hist) if s is None else s
        return (np.where(up, x @ high, x @ low) + sd * e[:, 0])[:, None]

    def draws(n: int, seed: int) -> list[Any]:
        rng = make_rng([seed, 7])
        lo = rng.multivariate_normal(fit.low, fit.cov_low, n)
        hi = rng.multivariate_normal(fit.high, fit.cov_high, n)
        return [(a, b, np.sqrt(fit.sigma2)) for a, b in zip(lo, hi)]

    return _Simulator(f"a threshold AR({p}) of {fit.dependent}", (fit.dependent,), ("low", "high"),
                      _Histories(index, lags, regime), (fit.low, fit.high, float(np.sqrt(fit.sigma2))), step, regime_of, draws=draws,
                      band_source="draws of each regime's coefficients from their asymptotic normal distribution (threshold, delay and error variance held)", provenance=getattr(fit, "provenance", None))


def smooth_transition_ar(fit: Any) -> _Simulator:
    """A fitted ``SmoothTransitionAR`` as a simulator: the regime groups are G(s_t) below one half (low) or not."""
    from .smooth_transition import transition

    p, d = fit.spec.lags, fit.delay
    m = max(p, d)
    kind = fit.spec.transition
    y_all = fit.data.to_numpy(float)
    rows = np.array([fit.data.index.get_loc(t) for t in fit.index])
    lags = _single_histories(y_all, rows, m)
    k = len(fit.phi1)
    regime = (transition(lags[:, -d, 0], fit.gamma, fit.c, fit.scale, kind) >= 0.5).astype(int)

    def regime_of(theta: Any, hist: np.ndarray) -> np.ndarray:  # the weight on the second regime
        return transition(hist[:, -d, 0], theta[2], theta[3], fit.scale, kind)

    def step(theta: Any, hist: np.ndarray, s: np.ndarray | None, e: np.ndarray) -> np.ndarray:
        phi1, phi2, _, _, sd = theta
        x = _ar_lags(hist, p)
        G = regime_of(theta, hist) if s is None else s
        return ((x @ phi1) * (1 - G) + (x @ phi2) * G + sd * e[:, 0])[:, None]

    def draws(n: int, seed: int) -> list[Any]:
        rng = make_rng([seed, 7])
        theta = np.r_[fit.phi1, fit.phi2, fit.gamma, fit.c]
        cov = fit.prediction_cov if getattr(fit, "prediction_cov", None) is not None else fit.cov  # NaN where not identified
        out = rng.multivariate_normal(theta, cov, n, method="eigh")
        return [(t[:k], t[k:2 * k], max(abs(t[2 * k]), 1e-6), t[2 * k + 1], float(np.sqrt(fit.sigma2))) for t in out]

    return _Simulator(f"a {kind} smooth-transition AR({p}) of {fit.dependent}", (fit.dependent,), ("low", "high"),
                      _Histories(fit.index, lags, regime), (fit.phi1, fit.phi2, fit.gamma, fit.c, float(np.sqrt(fit.sigma2))), step,
                      regime_of, draws=draws, band_source="draws of the coefficients, gamma and c from their asymptotic normal distribution (the error variance held)",
                      evolve_note="Regime groups: the transition weight G at the shock below one half (low) or not (high)", provenance=getattr(fit, "provenance", None))


def threshold_var(fit: Any) -> _Simulator:
    """A fitted threshold VAR as a simulator: regime 0 ("regime 1", at or below the threshold) and 1 ("regime 2")."""
    from .nonlinear_extra import _design

    p, d = fit.lags, fit.delay
    m = max(p, d)
    Y = fit.Y
    rows = np.arange(m, len(Y))
    lags = np.stack([Y[r - m:r] for r in rows])
    regime = (np.asarray(fit.z) > fit.gamma).astype(int)
    zi = fit.variables.index(fit.threshold_variable) if fit.threshold_variable in fit.variables else None

    def regime_of(theta: Any, hist: np.ndarray) -> np.ndarray:
        return hist[:, -d, zi] > fit.gamma

    def step(theta: Any, hist: np.ndarray, s: np.ndarray | None, e: np.ndarray) -> np.ndarray:
        b1, b2, L = theta
        x = _ar_lags(hist, p)
        up = regime_of(theta, hist) if s is None else s
        return np.where(up[:, None], x @ b2, x @ b1) + e @ L.T

    def draws(n: int, seed: int) -> list[Any]:
        rng = make_rng([seed, 7])
        y, X = _design(Y, m, p)
        low = np.asarray(fit.z) <= fit.gamma
        L = np.linalg.cholesky(fit.sigma)
        factors = [np.linalg.cholesky(np.linalg.inv(X[mask].T @ X[mask])) for mask in (low, ~low)]
        out = []
        for _ in range(n):
            b = [B + F @ rng.standard_normal(B.shape) @ L.T for B, F in zip((fit.coefs_low, fit.coefs_high), factors)]
            out.append((b[0], b[1], L))
        return out

    why = "" if zi is not None else (f"the threshold variable {fit.threshold_variable} is not in the VAR, so its path after the shock is "
                                     "not simulated: use regime='fixed'")
    return _Simulator(f"a threshold VAR({p}) of {', '.join(fit.variables)}", tuple(fit.variables), ("regime 1", "regime 2"),
                      _Histories(fit.regime.index, lags, regime), (fit.coefs_low, fit.coefs_high, np.linalg.cholesky(fit.sigma)),
                      step, regime_of if zi is not None else None, draws=draws, evolve_ok=why,
                      band_source="draws of each regime's coefficients from their asymptotic normal distribution (threshold, delay and covariance held)", provenance=getattr(fit, "provenance", None))


def ms_var(fit: Any) -> _Simulator:
    """A fitted Markov-switching VAR as a simulator; the regime is a state, drawn from the chain."""
    from .ms_var import _ergodic

    if fit.sample_rows is None:
        raise SpecificationError("this Markov-switching VAR was fitted before generalised responses: fit it again")
    p, M = fit.spec.lags, fit.spec.regimes
    K = len(fit.variables)
    Yall = fit.sample_rows.to_numpy(float)
    T = len(Yall) - p
    lags = np.stack([Yall[r:r + p] for r in range(T)]) if p else np.zeros((T, 0, K))
    regime = fit.regime_path().to_numpy()
    filt = fit.filtered.to_numpy()
    P = fit.transition
    pred = np.vstack([_ergodic(P)[None, :], filt[:-1] @ P])  # each period's regime probabilities before its data
    pred = np.maximum(pred, 0)
    pred /= pred.sum(axis=1, keepdims=True)

    def step(theta: Any, hist: np.ndarray, s: np.ndarray, e: np.ndarray) -> np.ndarray:
        C, B, Ls, _ = theta
        y = C[s] + np.einsum("nij,nj->ni", Ls[s], e)
        for l in range(p):
            y += np.einsum("nij,nj->ni", B[s][:, :, K * l:K * (l + 1)], hist[:, -l - 1, :])
        return y

    def draws(n: int, seed: int) -> list[Any]:
        dr = fit.parameter_draws(n, seed)
        return [(c, b, np.linalg.cholesky(s), t) for c, b, s, t in zip(dr["intercepts"], dr["coefs"], dr["sigmas"], dr["transition"])]

    from .ms_var_bands import band_source

    theta = (fit.intercepts, fit.coefs, np.linalg.cholesky(fit.sigmas), P)
    note = ("The regimes are an exogenous Markov chain: the shock does not change their probabilities, and with lag "
            "coefficients common to the regimes the responses depend on the regime only through the shock's impact")
    return _Simulator(f"a Markov-switching VAR({p}) of {', '.join(fit.variables)}", tuple(fit.variables),
                      tuple(f"regime {j}" for j in range(M)), _Histories(fit.smoothed.index, lags, regime, pred), theta, step,
                      transition=lambda th: th[3], draws=draws, band_source="parameter draws: " + band_source(fit, 1).replace("1 draws of ", ""),
                      evolve_note=note if fit.spec.switching != "all" else "", provenance=getattr(fit, "provenance", None))
