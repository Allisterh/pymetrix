"""The Shapley decomposition of a linear regression's R-squared among its regressors (Shapley-Owen, LMG).

    imp = shapley_r2(fit)                                       # each regressor's share of the R-squared
    imp = shapley_r2(fit, groups={"prices": ["p", "p[-1]"], "activity": ["y", "u"]}, controls=["C(region)"])
    imp.summary()                                               # contribution, share, alone and last, by group
    imp.contributions                                           # they add up to the full R-squared

Each group of regressors is a player of a cooperative game whose payoff, for any set of groups, is the R-squared of
the regression on them (with the constant, the controls and any absorbed fixed effects in every regression). A
group's contribution is its Shapley value: its gain in R-squared on joining, averaged over every order in which the
groups could be added (Lindeman, Merenda and Gold 1980; Grömping 2007). The contributions add up to the full R-squared
less that of the controls alone, which is reported as its own line, so the table adds up to the full R-squared; and
they do not depend on the order the regressors are written in, as sequential (type I) sums of squares do.

Every subset of groups is fitted, 2^p regressions, up to 15 groups (32,768); above that the call is refused unless
``draws`` asks for an estimate from that many random orderings (seeded, with Monte Carlo standard errors). The
decomposition is of a fit by least squares (OLS, or WLS with weights): R-squared is weighted as the fit's own.

This is a decomposition of explained variance, not of causal effects, and not SHAP values (``shap_values``), which
split each prediction of a machine-learning fit.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from math import factorial
from typing import Any

import numpy as np
import pandas as pd

from ._api import api
from ._random import generator as make_rng
from .errors import SpecificationError
from .output import Table
from ._maturity import maturity

__all__ = ["EXACT_UP_TO", "ShapleyR2", "shapley_r2"]

EXACT_UP_TO = 15  # groups: 2^15 = 32,768 regressions


@dataclass(frozen=True, eq=False)
class ShapleyR2:
    """The Shapley (LMG) decomposition of a regression's R-squared: each group's ``contributions`` (adding up, with the
    controls' own R-squared, to ``r2``), their shares, each group's R-squared alone and its gain when added last, and
    how they were computed (``method`` "exact" over every subset, or "sampled" from ``draws`` random orderings)."""

    frame: pd.DataFrame  # by group: regressors, contribution, share, alone, last (and se when sampled)
    r2: float  # the full regression's R-squared
    controls_r2: float  # the R-squared of the controls (and absorbed fixed effects) alone, held in every subset
    groups: Mapping[str, tuple[str, ...]] = field(default_factory=dict)  # group -> the design's columns
    controls: tuple[str, ...] = ()  # the design's columns held in every subset
    fixed_effects: tuple[str, ...] = ()  # absorbed fe() terms, held in every subset
    method: str = "exact"  # "exact" (every subset) or "sampled" (random orderings)
    draws: int | None = None
    seed: int | None = None
    regressions: int = 0  # the subsets fitted
    nobs: int = 0
    weighted: bool = False
    centered: bool = True  # False: the uncentred R-squared of an equation without a constant
    title: str = ""
    provenance: Any = field(default=None, repr=False)

    stage = "estimate"

    @property
    def contributions(self) -> pd.Series:
        """Each group's contribution to the R-squared (its Shapley value), largest first."""
        return self.frame["contribution"].sort_values(ascending=False)

    @property
    def shares(self) -> pd.Series:
        """Each group's contribution as a share of the full R-squared."""
        return self.frame["share"].sort_values(ascending=False)

    @property
    def additivity_error(self) -> float:
        """|controls' R-squared + contributions - R-squared|: rounding only, by construction."""
        return abs(self.controls_r2 + float(self.frame["contribution"].sum()) - self.r2)

    def _held(self) -> str:
        parts = []
        if self.fixed_effects:
            parts.append("fixed effects " + ", ".join(self.fixed_effects))
        if self.controls:
            parts.append(", ".join(self.controls))
        return "; ".join(parts)

    def summary(self) -> Table:
        sampled = self.method == "sampled"
        cols = ["contribution", "share", "alone", "last"] + (["se"] if sampled else [])
        order = self.frame.sort_values("contribution", ascending=False)
        rows = [[float(order.at[g, c]) for c in cols] for g in order.index]
        index = [str(g) for g in order.index]
        held = self._held()
        if held:
            rows.append([self.controls_r2, self.controls_r2 / self.r2 if self.r2 else np.nan, self.controls_r2, np.nan]
                        + ([np.nan] if sampled else []))
            index.append("held in every subset")
        rows.append([self.r2, 1.0 if self.r2 else np.nan, np.nan, np.nan] + ([np.nan] if sampled else []))
        index.append("R-squared")
        how = (f"exact: the regression on every subset of the {len(self.frame)} groups ({self.regressions} regressions)" if not sampled else
               f"estimated from {self.draws} random orderings of the {len(self.frame)} groups (seed {self.seed}); se: the Monte Carlo "
               f"standard error of each contribution")
        kind = ("weighted " if self.weighted else "") + ("" if self.centered else "uncentred ")
        notes = [f"Shapley (LMG) decomposition of the {kind}R-squared, {self.nobs} observations: {how}.",
                 "contribution: the group's gain in R-squared on joining, averaged over every order of joining; share: of the full "
                 "R-squared; alone: its gain over what is held when it joins alone (its own R-squared when nothing is held); last: its gain "
                 "when added last."]
        if held:
            notes.append(f"Held in every subset (its R-squared on its own line): {held}.")
        multi = {g: c for g, c in self.groups.items() if len(c) > 1 or c[0] != g}
        if multi:
            notes.append("Groups: " + "; ".join(f"{g} = {', '.join(c)}" for g, c in multi.items()) + ".")
        notes.append("A decomposition of explained variance among correlated regressors, not of causal effects.")
        return Table(cols, rows, index=index, index_name="group",
                     title=f"Shapley R-squared: {self.title}" if self.title else "Shapley R-squared", notes=tuple(notes))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        """The decomposition by group: regressors, contribution, share, alone, last (and se when sampled)."""
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.frame.copy()

    def plot(self) -> Any:
        from .figures import Bars, Figure, Panel

        bars = self.contributions.iloc[::-1]
        bars = pd.Series(bars.to_numpy(), index=[str(i) for i in bars.index])
        return Figure((Panel((Bars(bars, "contribution to R-squared", horizontal=True),), title="Contribution to R-squared by group",
                             legend=False),), title=f"Shapley R-squared: {self.title}" if self.title else "Shapley R-squared")

    def __repr__(self) -> str:
        return f"<ShapleyR2 {self.method}: {len(self.frame)} groups, R-squared {self.r2:.4g}>"


# -- the regressions --------------------------------------------------------------------------------------------------


def _check(fit: Any) -> None:
    from .estimation.families import Gaussian

    method = getattr(fit, "method", None)
    reasons = []
    if type(method).__name__ != "OLS" or getattr(fit.equation, "form", "linear") != "linear" or getattr(fit, "design", None) is None:
        reasons.append("it is estimated by linear least squares (OLS, or WLS with weights)")
    if not isinstance(getattr(fit.equation, "family", Gaussian()), Gaussian):
        reasons.append("its family is Gaussian")
    if getattr(method, "restrictions", None):
        reasons.append("it has no coefficient restrictions")
    if getattr(fit.equation, "has_error_model", False):
        reasons.append("it has no ARMA or GARCH errors")
    if reasons:
        raise SpecificationError("the Shapley decomposition of R-squared needs a fit where " + "; ".join(reasons))


def _columns(names: Sequence[str], eq: Any, item: str) -> list[str]:
    """The design's columns that ``item`` names: a column, a term's label, or a categorical (``C(region)`` or ``region``)."""
    if item in names:
        return [item]
    cat = item[2:-1] if item.startswith("C(") and item.endswith(")") else item
    if cat in tuple(getattr(eq, "categoricals", ())):
        found = [n for n in names if n.startswith(f"C({cat})[")]
        if found:
            return found
    raise SpecificationError(f"{item!r} is not a regressor of the equation; its regressors: {', '.join(n for n in names if n != 'const')}")


def _default_groups(names: Sequence[str], eq: Any, held: set[str]) -> dict[str, list[str]]:
    """One group per regressor, with a categorical's dummies together (as C(name))."""
    out: dict[str, list[str]] = {}
    for n in names:
        if n == "const" or n in held:
            continue
        key = n.split("[", 1)[0] if n.startswith("C(") and "[" in n else n
        out.setdefault(key, []).append(n)
    return out


def _payoffs(base: np.ndarray, X: np.ndarray, y: np.ndarray, tss: float, cols: list[np.ndarray]) -> tuple[float, Any]:
    """R-squared of the held columns ``base`` alone, and a function giving the R-squared of base plus a set of groups (a
    bit mask over ``cols``, each the positions in X of one group's columns)."""
    if base.shape[1]:
        coef = np.linalg.lstsq(base, np.column_stack([y, X]), rcond=None)[0]
        R = np.column_stack([y, X]) - base @ coef
        y, X = R[:, 0], R[:, 1:]
    rss0 = float(y @ y)
    scale = np.sqrt((X**2).sum(axis=0))
    Xs = X / np.where(scale > 0, scale, 1.0)
    G = Xs.T @ Xs
    b = Xs.T @ y

    def r2(mask: int) -> float:
        idx = np.concatenate([cols[j] for j in range(len(cols)) if mask >> j & 1]) if mask else np.array([], int)
        if not len(idx):
            return 1.0 - rss0 / tss
        Gs, bs = G[np.ix_(idx, idx)], b[idx]
        beta = np.linalg.lstsq(Gs, bs, rcond=None)[0]
        return 1.0 - (rss0 - float(bs @ beta)) / tss

    return 1.0 - rss0 / tss, r2


@maturity("beta")
@api("pymetrix:shapley_r2")
def shapley_r2(fit: Any, groups: Mapping[str, Sequence[str]] | None = None, controls: Sequence[str] = (),
               draws: int | None = None, seed: int = 0) -> ShapleyR2:
    """The Shapley (LMG) decomposition of a least-squares fit's R-squared among its regressors or ``groups`` of them.

    ``groups``: {name: [regressors]}, each regressor a term as written (``"dlog(y)[-1]"``), a design column, or a
    categorical (``"C(region)"``, its dummies together); regressors in no group and not in ``controls`` are a group of
    their own (default: one group per regressor, a categorical's dummies together). ``controls``: regressors held in
    every subset (the constant and absorbed ``fe()`` terms always are); their R-squared is reported on its own line.
    Exact over every subset up to 15 groups; above that, ``draws`` random orderings (seeded by ``seed``) estimate the
    contributions, with Monte Carlo standard errors."""
    _check(fit)
    eq = fit.equation
    D = fit.design
    names = [str(c) for c in D.columns]
    Xt = D.to_numpy(float)
    beta = np.asarray(fit.params.values, float)
    if len(beta) != Xt.shape[1]:
        raise SpecificationError("the fit's coefficients do not match its regressors")
    weighted = bool(getattr(fit, "weights", None))
    fe = tuple(str(f) for f in (getattr(eq, "fixed_effects", None) or ()))
    has_const = "const" in names
    resid = fit.resid.to_numpy(float)
    if weighted:
        if not has_const:
            raise SpecificationError("a weighted fit without a constant: give the equation a constant to decompose its R-squared")
        sw = Xt[:, names.index("const")]
        ut = resid * sw
    else:
        ut = resid
    yt = Xt @ beta + ut  # the regressand as the fit regressed it (weighted, or within fixed effects)
    if fe:
        y_obs = fit.fitted.to_numpy(float) + resid
        tss = float(((y_obs - y_obs.mean()) ** 2).sum())
    elif has_const:
        base_y = yt - Xt[:, [names.index("const")]] @ np.linalg.lstsq(Xt[:, [names.index("const")]], yt, rcond=None)[0]
        tss = float(base_y @ base_y)
    else:
        tss = float(yt @ yt)
    if tss <= 0:
        raise SpecificationError("the dependent variable does not vary: R-squared is undefined")

    held = {c for item in controls for c in _columns(names, eq, str(item))}
    if groups:
        named: dict[str, list[str]] = {}
        for g, items in dict(groups).items():
            items = [items] if isinstance(items, str) else list(items)
            cols = [c for item in items for c in _columns(names, eq, str(item))]
            if not cols:
                raise SpecificationError(f"group {g!r} has no regressors")
            named[str(g)] = cols
        taken = [c for cs in named.values() for c in cs]
        twice = sorted({c for c in taken if taken.count(c) > 1} | (set(taken) & held))
        if twice:
            raise SpecificationError(f"{', '.join(twice)} in more than one group (or a group and the controls)")
        rest = _default_groups([n for n in names if n not in taken], eq, held)
        group_cols = {**named, **rest}
    else:
        group_cols = _default_groups(names, eq, held)
    if "const" in held:
        held.discard("const")
    if not group_cols:
        raise SpecificationError("nothing to decompose: every regressor is a control")
    p = len(group_cols)
    if draws is None and p > EXACT_UP_TO:
        raise SpecificationError(f"{p} groups: the exact decomposition fits 2^{p} regressions; give draws (e.g. draws=2000) to estimate "
                                 f"it from random orderings, or put regressors together in groups (at most {EXACT_UP_TO} for exact)")
    if draws is not None and int(draws) < 1:
        raise SpecificationError(f"draws is 1 or more, or None for the exact decomposition; got {draws}")

    base_names = (["const"] if has_const else []) + [n for n in names if n in held]
    order = list(group_cols)
    free = [c for g in order for c in group_cols[g]]
    base = Xt[:, [names.index(n) for n in base_names]] if base_names else np.empty((len(yt), 0))
    X = Xt[:, [names.index(n) for n in free]]
    pos, at = [], 0
    for g in order:
        k = len(group_cols[g])
        pos.append(np.arange(at, at + k))
        at += k
    held_r2, r2_of = _payoffs(base, X, yt, tss, pos)
    full = (1 << p) - 1
    se = None
    if draws is None:
        v = np.array([r2_of(m) for m in range(full + 1)])
        size = np.array([bin(m).count("1") for m in range(full + 1)])
        weight = np.array([factorial(s) * factorial(p - s - 1) / factorial(p) for s in range(p)])
        masks = np.arange(full + 1)
        phi = np.empty(p)
        for j in range(p):
            without = masks[(masks >> j & 1) == 0]
            phi[j] = float(np.sum(weight[size[without]] * (v[without | (1 << j)] - v[without])))
        regressions, method = full + 1, "exact"
        alone = np.array([v[1 << j] for j in range(p)]) - held_r2
        last = v[full] - np.array([v[full & ~(1 << j)] for j in range(p)])
        total = v[full]
    else:
        rng = make_rng(seed)
        cache: dict[int, float] = {}

        def value(m: int) -> float:
            if m not in cache:
                cache[m] = r2_of(m)
            return cache[m]

        gains = np.empty((int(draws), p))
        for r in range(int(draws)):
            mask, before = 0, value(0)
            for j in rng.permutation(p):
                mask |= 1 << int(j)
                now = value(mask)
                gains[r, j] = now - before
                before = now
        phi = gains.mean(axis=0)
        se = gains.std(axis=0, ddof=1) / np.sqrt(len(gains)) if len(gains) > 1 else np.full(p, np.nan)
        alone = np.array([value(1 << j) for j in range(p)]) - held_r2
        last = value(full) - np.array([value(full & ~(1 << j)) for j in range(p)])
        total = value(full)
        regressions, method = len(cache), "sampled"
    reported = fit.stats.get("r2")
    if reported is not None and not fe and np.isfinite(reported) and abs(float(reported) - total) > 1e-6 * max(1.0, abs(total)):
        raise SpecificationError(f"the decomposition's R-squared {total:.8g} differs from the fit's {float(reported):.8g}")
    frame = pd.DataFrame({"regressors": [", ".join(group_cols[g]) for g in order], "contribution": phi,
                          "share": phi / total if total else np.nan, "alone": alone, "last": last}, index=pd.Index(order, name="group"))
    if se is not None:
        frame["se"] = se
    prov = _provenance(fit, method, p, draws, seed, regressions, group_cols, base_names, fe)
    return ShapleyR2(frame, float(total), float(held_r2), {g: tuple(c) for g, c in group_cols.items()},
                     tuple(n for n in base_names if n != "const"), fe, method, int(draws) if draws is not None else None,
                     int(seed) if draws is not None else None, int(regressions), len(yt), weighted, has_const or bool(fe),
                     getattr(eq, "text", ""), prov)


def _provenance(fit: Any, method: str, p: int, draws: int | None, seed: int, regressions: int, groups: Mapping[str, list[str]],
                held: list[str], fe: tuple[str, ...]) -> Any:
    from ._capture import derived_provenance, replace_seed

    out = derived_provenance(getattr(fit, "provenance", None), decomposition={
        "type": "Shapley (LMG) decomposition of R-squared", "computed": method, "groups": {g: list(c) for g, c in groups.items()},
        "held": [h for h in held if h != "const"] + [f"fe({f})" for f in fe], "regressions": regressions,
        "draws": int(draws) if draws is not None else None})
    return replace_seed(out, int(seed) if draws is not None else None)
