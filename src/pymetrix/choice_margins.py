"""Margins after the choice models (McFadden's conditional logit, the nested and the mixed logit) at chosen values of
the variables, in the vocabulary of ``marginal_effects`` (``pymetrix.estimation.margins``): ``at=`` profiles,
``change=`` and ``contrast=``.

    choice_margins(fit, at={"cost": [2, 4]})                       # dP(j)/dcost(k) with every alternative's cost 2, then 4
    choice_margins(fit, at={"cost": [2, 4]}, alternative="car")    # only the car's cost is set, and only it changes
    choice_margins(fit, change={"cost": (2, 4)})                   # discrete changes from 2 to 4
    choice_margins(fit, at={"income": [1, 3]}, contrast=True)      # the effects at income 3 less at income 1
    choice_margins(fit, at={"cost": [2, 4]}, predict=True)         # each alternative's probability (predictive margins)

A profile sets each named variable to a value in every case: an attribute for every alternative (or, with
``alternative``, for that one alternative only), a characteristic for the case; with several variables each with
several values, every combination is a profile. The other variables keep their observed values and the effects are
averaged over the cases (``atmeans=True``: the other variables at their means, as ``clogit_effects(at="mean")``;
not for the mixed logit, which has no one draw of the coefficients at the means). At each profile:

- the derivatives of each alternative's probability, dP(j)/dx(k) for an attribute of alternative k (own and cross,
  or only for ``alternative``'s attribute) and dP(j)/dz for a characteristic of the case;
- for a variable in ``change`` the discrete change instead: from a to b (``(a, b)``), or from the profile's value to
  it plus an amount; for an attribute one alternative's value at a time, as ``clogit_effects`` does;
- with ``predict=True`` each alternative's probability itself, averaged over the cases.

``contrast=True`` adds each profile's numbers less the first's. The probabilities are the model's own: McFadden's,
the nested logit's (with its estimated dissimilarity parameters) or the mixed logit's simulated with the draws of
the fit, so the margins of a mixed logit are those of the simulated model. Standard errors by the delta method, the
derivative of the margins in the parameters by central differences (for the mixed logit, of the simulated function).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np

from pymetrix._lazy import stats as sps

from ._api import api
from .errors import SpecificationError
from .output import Table
from ._maturity import maturity

__all__ = ["choice_margins"]

def _kernel(fit: Any) -> dict[str, Any]:
    """The fit's design and parameters, its probabilities and derivatives at given cases, and its name."""
    from .clogit_effects import _choice_effects, choice_probabilities
    from .clogit import FittedConditionalLogit
    from .mixed_logit import FittedMixedLogit
    from .nested_logit import FittedNestedLogit

    if isinstance(fit, FittedConditionalLogit):
        if fit.kind != "choice":
            raise SpecificationError("choice margins are for McFadden's choice logit (choice_logit): the panel logit's probabilities depend "
                                     "on the fixed effects, which it does not estimate (clogit_effects gives effects at a chosen fixed effect)")
        if fit.design is None or fit.design.get("alternative") is None:
            raise SpecificationError("choice margins need the alternatives: estimate the choice logit with alternative=")
        d = fit.design
        return {"design": d, "model": "conditional logit", "means": True,
                "probabilities": lambda t, c: choice_probabilities(t, d, c),
                "effects": lambda t, c: _choice_effects(t, d, c)}
    if isinstance(fit, FittedNestedLogit):
        from .nested_logit import _effects_at, _probabilities_at

        d = fit.design
        return {"design": d, "model": "nested logit", "means": True,
                "probabilities": lambda t, c: _probabilities_at(t, d, c), "effects": lambda t, c: _effects_at(t, d, c)}
    if isinstance(fit, FittedMixedLogit):
        from .mixed_logit import _effects_at as m_effects, _probabilities_at as m_probabilities

        d = fit.design
        return {"design": d, "model": "mixed logit", "means": False,
                "probabilities": lambda t, c: m_probabilities(t, d, c), "effects": lambda t, c: m_effects(t, d, c)}
    raise SpecificationError("choice_margins takes a choice_logit, nested_logit or mixed_logit result")


def _profiles(at: Mapping[str, Any] | None, names: Sequence[str]) -> list[dict[str, float]]:
    if at is None:
        return [{}]
    if not isinstance(at, Mapping):
        raise SpecificationError("at is a mapping of variables to values, e.g. at={'cost': [2, 4], 'income': 3}")
    keys, grids = [], []
    for name, values in at.items():
        if name not in names:
            raise SpecificationError(f"at: no variable {name!r} in the model: {', '.join(names)}")
        grid = [values] if np.ndim(values) == 0 else list(values)
        if not grid:
            raise SpecificationError(f"at: {name} has no values")
        try:
            grid = [float(v) for v in grid]
        except (TypeError, ValueError):
            raise SpecificationError(f"at: {name} takes a number or a list of numbers, not {values!r}") from None
        if not all(np.isfinite(grid)):
            raise SpecificationError(f"at: the values of {name} are finite numbers")
        keys.append(name)
        grids.append(grid)
    return [dict(zip(keys, combo)) for combo in itertools.product(*grids)]


def _number(v: float) -> str:
    return f"{v:g}"


@maturity("beta")
@api("pymetrix:choice_margins")
def choice_margins(fit: Any, at: Mapping[str, Any] | None = None, dydx: Sequence[str] | None = None, change: Mapping[str, Any] | None = None,
                   alternative: Any = None, predict: bool = False, contrast: bool = False, atmeans: bool = False,
                   alpha: float = 0.05) -> Table:
    """Effects on the choice probabilities at chosen values (Stata's ``margins, at()`` after ``cmclogit``) after
    ``choice_logit``, ``nested_logit`` or ``mixed_logit``: ``at={"cost": [2, 4]}`` sets the variable in every case (an
    attribute for every alternative, or only for ``alternative``), one profile per value (every combination of
    several). At each profile the derivatives of each alternative's probability in each variable of ``dydx`` (default
    all), or with ``change={"cost": (2, 4)}`` (from a to b) or ``{"cost": 1}`` (by an amount) the discrete change;
    ``predict=True`` gives the probabilities themselves. Averaged over the cases with the other variables as observed,
    or at their means (``atmeans``, not for the mixed logit, whose probabilities are simulated with the fit's draws).
    ``contrast=True`` adds each profile less the first. Delta-method standard errors."""
    from .clogit_effects import _at_means, _Cases, _cases, _change_label, _choice_discrete, _discrete_plan, _jacobian

    k = _kernel(fit)
    d = k["design"]
    if not 0 < alpha < 1:
        raise SpecificationError("alpha is between 0 and 1")
    if atmeans and not k["means"]:
        raise SpecificationError("the mixed logit's margins are averaged over the cases: at the means there is no one draw of the coefficients")
    regressors, chars = list(d["regressors"]), list(d["case_variables"])
    names = regressors + chars
    alts = list(d["alternatives"])
    labels = [str(a) for a in alts]
    if alternative is not None:
        match = [i for i, a in enumerate(alts) if a == alternative or str(a) == str(alternative)]
        if not match:
            raise SpecificationError(f"alternative: {alternative!r} is not among the alternatives {labels}")
        only = match[0]
    else:
        only = None
    profiles = _profiles(at, names)
    if predict:
        if dydx or change:
            raise SpecificationError("predictive margins take no dydx or change: they are the probabilities at each profile")
        variables: list[str] = []
        plan: dict[str, Any] = {}
    else:
        if not names:
            raise SpecificationError("the model has only alternative constants: there are no variables to take effects of")
        if dydx is None:
            variables = list(names)
        else:
            variables = [dydx] if isinstance(dydx, str) else list(dydx)
            bad = [v for v in variables if v not in names]
            if bad:
                raise SpecificationError(f"dydx: no variable {bad[0]!r} in the model: {', '.join(names)}")
        c0 = _cases(d)
        plan = _discrete_plan(d, names, [*c0.x, *c0.z.T], False, change)
        variables += [v for v in plan if v not in variables]
    observed = _cases(d)
    base = _at_means(observed) if atmeans else observed
    A = len(alts)
    states = []
    for prof in profiles:
        x, z = base.x.copy(), base.z.copy()
        for name, value in prof.items():
            if name in regressors:
                x[regressors.index(name), :, slice(None) if only is None else only] = value
            else:
                z[:, chars.index(name)] = value
        states.append(_Cases(x, z, base.available))
    columns = list(range(A)) if only is None else [only]
    probabilities: Callable[[np.ndarray, Any], np.ndarray] = k["probabilities"]

    def block(t: np.ndarray, c: Any) -> np.ndarray:
        if predict:
            return probabilities(t, c).mean(axis=0)
        out = []
        effects = k["effects"](t, c) if any(v not in plan for v in variables) else {}
        changes = _choice_discrete(t, d, c, {v: plan[v] for v in variables if v in plan}, probabilities, columns) if plan else {}
        for v in variables:
            got = changes[f"c:{v}"] if v in plan else effects[f"d:{v}"]
            out.append(got[:, columns].ravel() if v in regressors else got)
        return np.concatenate(out)

    def values(t: np.ndarray) -> np.ndarray:
        return np.concatenate([block(t, c) for c in states])

    rows: list[str] = []
    for v in variables:
        s = "Δ" if v in plan else "d"
        if v in regressors:
            rows += [f"{s}P({j})/{s}{v}({labels[kk]})" for j in labels for kk in columns]
        else:
            rows += [f"{s}P({j})/{s}{v}" for j in labels]
    if predict:
        rows = [f"P({j})" for j in labels]
    prof_labels = [", ".join(f"{n}={_number(v)}" for n, v in p.items()) for p in profiles]
    index = [r if not lab else f"{r} @ {lab}" for lab in prof_labels for r in rows]
    theta, V = np.asarray(fit.values, float), np.asarray(fit.cov, float)
    value = values(theta)
    J = _jacobian(values, theta)
    if contrast:
        if len(profiles) < 2:
            raise SpecificationError("contrast=True compares profiles: give at= at least two values")
        b = len(rows)
        C = np.zeros(((len(profiles) - 1) * b, len(value)))
        for p in range(1, len(profiles)):
            for i in range(b):
                C[(p - 1) * b + i, p * b + i] = 1.0
                C[(p - 1) * b + i, i] = -1.0
        value = np.concatenate([value, C @ value])
        J = np.vstack([J, C @ J])
        index += [f"{rows[i]}: ({prof_labels[p]}) - ({prof_labels[0]})" for p in range(1, len(profiles)) for i in range(b)]
    se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, V, J), 0.0))
    q = float(sps.norm.ppf(1 - alpha / 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = value / se
    table_rows = [[float(v), float(s), float(zz), float(2 * sps.norm.sf(abs(zz))), float(v - q * s), float(v + q * s)]
                  for v, s, zz in zip(value, se, z)]
    others = "the other variables at their means" if atmeans else f"the other variables as observed, averaged over the {len(observed.available)} cases"
    where = "" if only is None else f" (attributes set and changed for {labels[only]} only)"
    if predict:
        notes = [f"Predictive margins after the {k['model']}: each alternative's probability" + (" at each profile" if at else "")
                 + f"{where}, {others}. Delta-method standard errors."]
    else:
        first = f"Marginal effects on the choice probabilities after the {k['model']}" + (" at each profile" if at else "") + f"{where}, {others}"
        if plan:
            first += "; discrete changes (Δ) for " + "; ".join(f"{v} ({_change_label(plan[v])})" for v in variables if v in plan)
            if any(v in regressors for v in plan):
                first += ", one alternative's attribute at a time"
        notes = [first + ". Delta-method standard errors."]
    if at:
        notes.append("A profile sets each variable in every case: an attribute for " + ("every alternative" if only is None else labels[only])
                     + ", a characteristic of the case for the case.")
    if k["model"] == "mixed logit":
        notes.append(f"Probabilities simulated with the fit's {fit.draws} draws per decision maker; the standard errors are those of "
                     "the simulated function.")
    columns_out = ["margin" if predict else "effect", "std err", "z", "p-value", f"[{alpha / 2:.3g}", f"{1 - alpha / 2:.3g}]"]
    title = ("Predictive margins" if predict else "Marginal effects") + f" ({k['model']}): {fit.outcome}"
    return Table(columns_out, table_rows, index=index, index_name="margin" if predict else "effect", title=title, notes=tuple(notes))
