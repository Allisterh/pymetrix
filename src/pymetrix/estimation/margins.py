"""Margins after a fitted equation, in the manner of Stata's ``margins``: marginal effects and predictive margins of
logit, probit, Poisson, the limited dependent variable models (``estimation.limited``) and linear equations.

    fit.marginal_effects()                                         # average marginal effects, as before
    fit.marginal_effects(at={"age": [30, 40, 50], "female": 1})    # at() profiles: one row per profile
    fit.marginal_effects(change={"income": (10, 20), "educ": "sd"}) # discrete changes between two values, or by one SD
    fit.marginal_effects(dydx=["x"], at={"z": [0, 1]}, contrast=True)  # the effect of x at z = 0 and 1, and the difference
    predictive_margins(fit, at={"age": [30, 40, 50]})             # the predicted outcome at each profile

Effects are taken with respect to the *variables* the terms are built from, not the terms: in ``y ~ x + x^2 + x*z +
log(w)`` the effect of x goes through x, x^2 and x*z, the variable's values are changed and every term rebuilt from
them (the equation's own expressions), as Stata's factor-variable notation does. For a model whose terms are all
plain variables this is the old term-by-term calculation. The terms are rebuilt from the design matrix when each
variable is a term on its own; otherwise (``log(w)`` with no ``w`` term) give ``data=``, the dataset the model was
estimated on. ``terms=True`` keeps the old behaviour: each term varied on its own. A lagged variable (``x[-1]``) is a
variable of its own, as Stata's ``L.x``. Delta-method standard errors throughout.

A likelihood model fitted with weights (logit, probit, Poisson, the limited dependent variable models: sampling or
frequency weights, ``ML(weight_kind=...)``) averages over the sample with those weights, and takes the means at the
weighted means, as Stata's ``margins`` after a weighted fit: the effect in the population the weights describe (with
frequency weights, the replicated data's). Linear equations' weights are relative inverse variances, which say how
precise each row is rather than how many it stands for, so their margins stay unweighted averages.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from pymetrix._lazy import stats as sps

from .._api import api
from ..errors import SpecificationError
from ..expr import Expr, Name, evaluate
from .numdiff import jacobian
from .._maturity import maturity

if TYPE_CHECKING:
    from ..data import Dataset
    from .fitted import FittedEquation

Key = Any  # Name (a variable at a lag) or str (a column taken as it is: const, C() dummies, a term with no data)


def _setup(fit: FittedEquation) -> dict[str, Any]:
    """The response, parameters and design blocks of a fit, with each column's term expression where it has one."""
    from .families import CLogLog, Gaussian, Logit, Multinomial, Poisson, Probit, Tobit
    from .limited import LIMITED, ORDERED, _rebuild

    family = fit.equation.family
    terms = {t.label: t.expr for t in getattr(fit.equation, "terms", ())}
    exprs: dict[str, dict[str, Expr]] = {"X": terms}
    if isinstance(family, LIMITED):
        from .limited import _refuse_fixed_effects

        _refuse_fixed_effects(fit, "marginal effects")
        model, theta, cov = _rebuild(fit)
        response, inputs, names = model.response, model.inputs, model.input_names
        categories = model.categories if isinstance(family, (*ORDERED, Multinomial)) else []
        if "Z" in names:
            from .equation import Equation as Eq

            exprs["Z"] = {t.label: t.expr for t in Eq(f"{fit.equation.lhs} ~ {getattr(family, 'inflate', None) or '1'}").terms}
    elif isinstance(family, (Logit, Probit, CLogLog, Poisson, Gaussian)):
        if isinstance(family, Gaussian) and (fit.equation.form != "linear" or fit.equation.has_error_model
                                             or getattr(fit.equation, "fixed_effects", ())):
            raise SpecificationError("margins of a linear equation need a linear-form equation with no fe() terms and no error model")
        if fit.design is None or fit.params.cov is None:
            raise SpecificationError("this fit keeps no design matrix" if fit.design is None else "this fit has no coefficient covariance")
        if list(fit.design.columns) != list(fit.params.names):
            raise SpecificationError("margins need a fit whose coefficients are its regressors' (this one's are not)")
        theta, cov = np.asarray(fit.params.values, float), np.asarray(fit.params.cov, float)
        inputs, names, categories = {"X": _untransformed(fit, theta)}, {"X": list(fit.design.columns)}, []
        if isinstance(family, Gaussian):
            def response(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> np.ndarray:
                return inp["X"] @ t
        else:
            def response(t: np.ndarray, inp: Mapping[str, np.ndarray]) -> np.ndarray:
                return family.mean(inp["X"] @ t)
    else:
        raise SpecificationError("margins are for linear equations, logit, probit, complementary log-log, Poisson and the limited "
                                 "dependent variable models")
    what = ("each outcome's probability" if categories else "the probability" if isinstance(family, (Logit, Probit, CLogLog))
            else "E[y], censored as observed" if isinstance(family, Tobit) else "E[y]")
    return {"theta": theta, "cov": cov, "response": response, "inputs": inputs, "names": names, "exprs": exprs,
            "categories": list(categories), "what": what, "index": fit.design.index, "linear": isinstance(family, Gaussian),
            "weights": None if isinstance(family, Gaussian) else _averaging_weights(fit, fit.design.index)}


def _untransformed(fit: FittedEquation, theta: np.ndarray) -> np.ndarray:
    """The fit's regressors in the data's units. Weighted least squares and IV keep the transformed design,
    sqrt(w_t) x_t (what their leverages and covariances use): margins need x_t itself, so the rows are divided by
    sqrt(w_t) when the design times the coefficients is sqrt(w) times the fitted values."""
    X = fit.design.to_numpy(float)
    if not getattr(fit, "weights", None) or fit.fitted is None:
        return X
    from .fitted import weight_values

    w = weight_values(fit)
    if w is None:
        return X
    sw = np.sqrt(w.reindex(fit.design.index).to_numpy(float))
    fitted = fit.fitted.reindex(fit.design.index).to_numpy(float)
    xb = X @ theta
    if np.isfinite(sw).all() and not np.allclose(xb, fitted) and np.allclose(xb, sw * fitted):
        return X / sw[:, None]
    return X


def _averaging_weights(fit: FittedEquation, index: Any) -> np.ndarray | None:
    """A weighted likelihood fit's weights over its estimation rows (``index``), to average over; None unweighted."""
    from .fitted import weight_values

    if not getattr(fit, "weights", None):
        return None
    w = weight_values(fit)
    w = None if w is None else w.reindex(index).to_numpy(float)
    if w is None or not np.isfinite(w).all() or (w <= 0).any():
        raise SpecificationError(f"margins of a fit weighted by {fit.weights!r} average with those weights, which this fit "
                                 "does not keep for every row it used: estimate it again")
    return w


class _Space:
    """The design blocks as functions of the underlying variables: ``build(state)`` evaluates every column's term on
    the variables' values in ``state`` (a column with no term is taken from ``state`` as it is)."""

    def __init__(self, setup: Mapping[str, Any], data: Dataset | None, terms: bool) -> None:
        inputs, names, exprs = setup["inputs"], setup["names"], setup["exprs"]
        self.names: dict[str, list[str]] = {k: list(v) for k, v in names.items()}
        self.n = next(iter(inputs.values())).shape[0]
        self.spec: dict[str, list[Expr | None]] = {
            k: [None if terms or c == "const" or c not in exprs.get(k, {}) else exprs[k][c] for c in cols] for k, cols in self.names.items()}
        state: dict[Key, np.ndarray] = {}
        for k, cols in self.names.items():  # a variable that is a term on its own comes from the design
            for j, e in enumerate(self.spec[k]):
                if isinstance(e, Name):
                    state.setdefault(e, inputs[k][:, j])
        self.unresolved: list[str] = []
        self.rebuilt: list[str] = []
        for k, cols in self.names.items():
            for j, e in enumerate(self.spec[k]):
                if e is None or isinstance(e, Name):
                    continue
                missing = [r for r in _refs(e) if r not in state]
                if missing and data is not None:
                    for r in missing:
                        state[r] = self._from_data(data, r, setup["index"])
                    missing = []
                if missing:
                    self.spec[k][j] = None
                    self.unresolved.append(cols[j])
        for k, cols in self.names.items():  # columns taken as they are
            for j, e in enumerate(self.spec[k]):
                if e is None:
                    state.setdefault(cols[j], inputs[k][:, j])
        self.state = state
        built = self.build(state)
        for k, cols in self.names.items():  # a term that the expressions do not reproduce (a group-wise function...) is taken as it is
            for j, e in enumerate(self.spec[k]):
                if e is None or isinstance(e, Name):
                    continue
                if not np.allclose(built[k][:, j], inputs[k][:, j], rtol=1e-8, atol=1e-10, equal_nan=True):
                    self.spec[k][j] = None
                    state.setdefault(cols[j], inputs[k][:, j])
                    self.unresolved.append(cols[j])
                else:
                    self.rebuilt.append(cols[j])
        self.keys: list[Key] = []  # the variables, in the order they first appear
        for k, cols in self.names.items():
            for j, e in enumerate(self.spec[k]):
                for key in ([cols[j]] if e is None else _refs(e)):
                    if key != "const" and key not in self.keys:
                        self.keys.append(key)
        self.in_x = {key for j, e in enumerate(self.spec["X"]) for key in ([self.names["X"][j]] if e is None else _refs(e))}

    @staticmethod
    def _from_data(data: Dataset, ref: Name, index: Any) -> np.ndarray:
        try:
            values = data.lagged(ref.id, ref.lag).reindex(index).to_numpy(float)
        except Exception as exc:  # noqa: BLE001 - say which variable
            raise SpecificationError(f"margins: {ref} is not in the data given ({exc})") from exc
        if np.isnan(values).any():
            raise SpecificationError(f"margins: {ref} is missing on some of the estimation sample's rows: give the data the model was estimated on")
        return values

    def build(self, state: Mapping[Key, np.ndarray]) -> dict[str, np.ndarray]:
        rows = max(np.size(v) for v in state.values())
        out = {}
        for k, cols in self.names.items():
            M = np.empty((rows, len(cols)), order="F")  # as the design is: the same sums in the same order
            for j, e in enumerate(self.spec[k]):
                if e is None:
                    M[:, j] = state[cols[j]]
                else:
                    try:
                        M[:, j] = np.asarray(evaluate(e, lambda name, lag: state[Name(name, lag)]), float)
                    except KeyError as exc:
                        raise SpecificationError(f"margins: {cols[j]} needs {exc.args[0]}") from exc
            out[k] = M
        return out

    def label(self, key: Key) -> str:
        return key if isinstance(key, str) else str(key)

    def find(self, label: str) -> Key:
        for key in self.keys:
            if self.label(key) == label:
                return key
        for key in self.state:  # a variable all of whose terms were taken as they are, e.g. at={"w": ...} for log(w) without data
            if self.label(key) == label:
                return key
        terms = [c for c in self.unresolved if label in c]
        if terms:
            raise SpecificationError(f"margins: {label} enters {', '.join(terms)}; give data= (the dataset the model was estimated on) "
                                     f"to set or vary {label} itself")
        known = ", ".join(self.label(k) for k in self.keys)
        raise SpecificationError(f"margins: {label!r} is not a variable of the model ({known})")


def _refs(e: Expr) -> list[Name]:
    return list(dict.fromkeys(n for n in e.walk() if isinstance(n, Name)))


def _profiles(space: _Space, at: Mapping[str, Any]) -> list[dict[Key, float]]:
    keys, grids = [], []
    for label, values in at.items():
        keys.append(space.find(str(label)))
        grid = [values] if np.ndim(values) == 0 else list(values)
        try:
            grids.append([float(v) for v in grid])
        except (TypeError, ValueError):
            raise SpecificationError(f"margins: at {label} takes a number or a list of numbers, not {values!r}") from None
        if not grid:
            raise SpecificationError(f"margins: at {label} has no values")
    return [dict(zip(keys, combo)) for combo in itertools.product(*grids)]


def _number(v: float) -> str:
    return f"{v:g}"


def _change(space: _Space, key: Key, spec: Any) -> tuple[str, Any]:
    if isinstance(spec, str):
        if spec.strip().lower() != "sd":
            raise SpecificationError(f"margins: a change is a pair of values (a, b), an amount, or 'sd'; not {spec!r}")
        sd = float(np.std(space.state[key], ddof=1))
        return f"+1 SD ({sd:.4g})", ("shift", sd)
    if np.ndim(spec) == 1 and len(spec) == 2:
        a, b = (float(v) for v in spec)
        if a == b:
            raise SpecificationError(f"margins: the change in {space.label(key)} goes from {a:g} to the same value")
        return f"{a:g} to {b:g}", ("between", a, b)
    try:
        d = float(spec)
    except (TypeError, ValueError):
        raise SpecificationError(f"margins: a change is a pair of values (a, b), an amount, or 'sd'; not {spec!r}") from None
    if d == 0:
        raise SpecificationError("margins: a change by an amount needs a nonzero amount")
    return f"+{d:g}" if d > 0 else f"{d:g}", ("shift", d)


def _with(state: Mapping[Key, np.ndarray], key: Key, value: Any) -> dict[Key, np.ndarray]:
    out = dict(state)
    out[key] = np.broadcast_to(np.asarray(value, float), np.shape(state[key])).copy()
    return out


def _margins(fit: FittedEquation, at: Any, alpha: float, data: Dataset | None, dydx: Sequence[str] | None,
             change: Mapping[str, Any] | None, atmeans: bool, contrast: bool, terms: bool, predict: bool) -> Any:
    from ..output import Table
    from .limited import _label

    if isinstance(at, Mapping):
        profile_at, mode = dict(at), ("mean" if atmeans else "average")
    elif at in ("average", "mean"):
        profile_at, mode = {}, ("mean" if atmeans else at)
    else:
        raise SpecificationError("at='average' (over the sample), at='mean' (at the regressors' means), or a mapping of "
                                 "values, e.g. at={'age': [30, 40], 'female': 1}")
    if not 0 < alpha < 1:
        raise SpecificationError("alpha is between 0 and 1")
    setup = _setup(fit)
    space = _Space(setup, data, terms)
    if not space.keys and not predict:
        raise SpecificationError("the model has no regressors besides the constant")
    weights = setup["weights"]  # a weighted likelihood fit: averages and means weighted by its weights
    base = space.state if mode == "average" else {k: np.atleast_1d(np.average(v, weights=weights)) for k, v in space.state.items()}
    profiles = _profiles(space, profile_at)
    changes = {space.find(str(k)): _change(space, space.find(str(k)), v) for k, v in (change or {}).items()}
    if predict:
        if dydx or changes:
            raise SpecificationError("predictive margins take no dydx or change: they are the predicted outcome at each profile")
        variables: list[Key] = []
    elif dydx is None:
        variables = list(space.keys)
    else:
        variables = [space.find(str(v)) for v in ([dydx] if isinstance(dydx, str) else dydx)]
        variables += [k for k in changes if k not in variables]
    binary = {v: bool(np.isin(space.state[v], (0.0, 1.0)).all()) for v in variables}

    tasks: list[tuple[dict[str, np.ndarray], dict[str, np.ndarray] | None, float]] = []
    labels: list[str] = []
    how: dict[str, str] = {}
    for prof in profiles:
        state = dict(base)
        for key, value in prof.items():
            state = _with(state, key, value)
        if predict:
            tasks.append((space.build(state), None, 1.0))
            labels.append("")
            continue
        for v in variables:
            if v in changes:
                desc, plan = changes[v]
                if plan[0] == "between":
                    hi, lo, scale = _with(state, v, plan[2]), _with(state, v, plan[1]), 1.0
                else:
                    hi, lo, scale = _with(state, v, state[v] + plan[1]), state, 1.0
                how[space.label(v)] = desc
            elif binary[v]:
                hi, lo, scale = _with(state, v, 1.0), _with(state, v, 0.0), 1.0
                how[space.label(v)] = "0 to 1"
            else:
                h = 1e-5 * max(float(np.mean(np.abs(space.state[v]))) if v in space.in_x else 1.0, 1e-3)
                hi, lo, scale = _with(state, v, state[v] + h), _with(state, v, state[v] - h), 2 * h
            tasks.append((space.build(hi), space.build(lo), scale))
            labels.append(space.label(v))
    response = setup["response"]
    n = space.n

    def values(t: np.ndarray) -> np.ndarray:
        out = []
        for hi, lo, scale in tasks:
            r = response(t, hi)
            if lo is not None:
                r = (r - response(t, lo)) / scale
            out.append(np.atleast_1d(np.average(r, axis=0, weights=weights if np.shape(r)[0] == n else None)))
        return np.concatenate(out)

    theta, cov = setup["theta"], setup["cov"]
    value = values(theta)
    J = jacobian(values, theta)
    categories = setup["categories"]
    items = [f"{lab}: P({_label(c)})" if lab else f"P({_label(c)})" for lab in labels for c in categories] if categories else list(labels)
    if predict and not categories:
        items = ["margin"] * len(labels)
    prof_labels = [", ".join(f"{space.label(k)}={_number(v)}" for k, v in p.items()) for p in profiles]
    block = len(items) // len(profiles)
    index = [it if not prof_labels[i // block] else (f"{it} @ {prof_labels[i // block]}" if it != "margin" else prof_labels[i // block])
             for i, it in enumerate(items)] if prof_labels[0] else list(items)
    if contrast:
        if len(profiles) < 2:
            raise SpecificationError("contrast=True compares profiles: give at= at least two values")
        C = np.zeros(((len(profiles) - 1) * block, len(value)))
        for p in range(1, len(profiles)):
            for i in range(block):
                C[(p - 1) * block + i, p * block + i] = 1.0
                C[(p - 1) * block + i, i] = -1.0
        value = np.concatenate([value, C @ value])
        J = np.vstack([J, C @ J])
        index += [(f"{items[i]}: " if items[i] != "margin" else "") + f"({prof_labels[p]}) - ({prof_labels[0]})"
                  for p in range(1, len(profiles)) for i in range(block)]
    se = np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", J, cov, J), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = value / se
    q = sps.norm.ppf(1 - alpha / 2)
    rows = [[float(v), float(s), float(zz), float(2 * sps.norm.sf(abs(zz))), float(v - q * s), float(v + q * s)]
            for v, s, zz in zip(value, se, z)]
    return _table(Table, setup, space, rows, index, mode, alpha, predict, bool(profile_at), how, terms, bool(changes),
                  getattr(fit, "weights", None) if weights is not None else None)


def _table(Table: Any, setup: Mapping[str, Any], space: _Space, rows: list, index: list[str], mode: str, alpha: float, predict: bool,
           profiled: bool, how: Mapping[str, str], terms: bool, changed: bool, weighted: str | None = None) -> Any:
    what = setup["what"]
    others = "the other variables at their observed values, averaged" if mode == "average" else "the other variables at their means"
    if predict:
        title = "Predictive margins"
        first = (f"Predictive margins: {what}" + (f" at each profile, {others}" if profiled else
                 (", averaged over the sample" if mode == "average" else " at the means")) + ". Delta-method standard errors.")
        notes: list[str] = [first]
    else:
        title = "Marginal effects"
        if profiled:
            first = f"Marginal effects on {what} at each profile, {others}; "
        else:
            first = f"{'Average marginal effects' if mode == 'average' else 'Marginal effects at the means'} on {what}; "
        if changed:
            first += "discrete changes: " + "; ".join(f"{v} {d}" for v, d in how.items()) + ". Delta-method standard errors."
        else:
            first += "0/1 regressors: the change from 0 to 1. Delta-method standard errors."
        notes = [first]
        names = [c for cols in space.names.values() for c in cols]
        if terms and any("^" in v or "**" in v or "*" in v for v in names):
            notes.append("Terms built from the same variable (x and x^2) are each varied on their own.")
        elif space.rebuilt:
            notes.append("Effects of each variable through every term it enters (" + ", ".join(dict.fromkeys(space.rebuilt))
                         + "): the variable is changed and the terms rebuilt.")
    if weighted:
        notes.append(f"Weighted by {weighted}, as the fit is: " + ("the average over the sample" if mode == "average" else "the means")
                     + f" weighted by {weighted}.")
    if space.unresolved and not terms:
        notes.append("Taken as variables in their own right (give data= to vary what they are built from): " + ", ".join(dict.fromkeys(space.unresolved)) + ".")
    columns = ["margin" if predict else "effect", "std err", "z", "p-value", f"[{alpha / 2:.3g}", f"{1 - alpha / 2:.3g}]"]
    return Table(columns, rows, index=index, index_name="at" if predict else "regressor", title=title, notes=tuple(notes))


@maturity("beta")
@api("pymetrix:marginal_effects")
def marginal_effects(fit: FittedEquation, at: Literal["average", "mean"] | Mapping[str, Any] = "average", alpha: float = 0.05,
                     data: Dataset | None = None, dydx: Sequence[str] | None = None, change: Mapping[str, Any] | None = None,
                     atmeans: bool = False, contrast: bool = False, terms: bool = False) -> Any:
    """The change in E[y] (linear, counts, Tobit: the censored mean), the probability (logit, probit) or each outcome's
    probability (ordered, multinomial) for a unit change in each variable: averaged over the sample (``at="average"``),
    at the variables' means (``"mean"``), or at chosen values (Stata's ``at()``: ``at={"age": [30, 40], "female": 1}``,
    one row per profile, the other variables at their observed values, or at their means with ``atmeans=True``). A 0/1
    variable's effect is the change from 0 to 1; ``change={"income": (10, 20), "educ": 1, "age": "sd"}`` gives the
    change between two values, by an amount or by one standard deviation instead. ``dydx`` picks the variables;
    ``contrast=True`` adds each profile's effects less the first's (the effect of x at z = 1 less at z = 0). Effects
    are with respect to the variables the terms are built from (x through x, x^2 and x*z); ``data=`` (the estimation
    data) is needed for a variable that is not a term of its own (log(x) alone), and ``terms=True`` varies each term on
    its own instead. Delta-method standard errors."""
    return _margins(fit, at, alpha, data, dydx, change, atmeans, contrast, terms, predict=False)


@maturity("beta")
@api("pymetrix:predictive_margins")
def predictive_margins(fit: FittedEquation, at: Literal["average", "mean"] | Mapping[str, Any] = "average", alpha: float = 0.05,
                       data: Dataset | None = None, atmeans: bool = False, contrast: bool = False) -> Any:
    """Predictive margins (Stata's ``margins`` without ``dydx``): the predicted E[y] or probability, averaged over the
    sample with the variables in ``at`` set to each profile's values (``at={"age": [30, 40, 50]}``), or at the means
    (``at="mean"``, or ``atmeans=True`` with a profile). ``contrast=True`` adds each profile's margin less the first's.
    Terms built from a variable (x^2, x*z, log(x)) are rebuilt from its value; ``data=`` is needed for a variable that is
    not a term of its own. Delta-method standard errors."""
    return _margins(fit, at, alpha, data, None, None, atmeans, contrast, False, predict=True)

