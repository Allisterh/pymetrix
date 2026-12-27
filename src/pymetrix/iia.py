"""The Hausman and McFadden (1984) test of the independence of irrelevant alternatives after McFadden's conditional
logit (``choice_logit``).

    fit = choice_logit(trips, "chosen", ["cost", "time"], alternative_constants=True)
    hausman_mcfadden(fit, drop="air")          # refit without air, and compare the coefficients the fits share

Under IIA the odds between two alternatives do not depend on the others, so the model estimated on a subset of the
alternatives (the cases that chose an omitted alternative dropped, and the omitted alternatives' rows) is consistent
for the coefficients it shares with the full model, but less efficient; under the alternative the two differ. With
b_s, V_s the subset's estimates and covariance and b_f, V_f the full model's on the shared coefficients,

    H = (b_s - b_f)' (V_s - V_f)^- (b_s - b_f)  ~  chi-squared(rank(V_s - V_f)).

The difference V_s - V_f need not be positive definite in a sample. As Stata's ``hausman`` does, the statistic then
uses a generalised inverse (Moore-Penrose's), the degrees of freedom are the rank of the difference, and the result
says so; a negative statistic (possible then) is evidence that the data do not meet the test's asymptotic
assumptions rather than against IIA, and gets a p-value of 1 and a note.

The shared coefficients are the attributes', and, when the base alternative is kept, the alternative constants and
case characteristics of the alternatives kept (with the base omitted, the subset's constants are against another
base, so they are not compared). Cases with one alternative left carry no information and are dropped from the
subset fit. The subset fit uses the full fit's standard errors (inverse Hessian, or clustered by case).
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from typing import Any

import numpy as np
import pandas as pd

from pymetrix._lazy import stats as sps

from ._api import api
from .errors import SpecificationError
from .stats.base import TestResult
from ._maturity import maturity

__all__ = ["hausman_mcfadden"]


def _restricted(fit: Any, drop: list[Any]) -> tuple[dict[str, Any], list[str], dict[str, Any]]:
    """The conditional logit refitted without the alternatives in ``drop``: the fit's numbers, its coefficients'
    names and the subset's description."""
    from .clogit import _fit

    d = fit.design
    alts = list(d["alternatives"])
    alt = np.asarray(d["alternative"], dtype=object)
    case = np.asarray(d["case"])
    y = np.asarray(d["y"], float)
    gone = np.isin(alt, np.asarray(drop, dtype=object))
    chosen_alt = pd.Series(alt[y == 1], index=case[y == 1])
    left = pd.Series(~gone).groupby(case).sum()
    keep_case = pd.Series(True, index=left.index)
    keep_case &= ~chosen_alt.reindex(left.index).isin(drop).to_numpy()
    keep_case &= (left >= 2).to_numpy()
    rows = ~gone & keep_case.reindex(case).to_numpy()
    if not rows.any():
        raise SpecificationError("no case is left once the omitted alternatives (and the cases that chose them) are dropped")
    remaining = [a for a in alts if a not in drop]
    base = d.get("base")
    keeps_base = base is None or base not in drop
    new_base = base if keeps_base else remaining[0]
    others = [a for a in remaining if a != new_base]
    blocks, names = [], list(d["regressors"])
    x = np.asarray(d["x"], float)[rows]
    if x.shape[1]:
        blocks.append(x)
    ar = alt[rows]
    dummies = np.column_stack([(ar == a).astype(float) for a in others]) if others else np.zeros((int(rows.sum()), 0))
    if d["constants"]:
        blocks.append(dummies)
        names += [f"{a}" for a in others]
    z = np.asarray(d["z"], float)[rows]
    for v, var in enumerate(d["case_variables"]):
        blocks.append(dummies * z[:, [v]])
        names += [f"{var}:{a}" for a in others]
    if not blocks or not np.column_stack(blocks).shape[1]:
        raise SpecificationError("the subset model has no coefficients to compare")
    X = np.column_stack(blocks)
    gid = pd.factorize(case[rows])[0]
    out = _fit(pd.DataFrame({"y": y[rows]}), "y", X, gid, names, fit.cov_type, exactly_one=True)
    about = {"alternatives kept": ", ".join(map(str, remaining)), "base kept": keeps_base, "cases": out["groups"],
             "cases dropped": int(len(left) - out["groups"])}
    return out, names, about


@maturity("beta")
@api("pymetrix:hausman_mcfadden")
def hausman_mcfadden(fit: Any, drop: Any, coefficients: Sequence[str] | None = None) -> TestResult:
    """Hausman and McFadden's test of IIA after ``choice_logit``: the model refitted without the alternatives in
    ``drop`` (one, or a list; the cases that chose them dropped), and Hausman's quadratic form in the difference of
    the coefficients the two fits share (or those named in ``coefficients``), chi-squared with the rank of the
    difference of their covariances as degrees of freedom. A difference that is not positive definite is handled as
    Stata's ``hausman`` does: a generalised inverse, reported in the result."""
    from .clogit import FittedConditionalLogit

    if not isinstance(fit, FittedConditionalLogit) or fit.kind != "choice":
        raise SpecificationError("the Hausman-McFadden test is for McFadden's choice logit (choice_logit)")
    d = fit.design
    if d is None or d.get("alternative") is None or "y" not in d:
        raise SpecificationError("the test refits the model on a subset of the alternatives: estimate the choice logit with alternative= "
                                 "(a fit that was saved, or made by an older version, keeps no data: estimate it again)")
    alts = list(d["alternatives"])
    wanted = [drop] if isinstance(drop, (str, int, float)) or np.ndim(drop) == 0 else list(drop)
    omitted = []
    for w in wanted:
        match = [a for a in alts if a == w or str(a) == str(w)]
        if not match:
            raise SpecificationError(f"drop: {w!r} is not among the alternatives {[str(a) for a in alts]}")
        omitted.append(match[0])
    omitted = list(dict.fromkeys(omitted))
    if not omitted:
        raise SpecificationError("drop names the alternatives to leave out (at least one)")
    if len(alts) - len(omitted) < 2:
        raise SpecificationError("at least two alternatives must be left to refit the model")
    out, names, about = _restricted(fit, omitted)
    full = list(fit.names)
    if coefficients is None:
        common = list(d["regressors"]) + ([n for n in names[len(d["regressors"]):] if n in full] if about["base kept"] else [])
    else:
        common = [coefficients] if isinstance(coefficients, str) else list(coefficients)
        bad = [c for c in common if c not in full or c not in names]
        if bad:
            raise SpecificationError(f"coefficients: {bad[0]!r} is not in both fits (shared: {', '.join(n for n in names if n in full)})")
    if not common:
        raise SpecificationError("the two fits share no coefficients to compare")
    i_f = [full.index(c) for c in common]
    i_s = [names.index(c) for c in common]
    b_f, V_f = np.asarray(fit.values, float)[i_f], np.asarray(fit.cov, float)[np.ix_(i_f, i_f)]
    b_s, V_s = np.asarray(out["beta"], float)[i_s], np.asarray(out["cov"], float)[np.ix_(i_s, i_s)]
    diff = b_s - b_f
    Vd = V_s - V_f
    df = int(np.linalg.matrix_rank(Vd))
    if df == 0:
        raise SpecificationError("the covariance of the difference is zero: there is nothing to test")
    eig = np.linalg.eigvalsh((Vd + Vd.T) / 2)
    tol = np.finfo(float).eps * max(Vd.shape) * max(np.max(np.abs(eig)), 1e-300) * 10
    positive = bool(np.all(eig > tol))
    stat = float(diff @ np.linalg.pinv(Vd) @ diff)
    p = float(sps.chi2.sf(stat, df)) if stat >= 0 else 1.0
    details: dict[str, Any] = {"omitted": ", ".join(map(str, omitted)), "coefficients": ", ".join(common), **about,
                               "difference": ", ".join(f"{c} {v:.4g}" for c, v in zip(common, diff)),
                               "positive definite": positive}
    if not positive:
        details["note"] = ("V_subset - V_full is not positive definite: the statistic uses a generalised inverse (Moore-Penrose), with the "
                           f"rank of the difference ({df}) as the degrees of freedom")
    if stat < 0:
        details["warning"] = ("chi-squared < 0: the data do not meet the asymptotic assumptions of the Hausman test (Stata reports no "
                              "p-value); the p-value is set to 1")
    prov = fit.provenance
    if prov is not None:
        prov = dataclasses.replace(prov, spec={**dict(prov.spec), "hausman_mcfadden": {"drop": [str(a) for a in omitted],
                                                                                       **({"coefficients": common} if coefficients else {})}},
                                   method={**dict(prov.method), "test": "Hausman-McFadden test of IIA (refit on a subset of the alternatives)"})
    return TestResult("Hausman-McFadden test of IIA", f"IIA: the odds between the other alternatives do not depend on {', '.join(map(str, omitted))}",
                      stat, df, p, f"chi-squared({df})", details=details, provenance=prov)
