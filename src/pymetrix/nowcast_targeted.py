"""Targeted predictors (Bai and Ng 2008): choose the monthly indicators that help nowcast the quarterly series, then
nowcast with a factor model or a bridge equation on those alone.

    tp = TargetedPredictors("gy", rule="hard", threshold=1.65, model="factor").fit(quarterly, monthly)
    tp.kept                     # the indicators kept
    tp.selection                # each candidate's t-statistic (hard) or the step at which it entered (soft)
    tp.nowcast(quarterly, monthly.as_of("2025-02-15"))
    nowcast_backtest(TargetedPredictors("gy"), quarterly, monthly, "gy", ("2015Q1", "2024Q4")).selected()

**Hard thresholding.** For each candidate x (its quarterly average, complete quarters only), the quarterly series y is
regressed by least squares on a constant, ``lags`` of its own lags and x; the candidate is kept when x's
t-statistic is above ``threshold`` in absolute value (1.28, 1.65 and 2.58 in Bai and Ng). Each candidate is tested on
its own, so correlated indicators are all kept or all dropped together.

**Soft thresholding.** The candidates are standardised and, as y, cleared of the constant and y's lags (regressed on
them, residuals kept); then the first ``keep`` candidates to enter a penalised regression path are kept: least angle
regression (``rule="lars"``, Efron, Hastie, Johnstone and Tibshirani 2004, computed here) or the elastic net
(``rule="elastic_net"``, Zou and Hastie 2005, Bai and Ng's LARS-EN; scikit-learn's ``enet_path``, the ``[ml]``
extra), with ``l1_ratio`` the weight on the lasso penalty. Unlike hard thresholding, a candidate that adds nothing
to those already in does not enter early.

**The model.** ``model="factor"``: a ``DynamicFactor`` on the kept indicators and y (``factors`` factors);
``model="bridge"``: a ``Bridge`` equation of y on the kept indicators. In ``nowcast_backtest`` the selection is made
again at each re-estimation, from the data known that day; ``NowcastBacktest.selected()`` lists what was kept.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api, renamed_arguments, renamed_call
from .errors import SpecificationError
from .output import Table
from typing import ClassVar
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["FittedTargetedPredictors", "TargetedPredictors", "enet_alphas", "enet_coefficients", "entry_order", "lar_order",
           "select_predictors"]

RULES = ("hard", "lars", "elastic_net")


def lar_order(X: np.ndarray, y: np.ndarray, steps: int | None = None) -> list[int]:
    """The order in which the columns of ``X`` enter the least-angle-regression path of ``y`` (no intercept: centre
    first). At each step the fitted values move along the equiangular direction of the active columns until an
    inactive column is as correlated with the residual as they are (Efron et al. 2004, the LAR form, without lasso
    drops)."""
    X, y = np.asarray(X, float), np.asarray(y, float)
    n, p = X.shape
    steps = min(p, n - 1) if steps is None else min(int(steps), p, n - 1)
    mu = np.zeros(n)
    c = X.T @ y
    active = [int(np.argmax(np.abs(c)))]
    while True:
        C = float(np.max(np.abs(c[active])))
        s = np.sign(c[active])
        XA = X[:, active] * s
        G = XA.T @ XA
        g1 = np.linalg.solve(G, np.ones(len(active)))
        AA = 1.0 / np.sqrt(np.sum(g1))
        u = XA @ (AA * g1)
        if len(active) >= steps:
            break
        a = X.T @ u
        best, chosen = np.inf, None
        for j in range(p):
            if j in active:
                continue
            for gamma in ((C - c[j]) / (AA - a[j]) if AA != a[j] else np.inf, (C + c[j]) / (AA + a[j]) if AA != -a[j] else np.inf):
                if 1e-12 < gamma < best:
                    best, chosen = gamma, j
        if chosen is None:
            break
        mu = mu + best * u
        active.append(chosen)
        c = X.T @ (y - mu)
    return active


def enet_alphas(X: np.ndarray, y: np.ndarray, l1_ratio: float, n: int = 100, eps: float = 1e-3) -> np.ndarray:
    """The elastic net's penalties: ``n`` on a log scale from the smallest that keeps every coefficient at zero,
    max |X'y| / (T l1_ratio), down to ``eps`` times it (scikit-learn's grid)."""
    top = float(np.max(np.abs(X.T @ y))) / (len(y) * l1_ratio)
    return np.logspace(np.log10(top), np.log10(top * eps), n)


def entry_order(X: np.ndarray, y: np.ndarray, coefs: np.ndarray) -> list[int]:
    """The order in which columns enter a path of coefficients (columns: the penalties, largest first): by the first
    penalty at which a coefficient is not zero; columns entering at the same penalty by their correlation with the
    residual at the penalty before (the nearer the threshold, the sooner it entered)."""
    nonzero = np.abs(coefs) > 0
    first = np.where(nonzero.any(axis=1), nonzero.argmax(axis=1), coefs.shape[1])
    pull = []
    for j in range(coefs.shape[0]):
        before = coefs[:, first[j] - 1] if 0 < first[j] <= coefs.shape[1] else np.zeros(coefs.shape[0])
        pull.append(abs(float(X[:, j] @ (y - X @ before))))
    order = sorted(range(coefs.shape[0]), key=lambda j: (first[j], -pull[j]))
    return [j for j in order if first[j] < coefs.shape[1]]


def enet_coefficients(X: np.ndarray, y: np.ndarray, l1_ratio: float) -> tuple[np.ndarray, np.ndarray]:
    """The penalties (``enet_alphas``) and the elastic net's coefficients at each (columns), by scikit-learn's
    ``enet_path`` (the ``[ml]`` extra), solved to a tolerance of 1e-12."""
    from .adapters import require

    linear = require("sklearn.linear_model")
    alphas = enet_alphas(X, y, l1_ratio)
    _, coefs, _ = linear.enet_path(X, y, l1_ratio=l1_ratio, alphas=alphas, tol=1e-12, max_iter=200_000)
    return alphas, coefs


def _enet_order(X: np.ndarray, y: np.ndarray, l1_ratio: float) -> list[int]:
    """The order of entry on the elastic-net path (``enet_coefficients``; ``entry_order``)."""
    return entry_order(X, y, enet_coefficients(X, y, l1_ratio)[1])


def _quarterly(low: Dataset, high: Dataset, variable: str, candidates: Sequence[str], lags: int) -> pd.DataFrame:
    """y, its lags and the candidates' quarterly averages over complete quarters, where all are observed."""
    if variable not in low.names:
        raise SpecificationError(f"no series {variable!r} in the quarterly data")
    missing = [c for c in candidates if c not in high.names]
    if missing:
        raise SpecificationError(f"no indicator {', '.join(missing)} in the monthly data")
    freq = low.frame.index.freqstr
    from .data.sample import active_frame

    m = active_frame(high, candidates).astype(float)  # each dataset's active sample, as if trimmed to it
    quarter = pd.PeriodIndex(m.index).asfreq(freq)
    means = m.groupby(quarter).mean().where(m.groupby(quarter).count() == 3)  # complete quarters only
    y = active_frame(low, [variable])[variable].astype(float)
    from ._calendar import dated_lag

    parts = {variable: y, **{f"{variable}[-{k}]": dated_lag(y, k) for k in range(1, lags + 1)}}
    frame = pd.concat([pd.DataFrame(parts), means], axis=1).dropna()
    if len(frame) < lags + 5:
        raise SpecificationError(f"too few complete quarters ({len(frame)}) to choose predictors")
    return frame


@maturity("beta")
@positional(4)
def select_predictors(low: Dataset, high: Dataset, variable: str, candidates: Sequence[str] | None = None, rule: str = "hard",
                      threshold: float = 1.65, keep: int = 5, lags: int = 1, l1_ratio: float = 0.5) -> pd.DataFrame:
    """The selection step of ``TargetedPredictors`` alone: a row per candidate with its statistic (hard: the t-statistic;
    soft: the step at which it entered, blank if it did not), and whether it is kept."""
    if rule not in RULES:
        raise SpecificationError(f"rule is one of {', '.join(RULES)}, not {rule!r}")
    candidates = list(candidates) if candidates is not None else [n for n in high.names if n != variable]
    frame = _quarterly(low, high, variable, candidates, int(lags))
    y = frame[variable].to_numpy()
    W = np.column_stack([np.ones(len(frame))] + [frame[f"{variable}[-{k}]"].to_numpy() for k in range(1, int(lags) + 1)])
    if rule == "hard":
        rows = []
        for name in candidates:
            Z = np.column_stack([W, frame[name].to_numpy()])
            beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
            u = y - Z @ beta
            s2 = u @ u / (len(y) - Z.shape[1])
            se = np.sqrt(s2 * np.linalg.inv(Z.T @ Z)[-1, -1])
            t = beta[-1] / se
            rows.append({"series": name, "coefficient": float(beta[-1]), "t": float(t), "kept": bool(abs(t) > threshold)})
        return pd.DataFrame(rows).set_index("series")
    X = frame[candidates].to_numpy()
    X = (X - X.mean(axis=0)) / X.std(axis=0)

    def clear(v: np.ndarray) -> np.ndarray:
        return v - W @ np.linalg.lstsq(W, v, rcond=None)[0]

    Xr, yr = np.column_stack([clear(X[:, j]) for j in range(X.shape[1])]), clear(y)
    order = lar_order(Xr, yr) if rule == "lars" else _enet_order(Xr, yr, float(l1_ratio))
    step = {j: k + 1 for k, j in enumerate(order)}
    rows = [{"series": name, "entered": step.get(j, np.nan), "kept": step.get(j, np.inf) <= int(keep)} for j, name in enumerate(candidates)]
    return pd.DataFrame(rows).set_index("series")


@positional()
@dataclass(frozen=True)
class TargetedPredictors:
    """Choose the indicators for ``variable`` (Bai and Ng's targeted predictors), then nowcast it with a factor model
    or a bridge equation on those kept. See the module notes."""
    maturity: ClassVar[str] = "beta"

    variable: str
    candidates: tuple[str, ...] | None = None  # the monthly indicators to choose from (default: every series)
    rule: Literal["hard", "lars", "elastic_net"] = "hard"
    threshold: float = 1.65  # hard: |t| above which a candidate is kept
    keep: int = 5  # soft: how many of the first to enter are kept
    lags: int = 1  # lags of the variable in the selection regressions
    model: Literal["factor", "bridge"] = "factor"
    factors: int = 1
    l1_ratio: float = 0.5  # elastic net: the weight on the lasso penalty

    def __post_init__(self) -> None:
        if self.rule not in RULES:
            raise SpecificationError(f"rule is one of {', '.join(RULES)}, not {self.rule!r}")
        if self.model not in ("factor", "bridge"):
            raise SpecificationError(f"model is 'factor' or 'bridge', not {self.model!r}")
        if self.lags < 0 or self.keep < 1 or self.threshold < 0 or not 0 < self.l1_ratio <= 1:
            raise SpecificationError("lags is 0 or more, keep 1 or more, threshold 0 or more and l1_ratio in (0, 1]")
        if self.candidates is not None:
            object.__setattr__(self, "candidates", tuple(self.candidates))

    def select(self, low: Dataset, high: Dataset) -> pd.DataFrame:
        """The selection table on these data (see ``select_predictors``)."""
        return select_predictors(low, high, self.variable, self.candidates, rule=self.rule, threshold=self.threshold, keep=self.keep, lags=self.lags,
                                 l1_ratio=self.l1_ratio)

    @api("pymetrix:targeted_predictors.fit")
    def fit(self, low: Dataset, high: Dataset) -> FittedTargetedPredictors:
        """Choose the indicators, then estimate the model on them."""
        from .nowcast import Bridge, DynamicFactor

        selection = self.select(low, high)
        kept = tuple(selection.index[selection["kept"]])
        if not kept:
            raise SpecificationError(f"no candidate passed the selection ({self.rule}); lower the threshold or raise keep")
        if self.model == "factor":
            fitted = DynamicFactor(monthly=list(kept), quarterly=[self.variable], factors=int(self.factors)).fit(low, high)
        else:
            fitted = Bridge(f"{self.variable} ~ {' + '.join(kept)}").fit(low, high)
        return FittedTargetedPredictors(self, selection, kept, fitted)


@dataclass(frozen=True, eq=False)
class FittedTargetedPredictors:
    """Targeted predictors chosen and the model estimated on them: ``kept``, the ``selection`` table and ``model``."""

    spec: TargetedPredictors
    selection: pd.DataFrame = field(repr=False)
    kept: tuple[str, ...]
    model: Any = field(repr=False)  # FittedDynamicFactor or FittedBridge

    @property
    def provenance(self) -> Any:
        return getattr(self.model, "provenance", None)

    @api("pymetrix:fitted_targeted_predictors.nowcast")
    def nowcast(self, low: Dataset, high: Dataset, through: Any = None) -> pd.Series:
        """The variable for each quarter after its last figure: the factor model's parameters kept and the data new
        (``update``), or the bridge equation applied."""
        if self.spec.model == "factor":
            return self.model.update(low, high).nowcast(self.spec.variable, through=through)
        return self.model.nowcast(low, high, through=through)

    @renamed_arguments(level="coverage")
    @api("pymetrix:fitted_targeted_predictors.nowcast_density", version=2)
    def nowcast_density(self, low: Dataset, high: Dataset, through: Any = None, coverage: float = 0.9) -> Any:
        """The nowcast with its standard error and a ``coverage`` interval (the model's own ``nowcast_density``)."""
        from ._api import check_coverage

        check_coverage(coverage)
        if self.spec.model == "factor":
            return self.model.update(low, high).nowcast_density(self.spec.variable, through=through, coverage=coverage)
        return self.model.nowcast_density(low, high, through=through, coverage=coverage)

    def selection_table(self) -> Table:
        frame = self.selection.copy()
        frame["kept"] = frame["kept"].map({True: "yes", False: ""})
        how = (f"|t| above {self.spec.threshold:g} in a regression of {self.spec.variable} on a constant, {self.spec.lags} lag(s) "
               "and the indicator's quarterly average" if self.spec.rule == "hard" else
               f"the first {self.spec.keep} to enter the {'least-angle regression' if self.spec.rule == 'lars' else 'elastic-net'} path "
               f"(standardised, {self.spec.lags} lag(s) of {self.spec.variable} partialled out)")
        return Table.from_frame(frame, title=f"Targeted predictors of {self.spec.variable}", notes=[f"Kept: {how}"])

    def summary(self) -> Table:
        table = self.selection_table()
        kind = f"a dynamic factor model ({self.spec.factors} factor(s))" if self.spec.model == "factor" else "a bridge equation"
        return Table(table.columns, table.rows, index=table.index, index_name=table.index_name, title=table.title,
                     notes=[*table.notes, f"{len(self.kept)} of {len(self.selection)} kept ({', '.join(self.kept)}), then {kind}"])

    def __repr__(self) -> str:
        return f"<FittedTargetedPredictors {self.spec.variable}: kept {', '.join(self.kept)}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


renamed_call("pymetrix:fitted_targeted_predictors.nowcast_density", 1, level="coverage")
