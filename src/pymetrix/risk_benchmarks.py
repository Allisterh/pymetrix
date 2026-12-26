"""Benchmarks for an at-risk model (phase 6 of docs/design/growth-at-risk.md): the same target, predictors and horizons
forecast by other models, backtested the same way, so their predictive distributions can be compared with the quantile
regressions' (``Backtest.compare`` with the quantile score, the CRPS or the log score; ``density_accuracy``).

    gar.benchmark(data, ("2005Q1", "2019Q4"), kind="garch")       # a location-scale regression with GARCH errors
    gar.benchmark(data, ("2005Q1", "2019Q4"), kind="bvar-sv")     # a BVAR with stochastic volatility

**The location-scale GARCH benchmark** (``kind="garch"``) regresses the target on the predictors, as the quantile
regressions do, with GARCH(``arch``, ``garch``) errors, GJR terms with ``asym``, and Hansen's skewed t (``dist``): only
the mean and the scale of the distribution move with the predictors and its shape is fixed, where the quantile
regressions let every quantile move on its own (in the spirit of the location-scale comparisons of Brownlees and
Souza). At each origin the regression is re-estimated on the targets known then. The target of the origin's row is h
periods away and the errors of the rows between are unknown, so the predictive distribution is simulated: the
variance recursion is run on from the last known error, each unknown error drawn, and the origin's value is the fitted
mean plus its drawn error (``draws`` paths). Each row of the backtest keeps the distribution (``Empirical``).

**The BVAR-SV benchmark** (``kind="bvar-sv"``) is a VAR in the target variable and the predictors (``lags``), with
stochastic volatility (``BVARSV``), re-estimated at each origin by its Gibbs sampler; its predictive distribution of
the target is formed from the simulated paths (``BVARSV.backtest``). The predictors must be series, not expressions.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from .errors import SpecificationError

if TYPE_CHECKING:
    from .data import Dataset
    from .forecasting import Backtest
    from .quantile_risk import AtRisk

__all__ = ["BENCHMARKS", "benchmark"]

BENCHMARKS = ("garch", "bvar-sv")


def benchmark(model: AtRisk, data: Dataset, origins: Any, kind: str = "garch", horizons: Sequence[int] | None = None,
              window: int | None = None, draws: int | None = None, seed: int = 0, label: str = "", **options: Any) -> Backtest:
    """See ``AtRisk.benchmark``."""
    if kind not in BENCHMARKS:
        raise SpecificationError(f"a benchmark is one of {', '.join(BENCHMARKS)}; got {kind!r}")
    if model.entities or model.effects_method is not None:
        raise SpecificationError("benchmarks are of an at-risk model of a time series; for a panel, benchmark one entity's "
                                 "series with at_risk on it alone")
    hs = tuple(int(h) for h in (horizons or model.horizons))
    if kind == "bvar-sv":
        from .bvar_sv import BVARSV

        unknown = {"lags", "burn", "per_draw", "tightness", "decay", "own_mean", "kw"}
        extra = set(options) - unknown
        if extra:
            raise SpecificationError(f"the BVAR-SV benchmark takes {', '.join(sorted(unknown))}; not {', '.join(sorted(extra))}")
        names = [model.dependent, *model.regressors]
        bad = [n for n in names if n not in data]
        if bad:
            raise SpecificationError(f"the BVAR-SV benchmark is a VAR in series of the data: {', '.join(bad)} "
                                     "are not (make them series first)")
        lags = int(options.pop("lags", 2))
        return BVARSV(names, lags=lags).backtest(data, model.dependent, origins, hs, model.future, window,
                                                 draws=int(draws or 1000), seed=seed, levels=model.levels,
                                                 label=label or f"BVAR-SV: {model.dependent}", **options)
    unknown = {"arch", "garch", "asym", "dist"}
    extra = set(options) - unknown
    if extra:
        raise SpecificationError(f"the GARCH benchmark takes {', '.join(sorted(unknown))}; not {', '.join(sorted(extra))}")
    return _garch_backtest(model, data, origins, hs, window, int(draws or 2000), seed, label, **options)


def _garch_backtest(model: AtRisk, data: Dataset, origins: Any, hs: tuple[int, ...], window: int | None, draws: int,
                    seed: int, label: str, arch: int = 1, garch: int = 1, asym: int = 0, dist: str = "skewt") -> Backtest:
    import warnings

    from ._capture import data_fingerprint
    from ._random import generator
    from ._version import __version__
    from .data import Dataset
    from .estimation.equation import Equation
    from .estimation.timeseries import _DIST_PARAMS, GARCH, std_ppf
    from .forecasting import Backtest, _density_row
    from .metadata import Provenance
    from .progress import check, report
    from .quantile_risk import _future, _safe_names
    from .stats.predictive import Empirical

    if dist not in _DIST_PARAMS:
        raise SpecificationError(f"dist is one of {', '.join(_DIST_PARAMS)}; got {dist!r}")
    if not isinstance(origins, (tuple, list)) or len(origins) != 2:
        raise SpecificationError("origins is (first, last): the periods the forecasts are made from")
    if window is not None and int(window) < 30:
        raise SpecificationError("a GARCH benchmark's rolling window is at least 30 periods")
    spec = GARCH(arch, garch, asym=asym, dist=dist)
    y = data.eval(model.dependent)
    safe = _safe_names(model.regressors)
    X = pd.DataFrame({s: data.eval(p) for s, p in zip(safe, model.regressors)})
    index = pd.PeriodIndex(X.index)
    first, last = (pd.Period(str(o), freq=index.freq) for o in origins)
    points = [p for p in index if first <= p <= last]
    if not points:
        raise SpecificationError(f"no period of the data lies between {first} and {last}")
    formula = "future ~ " + " + ".join(safe)
    futures = {h: _future(y, h, model.future) for h in hs}
    rng = generator(seed)
    rows, samples, failed = [], {}, []
    total, k = len(points) * len(hs), 0
    for o in points:
        if o not in X.index or X.loc[o].isna().any():
            continue
        x0 = np.r_[1.0, X.loc[o].to_numpy(float)]
        for h in hs:
            report(k / total, f"origin {o}, horizon {h}")
            k += 1
            frame = pd.concat([futures[h].rename("future"), X], axis=1).dropna()
            frame = frame[frame.index <= o - h]
            if window is not None:
                frame = frame.iloc[-int(window):]
            if len(frame) < 30:
                continue
            frame.index = pd.PeriodIndex(frame.index, name="time")
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    fit = Equation(formula, variance=spec).fit(Dataset.from_frame(frame))
            except Exception as exc:  # noqa: BLE001 (an origin whose likelihood fails is left out, and said so)
                failed.append(f"{o}, h={h}: {exc}")
                continue
            values = dict(zip(fit.params.names, np.asarray(fit.params.values, float)))
            beta = np.array([values["const"], *(values[s] for s in safe)])
            shape = [values[n] for n, _, _ in _DIST_PARAMS[dist]]
            e = fit.resid.to_numpy(float)
            s2 = fit.extra["volatility"].to_numpy(float) ** 2
            steps = max(1, (o - frame.index[-1]).n)  # the origin's row is this many past the last known
            z = std_ppf(rng.random((draws, steps)), dist, shape)
            path = _simulate_errors(values, spec, e, s2, z)
            dist_o = Empirical(float(x0 @ beta) + path)
            actual = float(futures[h].get(o, np.nan)) if o in futures[h].index else np.nan
            median = dist_o.quantile(0.5)
            sd = dist_o.moments()["sd"]
            row = {"origin": str(o), "target": o + h, "horizon": h, "variable": model.dependent, "forecast": median,
                   "actual": actual, "error": actual - median, "sd": sd}
            row.update(_density_row(actual, median, sd, None, dist_o))
            row.update({f"q{q:g}": float(v) for q, v in zip(model.levels, dist_o.quantile(list(model.levels)))})
            row["predictive"] = dist_o
            rows.append(row)
            samples[f"{o}, h={h}"] = (str(frame.index[0]), str(frame.index[-1]), len(frame))
        check()
    if not rows:
        raise SpecificationError("no origin had enough known targets (30) to estimate the GARCH regression on"
                                 + (f"; failed: {failed[0]}" if failed else ""))
    errors = pd.DataFrame(rows)
    waiting = errors[errors["actual"].isna()]
    what = {"what": "AtRisk benchmark", "benchmark": "location-scale regression with GARCH errors",
            "variance": f"GARCH({arch}, {garch})" + (f", {asym} GJR" if asym else ""), "errors": dist,
            "origins": [str(points[0]), str(points[-1])], "horizon": max(hs), "real time": False,
            "window": f"rolling, {int(window)} periods" if window else "expanding", "future": model.future,
            "distribution": "draws", "draws": draws, "seed": seed, "forecast": "the predictive distribution's median",
            "outturn": f"the target ({model.future}) computed from the data given", "estimation samples": samples}
    prov = Provenance(data_vintages={}, spec=what, method={"type": "pseudo out-of-sample backtest of a GARCH benchmark",
                                                          "re-estimates": "the GARCH regression at each origin and horizon"},
                      sample=(str(points[0]), str(points[-1])), nobs=len(errors) - len(waiting), dropped=len(waiting),
                      package_version=__version__, data_fingerprint=data_fingerprint(data, []),
                      warnings=tuple(f"left out (the fit failed): {f}" for f in failed))
    return Backtest(errors, label or f"GARCH benchmark: {model.dependent}", prov)


def _simulate_errors(values: dict[str, float], spec: Any, e: np.ndarray, s2: np.ndarray, z: np.ndarray) -> np.ndarray:
    """The error of the row ``z.shape[1]`` rows past the sample's last, for each row of standardised draws ``z``: the
    variance recursion run on from the sample's errors ``e`` and variances ``s2``, each unknown error drawn."""
    omega = values["omega"]
    alpha = [values[f"alpha[{i}]"] for i in range(1, spec.arch + 1)]
    gamma = [values[f"gamma[{i}]"] for i in range(1, spec.asym + 1)]
    beta = [values[f"beta[{i}]"] for i in range(1, spec.garch + 1)]
    n, h = z.shape
    m = max(len(alpha), len(gamma), len(beta), 1)
    E = [np.full(n, v) for v in e[-m:]]
    V = [np.full(n, v) for v in s2[-m:]]
    out = np.zeros(n)
    for j in range(h):
        var = omega + sum(a * E[-i] ** 2 for i, a in enumerate(alpha, 1)) \
            + sum(g * E[-i] ** 2 * (E[-i] < 0) for i, g in enumerate(gamma, 1)) + sum(b * V[-i] for i, b in enumerate(beta, 1))
        eps = np.sqrt(np.maximum(var, 0.0)) * z[:, j]
        E.append(eps)
        V.append(var)
        out = eps
    return out
