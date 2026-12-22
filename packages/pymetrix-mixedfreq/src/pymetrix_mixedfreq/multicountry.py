"""A multi-country Bayesian VAR with a hierarchical (exchangeable) prior (brief section 19; Jarocinski 2010): each
country has its own VAR, and the countries' coefficients are drawn from a common distribution whose mean and
tightness are estimated, so a country with a short or noisy sample borrows strength from the others in proportion
to how alike the data say the countries are.

    mc = MultiCountryBVAR(["gdp", "inflation", "rate"], lags=2).fit(panel)      # a panel Dataset (country, time)
    mc = MultiCountryBVAR([...]).fit({"KEN": kenya, "UGA": uganda, ...})          # or a dataset per country
    mc.summary()                     # the common mean, the tightness and how far each country is from the mean
    mc.coefficients("KEN")           # one country's posterior mean coefficients
    mc.prior_sensitivity()           # the same model with the tightness held at several values

**The model.** For country i = 1..N: y_i,t = c_i + A_i,1 y_i,t-1 + ... + A_i,p y_i,t-p + e_i,t, e ~ N(0, Sigma_i).
With beta_i the slope coefficients (the A's; the constants have their own loose prior, not pooled):

    beta_i ~ N(beta_bar, lambda D)            D: Minnesota scales, (1/l^decay)^2 s_m^2 / s_j^2 for lag l of j in eq m
    beta_bar ~ N(0, 100 I)                    (proper but loose)
    lambda ~ inverse gamma(a, b)              the tightness: small pools the countries, large leaves them apart
    Sigma_i ~ inverse Wishart(diag(s_i^2), K + 2)

s from each variable's AR(1) residuals pooled across countries. Gibbs sampling, all conditionals conjugate: each
beta_i given Sigma_i, beta_bar and lambda; each Sigma_i given beta_i; beta_bar given the beta_i and lambda; lambda
given the beta_i and beta_bar. ``shrinkage`` fixes lambda instead (``prior_sensitivity`` refits at several values).
The tests check the sampler by Geweke's (2004) "getting it right" test and the limits: lambda near zero gives one
common VAR, a large lambda each country's own.

It is a reduced-form model. Pooling the coefficients identifies no structural shock: identification (a Cholesky
ordering, sign restrictions) is a further assumption, made as for any VAR.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from pymetrix import Dataset, Draws, Table
from pymetrix.errors import DataError, NotFoundError, SpecificationError
from pymetrix.extension import random_number_generator
from scipy import linalg, stats

from ._provenance import provenance

BAR_VARIANCE = 100.0  # beta_bar's prior variance
CONSTANT_VARIANCE = 1e4  # each country's constants: loose, not pooled


@dataclass(frozen=True, eq=False)
class _Country:
    name: str
    Y: np.ndarray  # T_i by K
    X: np.ndarray  # T_i by 1 + K p: the constant, then lag 1 of each variable, lag 2...
    index: pd.PeriodIndex


@dataclass(frozen=True, eq=False)
class _Hyper:
    """The prior's fixed parts."""

    D: np.ndarray  # (K p) by K: the slopes' relative prior variances (row: regressor, column: equation)
    Psi: np.ndarray  # K by K
    d: float
    a: float  # lambda's inverse-gamma shape and scale
    b: float
    bar_var: float = BAR_VARIANCE
    const_var: float = CONSTANT_VARIANCE


def _countries(data: Any, variables: Sequence[str], p: int, by: str | None,
               dropped: dict[str, str] | None = None) -> list[_Country]:
    """Each country's data over its longest stretch with every variable observed; a country left out (no such period,
    or too few periods for the lags) is named in ``dropped`` with the reason."""
    dropped = {} if dropped is None else dropped
    if isinstance(data, Mapping):
        items = [(str(k), v.frame if isinstance(v, Dataset) else pd.DataFrame(v)) for k, v in data.items()]
    elif isinstance(data, Dataset):
        frame = data.frame
        if not isinstance(frame.index, pd.MultiIndex):
            raise SpecificationError("give a panel dataset (country and time) or a dict of datasets by country")
        level = by or frame.index.names[0]
        if level not in frame.index.names:
            raise NotFoundError(f"no index level {level!r}; the panel's levels are {list(frame.index.names)}")
        items = [(str(k), g.droplevel(level)) for k, g in frame.groupby(level=level, sort=True)]
    else:
        raise SpecificationError("give a panel dataset or a dict of datasets by country")
    out = []
    for name, frame in items:
        missing = [v for v in variables if v not in frame.columns]
        if missing:
            raise NotFoundError(f"{name} has no {missing[0]!r}")
        f = frame[list(variables)].astype(float)
        ok = f.notna().all(axis=1).to_numpy()
        if not ok.any():
            empty = [v for v in variables if not f[v].notna().any()]
            dropped[name] = f"no values of {empty[0]}" if empty else "no period with every variable observed"
            continue
        a, b = np.flatnonzero(ok)[[0, -1]]
        f = f.iloc[a : b + 1]
        if f.isna().any().any():
            raise DataError(f"{name} has gaps inside its sample: a VAR needs consecutive periods")
        Z = f.to_numpy()
        T = len(Z) - p
        if T < p + 2:
            dropped[name] = f"{len(Z)} periods with every variable observed, too few for {p} lag(s)"
            continue  # too short to say anything; reported in the summary as dropped
        X = np.column_stack([np.ones(T)] + [Z[p - l : len(Z) - l] for l in range(1, p + 1)])
        out.append(_Country(name, Z[p:], X, pd.PeriodIndex(f.index)[p:] if isinstance(f.index, pd.PeriodIndex) else pd.PeriodIndex([])))
    if len(out) < 2:
        left = "; ".join(f"{k}: {v}" for k, v in dropped.items())
        raise DataError(f"{len(out)} country with enough data: a multi-country prior needs two or more"
                        + (f" (left out: {left})" if left else ""))
    freqs = {c.name: c.index.freqstr for c in out if len(c.index)}
    if len(set(freqs.values())) > 1:
        raise SpecificationError("the countries' data have different frequencies ("
                                 + ", ".join(f"{k} {v}" for k, v in freqs.items()) + "): give every country at one frequency")
    return out


def _scales(countries: list[_Country], K: int) -> np.ndarray:
    """Each variable's residual variance from an AR(1) with a constant, pooled across countries."""
    out = np.empty(K)
    for j in range(K):
        sse, df = 0.0, 0
        for c in countries:
            W = c.X[:, [0, 1 + j]]
            e = c.Y[:, j] - W @ np.linalg.lstsq(W, c.Y[:, j], rcond=None)[0]
            sse, df = sse + float(e @ e), df + len(e) - 2
        out[j] = max(sse / max(df, 1), 1e-12)
    return out


def _hyper(s2: np.ndarray, K: int, p: int, decay: float, a: float, b: float) -> _Hyper:
    D = np.empty((K * p, K))
    for l in range(1, p + 1):
        for j in range(K):
            D[(l - 1) * K + j] = (1.0 / l**decay) ** 2 * s2 / s2[j]
    return _Hyper(D, np.diag(s2), K + 2.0, a, b)


def _draw_beta(c: _Country, Sigma: np.ndarray, bar: np.ndarray, lam: float, h: _Hyper, rng: np.random.Generator) -> np.ndarray:
    """One country's coefficients (1 + K p by K: constants first) given Sigma_i, beta_bar and lambda."""
    k, K = c.X.shape[1], c.Y.shape[1]
    prior_var = np.vstack([np.full((1, K), h.const_var), lam * h.D])  # column by column: equation by equation
    prior_mean = np.vstack([np.zeros((1, K)), bar])
    prec_prior = 1.0 / prior_var.reshape(-1, order="F")
    Si = np.linalg.inv(Sigma)
    P = np.kron(Si, c.X.T @ c.X)
    P[np.diag_indices_from(P)] += prec_prior
    rhs = prec_prior * prior_mean.reshape(-1, order="F") + (c.X.T @ c.Y @ Si).reshape(-1, order="F")
    ch = linalg.cho_factor(P)
    draw = linalg.cho_solve(ch, rhs) + linalg.solve_triangular(ch[0], rng.standard_normal(k * K), lower=ch[1])
    return draw.reshape(k, K, order="F")


def _draw_sigma(c: _Country, B: np.ndarray, h: _Hyper, rng: np.random.Generator) -> np.ndarray:
    E = c.Y - c.X @ B
    S = h.Psi + E.T @ E
    K = len(S)
    return stats.invwishart.rvs(df=h.d + len(E), scale=(S + S.T) / 2, random_state=rng).reshape(K, K)


def _draw_bar(slopes: np.ndarray, lam: float, h: _Hyper, rng: np.random.Generator) -> np.ndarray:
    """beta_bar given the countries' slopes (N by K p by K) and lambda: elementwise normal (D is diagonal)."""
    N = len(slopes)
    prec = 1.0 / h.bar_var + N / (lam * h.D)
    mean = (slopes.sum(axis=0) / (lam * h.D)) / prec
    return mean + rng.standard_normal(mean.shape) / np.sqrt(prec)


def _draw_lambda(slopes: np.ndarray, bar: np.ndarray, h: _Hyper, rng: np.random.Generator) -> float:
    q = float(np.sum((slopes - bar[None]) ** 2 / h.D[None]))
    shape = h.a + slopes[0].size * len(slopes) / 2
    return float(stats.invgamma.rvs(shape, scale=h.b + q / 2, random_state=rng))


def _sweep(countries: list[_Country], state: dict[str, Any], h: _Hyper, rng: np.random.Generator,
           fixed_lambda: float | None) -> dict[str, Any]:
    lam, bar = state["lambda"], state["bar"]
    Bs, Ss = [], []
    for i, c in enumerate(countries):
        S = _draw_sigma(c, state["B"][i], h, rng)
        B = _draw_beta(c, S, bar, lam, h, rng)
        Bs.append(B)
        Ss.append(S)
    slopes = np.stack([B[1:] for B in Bs])
    bar = _draw_bar(slopes, lam, h, rng)
    lam = fixed_lambda if fixed_lambda is not None else _draw_lambda(slopes, bar, h, rng)
    return {"B": Bs, "Sigma": Ss, "bar": bar, "lambda": lam}


@dataclass(frozen=True)
class MultiCountryBVAR:
    """A VAR in ``variables`` with ``lags`` for each country, the countries' slope coefficients drawn from a common
    normal distribution (an exchangeable prior, Jarocinski 2010). ``shrinkage``: lambda held fixed (None: estimated,
    with an inverse-gamma prior of shape and scale ``lambda_prior``); ``decay``: the Minnesota lag decay of the
    prior's scales; ``by``: the panel's country level (default its first); ``draws`` kept after ``burn``; ``seed``.
    See the module notes."""

    variables: Sequence[str]
    lags: int = 1
    shrinkage: float | None = None
    lambda_prior: tuple[float, float] = (1.0, 0.1)
    decay: float = 1.0
    by: str | None = None
    draws: int = 1000
    burn: int = 500
    seed: int | None = 0

    def __post_init__(self) -> None:
        names = [self.variables] if isinstance(self.variables, str) else list(self.variables)
        object.__setattr__(self, "variables", tuple(names))
        if not names:
            raise SpecificationError("give the VAR's variables")
        if int(self.lags) < 1 or int(self.draws) < 1 or int(self.burn) < 0:
            raise SpecificationError("lags and draws are 1 or more, burn 0 or more")
        if self.shrinkage is not None and not float(self.shrinkage) > 0:
            raise SpecificationError(f"shrinkage is a positive number (or None to estimate it), not {self.shrinkage!r}")
        a, b = self.lambda_prior
        if not (a > 0 and b > 0):
            raise SpecificationError("lambda_prior is a positive shape and scale")

    def fit(self, data: Any) -> FittedMultiCountryBVAR:
        """Gibbs sampling on a panel ``Dataset`` (country, time) or a dict of datasets by country; each country's
        sample is its longest stretch with every variable observed (a gap inside it is an error)."""
        K, p = len(self.variables), int(self.lags)
        dropped: dict[str, str] = {}
        countries = _countries(data, self.variables, p, self.by, dropped)
        h = _hyper(_scales(countries, K), K, p, float(self.decay), *map(float, self.lambda_prior))
        rng = random_number_generator(self.seed)
        ols = [np.linalg.lstsq(c.X, c.Y, rcond=None)[0] for c in countries]
        state = {"B": ols, "Sigma": None, "bar": np.mean([B[1:] for B in ols], axis=0),
                 "lambda": float(self.shrinkage) if self.shrinkage is not None else 1.0}
        n = int(self.draws)
        N, k = len(countries), 1 + K * p
        out_B, out_S = np.empty((n, N, k, K)), np.empty((n, N, K, K))
        out_bar, out_lam = np.empty((n, K * p, K)), np.empty(n)
        for i in range(int(self.burn) + n):
            state = _sweep(countries, state, h, rng, None if self.shrinkage is None else float(self.shrinkage))
            j = i - int(self.burn)
            if j >= 0:
                out_B[j], out_S[j] = np.stack(state["B"]), np.stack(state["Sigma"])
                out_bar[j], out_lam[j] = state["bar"], state["lambda"]
        return FittedMultiCountryBVAR(self, tuple(c.name for c in countries), countries, h, out_B, out_S, out_bar, out_lam,
                                      dropped)


@dataclass(frozen=True, eq=False)
class FittedMultiCountryBVAR:
    """The posterior draws: ``draws_B`` (draw, country, regressor, equation), ``draws_sigma``, ``draws_mean`` (the
    common mean of the slopes) and ``draws_lambda`` (the tightness)."""

    spec: MultiCountryBVAR
    countries: tuple[str, ...]
    data: list[_Country] = field(repr=False)
    hyper: _Hyper = field(repr=False)
    draws_B: np.ndarray = field(repr=False)
    draws_sigma: np.ndarray = field(repr=False)
    draws_mean: np.ndarray = field(repr=False)
    draws_lambda: np.ndarray = field(repr=False)
    dropped: Mapping[str, str] = field(default_factory=dict)  # countries left out, and why

    @property
    def params(self) -> Draws:
        """The hyperparameters' draws: the common mean of the slopes ("equation: regressor") and lambda."""
        v = list(self.spec.variables)
        names = [f"{eq}: {r}" for eq in v for r in self.regressors[1:]] + ["lambda"]
        cols = self.draws_mean.transpose(0, 2, 1).reshape(len(self.draws_mean), -1)
        return Draws(tuple(names), np.column_stack([cols, self.draws_lambda]))

    @property
    def regressors(self) -> list[str]:
        v = self.spec.variables
        return ["const"] + [f"{n}[-{l}]" for l in range(1, int(self.spec.lags) + 1) for n in v]

    def _country(self, country: str) -> int:
        if country not in self.countries:
            raise NotFoundError(f"no country {country!r}; the countries are {', '.join(self.countries)}")
        return self.countries.index(country)

    def coefficients(self, country: str | None = None) -> pd.DataFrame:
        """One country's posterior mean coefficients: rows the regressors, columns the equations (no country: the tidy
        table of ``params``, the common mean of the slopes and lambda)."""
        v = list(self.spec.variables)
        if country is None:
            d = self.params
            ci = d.interval(0.05)
            nan = np.full(len(d.names), np.nan)
            return pd.DataFrame({"term": list(d.names), "estimate": d.values, "std_error": d.se, "statistic": nan,
                                 "p_value": nan, "ci_low": ci["lower"].to_numpy(), "ci_high": ci["upper"].to_numpy()})
        i = self._country(country)
        out = pd.DataFrame(self.draws_B[:, i].mean(axis=0), index=self.regressors, columns=v)
        out.index.name = "regressor"
        return out

    def sigma(self, country: str) -> pd.DataFrame:
        i = self._country(country)
        v = list(self.spec.variables)
        return pd.DataFrame(self.draws_sigma[:, i].mean(axis=0), index=v, columns=v)

    def mean_coefficients(self) -> pd.DataFrame:
        """The common mean of the slopes (beta_bar), posterior mean."""
        return pd.DataFrame(self.draws_mean.mean(axis=0), index=self.regressors[1:], columns=list(self.spec.variables))

    def shrinkage(self, coverage: float = 0.9) -> pd.Series:
        """lambda's posterior: mean, median and the central ``coverage`` interval (fixed: that value)."""
        lam = self.draws_lambda
        lo, hi = np.quantile(lam, [(1 - coverage) / 2, (1 + coverage) / 2])
        return pd.Series({"mean": lam.mean(), "median": np.median(lam), "lower": lo, "upper": hi}, name="lambda")

    def distances(self) -> pd.Series:
        """How far each country's slopes sit from the common mean, in the prior's scale: the posterior mean of
        sqrt(sum (beta_i - beta_bar)^2 / D / number of slopes); about sqrt(lambda) for a typical country."""
        diff = (self.draws_B[:, :, 1:] - self.draws_mean[:, None]) ** 2 / self.hyper.D[None, None]
        return pd.Series(np.sqrt(diff.mean(axis=(2, 3))).mean(axis=0), index=list(self.countries), name="distance")

    def own_persistence(self) -> pd.DataFrame:
        """Each country's sum of own-lag coefficients by variable (posterior mean), beside the common mean's."""
        K, p = len(self.spec.variables), int(self.spec.lags)
        rows = {}
        for i, c in enumerate(self.countries):
            B = self.draws_B[:, i].mean(axis=0)
            rows[c] = [sum(B[1 + l * K + j, j] for l in range(p)) for j in range(K)]
        bar = self.draws_mean.mean(axis=0)
        rows["common mean"] = [sum(bar[l * K + j, j] for l in range(p)) for j in range(K)]
        return pd.DataFrame(rows, index=list(self.spec.variables)).T

    def prior_sensitivity(self, values: Sequence[float] = (0.001, 0.01, 0.1, 1.0, 10.0), draws: int | None = None) -> Table:
        """The model refitted with lambda held at each of ``values``: each country's own persistence (sum of own lags of
        the first variable) and its distance from the common mean, so that how much the prior decides is in view.
        ``draws``: per refit (default a quarter of the fit's, at least 200)."""
        n = int(draws) if draws is not None else max(200, int(self.spec.draws) // 4)
        from dataclasses import replace

        cols, rows, fits = [], [], []
        for v in values:
            spec = replace(self.spec, shrinkage=float(v), draws=n, burn=max(100, n // 2))
            fits.append(_refit(spec, self))
            cols.append(f"lambda {v:g}")
        first = self.spec.variables[0]
        for c in self.countries:
            rows.append([f.own_persistence().loc[c, first] for f in fits])
        rows.append([f.own_persistence().loc["common mean", first] for f in fits])
        est = self.own_persistence()[first].tolist()
        frame = pd.DataFrame(rows, index=[*self.countries, "common mean"], columns=cols)
        frame["estimated lambda"] = est
        return Table(list(frame.columns), frame.to_numpy().tolist(), index=list(frame.index),
                     title=f"Prior sensitivity: sum of {first}'s own lags",
                     notes=[f"lambda held at each value ({n} draws each); the last column is the fit's own "
                            f"(lambda {'estimated' if self.spec.shrinkage is None else 'fixed'}, mean {self.draws_lambda.mean():.3g})",
                            "Small lambda: one common VAR; large: each country's own"])

    def summary(self) -> Table:
        frame = self.own_persistence()
        dist = self.distances()
        frame["distance from the mean"] = dist.reindex(frame.index)
        lam = self.shrinkage()
        notes = [f"{len(self.countries)} countries, a VAR({self.spec.lags}) in {', '.join(self.spec.variables)}; "
                 f"{self.spec.draws} draws after {self.spec.burn} (seed {self.spec.seed})",
                 (f"Tightness lambda: posterior mean {lam['mean']:.4g} (90% {lam['lower']:.3g} to {lam['upper']:.3g}), "
                  "estimated" if self.spec.shrinkage is None else f"Tightness lambda fixed at {self.spec.shrinkage:g}"),
                 "Rows: each country's sum of own-lag coefficients by variable (posterior mean), and the common mean",
                 "Reduced form: pooling identifies no structural shock"]
        if self.dropped:
            notes.append("Left out: " + "; ".join(f"{k} ({v})" for k, v in self.dropped.items()))
        return Table(list(frame.columns), frame.to_numpy().tolist(), index=list(frame.index),
                     title="Multi-country BVAR (exchangeable prior)", notes=notes)

    @property
    def provenance(self) -> Any:
        return provenance(self.spec, {"method": "multi-country BVAR, exchangeable prior (Gibbs)",
                                      "countries": list(self.countries),
                                      "observations": {c.name: len(c.Y) for c in self.data},
                                      **({"left out": dict(self.dropped)} if self.dropped else {})},
                          wraps="pymetrix_mixedfreq.MultiCountryBVAR",
                          seed=self.spec.seed if isinstance(self.spec.seed, int) else None)


def _refit(spec: MultiCountryBVAR, fitted: FittedMultiCountryBVAR) -> FittedMultiCountryBVAR:
    """The same countries' data under another specification (prior_sensitivity)."""
    K, p = len(spec.variables), int(spec.lags)
    countries, h = fitted.data, fitted.hyper
    rng = random_number_generator(spec.seed)
    ols = [np.linalg.lstsq(c.X, c.Y, rcond=None)[0] for c in countries]
    state = {"B": ols, "Sigma": None, "bar": np.mean([B[1:] for B in ols], axis=0), "lambda": float(spec.shrinkage)}
    n, N, k = int(spec.draws), len(countries), 1 + K * p
    out_B, out_S = np.empty((n, N, k, K)), np.empty((n, N, K, K))
    out_bar, out_lam = np.empty((n, K * p, K)), np.empty(n)
    for i in range(int(spec.burn) + n):
        state = _sweep(countries, state, h, rng, float(spec.shrinkage))
        j = i - int(spec.burn)
        if j >= 0:
            out_B[j], out_S[j] = np.stack(state["B"]), np.stack(state["Sigma"])
            out_bar[j], out_lam[j] = state["bar"], state["lambda"]
    return FittedMultiCountryBVAR(spec, fitted.countries, countries, h, out_B, out_S, out_bar, out_lam, fitted.dropped)


def example_countries(countries: int = 6, years: int = 20, seed: int | None = 0, spread: float = 0.1) -> Dataset:
    """A simulated panel of quarterly ``gdp`` growth and ``inflation`` for ``countries`` countries (C1, C2, ...) of
    ``years`` years, each a VAR(1) whose coefficients scatter by ``spread`` around a common mean; the first two
    countries have only the last five years of data. Returns a panel Dataset (country, time)."""
    rng = random_number_generator(seed)
    A = np.array([[0.5, -0.1], [0.2, 0.6]])
    frames = []
    for i in range(countries):
        Ai = A + spread * rng.standard_normal((2, 2))
        while np.max(np.abs(np.linalg.eigvals(Ai))) >= 0.95:
            Ai = A + spread * rng.standard_normal((2, 2))
        n = 4 * years
        z = np.zeros((n + 20, 2))
        c = np.array([1.0, 0.8])
        for t in range(1, n + 20):
            z[t] = c + Ai @ z[t - 1] + rng.standard_normal(2) * [0.8, 0.5]
        z = z[20:]
        index = pd.period_range("2000Q1", periods=n, freq="Q", name="time")
        frame = pd.DataFrame({"gdp": z[:, 0], "inflation": z[:, 1]}, index=index)
        if i < 2:
            frame.iloc[: n - 20] = np.nan
        frame["country"] = f"C{i + 1}"
        frames.append(frame.reset_index())
    return Dataset.from_frame(pd.concat(frames, ignore_index=True), time="time", entity="country")
