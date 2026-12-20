"""The Monte Carlo experiment of brief section 14: a quarterly dynamic regression with known parameters, its dependent
variable observed only as annual sums (and, in part of the sample, through a noisy quarterly indicator), estimated
five ways:

1. ``interpolate``: Chow-Lin on the regressor first, then OLS on the interpolated quarters (the common practice).
2. ``annual``: OLS on the annual data, the quarterly parameters recovered from the annual ones (rho as the fourth
   root of the annual autoregressive coefficient, beta from the long-run multiplier), an approximation.
3. ``paths``: OLS on each of the Chow-Lin simulated paths (coefficients drawn), combined by Rubin's rules.
4. ``direct``: the mixed-frequency likelihood (``MixedFrequencyRegression``), no interpolation.
5. ``joint``: the same with the indicator's measurement equation.

For each method and parameter: bias, standard deviation, RMSE and 95% interval coverage, each with its Monte Carlo
standard error, and the number of failed estimations. A few replications do not settle anything: the summary gives
the Monte Carlo standard errors so that differences can be judged against them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from pymetrix import Dataset, Table, TemporalDisaggregation
from pymetrix.errors import SpecificationError
from pymetrix.extension import random_number_generator
from scipy import stats

from ._provenance import provenance
from .regression import MixedFrequencyRegression

METHODS = ("interpolate", "annual", "paths", "direct", "joint")


def _ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    s2 = float(e @ e) / max(len(y) - X.shape[1], 1)
    return b, np.sqrt(np.diag(s2 * np.linalg.inv(X.T @ X)))


def _dynamic_ols(y: np.ndarray, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS of y on a constant, y(-1) and x: (rho, beta) and their standard errors."""
    X = np.column_stack([np.ones(len(y) - 1), y[:-1], x[1:]])
    b, se = _ols(y[1:], X)
    return b[1:], se[1:]


def simulate(rng: np.random.Generator, years: int, rho: float, beta: float, phi_x: float, sigma: float,
             noise: float, indicator_share: float, burn: int = 40) -> dict[str, np.ndarray]:
    """One history: x an AR(1) (phi_x) around 10, y(t) = 1 + rho y(t-1) + beta x(t) + e(t), e ~ N(0, sigma^2); the
    annual sums of y; an indicator z = y + v, v ~ N(0, (noise sigma)^2), observed in the last ``indicator_share`` of the
    quarters."""
    n = 4 * years
    x = np.empty(n + burn)
    y = np.empty(n + burn)
    x[0], y[0] = 10.0, (1 + beta * 10) / (1 - rho)
    for t in range(1, n + burn):
        x[t] = 10 + phi_x * (x[t - 1] - 10) + rng.standard_normal()
        y[t] = 1 + rho * y[t - 1] + beta * x[t] + sigma * rng.standard_normal()
    x, y = x[burn:], y[burn:]
    z = y + noise * sigma * rng.standard_normal(n)
    z[: int(round(n * (1 - indicator_share)))] = np.nan
    return {"x": x, "y": y, "z": z, "Y": y.reshape(years, 4).sum(1)}


def _datasets(h: dict[str, np.ndarray], years: int) -> tuple[Dataset, Dataset]:
    hi = pd.period_range("1990Q1", periods=4 * years, freq="Q", name="time")
    lo = pd.period_range("1990", periods=years, freq="Y", name="time")
    return (Dataset.from_frame(pd.DataFrame({"y": h["Y"]}, index=lo)),
            Dataset.from_frame(pd.DataFrame({"x": h["x"], "z": h["z"]}, index=hi)))


def _one(h: dict[str, np.ndarray], years: int, methods: tuple[str, ...], draws: int, seed: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    low, high = _datasets(h, years)
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    td = None
    if "interpolate" in methods or "paths" in methods:
        td = TemporalDisaggregation("y ~ x", method="chow-lin").fit(low, high)
    if "interpolate" in methods and td is not None:
        out["interpolate"] = _dynamic_ols(td.series.to_numpy(), h["x"])
    if "annual" in methods:
        X = h["x"].reshape(years, 4).sum(1)
        b, _ = _ols(h["Y"][1:], np.column_stack([np.ones(years - 1), h["Y"][:-1], X[1:]]))
        ra = b[1]
        r = np.sign(ra) * abs(ra) ** 0.25
        lr = b[2] / (1 - ra)  # the long-run effect of x on y, the same at both frequencies (sums of four quarters)
        out["annual"] = (np.array([r, lr * (1 - r)]), np.full(2, np.nan))
    if "paths" in methods and td is not None:
        paths = td.draws(draws, parameters=True, seed=seed).values
        est = np.array([_dynamic_ols(p, h["x"]) for p in paths])  # draws by (estimate, se) by 2
        mean = est[:, 0].mean(0)
        within = (est[:, 1] ** 2).mean(0)
        between = est[:, 0].var(0, ddof=1)
        out["paths"] = (mean, np.sqrt(within + (1 + 1 / draws) * between))
    for name, ind in (("direct", None), ("joint", ["z"])):
        if name in methods:
            fit = MixedFrequencyRegression("y ~ x", lags=1, indicators=ind).fit(low, high)
            out[name] = (fit.params[["rho1", "x"]].to_numpy(float), fit.bse[["rho1", "x"]].to_numpy(float))
    return out


@dataclass(frozen=True, eq=False)
class RecoveryExperiment:
    """The replications' estimates (``estimates``: replication, method, parameter, estimate, std err) and the truth;
    ``summary()`` gives bias, standard deviation, RMSE and coverage with Monte Carlo standard errors."""

    estimates: pd.DataFrame
    truth: dict[str, float]
    settings: dict[str, Any]
    failures: dict[str, int]

    @property
    def provenance(self) -> Any:
        """The design of the experiment: the true values and the settings, the seed among them."""
        seed = self.settings.get("seed")
        return provenance({"truth": self.truth}, {"method": "Monte Carlo recovery experiment", **self.settings},
                          wraps="pymetrix_mixedfreq.recovery_experiment", seed=seed if isinstance(seed, int) else None)

    def table(self) -> pd.DataFrame:
        rows = []
        z = stats.norm.ppf(0.975)
        for (method, param), g in self.estimates.groupby(["method", "parameter"], sort=False):
            est, se = g["estimate"].to_numpy(float), g["std err"].to_numpy(float)
            R = len(est)
            err = est - self.truth[param]
            sd = est.std(ddof=1) if R > 1 else np.nan
            rmse = float(np.sqrt(np.mean(err**2)))
            # the RMSE's Monte Carlo standard error by the delta method on the mean squared error
            rmse_mc = float(np.std(err**2, ddof=1) / np.sqrt(R) / (2 * rmse)) if R > 1 and rmse > 0 else np.nan
            has_se = np.isfinite(se).all()
            cover = float(np.mean(np.abs(err) <= z * se)) if has_se else np.nan
            rows.append({"method": method, "parameter": param, "replications": R, "bias": float(err.mean()),
                         "bias mc se": sd / np.sqrt(R), "sd": sd, "rmse": rmse, "rmse mc se": rmse_mc,
                         "coverage 95%": cover,
                         "coverage mc se": float(np.sqrt(cover * (1 - cover) / R)) if has_se else np.nan,
                         "failures": self.failures.get(method, 0)})
        return pd.DataFrame(rows)

    def summary(self) -> Table:
        t = self.table()
        s = self.settings
        notes = [f"{s['replications']} replications, seed {s['seed']}: {s['years']} years of quarters; rho {self.truth['rho']}, "
                 f"beta {self.truth['beta']}; x an AR(1) with {s['phi_x']}; the indicator observed in the last "
                 f"{s['indicator_share']:.0%} of the quarters with noise sd {s['noise']} x sigma",
                 "interpolate: Chow-Lin then OLS; annual: OLS on annual data, rho as the fourth root (an approximation, no "
                 "standard errors); paths: OLS on Chow-Lin draws, Rubin's rules; direct: the mixed-frequency likelihood; "
                 "joint: with the indicator's measurement equation",
                 "Judge differences against the Monte Carlo standard errors; a few hundred replications are a minimum"]
        cols = [c for c in t.columns if c not in ("method", "parameter")]
        return Table(cols, t[cols].to_numpy().tolist(), index=[f"{m}: {p}" for m, p in zip(t["method"], t["parameter"])],
                     title="Parameter recovery from annual data", notes=notes)


def recovery_experiment(replications: int = 200, years: int = 30, rho: float = 0.6, beta: float = 0.5, phi_x: float = 0.8,
                        sigma: float = 1.0, noise: float = 0.5, indicator_share: float = 0.5, draws: int = 20,
                        methods: tuple[str, ...] = METHODS, seed: int = 0) -> RecoveryExperiment:
    """Run the experiment: ``replications`` histories of ``years`` years, each estimated by ``methods``. Each
    replication has its own seed from ``seed`` (a SeedSequence spawn), so a replication can be rerun alone; a method
    that fails on a replication is counted, not hidden."""
    unknown = [m for m in methods if m not in METHODS]
    if unknown:
        raise SpecificationError(f"methods are among {', '.join(METHODS)}, not {unknown[0]!r}")
    if int(replications) < 2:
        raise SpecificationError("replications is 2 or more")
    if years < 8:
        raise SpecificationError("years is 8 or more")
    seeds = np.random.SeedSequence(seed).spawn(int(replications))
    rows: list[dict[str, Any]] = []
    failures = {m: 0 for m in methods}
    for r, ss in enumerate(seeds):
        rng = random_number_generator(ss)
        h = simulate(rng, years, rho, beta, phi_x, sigma, noise, indicator_share)
        for m in methods:
            try:
                est, se = _one(h, years, (m,), draws, int(ss.generate_state(1)[0]))[m]
            except (SpecificationError, np.linalg.LinAlgError, ValueError):
                failures[m] += 1
                continue
            if not np.all(np.isfinite(est)):
                failures[m] += 1
                continue
            for param, e, s in zip(("rho", "beta"), est, se):
                rows.append({"replication": r, "method": m, "parameter": param, "estimate": float(e), "std err": float(s)})
    settings = {"replications": int(replications), "years": years, "phi_x": phi_x, "sigma": sigma, "noise": noise,
                "indicator_share": indicator_share, "draws": draws, "seed": seed}
    return RecoveryExperiment(pd.DataFrame(rows), {"rho": rho, "beta": beta}, settings, failures)


def example_data(years: int = 25, seed: int | None = 0) -> tuple[Dataset, Dataset]:
    """Simulated data for trying the estimators: ``annual`` (consumption ``cons``, annual sums) and ``quarterly``
    (``income``, a random walk with drift; ``remit``, remittances, an AR(1); ``retail``, a noisy indicator of quarterly
    consumption observed in the last half of the sample). Quarterly consumption error-corrects towards 0.8 x income:
    d(cons) = 0.3 d(income) + 0.1 d(remit) - 0.25 (cons[-1] - 0.8 income[-1] - 5) + e.

        annual, quarterly = example_data()
    """
    rng = random_number_generator(seed)
    n = 4 * years
    income = 100 + np.cumsum(0.5 + rng.standard_normal(n))
    remit = np.empty(n)
    remit[0] = 10.0
    for t in range(1, n):
        remit[t] = 10 + 0.7 * (remit[t - 1] - 10) + 0.5 * rng.standard_normal()
    cons = np.empty(n)
    cons[0] = 5 + 0.8 * income[0]
    for t in range(1, n):
        gap = cons[t - 1] - 0.8 * income[t - 1] - 5
        cons[t] = cons[t - 1] + 0.3 * (income[t] - income[t - 1]) + 0.1 * (remit[t] - remit[t - 1]) - 0.25 * gap \
            + 0.5 * rng.standard_normal()
    retail = cons + 0.3 * rng.standard_normal(n)
    retail[: n // 2] = np.nan
    hi = pd.period_range("2000Q1", periods=n, freq="Q", name="time")
    lo = pd.period_range("2000", periods=years, freq="Y", name="time")
    annual = Dataset.from_frame(pd.DataFrame({"cons": cons.reshape(years, 4).sum(1)}, index=lo))
    quarterly = Dataset.from_frame(pd.DataFrame({"income": income, "remit": remit, "retail": retail}, index=hi))
    return annual, quarterly
