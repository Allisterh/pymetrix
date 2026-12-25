"""The multi-country BVAR (exchangeable prior): its Gibbs sampler by Geweke's (2004) "getting it right" test, the two
limits (lambda near zero: one common VAR; large: each country's own), more pooling for countries with short samples,
the two ways of giving the data, the prior-sensitivity report and refusals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from pymetrix import Dataset
from pymetrix.errors import DataError, NotFoundError, SpecificationError
from scipy import stats

from pymetrix_mixedfreq import MultiCountryBVAR, example_countries
from pymetrix_mixedfreq.multicountry import _Country, _hyper, _sweep

V = ["gdp", "inflation"]


@pytest.fixture(scope="module")
def panel():
    return example_countries(countries=6, years=20, seed=1)


@pytest.fixture(scope="module")
def fitted(panel):
    return MultiCountryBVAR(V, lags=1, draws=800, burn=300, seed=2).fit(panel)


def _country(y0: np.ndarray, B: np.ndarray, Sigma: np.ndarray, T: int, rng: np.random.Generator) -> _Country:
    K = len(y0)
    L = np.linalg.cholesky(Sigma)
    z = np.empty((T + 1, K))
    z[0] = y0
    for t in range(1, T + 1):
        z[t] = B[0] + B[1:].T @ z[t - 1] + L @ rng.standard_normal(K)
    X = np.column_stack([np.ones(T), z[:-1]])
    return _Country("c", z[1:], X, pd.period_range("2000", periods=T, freq="Y"))


def test_sampler_gets_it_right() -> None:
    """Geweke (2004): parameters from the prior and data from the model, against the Gibbs sweep alternated with
    drawing data given the parameters: the same distribution of the parameters, if the conditionals are right."""
    K, N, T = 2, 3, 6
    h = _hyper(np.array([1.0, 0.5]), K, 1, 1.0, 4.0, 0.6)
    h = type(h)(h.D, h.Psi, h.d, h.a, h.b, bar_var=0.09, const_var=0.25)
    rng = np.random.default_rng(5)
    y0 = np.zeros(K)

    def prior():
        lam = float(stats.invgamma.rvs(h.a, scale=h.b, random_state=rng))
        bar = rng.standard_normal((K, K)) * np.sqrt(h.bar_var)
        Bs, Ss = [], []
        for _ in range(N):
            slopes = bar + rng.standard_normal((K, K)) * np.sqrt(lam * h.D)
            const = rng.standard_normal((1, K)) * np.sqrt(h.const_var)
            Bs.append(np.vstack([const, slopes]))
            Ss.append(stats.invwishart.rvs(df=h.d, scale=h.Psi, random_state=rng).reshape(K, K))
        return {"B": Bs, "Sigma": Ss, "bar": bar, "lambda": lam}

    def g(s):
        return np.array([s["bar"][0, 0], s["bar"][1, 0], np.log(s["lambda"]), s["B"][0][1, 0], s["B"][1][0, 1],
                         np.log(s["Sigma"][2][0, 0]), s["Sigma"][0][0, 1]])

    m = 3000
    marginal = np.array([g(prior()) for _ in range(m)])
    state = prior()
    data = [_country(y0, state["B"][i], state["Sigma"][i], T, rng) for i in range(N)]
    chain = []
    for _ in range(4 * m):
        state = _sweep(data, state, h, rng, None)
        data = [_country(y0, state["B"][i], state["Sigma"][i], T, rng) for i in range(N)]
        chain.append(g(state))
    chain = np.array(chain)
    batches = chain.reshape(40, -1, chain.shape[1]).mean(axis=1)
    se = np.sqrt(marginal.var(axis=0) / m + batches.var(axis=0, ddof=1) / len(batches))
    z = (chain.mean(axis=0) - marginal.mean(axis=0)) / se
    assert np.all(np.abs(z) < 4), z


def test_the_two_limits(panel):
    pooled = MultiCountryBVAR(V, shrinkage=1e-6, draws=300, burn=100).fit(panel)
    slopes = pooled.draws_B[:, :, 1:].mean(axis=0)
    assert np.max(np.abs(slopes - slopes.mean(axis=0, keepdims=True))) < 0.01  # one common VAR
    apart = MultiCountryBVAR(V, shrinkage=1e4, draws=600, burn=100).fit(panel)
    for i, c in enumerate(apart.data):
        ols = np.linalg.lstsq(c.X, c.Y, rcond=None)[0]
        mc = apart.draws_B[:, i].std(axis=0) / np.sqrt(len(apart.draws_B)) * 6 + 0.01
        assert np.all(np.abs(apart.draws_B[:, i].mean(axis=0) - ols) < mc + 0.03)  # each country's own (OLS)


def test_short_samples_borrow_more(fitted):
    """C1 and C2 have five years, the others twenty: their estimates move further from their own least squares
    towards the common mean."""
    dist = fitted.distances()
    assert fitted.countries == ("C1", "C2", "C3", "C4", "C5", "C6")
    bar = fitted.draws_mean.mean(axis=0)
    moved = []
    for i, c in enumerate(fitted.data):
        ols = np.linalg.lstsq(c.X, c.Y, rcond=None)[0][1:]
        post = fitted.draws_B[:, i].mean(axis=0)[1:]
        moved.append(np.linalg.norm(post - ols) / max(np.linalg.norm(bar - ols), 1e-9))  # share of the way to the mean
    assert min(moved[:2]) > max(moved[2:])
    assert 0 < fitted.shrinkage()["mean"] < 1 and (dist > 0).all()
    common = fitted.mean_coefficients()
    assert common.loc["gdp[-1]", "gdp"] == pytest.approx(0.5, abs=0.15)
    assert common.loc["gdp[-1]", "inflation"] == pytest.approx(0.2, abs=0.15)
    text = str(fitted.summary())
    assert "Reduced form" in text and "common mean" in text


def test_data_as_a_dict_and_sensitivity(panel, fitted):
    frame = panel.frame
    by_country = {c: Dataset.from_frame(g.droplevel("country")) for c, g in frame.groupby(level="country")}
    again = MultiCountryBVAR(V, lags=1, draws=800, burn=300, seed=2).fit(by_country)
    assert np.array_equal(again.draws_B, fitted.draws_B)
    table = fitted.prior_sensitivity(values=(0.001, 1.0), draws=200)
    frame = table.to_frame() if hasattr(table, "to_frame") else None
    assert "Prior sensitivity" in str(table)
    assert frame is None or frame.shape == (7, 3)
    assert fitted.provenance.method["countries"] == list(fitted.countries)


def test_refusals(panel):
    with pytest.raises(SpecificationError):
        MultiCountryBVAR(V, shrinkage=0.0)
    with pytest.raises(NotFoundError):
        MultiCountryBVAR(["gdp", "nope"]).fit(panel)
    with pytest.raises(NotFoundError):
        MultiCountryBVAR(V).fit(panel).coefficients("ZZZ")
    one = Dataset.from_frame(panel.frame.loc[["C3"]].reset_index(), time="time", entity="country")
    with pytest.raises(DataError, match="two or more"):
        MultiCountryBVAR(V, draws=10, burn=0).fit(one)


def test_countries_left_out_are_reported_and_frequencies_must_agree(panel):
    """A country without a period with every variable observed is left out and named in the summary and the
    provenance (it was dropped without a word); countries at different frequencies are refused."""
    frame = panel.frame
    names = sorted(set(frame.index.get_level_values(0)))
    data = {n: Dataset.from_frame(frame.xs(n, level=0)) for n in names}
    empty = data[names[0]].frame.copy()
    empty["gdp"] = np.nan
    fit = MultiCountryBVAR(V, lags=1, draws=20, burn=5).fit({**data, names[0]: Dataset.from_frame(empty)})
    assert names[0] not in fit.countries
    assert fit.dropped == {names[0]: "no values of gdp"}
    assert any(names[0] in n and "Left out" in n for n in fit.summary().notes)
    assert fit.provenance.method["left out"] == {names[0]: "no values of gdp"}
    with pytest.raises(DataError, match="left out"):
        MultiCountryBVAR(V, lags=1, draws=20, burn=5).fit({names[0]: Dataset.from_frame(empty), names[1]: data[names[1]]})
    monthly = data[names[1]].frame.copy()
    monthly.index = pd.period_range("2000-01", periods=len(monthly), freq="M", name="time")
    with pytest.raises(SpecificationError, match="different frequencies"):
        MultiCountryBVAR(V, lags=1, draws=20, burn=5).fit({**data, names[1]: Dataset.from_frame(monthly)})
