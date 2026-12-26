"""Fragile inference: near-collinear designs, dependent restrictions and redundant instruments (QA sweep, a25).

I1. The covariance of least squares was the sandwich around (X'X)^-1, X'X formed and inverted, which squares the
design's condition number. On a full-rank design with z = x + 2e-7 v the classical, HC1 and HC3 standard errors of x
were 559,247.89, 525,587.62 and 507,982.42 against 562,491.79, 517,705.46 and 531,028.90 from statsmodels on the
well-scaled basis (1, x, (z - x) / 2e-7) mapped back to (1, x, z). They are now computed in the orthonormal basis of
X's singular value decomposition (the leverages from it too), for every covariance kind.

I2. The Wald test solved R V R' directly: a raw LinAlgError for x = 0, 2*x = 0 (redundant) and x = 0, x = 1
(inconsistent), and 247.027519 instead of 246.913498 (statsmodels' x = 0, z = 0) for the nearly redundant
x = 0, x + 2e-8 z = 0.

I3. Anderson-Rubin counted a duplicated excluded instrument, or an included regressor listed as excluded, as a second
direction: F = 0.02260249 with (2, 346) degrees of freedom instead of the one-instrument F = 0.04533563, (1, 347).
These are now refused, as the IV and GMM estimators refuse collinear instruments.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
import statsmodels.api as sm  # noqa: E402
from scipy import stats  # noqa: E402

from pymetrix import IV, OLS, Cluster, Dataset, Equation  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402
from pymetrix.estimation.covariance import covariance  # noqa: E402


def _data(frame):
    frame = pd.DataFrame(frame).copy()
    frame.index = pd.period_range("1900Q1", periods=len(frame), freq="Q")
    return Dataset.from_frame(frame)


EPS = 2e-7
TO_ORIGINAL = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, -1 / EPS], [0.0, 0.0, 1 / EPS]])  # (1, x, (z - x)/eps) -> (1, x, z)


@pytest.fixture(scope="module")
def collinear():
    rng = np.random.default_rng(81462)
    n = 170
    x, v, u = rng.normal(size=(3, n))
    z = x + EPS * v
    y = 0.4 + 1.3 * x + 0.45 * v + (0.7 + abs(x)) * u
    g = np.repeat(np.arange(17), 10)
    return {"y": y, "x": x, "z": z, "g": g, "stable": np.column_stack([np.ones(n), x, v])}


def _expected_se(ref):
    return np.sqrt(np.diag(TO_ORIGINAL @ np.asarray(ref.cov_params()) @ TO_ORIGINAL.T))


@pytest.mark.parametrize("cov, sm_cov, before", [
    ("classic", "nonrobust", 559247.89),
    ("white", "HC1", 525587.62),
    ("hc3", "HC3", 507982.42),
    ("hc0", "HC0", None),
    ("hc2", "HC2", None),
])
def test_near_collinear_standard_errors_match_a_well_scaled_basis(collinear, cov, sm_cov, before):
    c = collinear
    ref = sm.OLS(c["y"], c["stable"]).fit(cov_type=sm_cov)
    fit = Equation("y ~ x + z").fit(_data({k: c[k] for k in ("y", "x", "z")}), method=OLS(cov=cov))
    expected = _expected_se(ref)
    np.testing.assert_allclose(fit.params.se, expected, rtol=1e-6)
    if before is not None:  # the old number was off by more than 1%
        assert abs(before - expected[1]) / expected[1] > 0.005


def test_near_collinear_clustered_and_hac_match_a_well_scaled_basis(collinear):
    c = collinear
    d = _data({k: c[k] for k in ("y", "x", "z", "g")})
    fit = Equation("y ~ x + z").fit(d, method=OLS(cov=Cluster("g")))
    ref = sm.OLS(c["y"], c["stable"]).fit(cov_type="cluster", cov_kwds={"groups": c["g"]})
    np.testing.assert_allclose(fit.params.se, _expected_se(ref), rtol=1e-6)
    fit = Equation("y ~ x + z").fit(d, method=OLS(cov="hac", hac_lags=3))
    ref = sm.OLS(c["y"], c["stable"]).fit(cov_type="HAC", cov_kwds={"maxlags": 3, "use_correction": True})
    np.testing.assert_allclose(fit.params.se, _expected_se(ref), rtol=1e-6)


def test_well_conditioned_covariances_are_unchanged():
    """The orthonormal basis gives the inverted cross-product's numbers, to rounding, on an ordinary design."""
    rng = np.random.default_rng(3)
    n = 120
    X = np.column_stack([np.ones(n), rng.normal(size=(n, 3))])
    u = rng.normal(size=n) * (1 + np.abs(X[:, 1]))
    bread = np.linalg.inv(X.T @ X)
    S = (X * u[:, None]).T @ (X * u[:, None])
    h = np.einsum("ij,jk,ik->i", X, bread, X)
    S3 = (X * (u / (1 - h))[:, None]).T @ (X * (u / (1 - h))[:, None])
    old = {"classic": u @ u / (n - 4) * bread, "hc0": bread @ S @ bread, "white": n / (n - 4) * bread @ S @ bread,
           "hc3": bread @ S3 @ bread}
    for kind, expected in old.items():
        np.testing.assert_allclose(covariance(kind, X, u, n - 4), expected, rtol=1e-12, atol=0)


def test_a_singular_design_is_still_refused():
    x = np.arange(30.0)
    with pytest.raises(SpecificationError, match=r"collinear.*x.*z"):
        Equation("y ~ x + z").fit(_data({"y": x**2, "x": x, "z": 2 * x}))


@pytest.fixture(scope="module")
def simple():
    rng = np.random.default_rng(261)
    x, u = rng.normal(size=(2, 100))
    y = 1.5 * x + u
    return Equation("y ~ x").fit(_data({"x": x, "y": y})), float(sm.OLS(y, sm.add_constant(x)).fit().tvalues[1]) ** 2


@pytest.mark.parametrize("restriction", ["x = 0, 2*x = 0", "x = 0, x = 0", "x = 0, -x = 0, 3 * x = 0"])
def test_redundant_wald_restrictions_use_their_rank(simple, restriction):
    fit, reference = simple
    out = fit.wald(restriction)
    assert out.df == 1
    assert out.statistic == pytest.approx(reference, rel=1e-10)
    assert out.p_value == pytest.approx(stats.chi2.sf(reference, 1), abs=1e-12)
    assert out.details["F"] == pytest.approx(reference, rel=1e-10)


@pytest.mark.parametrize("restriction", ["x = 0, x = 1", "x = 0, 2*x = 1", "x + const = 1, x = 0, const = 0"])
def test_inconsistent_wald_restrictions_are_refused(simple, restriction):
    fit, _ = simple
    with pytest.raises(SpecificationError, match="inconsistent"):
        fit.wald(restriction)


def test_nearly_redundant_wald_matches_the_equivalent_well_scaled_null():
    rng = np.random.default_rng(261)
    x, z, u = rng.normal(size=(3, 100))
    y = 1.5 * x - 0.4 * z + u
    fit = Equation("y ~ x + z").fit(_data({"x": x, "z": z, "y": y}))
    ref = sm.OLS(y, sm.add_constant(np.column_stack([x, z]))).fit()
    expected = float(ref.wald_test("x1 = 0, x2 = 0", use_f=False, scalar=True).statistic)
    assert expected == pytest.approx(246.913498, abs=1e-6)
    out = fit.wald("x = 0, x + 0.00000002*z = 0")  # was 247.027519
    assert out.df == 2
    assert out.statistic == pytest.approx(expected, rel=1e-8)


def test_restricted_least_squares_refuses_dependent_restrictions_by_kind():
    rng = np.random.default_rng(5)
    x, z, u = rng.normal(size=(3, 80))
    d = _data({"x": x, "z": z, "y": x + z + u})
    with pytest.raises(SpecificationError, match="linearly dependent"):
        Equation("y ~ x + z").fit(d, method=OLS(restrictions="x + z = 2, 2*x + 2*z = 4"))
    with pytest.raises(SpecificationError, match="inconsistent"):
        Equation("y ~ x + z").fit(d, method=OLS(restrictions="x + z = 2, 2*x + 2*z = 3"))


def test_nearly_redundant_restricted_least_squares_matches_the_well_scaled_restrictions():
    """x = 1, x + 1e-8 z = 1 is z = 0 and x = 1: the restricted fit and its test equal those of the well-scaled pair."""
    rng = np.random.default_rng(11)
    x, z, w, u = rng.normal(size=(4, 120))
    d = _data({"x": x, "z": z, "w": w, "y": 1 + x + 0.05 * z + 0.5 * w + u})
    near = Equation("y ~ x + z + w").fit(d, method=OLS(restrictions="x = 1, x + 0.00000001*z = 1"))
    clean = Equation("y ~ x + z + w").fit(d, method=OLS(restrictions="x = 1, z = 0"))
    # before: x 1.0270 and z 0.0156 (the restrictions not met); now z is zero to the problem's own conditioning (the
    # restriction's 1e-8 scale times machine precision)
    np.testing.assert_allclose(near.params.values, clean.params.values, rtol=1e-8, atol=1e-7)
    np.testing.assert_allclose(near.params.se, clean.params.se, rtol=1e-8, atol=1e-7)
    assert near.stats["restrictions_wald"] == pytest.approx(clean.stats["restrictions_wald"], rel=1e-5)  # conditioning, as above
    # the independent reference: least squares of y - x on (1, w)
    ref = sm.OLS(d["y"].to_numpy() - x, sm.add_constant(w)).fit()
    assert near.params["w"] == pytest.approx(float(ref.params[1]), rel=1e-7)


def test_nonlinear_wald_with_a_dependent_jacobian_is_refused(simple):
    fit, _ = simple
    with pytest.raises(SpecificationError, match="dependent"):
        fit.wald("x^2 = 2.25, x^3 = 3.375")


@pytest.fixture(scope="module")
def weak():
    rng = np.random.default_rng(290)
    n = 350
    z, q, w, u, v = rng.normal(size=(5, n))
    x = 0.02 * z + 0.015 * q + 0.3 * w + 0.65 * u + v
    y = 1 + 0.8 * x + 0.4 * w + u
    return pd.DataFrame({"y": y, "x": x, "z": z, "q": q, "w": w, "duplicate": 2 * z})


@pytest.mark.parametrize("instruments, redundant", [(["z", "duplicate"], "duplicate"), (["z", "w"], "w")])
@pytest.mark.parametrize("cov", ["classic", "white"])
def test_anderson_rubin_refuses_an_instrument_without_a_direction_of_its_own(weak, instruments, redundant, cov):
    """Before: F = 0.02260249 with (2, 346) degrees of freedom, counting two directions where there is one."""
    from pymetrix.estimation.gmm import anderson_rubin, anderson_rubin_set

    with pytest.raises(SpecificationError, match=rf"rank 1 .*\['{redundant}'\].*collinear"):
        anderson_rubin(Equation("y ~ w + x"), _data(weak), "x", instruments, 0.8, cov=cov)
    with pytest.raises(SpecificationError, match="rank 1"):
        anderson_rubin_set(Equation("y ~ w + x"), _data(weak), "x", instruments, grid=[0.0, 0.8], cov=cov)


@pytest.mark.parametrize("cov, sm_cov", [("classic", "nonrobust"), ("white", "HC1")])
def test_anderson_rubin_with_the_one_valid_instrument_matches_statsmodels(weak, cov, sm_cov):
    from pymetrix.estimation.gmm import anderson_rubin

    ref = sm.OLS(weak.y - 0.8 * weak.x, sm.add_constant(weak[["w", "z"]])).fit(cov_type=sm_cov)
    out = anderson_rubin(Equation("y ~ w + x"), _data(weak), "x", ["z"], 0.8, cov=cov)
    if cov == "classic":
        expected = ref.f_test("z = 0")
        assert float(expected.fvalue) == pytest.approx(0.04533563, rel=1e-7)
        assert out.df == (1, 347)
        assert out.statistic == pytest.approx(float(expected.fvalue), rel=1e-10)
        assert out.p_value == pytest.approx(0.83151311, abs=1e-8)
    else:
        expected = ref.wald_test("z = 0", use_f=False, scalar=True)
        assert out.df == 1
        assert out.statistic == pytest.approx(float(expected.statistic), rel=1e-10)


@pytest.mark.parametrize("instruments", [["z", "duplicate"], ["z", "w"]])
def test_iv_and_gmm_refuse_the_same_instruments(weak, instruments):
    """The estimators already refuse such instrument sets, so their first-stage F and overidentification tests never
    count a redundant instrument; the Anderson-Rubin test now applies the same rule."""
    from pymetrix import GMM

    with pytest.raises(SpecificationError, match="collinear"):
        Equation("y ~ w + x").fit(_data(weak), method=IV(["x"], instruments))
    if "duplicate" in instruments:
        with pytest.raises(SpecificationError, match="collinear"):
            Equation("y ~ w + x").fit(_data(weak), method=GMM(instruments=["w", *instruments]))
    else:  # GMM lists every instrument, included ones too: w named twice is one moment, and J has 0 df
        fit = Equation("y ~ w + x").fit(_data(weak), method=GMM(instruments=["w", *instruments]))
        assert fit.extra["instruments"].columns.tolist() == ["const", "w", "z"]
        assert fit.stats["J_df"] == 0


@pytest.mark.parametrize("seed", [0, 6])
def test_a_joint_wald_test_beyond_the_covariance_rank_is_refused(seed):
    """I4 (QA recheck, 8 December). With two clusters the cluster-robust covariance of two slopes has rank one (the two
    clusters' scores sum to zero at the estimates), but the joint test of both was reported: Wald 1.07e17 with p = 0 for
    seed 0, and -4.76e16 with p = 1 for seed 6, on 2 degrees of freedom. It is now refused, naming the rank; one
    restriction, and the same test with 15 clusters, are still computed."""
    n = 150
    z, v, noise = np.random.default_rng(seed).normal(size=(3, n))

    def data(clusters):
        return Dataset.from_frame(pd.DataFrame(
            {"y": 2 + 1.4 * z - .75 * v + noise, "z": z, "v": v, "g": np.repeat(np.arange(clusters), n // clusters)},
            index=pd.period_range("1980Q1", periods=n, freq="Q")))

    two = Equation("y ~ z + v").fit(data(2), method=OLS(cov=Cluster("g")))
    with pytest.raises(SpecificationError, match="has rank 1, not 2"):
        two.wald("z=0, v=0")
    one = two.wald("z=0")
    assert one.df == 1 and np.isfinite(one.statistic) and one.statistic >= 0

    fifteen = Equation("y ~ z + v").fit(data(15), method=OLS(cov=Cluster("g")))
    full = fifteen.wald("z=0, v=0")
    b, V = fifteen.params.values[1:], fifteen.params.cov[1:, 1:]
    assert full.df == 2 and full.statistic == pytest.approx(float(b @ np.linalg.solve(V, b)), rel=1e-10)
