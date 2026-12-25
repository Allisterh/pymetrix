"""Johansen tests with centred seasonal dummies and a restricted constant (case 2).

pymetrix computes these by reduced-rank regression. Three checks:
- without the options, the same code matches statsmodels' coint_johansen;
- with them, it matches R's urca::ca.jo on the Danish money data of Johansen and Juselius (1990). The numbers were
  produced with urca 1.3.4: ``ca.jo(denmark[, c("LRM", "LRY", "IBO", "IDE")], type = "trace", ecdet = "const",
  K = 2, spec = "longrun", season = 4)``, and the same with ``ecdet = "none"``. statsmodels' copy of the data is
  the same series;
- the case-2 critical values are Osterwald-Lenum's (1992) Table 1*.
"""

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")
from statsmodels.tsa.vector_ar.vecm import coint_johansen  # noqa: E402

from _replications import gallery  # noqa: E402
from pymetrix import VECM, Dataset, johansen  # noqa: E402
from pymetrix.commands import FitVECM, Johansen, Session  # noqa: E402
from pymetrix.errors import SpecificationError  # noqa: E402
from pymetrix.vecm import _reduced_rank  # noqa: E402

VARIABLES = ["lrm", "lry", "ibo", "ide"]

# urca 1.3.4 ca.jo, K = 2, season = 4; the statistics are listed from r0 = 0 up
URCA_CONST = {  # ecdet = "const": the constant restricted to the cointegrating relations
    "eigenvalues": [0.433165419496, 0.177583639403, 0.112790521526, 0.0434112996687],
    "trace": [49.14436518332, 19.05691374630, 8.69496373617, 2.35223328685],
    "maxeig": [30.08745143702, 10.36195001013, 6.34273044932, 2.35223328685],
}
URCA_NONE = {  # ecdet = "none": an unrestricted constant
    "eigenvalues": [0.41694626121331, 0.17758272515653, 0.11254796627861, 0.00722004542284],
    "trace": [45.666408092520, 17.074184302145, 6.712293209908, 0.384050512884],
}


@pytest.fixture(scope="module")
def frame():
    frame = pd.read_csv(gallery.DATA / "danish_money.csv", comment="#", index_col="quarter")
    frame.index = pd.PeriodIndex(frame.index, freq="Q")
    return frame


@pytest.fixture(scope="module")
def data(frame):
    return Dataset.from_frame(frame)


@pytest.mark.reference("johansen", ref="statsmodels coint_johansen",
                       what="pymetrix's own reduced-rank computation without seasons or restricted constant: trace, max-eig and critical values, det_order -1, 0, 1",
                       tol="1e-8")
@pytest.mark.parametrize("det_order", [-1, 0, 1])
@pytest.mark.parametrize("lags", [1, 2, 3])
def test_the_computation_matches_statsmodels_without_the_options(frame, det_order, lags):
    y = frame[VARIABLES].to_numpy()
    ref = coint_johansen(y, det_order, lags)
    ours = _reduced_rank(y, lags, det_order, 0, 0, False)
    assert np.allclose(ours.eig, np.real(ref.eig), atol=1e-10)
    assert np.allclose(ours.lr1, ref.lr1, atol=1e-8) and np.allclose(ours.lr2, ref.lr2, atol=1e-8)
    assert np.array_equal(ours.cvt, ref.cvt) and np.array_equal(ours.cvm, ref.cvm)


@pytest.mark.reference("johansen", ref="R urca 1.3.4 ca.jo (ecdet='const', season=4)",
                       what="eigenvalues, trace and max-eig statistics with a restricted constant and centred seasonal dummies",
                       tol="1e-8")
def test_restricted_constant_and_seasons_match_urca(data):
    result = johansen(data, VARIABLES, lags=1, seasons=4, restricted_constant=True)
    table = result.table.to_frame()
    assert np.allclose(result.eigenvalues, URCA_CONST["eigenvalues"], atol=1e-10)
    assert np.allclose(table["trace"], URCA_CONST["trace"], atol=1e-8)
    assert np.allclose(table["max-eig"], URCA_CONST["maxeig"], atol=1e-8)


@pytest.mark.reference("johansen", ref="R urca 1.3.4 ca.jo (ecdet='none', season=4)",
                       what="eigenvalues and trace statistics with an unrestricted constant and centred seasonal dummies",
                       tol="1e-8")
def test_seasons_with_an_unrestricted_constant_match_urca(data):
    result = data.johansen(VARIABLES, lags=1, seasons=4)
    assert np.allclose(result.eigenvalues, URCA_NONE["eigenvalues"], atol=1e-10)
    assert np.allclose(result.table.to_frame()["trace"], URCA_NONE["trace"], atol=1e-8)
    assert "4 centred seasonal dummies" in str(result)


def test_case_2_critical_values_are_osterwald_lenum_table_1_star(data):
    """Four variables: rows p - r = 4, 3, 2, 1 of Osterwald-Lenum (1992), Table 1*, at 10%, 5% and 1%."""
    table = johansen(data, VARIABLES, lags=1, restricted_constant=True).table.to_frame()
    assert table[["trace 10%", "trace 5%", "trace 1%"]].to_numpy().tolist() == [
        [49.65, 53.12, 60.16], [32.00, 34.91, 41.07], [17.85, 19.96, 24.60], [7.52, 9.24, 12.97]]
    assert table[["max-eig 10%", "max-eig 5%", "max-eig 1%"]].to_numpy().tolist() == [
        [25.56, 28.14, 33.24], [19.77, 22.00, 26.81], [13.75, 15.67, 20.20], [7.52, 9.24, 12.97]]
    assert "Osterwald-Lenum (1992), Table 1*" in str(johansen(data, VARIABLES, restricted_constant=True))


def test_the_defaults_still_go_through_statsmodels(frame, data):
    result = johansen(data, VARIABLES, lags=1)
    assert "computed by" not in result.provenance.method["settings"]
    assert np.allclose(result.table.to_frame()["trace"], coint_johansen(frame[VARIABLES].to_numpy(), 0, 1).lr1)


def test_settings_that_do_not_fit_are_refused(data):
    with pytest.raises(SpecificationError, match="det_order 0"):
        johansen(data, VARIABLES, det_order=1, restricted_constant=True)
    with pytest.raises(SpecificationError, match="seasons"):
        johansen(data, VARIABLES, seasons=1)
    many = Dataset.from_frame(pd.DataFrame(np.cumsum(np.random.default_rng(0).normal(size=(200, 12)), axis=0),
                                           columns=[f"x{i}" for i in range(12)],
                                           index=pd.period_range("1950Q1", periods=200, freq="Q")))
    with pytest.raises(SpecificationError, match="up to 11"):
        johansen(many, list(many.names), restricted_constant=True)


def test_vecm_rank_tests_can_include_the_models_terms(data):
    plain = VECM(VARIABLES, lags=1, rank="maxeig", deterministic="ci", seasons=4)
    assert "does not model 4 seasonal dummies" in str(plain.johansen(data))  # unchanged without the option
    spec = VECM(VARIABLES, lags=1, rank="maxeig", deterministic="ci", seasons=4, rank_test_terms=True)
    test = spec.johansen(data)
    assert np.allclose(test.table.to_frame()["max-eig"], URCA_CONST["maxeig"], atol=1e-8)
    assert "does not model" not in str(test)
    fitted = spec.fit(data)
    assert fitted.rank == 1
    selection = fitted.provenance.method["rank selection"]
    assert selection["terms in the test"] == {"seasons": 4, "restricted_constant": True}
    with pytest.raises(SpecificationError, match="no cointegration"):  # trace: 49.14 is below 53.12, the 5% value
        VECM(VARIABLES, lags=1, rank="trace", deterministic="ci", seasons=4, rank_test_terms=True).fit(data)


def test_the_dialogs_record_and_replay_the_options(data):
    session = Session()
    session.objects["data"] = data
    session.run(Johansen("lrm, lry, ibo, ide", trend="restricted constant", seasons=4))
    session.run(Johansen("lrm, lry, ibo, ide", name="plain"))
    session.run(FitVECM("lrm, lry, ibo, ide", rank="maxeig", deterministic="restricted constant (case 2)", seasons=4,
                        rank_test_terms=True))
    script = session.script()
    assert "data.johansen(['lrm', 'lry', 'ibo', 'ide'], seasons=4, restricted_constant=True)" in script
    assert "plain = data.johansen(['lrm', 'lry', 'ibo', 'ide'])" in script
    assert "rank_test_terms=True" in script
    ns = {"data": data}
    exec(script, ns)
    assert np.allclose(ns["johansen_result"].eigenvalues, URCA_CONST["eigenvalues"], atol=1e-10)
    assert ns["vecm"].rank == session["vecm"].rank == 1


# lags=0: Johansen's statistics by hand in base R (R 4, no packages): R0 = dY_t and R1 = Y_t-1, each demeaned for a
# constant, then the eigenvalues of S11^-1 S10 S00^-1 S01 (urca's ca.jo needs K >= 2, so it cannot be used here)
R_LAGS0 = {
    -1: {"eigenvalues": [0.299414790887, 0.175287210306, 0.148558087948, 0.016045461495],
         "trace": [39.1801833235, 19.9648621935, 9.5579774975, 0.8734815200],
         "maxeig": [19.2153211300, 10.4068846961, 8.6844959775, 0.8734815200]},
    0: {"eigenvalues": [0.423967117024, 0.242871997076, 0.161696995239, 0.008637675001],
        "trace": [54.8026742419, 25.0167855455, 9.9927463821, 0.4684605805],
        "maxeig": [29.7858886965, 15.0240391633, 9.5242858017, 0.4684605805]},
}


@pytest.mark.reference("johansen", ref="hand computation in R (Johansen 1988), lags=0",
                       what="eigenvalues, trace and max-eig with no lagged differences (the levels lagged once), det_order -1 and 0",
                       tol="1e-8")
@pytest.mark.parametrize("det_order", [-1, 0])
def test_no_lagged_differences_use_the_lagged_levels(data, det_order):
    result = johansen(data, VARIABLES, lags=0, det_order=det_order)
    table = result.table.to_frame()
    ref = R_LAGS0[det_order]
    assert np.allclose(result.eigenvalues, ref["eigenvalues"], atol=1e-10)
    assert np.allclose(table["trace"], ref["trace"], atol=1e-8) and np.allclose(table["max-eig"], ref["maxeig"], atol=1e-8)
    assert result.provenance.method["settings"]["computed by"] == "pymetrix (reduced-rank regression)"


@pytest.mark.reference("johansen", ref="statsmodels VECM log likelihoods at each rank (lags=0, deterministic='co')",
                       what="eigenvalues with no lagged differences: 2 (logL(r) - logL(r - 1)) = -T ln(1 - lambda_r)",
                       tol="1e-8")
def test_no_lagged_differences_match_the_vecm_likelihoods(frame, data):
    from statsmodels.tsa.vector_ar.vecm import VECM as SMVECM

    y = frame[VARIABLES].to_numpy()
    dy = np.diff(y, axis=0)
    T, K = dy.shape
    e = dy - dy.mean(axis=0)
    loglike = [-T / 2 * (K * np.log(2 * np.pi) + np.log(np.linalg.det(e.T @ e / T)) + K)]  # rank 0: a constant only
    loglike += [SMVECM(y, k_ar_diff=0, coint_rank=r, deterministic="co").fit().llf for r in range(1, K + 1)]
    implied = [1 - np.exp(-2 * (loglike[r] - loglike[r - 1]) / T) for r in range(1, K + 1)]
    assert np.allclose(johansen(data, VARIABLES, lags=0).eigenvalues, implied, atol=1e-8)


def test_no_lagged_differences_in_the_dialog_and_the_vecm(data):
    session = Session()
    session.objects["data"] = data
    session.run(Johansen("lrm, lry, ibo, ide", lags=0))
    assert np.allclose(session["johansen_result"].table.to_frame()["trace"], R_LAGS0[0]["trace"], atol=1e-8)
    test = VECM(VARIABLES, lags=0, rank="trace").johansen(data)
    assert np.allclose(test.table.to_frame()["trace"], R_LAGS0[0]["trace"], atol=1e-8)
    fitted = VECM(VARIABLES, lags=0, rank="trace").fit(data)
    assert fitted.rank == test.rank_trace
