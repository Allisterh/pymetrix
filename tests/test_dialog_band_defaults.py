"""The Impulse responses, Variance decomposition and Historical decomposition dialogs follow each model's own band
defaults (Draws and Coverage left empty), as the same call from Python does; steps saved before keep the bands they
had."""

import numpy as np
import pytest

from pymetrix import BVARSV, MSVAR, VAR, Dataset
from pymetrix.commands import HistoricalDecomposition, ImpulseResponse, Session, VarianceDecomposition
from pymetrix.commands.builtin import FitVAR
from pymetrix.commands.registry import from_json, to_json, upgrade
from pymetrix.commands.var_extra import FitBVARSV, FitMSVAR

pytest.importorskip("statsmodels")


@pytest.fixture(scope="module")
def session():
    s = Session()
    s.objects["data"] = Dataset.example("sample_macro").derive(dy="400*dlog(y)", dc="400*dlog(c)", di="400*dlog(i)")
    s.run(FitBVARSV("dy, dc", lags=1, draws=30, burn=20, seed=3, name="sv"))
    s.run(FitMSVAR("dy, di", lags=1, regimes=2, switching="intercept", starts=2, name="msv"))
    s.run(FitVAR("dy, dc", lags="1", name="var"))
    return s


def _same(a, b):
    np.testing.assert_allclose(a.values, b.values, rtol=1e-10, atol=1e-12)
    for x, y in ((a.lower, b.lower), (a.upper, b.upper)):
        assert (x is None) == (y is None)
        if x is not None:
            np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-12)


def test_the_band_fields_start_empty():
    for cls in (ImpulseResponse, VarianceDecomposition, HistoricalDecomposition):
        assert cls.__dataclass_fields__["coverage"].default is None
        assert cls.schema_version == 2
    assert ImpulseResponse.__dataclass_fields__["draws"].default is None


def test_a_markov_switching_var_gets_its_own_defaults(session):
    ref = MSVAR(["dy", "di"], lags=1, regimes=2, switching="intercept").fit(session["data"], starts=2)
    session.run(ImpulseResponse("msv", periods=6, name="msv_irf"))
    _same(session["msv_irf"], ref.irf(periods=6))  # no bands, as from Python (the dialog drew 500 at 0.95 before)
    assert session["msv_irf"].lower is None
    session.run(ImpulseResponse("msv", periods=6, draws=40, seed=2, name="msv_bands"))
    _same(session["msv_bands"], ref.irf(periods=6, draws=40, seed=2))  # its own coverage: 0.68
    session.run(HistoricalDecomposition("msv", draws=20, seed=1, name="msv_hd"))
    want = ref.historical_decomposition(draws=20, seed=1)
    for v in want.contributions:
        np.testing.assert_allclose(session["msv_hd"].upper[v].to_numpy(), want.upper[v].to_numpy(), rtol=1e-10, atol=1e-10)


def test_a_bvar_with_stochastic_volatility_gets_its_own_coverage(session):
    ref = BVARSV(["dy", "dc"], lags=1).fit(session["data"], draws=30, burn=20, seed=3)
    session.run(ImpulseResponse("sv", periods=6, name="sv_irf"))
    _same(session["sv_irf"], ref.irf(6))  # 0.68 bands, as from Python (0.95 before)
    session.run(VarianceDecomposition("sv", periods=6, name="sv_fevd"))
    _same(session["sv_fevd"], ref.fevd(6))
    session.run(HistoricalDecomposition("sv", name="sv_hd"))
    want = ref.historical_decomposition()
    for v in want.contributions:
        np.testing.assert_allclose(session["sv_hd"].upper[v].to_numpy(), want.upper[v].to_numpy(), rtol=1e-10, atol=1e-10)


def test_a_var_keeps_its_bootstrap_bands(session):
    session.run(ImpulseResponse("var", periods=6, seed=4, name="var_irf"))
    ref = VAR(["dy", "dc"], lags=1).fit(session["data"]).irf(6, seed=4)  # 500 draws at 0.95: its own default
    _same(session["var_irf"], ref)
    assert "var_irf = var.irf(periods=6, seed=4)" in session.script()


def test_saved_steps_keep_the_bands_they_had():
    old = {"var": "msv", "periods": 6, "name": "irf"}  # a schema-1 step that left the band fields at the dialog's
    assert upgrade("pymetrix:impulse_response", 1, old) | {} == {**old, "draws": 500, "coverage": 0.95}
    assert upgrade("pymetrix:variance_decomposition", 1, {"var": "sv"})["coverage"] == 0.68
    assert upgrade("pymetrix:historical_decomposition", 1, {"var": "sv"})["coverage"] == 0.95
    saved = to_json(ImpulseResponse("msv", draws=500, coverage=0.95))  # every field is saved, so the bands stay
    saved["version"] = 1
    step = from_json(saved)
    assert (step.draws, step.coverage) == (500, 0.95)
    new = from_json(to_json(ImpulseResponse("msv")))
    assert (new.draws, new.coverage) == (None, None)
