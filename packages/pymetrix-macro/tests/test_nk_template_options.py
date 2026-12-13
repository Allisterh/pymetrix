"""The new_keynesian template's options for taking it to data: the output gap observed (observe_gap) and AR(1) demand and
cost-push shocks (rho_d, rho_u). The defaults are unchanged; the responses with AR(1) shocks match the closed form of
the method of undetermined coefficients; the dialog selects them and the script records them."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import templates

pytestmark = pytest.mark.macro


def test_the_defaults_are_unchanged():
    nk = templates.new_keynesian()
    assert [m.observable for m in nk.measurement.measurements] == ["infl", "rate", "growth"]
    assert set(nk.model.params) == {"sigma", "beta", "kappa", "rho", "phi_pi", "phi_y"}
    assert dict(nk.measurement.params) == {"pi_ss": 2.0, "r_ss": 1.0, "g": 2.0}


@pytest.mark.parametrize("rho_u", [0.0, 0.5, 0.9])
def test_an_ar1_cost_push_shock_has_the_closed_form_responses(rho_u):
    """With no smoothing (rho = 0) the solution is y = a u, pi = b u (u the cost-push shifter), where by undetermined
    coefficients a = rho_u a - (phi_pi b + phi_y a - rho_u b)/sigma and b = beta rho_u b + kappa a + 1 (Galí 2015,
    chapter 5): two linear equations, solved here by hand."""
    sigma, beta, kappa, phi_pi, phi_y = 1.0, 0.99, 0.3, 1.5, 0.125
    nk = templates.new_keynesian(sigma=sigma, beta=beta, kappa=kappa, rho=0.0, phi_pi=phi_pi, phi_y=phi_y, rho_u=rho_u)
    A = np.array([[1 - rho_u + phi_y / sigma, (phi_pi - rho_u) / sigma], [-kappa, 1 - beta * rho_u]])
    a, b = np.linalg.solve(A, [0.0, 1.0])
    irf = nk.solve().irf(6, shock_sd={"epi": 1.0}, shocks=["epi"]).to_frame()
    decay = rho_u ** np.arange(7)
    assert np.allclose(irf["u <- epi"].to_numpy(), decay)
    assert np.allclose(irf["y <- epi"].to_numpy(), a * decay) and np.allclose(irf["pi <- epi"].to_numpy(), b * decay)


def test_the_gap_observed_and_persistent_shocks_from_the_dialog():
    from pymetrix.commands import LoadTemplate, Session

    s = Session()
    s.run(LoadTemplate("new_keynesian", params="observe_gap=1, gap_ss=-0.5, rho_d=0.6, rho_u=0.7", name="nk",
                       sources="gap_ss: the gap's mean\nrho_u: an assumption"))
    nk = s["nk"]
    assert [m.observable for m in nk.measurement.measurements] == ["infl", "rate", "gap"]
    assert dict(nk.measurement.params) == {"pi_ss": 2.0, "r_ss": 1.0, "gap_ss": -0.5}
    assert nk.model.params["rho_d"] == 0.6 and nk.model.params["rho_u"] == 0.7
    assert nk.sources == {"gap_ss": "the gap's mean", "rho_u": "an assumption"}  # a measurement constant has a source
    script = s.script()
    assert "observe_gap=True" in script and "rho_u=0.7" in script
    irf = nk.solve().irf(4, shock_sd={"ey": 1.0}, shocks=["ey"]).to_frame()
    assert np.allclose(irf["d <- ey"].to_numpy(), 0.6 ** np.arange(5))  # the demand shifter: AR(1)
    from pymetrix import Dataset

    simulated = nk.solve().simulate(40, nk.shock_sd, seed=1)
    simulated.index = pd.period_range("2000Q1", periods=40, freq="Q", name="time")
    observed = nk.measurement.apply(Dataset.from_frame(simulated)).frame
    assert np.allclose(observed["gap"].to_numpy(), -0.5 + simulated["y"].to_numpy())  # the gap is the model's y
