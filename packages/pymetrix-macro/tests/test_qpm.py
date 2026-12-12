"""The quarterly projection model of Berg, Karam and Laxton (2006), ``templates.qpm``: its balanced growth path, the
signs and shapes of its responses against those the how-to guide describes, the closed-economy limit against
``gap_model``, the model written independently in the QPM toolkit's IRIS dialect (tests/fixtures/iris/qpm_bkl.model)
and read back, and filtering, forecasting and a policy scenario on data simulated from it.

BKL (2006a) is the overview (IMF WP/06/80), BKL (2006b) the how-to guide (IMF WP/06/81); page numbers are the papers'."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import Dataset, Equation, ForecastRound, Model, Scenario, read_iris, templates
from pymetrix.models import export_model
from pymetrix_macro.sweeps import scenarios

CORE_TESTS = Path(__file__).resolve().parents[3] / "tests"  # the core tests' fixtures and helpers

FIXTURE = CORE_TESTS / "fixtures" / "iris" / "qpm_bkl.model"
DOMESTIC = ("y_gap", "pi", "pi4", "rs", "rr", "rr_gap")


def _response(irf, variable: str, shock: str) -> np.ndarray:
    return irf.values[:, list(irf.responses).index(variable), list(irf.shocks).index(shock)]


@pytest.fixture(scope="module")
def qpm():
    return templates.qpm()


@pytest.fixture(scope="module")
def irf(qpm):
    return qpm.solve().irf(40)


def test_the_defaults_are_bkls_calibration_for_canada(qpm):
    """BKL (2006b), Table 1 (p. 51), Canada: the parameters of the output gap, headline inflation, policy rule and
    modified interest parity equations (oil and core inflation left out)."""
    table1 = {"beta_rrgap": 0.10, "beta_lag": 0.85, "beta_ld": 0.10, "beta_zgap": 0.05, "beta_rw": 0.25, "alpha_pild": 0.20,
              "alpha_ygap": 0.30, "alpha_z": 0.10, "gamma_pi": 2.00, "gamma_rslag": 0.50, "gamma_ygap": 0.50, "delta_z": 0.50}
    values = qpm.model.parameters.values()
    assert {k: values[k] for k in table1} == table1
    for name in table1:  # labelled and bounded, as the other templates' parameters
        spec = qpm.model.spec(name)
        assert spec.label and "BKL Table 1" in spec.label and spec.bounds[0] == 0
    assert set(qpm.shock_sd) == set(qpm.shocks) and all(sd > 0 for sd in qpm.shock_sd.values())
    assert qpm.growth and qpm.measurement.observables == ("obs_l_gdp", "obs_l_cpi", "obs_rs", "obs_l_s", "obs_y_gap_rw",
                                                          "obs_l_cpi_rw", "obs_rs_rw")


@pytest.mark.reference("templates", ref="hand derivation of the model's steady state (BKL 2006b, section II.E, p. 13)",
                       what="gaps zero, real rate at its equilibrium, inflation at target, growth rates of the levels", tol="1e-9")
def test_the_balanced_growth_path(qpm):
    """BKL (2006b), p. 13: in the steady state ygap = 0, pigap = 0, RRgap = 0 and zgap = 0. With trends: real GDP and
    potential grow at g_ss/4 a quarter (100*log), the CPI at pi_ss/4, the foreign CPI at pi_rw_ss/4 and the nominal
    exchange rate at (pi_ss - pi_rw_ss + dz_ss)/4; the risk premium is BKL's rr_bar - rr_bar_rw - dz (Appendix II.B)."""
    assert qpm.check().ok
    ss = qpm.steady_state()
    p = qpm.model.parameters.values()
    for gap in ("y_gap", "rr_gap", "z_gap", "y_gap_rw"):
        assert ss[gap] == pytest.approx(0, abs=1e-9)
    expected = {"pi": p["pi_ss"], "pi4": p["pi_ss"], "pi_tar": p["pi_ss"], "rr": p["rr_bar_ss"], "rr_bar": p["rr_bar_ss"],
                "rs": p["rr_bar_ss"] + p["pi_ss"], "g_bar": p["g_ss"], "dz_bar": p["dz_ss"], "pi_rw": p["pi_rw_ss"],
                "rr_rw": p["rr_bar_rw_ss"], "rs_rw": p["rr_bar_rw_ss"] + p["pi_rw_ss"],
                "prem": p["rr_bar_ss"] - p["rr_bar_rw_ss"] - p["dz_ss"]}
    assert {k: ss[k] for k in expected} == pytest.approx(expected, abs=1e-9)
    assert ss.growth == pytest.approx({"l_gdp": p["g_ss"] / 4, "l_gdp_bar": p["g_ss"] / 4, "l_cpi": p["pi_ss"] / 4,
                                       "l_cpi_rw": p["pi_rw_ss"] / 4, "l_s": (p["pi_ss"] - p["pi_rw_ss"]) / 4}, abs=1e-9)
    # a trend in the equilibrium real exchange rate: the real rate depreciates at dz_ss, the premium falls by as much
    trending = templates.qpm(dz_ss=1.0).steady_state()
    assert trending.growth["z"] == pytest.approx(0.25) and trending.growth["z_bar"] == pytest.approx(0.25)
    assert trending.growth["l_s"] == pytest.approx((2.0 - 2.5 + 1.0) / 4) and trending["z_gap"] == pytest.approx(0, abs=1e-9)
    assert trending["prem"] == pytest.approx(2.7 - 2.3 - 1.0) and trending["pi"] == pytest.approx(2.0)


@pytest.mark.reference("templates", ref="BKL (2006b), pp. 32-34 (Tables 7, 9 and 11) and BKL (2006a), p. 17: the responses described",
                       what="signs and shapes of the responses to policy, demand, cost-push, risk-premium and foreign demand shocks",
                       tol="signs")
def test_the_responses_have_the_shapes_bkl_describe(irf):
    rs, y, pi4 = (_response(irf, v, "e_rs") for v in ("rs", "y_gap", "pi4"))
    z = _response(irf, "z_gap", "e_rs")
    # a policy tightening (Table 7, p. 32): excess supply for about two years, core inflation troughs around the end of
    # the second year, the exchange rate appreciates on impact and depreciates later as rates are lowered below control
    assert rs[0] > 0.5 and all(y[1:6] < 0) and np.argmin(y) in range(1, 5) and all(pi4[:9] < 0) and 4 <= np.argmin(pi4) <= 9
    assert z[0] < 0 and max(z[4:10]) > 0 and min(rs[3:10]) < 0
    # a demand shock (p. 33-34, the Canadian case): inflation above target, peaking within two years; rates up; the
    # currency appreciates and works with policy to close the gap
    y, pi4, rs, z = (_response(irf, v, "e_y_gap") for v in ("y_gap", "pi4", "rs", "z_gap"))
    assert y[0] > 0 and max(pi4[:8]) > 0.2 and 2 <= np.argmax(pi4) <= 8 and rs[0] > 0 and min(z[:8]) < -1
    assert np.argmax(y < 0) <= 8  # the gap closes, overshooting as policy and the currency act
    # an exchange-rate (risk-premium) shock, a depreciation (Table 9, p. 33): inflation and output up, the policy rate
    # up, the exchange rate back to baseline by about the second year and appreciating after
    z, pi4, y, rs = (_response(irf, v, "e_z") for v in ("z_gap", "pi4", "y_gap", "rs"))
    assert z[0] > 1 and pi4[0] > 0 and max(y[:6]) > 0 and max(rs[:8]) > 0 and min(z[3:8]) < 0
    # a cost-push shock: inflation up, the policy rate up, output below potential (BKL describe no such table; the
    # textbook response: the rate rises more than inflation, so the real rate and the gap fall)
    pi, rs, rr, y = (_response(irf, v, "e_pi") for v in ("pi", "rs", "rr_gap", "y_gap"))
    assert pi[0] == pytest.approx(1.0, abs=0.05) and rs[0] > 0 and rr[0] > 0 and all(y[1:8] < 0)
    # foreign demand (Table 11, p. 34): the domestic gap follows the foreign one (the "closely correlated business
    # cycle"), with inflation and rates up
    y, pi4, rs = (_response(irf, v, "e_y_gap_rw") for v in ("y_gap", "pi4", "rs"))
    assert all(y[:5] > 0.2) and max(pi4[:10]) > 0 and max(rs[:8]) > 0
    # potential output: a level shock moves output, not the gap or inflation (BKL 2006a, p. 17)
    assert np.allclose(_response(irf, "y_gap", "e_l_gdp_bar"), 0, atol=1e-12)
    assert np.allclose(_response(irf, "pi", "e_l_gdp_bar"), 0, atol=1e-12)
    assert np.allclose(_response(irf, "l_gdp", "e_l_gdp_bar")[1:], 0.25 * 0.5 / 0.5)


def test_the_closed_economy_is_the_limit_of_the_open_one():
    """open=False drops the exchange rate and the foreign block. With the foreign weights (beta_zgap, beta_rw, alpha_z)
    exactly zero the open model has no solution to speak of: nothing then anchors the real exchange rate's level (UIP
    alone has two unit roots: indeterminacy), which is why the closed economy is its own model. As the weights go to
    zero, the open model's domestic responses go to the closed economy's, in proportion."""
    closed = templates.qpm(open=False)
    assert "z" not in closed.model.endogenous and "e_z" not in closed.shocks and "obs_l_s" not in closed.measurement.observables
    assert set(closed.shocks) == {"e_y_gap", "e_pi", "e_rs", "e_l_gdp_bar", "e_g_bar", "e_rr_bar", "e_pi_tar"}
    assert closed.check().ok
    from pymetrix.models import ModelError

    with pytest.raises(ModelError, match="not unique"):
        templates.qpm(beta_zgap=0, beta_rw=0, alpha_z=0).solve()
    a = closed.solve().irf(30)
    gaps = []
    for eps in (1e-5, 1e-7):
        b = templates.qpm(beta_zgap=0.05 * eps, beta_rw=0, alpha_z=0.1 * eps).solve().irf(30)
        gaps.append(max(np.max(np.abs(_response(a, v, s) - _response(b, v, s))) for s in closed.shocks for v in DOMESTIC))
    assert gaps[1] < 1e-5 and gaps[0] / gaps[1] == pytest.approx(100, rel=0.05)


@pytest.mark.reference("templates", ref="templates.gap_model, where the equations coincide",
                       what="impulse responses of the output gap, inflation, the policy and real rates", tol="1e-10")
def test_the_closed_economy_against_the_gap_model():
    """gap_model shares BKL's closed-economy IS curve (a1 = beta_lag, a2 = beta_ld, a3 = beta_rrgap, rr_bar =
    rr_bar_ss) and the real-rate definition; its Phillips curve and rule use quarter-on-quarter inflation and the
    current gap where BKL use year-on-year inflation four quarters ahead and the lagged gap. With gap_model's two
    equations put in qpm(open=False) (b1, b2; g1 = gamma_rslag, g2 = gamma_pi, g3 = gamma_ygap, pi_target = pi_ss),
    the two models' responses to their three shocks are the same."""
    gap = templates.gap_model()
    p = gap.model.parameters.values()
    closed = templates.qpm(open=False, beta_lag=p["a1"], beta_ld=p["a2"], beta_rrgap=p["a3"], rr_bar_ss=p["rr_bar"],
                           gamma_rslag=p["g1"], gamma_pi=p["g2"], gamma_ygap=p["g3"], pi_ss=p["pi_target"])
    swap = {"Phillips curve": Equation("pi ~ b1*pi[+1] + (1 - b1)*pi[-1] + b2*y_gap + e_pi", params=["b1", "b2"], name="Phillips curve"),
            "policy rule": Equation("rs ~ gamma_rslag*rs[-1] + (1 - gamma_rslag)*(rr_bar + pi[+1] + gamma_pi*(pi[+1] - pi_tar) "
                                    "+ gamma_ygap*y_gap) + e_rs", params=["gamma_rslag", "gamma_pi", "gamma_ygap"], name="policy rule")}
    values = {k: v for k, v in closed.model.parameters.values().items() if not k.startswith("alpha_")}
    model = Model([swap.get(e.name, e) for e in closed.model.equations], params={**values, "b1": p["b1"], "b2": p["b2"]},
                  roles=closed.model.roles)
    a = replace(closed, model=model).solve().irf(30)
    b = gap.solve().irf(30)
    names = {"y_gap": "y_gap", "pi": "pi", "rs": "i", "rr": "rr"}
    for mine, theirs in {"e_y_gap": "e_y", "e_pi": "e_pi", "e_rs": "e_i"}.items():
        for v, w in names.items():
            np.testing.assert_allclose(_response(a, v, mine), _response(b, w, theirs), rtol=0, atol=1e-10, err_msg=(v, mine))
    ss = replace(closed, model=model).steady_state()
    assert {k: ss[k] for k in ("y_gap", "pi", "rs", "rr")} == pytest.approx({"y_gap": 0, "pi": 2.0, "rs": 3.0, "rr": 1.0})


TO_FILE = {"y_gap": "L_GDP_GAP", "pi": "PIE", "pi4": "PIE4", "rs": "RS", "rr": "RR", "rr_gap": "RR_GAP", "l_gdp": "L_GDP",
           "l_gdp_bar": "L_GDP_BAR", "g_bar": "DLA_GDP_BAR", "l_cpi": "L_CPI", "pi_tar": "PIE_TAR", "rr_bar": "RR_BAR", "z": "L_Z",
           "z_bar": "L_Z_BAR", "z_gap": "L_Z_GAP", "dz_bar": "DLA_Z_BAR", "prem": "PREM", "l_s": "L_S", "y_gap_rw": "L_GDP_RW_GAP",
           "pi_rw": "PIE_RW", "l_cpi_rw": "L_CPI_RW", "rs_rw": "RS_RW", "rr_rw": "RR_RW", "rr_bar_rw": "RR_RW_BAR"}
SHOCKS_TO_FILE = {"e_y_gap": "SHK_L_GDP_GAP", "e_pi": "SHK_PIE", "e_rs": "SHK_RS", "e_z": "SHK_L_Z", "e_l_gdp_bar": "SHK_L_GDP_BAR",
                  "e_g_bar": "SHK_DLA_GDP_BAR", "e_rr_bar": "SHK_RR_BAR", "e_pi_tar": "SHK_PIE_TAR", "e_z_bar": "SHK_L_Z_BAR",
                  "e_dz_bar": "SHK_DLA_Z_BAR", "e_y_gap_rw": "SHK_L_GDP_RW_GAP", "e_pi_rw": "SHK_PIE_RW", "e_rs_rw": "SHK_RS_RW",
                  "e_rr_bar_rw": "SHK_RR_RW_BAR"}


@pytest.mark.reference("templates", "read_iris",
                       ref="the model written from BKL's equations (2006b, Appendix II) in the QPM toolkit's IRIS dialect, independently",
                       what="impulse responses of every variable to every shock, shock sizes, the growth path", tol="1e-10")
def test_the_model_written_in_the_qpm_toolkits_dialect(qpm, irf):
    """tests/fixtures/iris/qpm_bkl.model is BKL's Appendix II without oil and core inflation, written in the QPM
    toolkit's dialect with Table 1's parameter names and the identities in their level form (pi = 4 (l_cpi - l_cpi[-1]),
    pi4 = l_cpi - l_cpi[-4], z = l_s + l_cpi_rw - l_cpi); read with read_iris, it solves to the template's solution."""
    read = read_iris(FIXTURE, growth=True)
    assert "BKL quarterly projection model" in read.description and read.growth
    assert {SHOCKS_TO_FILE[s]: sd for s, sd in qpm.shock_sd.items()} == read.shock_sd
    ss, theirs = qpm.steady_state(), read.steady_state()
    assert {TO_FILE[k]: v for k, v in ss.growth.items()} == pytest.approx(theirs.growth, abs=1e-10)
    for v, w in TO_FILE.items():
        if v not in ss.undetermined:
            assert ss[v] == pytest.approx(theirs[w], abs=1e-10), v
    other = read.solve().irf(40)
    for v, w in TO_FILE.items():
        for s, t in SHOCKS_TO_FILE.items():
            np.testing.assert_allclose(_response(irf, v, s), _response(other, w, t), rtol=0, atol=1e-10, err_msg=(v, s))


def test_the_template_written_out_as_iris_reads_back_the_same(qpm, irf):
    written = export_model(qpm, "iris")
    assert written.checked and written.difference < 1e-10
    assert any("growth=True" in n for n in written.notes)
    back = read_iris(written.text, growth=True, guess=dict(qpm.guess))
    other = back.solve().irf(40)
    for v in TO_FILE:
        for s in qpm.shocks:
            np.testing.assert_allclose(_response(irf, v, s), _response(other, v, s), rtol=0, atol=1e-10, err_msg=(v, s))


def simulate(template, span=("2000Q1", "2024Q4"), seed: int = 20261203) -> tuple[pd.DataFrame, Dataset]:
    """The model's variables and its observed series over ``span``, with every shock drawn at its size."""
    rng = np.random.default_rng(seed)
    periods = pd.period_range(*span, freq="Q", name="time")
    shocks = {s: {str(p): v for p, v in zip(periods, rng.normal(0, sd, len(periods)))} for s, sd in template.shock_sd.items()}
    truth = template.solve().solve(None, span, Scenario(set=shocks, unanticipated=list(shocks))).frame.loc[span[0]:span[1]]
    observed = {m.observable: truth[m.text.split("=")[1].strip()] for m in template.measurement.measurements}
    return truth, Dataset.from_frame(pd.DataFrame(observed))


@pytest.mark.reference("templates", ref="recovery of the simulated model's variables", what="smoothed gaps against the truth",
                       tol="correlation above 0.95")
def test_filtering_forecasting_and_a_policy_scenario(qpm):
    truth, data = simulate(qpm)
    system = qpm.system()
    smoothed = system.filter(data)
    assert np.isfinite(system.loglike(data))
    for v in ("y_gap", "rr_gap", "z_gap", "pi4"):  # the unobserved gaps, from the levels
        assert np.corrcoef(smoothed[v].loc["2000Q1":"2024Q4"], truth[v])[0, 1] > 0.95, v
    for obs in data.names:  # observed without error: the fitted series are the data
        np.testing.assert_allclose(smoothed[f"{obs}_fitted"].loc["2000Q1":"2024Q4"], data[obs], atol=1e-6)
    sol = qpm.solve()
    span = ("2025Q1", "2027Q4")
    baseline = sol.solve(smoothed, span)
    gap = baseline["y_gap"].loc["2025Q1":"2027Q4"]
    assert abs(gap.iloc[-1]) < abs(smoothed["y_gap"].loc["2024Q4"]) + 0.5  # back towards potential
    # the policy scenario: a 100 basis-point surprise in 2025Q1, as BKL's Table 7; its effect is the impulse response
    tight = Scenario(shift={"e_rs": {"2025Q1": 1.0}}, unanticipated=["e_rs"])
    c = scenarios(sol, {"baseline": Scenario(), "tighter": tight}, span, data=smoothed)
    effect = c["tighter"]["y_gap"].loc["2025Q1":"2027Q4"] - c["baseline"]["y_gap"].loc["2025Q1":"2027Q4"]
    np.testing.assert_allclose(effect.to_numpy(float), _response(sol.irf(12), "y_gap", "e_rs")[:12], atol=1e-10)
    rnd = ForecastRound.from_forecast("2025Q1 QPM baseline", baseline.solved(), variables=["y_gap", "pi4", "rs", "z_gap"],
                                      data=smoothed)
    assert str(rnd.paths.index[0]) == "2025Q1" and rnd.data_end == "2024Q4"


def test_the_example_dataset_is_the_templates_simulation(qpm):
    """sample_open_economy (scripts/make_examples.py) is simulate(qpm) with GDP and the CPIs moved to start near 100."""
    _, data = simulate(qpm)
    example = Dataset.example("sample_open_economy")
    assert list(example.names) == list(data.names) and str(example.frame.index[0]) == "2000Q1" and len(example.frame) == 100
    shift = {"obs_l_gdp": 100 * np.log(100), "obs_l_cpi": 100 * np.log(100), "obs_l_cpi_rw": 100 * np.log(100)}
    for name in data.names:
        np.testing.assert_allclose(example[name].to_numpy(float), data[name].to_numpy(float) + shift.get(name, 0.0), atol=1e-4)
    assert example.variables["obs_l_s"].label == "nominal exchange rate, 100*log (domestic per foreign)"


# -- the multivariate filter's labour block (docs/design/multivariate-filter.md, section 7; section 15) ------------------

@pytest.fixture(scope="module")
def qpm_u():
    return templates.qpm(unemployment=True)


@pytest.mark.reference("templates", ref="hand derivation of the labour block's steady state and long-run Okun coefficient "
                                        "(Blagrave et al. 2015, equations 6-9)",
                       what="u = u_bar = u_ss and u_gap = 0 in the steady state; the unemployment gap's response to the output "
                            "gap held at 1, tau1/(1 - tau2)", tol="1e-9")
def test_the_labour_block_steady_state_and_okuns_law(qpm, qpm_u):
    ss = qpm_u.steady_state()
    assert ss["u"] == pytest.approx(5.0, abs=1e-9) and ss["u_bar"] == pytest.approx(5.0, abs=1e-9)
    assert ss["u_gap"] == pytest.approx(0.0, abs=1e-9) and ss["g_u_bar"] == pytest.approx(0.0, abs=1e-9)
    assert qpm_u.measurement.observables[-1] == "obs_u" and set(qpm_u.shocks) - set(qpm.shocks) == {"e_u_gap", "e_u_bar", "e_g_u_bar"}
    values = qpm_u.model.parameters.values()
    assert values["tau1"] / (1 - values["tau2"]) == pytest.approx(0.4)
    # the rest of the model is unchanged: the domestic responses are the same as without the block
    a, b = qpm.solve().irf(20), qpm_u.solve().irf(20)
    for v in DOMESTIC:
        for s in qpm.shocks:
            np.testing.assert_allclose(_response(a, v, s), _response(b, v, s), rtol=0, atol=1e-10, err_msg=(v, s))
    # Okun's law: u_gap(t) = tau2 u_gap(t-1) + tau1 y_gap(t), so the response of u to a demand shock is its recursion
    y, u = _response(b, "y_gap", "e_y_gap"), _response(b, "u", "e_y_gap")
    gap = np.zeros_like(y)
    for t in range(len(y)):
        gap[t] = values["tau2"] * (gap[t - 1] if t else 0.0) + values["tau1"] * y[t]
    np.testing.assert_allclose(u, -gap, atol=1e-10)
    assert u[0] < 0 and min(u) < u[0]  # unemployment falls, and further before it recovers


def test_the_labour_block_filters_the_nairu(qpm_u):
    truth, data = simulate(qpm_u)
    smoothed = qpm_u.system().filter(data, se=True)
    # the unemployment gap is the least well told apart (from the NAIRU's own shocks): 0.76 here, 0.89-0.91 at other seeds
    for v, least in (("y_gap", 0.95), ("u_bar", 0.95), ("u_gap", 0.7)):
        assert np.corrcoef(smoothed[v].loc["2000Q1":"2024Q4"], truth[v])[0, 1] > least, v
    np.testing.assert_allclose(smoothed["obs_u_fitted"].loc["2000Q1":"2024Q4"], data["obs_u"], atol=1e-6)
    assert (smoothed["u_bar_se"].loc["2010Q1":"2020Q4"] > 0).all()
    closed = templates.qpm(open=False, unemployment=True)
    assert closed.measurement.observables == ("obs_l_gdp", "obs_l_cpi", "obs_rs", "obs_u")


@pytest.mark.reference("templates", "read_iris", ref="the templates written out in IRIS's syntax (models/data/qpm.model, "
                                                     "qpm_unemployment.model) and read back",
                       what="impulse responses of every variable to every shock, shock sizes, the growth path", tol="1e-10")
@pytest.mark.parametrize(("name", "options"), [("qpm", {}), ("qpm_unemployment", {"unemployment": True})])
def test_the_shipped_model_files_read_back_as_the_template(name, options):
    template = templates.qpm(**options)
    path = templates.model_file(name)
    assert path.read_text(encoding="utf-8").startswith("% The quarterly projection model (QPM) of Berg, Karam and Laxton")
    read = read_iris(path, growth=True, guess=dict(template.guess))
    assert read.shock_sd == pytest.approx(template.shock_sd) and read.measurement.observables == template.measurement.observables
    assert read.steady_state().growth == pytest.approx(template.steady_state().growth, abs=1e-10)
    a, b = template.solve().irf(30), read.solve().irf(30)
    for v in template.model.endogenous:
        for s in template.shocks:
            np.testing.assert_allclose(_response(a, v, s), _response(b, v, s), rtol=0, atol=1e-10, err_msg=(v, s))


def test_the_estimated_models_filtered_variables_keep_the_templates_descriptions():
    from pymetrix import Dataset, templates

    data = Dataset.example("sample_open_economy")
    fit = templates.qpm().estimate(data, estimate=["sd_e_pi"])
    filtered = fit.filter(data, se=True)
    assert filtered.variables["y_gap"].label == "output gap, percent of potential"
    assert filtered.variables["y_gap_se"].label == "standard error of the output gap, percent of potential"
    assert filtered.variables["obs_l_gdp_fitted"].label == ""  # not a model variable: left as the filter made it
