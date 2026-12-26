"""The quarterly multivariate filter, ``templates.mvf(variant="quarterly")``: the model of Benes, Clinton, Garcia-Saltos,
Johnson, Laxton, Manchev and Matheson (2010, IMF Working Paper 10/285; "Benes", page numbers the paper's). Its defaults
against the paper's Tables 1 and 3; the properties the paper states (the labour share's effect of the NAIRU on potential
output, hysteresis); the steady-state prior; validation check 3 of docs/design/multivariate-filter.md, section 9, in
kind on data simulated at the paper's US posterior modes (the filter's bands, the posterior mode, and Table 4's revision
test against the HP filter), and on the paper's own US data where a user supplies them; the model file in IRIS's
syntax; and the Template model dialog's option. ``Posterior.smoothed``, bands with parameter uncertainty, is checked on
the annual template."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pymetrix import HP, Dataset, Scenario, read_iris, real_time, templates
from pymetrix.errors import SpecificationError

# Benes Table 3 (p. 25): the priors (mode, dispersion) and the posterior modes for the United States, 1967Q1-2010Q2
TABLE_3 = {  # name -> (prior mode, prior dispersion, posterior mode)
    "g_ss": (2.140, 0.300, 2.143), "u_ss": (5.800, 0.300, 5.801), "theta": (0.700, 0.030, 0.700), "beta": (0.400, 0.300, 0.176),
    "omega": (0.500, 0.300, 0.265), "phi1": (0.800, 0.150, 0.729), "phi2": (0.300, 0.150, 0.241), "kappa1": (0.100, 0.600, 0.353),
    "kappa2": (1.500, 1.500, 1.421), "omega_u": (3.000, 1.500, 2.796), "lambda_": (2.000, 3.000, 2.078),
    "alpha": (0.900, 0.150, 0.895), "tau": (0.100, 0.150, 0.113), "delta": (0.500, 0.150, 0.496), "rho1": (0.800, 0.150, 0.821),
    "rho2": (5.000, 3.000, 5.145),
    "sd_e_pi4": (0.500, 0.300, 0.556), "sd_e_u_gap": (0.500, 0.300, 0.199), "sd_e_c_gap": (0.400, 0.300, 0.484),
    "sd_e_u_bar": (0.100, 0.150, 0.079), "sd_e_g_u_bar": (0.100, 0.150, 0.087), "sd_e_l_gdp_bar": (0.250, 0.100, 0.218),
    "sd_e_g_bar": (1.000, 0.300, 0.925), "sd_e_c_bar": (0.250, 0.150, 0.290), "sd_e_g_c_bar": (0.075, 0.030, 0.076),
    "sd_e_pi4_lte": (0.300, 0.300, 0.081), "sd_e_y_gap": (1.000, 0.300, 0.892),
}
POSTERIOR = {k: v[2] for k, v in TABLE_3.items() if not k.startswith("sd_")}
POSTERIOR_SD = {k[3:]: v[2] for k, v in TABLE_3.items() if k.startswith("sd_")}


@pytest.fixture(scope="module")
def benes():
    """The template at Benes's US posterior modes (Table 3)."""
    return templates.mvf(variant="quarterly", shock_sd=POSTERIOR_SD, **POSTERIOR)


def simulate(template, quarters: int = 174, seed: int = 20261208) -> tuple[pd.DataFrame, Dataset]:
    """The model's variables and its observed series (not the known constant) over ``quarters`` from 1967Q1, the start
    of Benes's US sample (174 quarters: to 2010Q2), every shock drawn at its size."""
    rng = np.random.default_rng(seed)
    periods = pd.period_range("1967Q1", periods=quarters, freq="Q", name="time")
    span = (str(periods[0]), str(periods[-1]))
    shocks = {s: {str(p): v for p, v in zip(periods, rng.normal(0, sd, quarters))} for s, sd in template.shock_sd.items()}
    truth = template.solve().solve(None, span, Scenario(set=shocks, unanticipated=list(shocks))).frame.loc[span[0]:span[1]]
    known = template.measurement.constants
    observed = {m.observable: truth[m.text.split("=")[1].strip()] for m in template.measurement.measurements if m.observable not in known}
    return truth, Dataset.from_frame(pd.DataFrame(observed))


def test_the_defaults_are_benes_priors_for_the_united_states():
    """Table 1 (p. 23): the US steady states and labour share; Table 3 (p. 25): every prior's mode and dispersion, the
    dispersion the normal prior's standard deviation (the appendix's p = 1, pp. 19-20). Every parameter and shock size
    of Table 3 is estimated, as the paper estimates them."""
    q = templates.mvf(variant="quarterly")
    values = q.model.parameters.values()
    for name, (mode, dispersion, _) in TABLE_3.items():
        value = q.shock_sd[name[3:]] if name.startswith("sd_") else values[name]
        prior = q.model.spec(name).prior
        assert value == pytest.approx(mode) and (prior.mean, prior.sd) == pytest.approx((mode, dispersion)), name
    assert set(q.estimated) == set(TABLE_3) and q.growth
    assert q.measurement.observables == ("obs_l_gdp", "obs_pi4", "obs_u", "obs_c", "prior_g_bar")
    assert q.measurement.constants == {"prior_g_bar": 0.0} and q.measurement.errors == {"prior_g_bar": 1.0}
    assert q.model.spec("lambda_").bounds == (0, 100)  # the NAIRU reverts to u_ss: 1 - lambda_/100 between 0 and 1
    assert "Benes" in q.description and "quarterly" in q.description


def test_the_balanced_growth_path():
    """Gaps zero; potential output and GDP grow by g_ss/4 a quarter (100*log); the NAIRU at u_ss; inflation and its
    long-term expectations equal, at a level the model leaves open (a unit root), as is capacity utilisation's."""
    q = templates.mvf(variant="quarterly", g_ss=2.4, u_ss=6.1)
    assert q.check().ok
    ss = q.steady_state()
    assert {k: ss[k] for k in ("y_gap", "u_gap", "c_gap", "g_u_bar", "g_c_bar", "dl_gdp_bar_dev")} == pytest.approx(dict.fromkeys(
        ("y_gap", "u_gap", "c_gap", "g_u_bar", "g_c_bar", "dl_gdp_bar_dev"), 0.0), abs=1e-9)
    assert {k: ss[k] for k in ("g_bar", "u_bar", "u")} == pytest.approx({"g_bar": 2.4, "u_bar": 6.1, "u": 6.1}, abs=1e-9)
    assert ss.growth == pytest.approx({"l_gdp": 0.6, "l_gdp_bar": 0.6}, abs=1e-9)
    assert {"pi4", "pi4_lte", "c", "c_bar"} <= set(ss.undetermined)


def test_what_the_paper_says_the_equations_do(benes):
    """p. 9: a permanent rise of one point in the NAIRU lowers potential output by theta per cent in the quarter and by
    1 per cent once the 19-quarter term has run (the capital stock adjusting), with GDP's gap unmoved. p. 9 and Ball
    (2009): hysteresis, a positive output gap lowers the NAIRU. Eq. 14: inflation above long-term expectations closes
    the gap."""
    permanent = templates.mvf(variant="quarterly", **{**POSTERIOR, "lambda_": 0.0, "omega_u": 0.0})
    irf = permanent.solve().irf(30, shock_sd={"e_u_bar": 1.0})
    names, s = list(irf.responses), list(irf.shocks).index("e_u_bar")
    potential = irf.values[:, names.index("l_gdp_bar"), s]
    assert irf.values[:, names.index("u_bar"), s] == pytest.approx(np.ones(31), abs=1e-10)
    assert potential[0] == pytest.approx(-0.7, abs=1e-10)  # theta
    assert np.diff(potential[:20]) == pytest.approx(np.full(19, -0.3 / 19), abs=1e-10)  # (1 - theta)/19 a quarter
    assert potential[19:] == pytest.approx(np.full(12, -1.0), abs=1e-10) and np.abs(irf.values[:, names.index("y_gap"), s]).max() < 1e-12
    irf = benes.solve().irf(12)
    names = list(irf.responses)
    demand, inflation = list(irf.shocks).index("e_y_gap"), list(irf.shocks).index("e_pi4")
    assert irf.values[1:, names.index("u_bar"), demand].max() < 0  # hysteresis: the NAIRU falls after a positive gap
    assert irf.values[1:, names.index("y_gap"), inflation].max() < 0  # inflation above expectations: a negative gap
    assert irf.values[0, names.index("c_gap"), demand] == pytest.approx(1.421 * irf.values[0, names.index("y_gap"), demand])


def test_the_blocks_and_the_steady_state_prior():
    """capacity=False, expectations=True, inflation=False and unemployment=False change the observed series; the
    steady-state prior's error (ss_prior_sd) holds the smoothed potential growth near g_ss: the tighter, the nearer;
    ss_prior_sd=None leaves equation 15 out."""
    assert templates.mvf(variant="quarterly", capacity=False).measurement.observables == ("obs_l_gdp", "obs_pi4", "obs_u", "prior_g_bar")
    assert templates.mvf(variant="quarterly", expectations=True).measurement.observables[-2:] == ("obs_pi4_lte", "prior_g_bar")
    assert templates.mvf(variant="quarterly", ss_prior_sd=None).measurement.observables == ("obs_l_gdp", "obs_pi4", "obs_u", "obs_c")
    output = templates.mvf(variant="quarterly", inflation=False, unemployment=False, capacity=False, ss_prior_sd=None)
    assert set(output.model.endogenous) == {"l_gdp", "l_gdp_bar", "g_bar", "y_gap"} and set(output.estimated) == {
        "g_ss", "tau", "rho1", "sd_e_y_gap", "sd_e_l_gdp_bar", "sd_e_g_bar"}
    with pytest.raises(SpecificationError, match="inflation=True"):
        templates.mvf(variant="quarterly", inflation=False, expectations=True)
    truth, data = simulate(templates.mvf(variant="quarterly", **POSTERIOR, shock_sd=POSTERIOR_SD), seed=7)
    spread = {}
    for sd in (None, 1.0, 0.1):
        q = templates.mvf(variant="quarterly", ss_prior_sd=sd, shock_sd=POSTERIOR_SD, **POSTERIOR)
        smoothed = q.system().filter(data)  # the data hold no prior_g_bar: it is known
        spread[sd] = float(np.std(smoothed["dl_gdp_bar"].to_numpy(float)[1:] - POSTERIOR["g_ss"]))
    assert spread[0.1] < spread[1.0] < spread[None], spread


@pytest.mark.reference("templates", ref="the smoother's own variances at Benes's US posterior modes (Table 3; 40 simulated "
                                        "samples of 174 quarters)",
                       what="share of quarters in which the truth is within 1.645 standard errors of the smoothed gap, "
                            "potential output, the NAIRU and equilibrium capacity utilisation", tol="0.86 to 0.94 (90% nominal)")
def test_the_standard_errors_cover_the_truth(benes):
    """At the parameters the data were simulated from, the 90% bands of filter(..., se=True) cover the truth about 90% of
    the time (89.2%, 89.2%, 90.0% and 89.3% when written), as for the annual template (check 2). Without the steady-state prior: it is a belief about potential
    growth added to the data, not part of the process that made them, so with it the bands are not meant to cover."""
    system = templates.mvf(variant="quarterly", ss_prior_sd=None, shock_sd=POSTERIOR_SD, **POSTERIOR).system()
    hits: dict[str, list[np.ndarray]] = {v: [] for v in ("y_gap", "l_gdp_bar", "u_bar", "c_bar")}
    for r in range(40):
        truth, data = simulate(benes, seed=300 + r)
        smoothed = system.filter(data, se=True)
        for v, h in hits.items():
            h.append(np.abs(smoothed[v].to_numpy(float) - truth[v].to_numpy(float)) <= 1.645 * smoothed[f"{v}_se"].to_numpy(float))
    coverage = {v: float(np.mean(h)) for v, h in hits.items()}
    assert all(0.86 <= c <= 0.94 for c in coverage.values()), coverage


@pytest.mark.reference("templates", ref="Benes et al. (2010), Table 4 (p. 26): end-point mean absolute revision 0.365 for the "
                                        "MVF, 1.242 for HP (lambda 1600), US data",
                       what="the same quasi-real-time test on data simulated at their US posterior modes (Table 3): ends "
                            "1980Q1-2010Q2, the MVF at those values and HP(1600) on 100*log GDP, three samples",
                       tol="the MVF's mean absolute revision below HP's in every sample, and below 0.75 of it on average")
def test_check_3_in_kind_revisions_against_hp(benes):
    """docs/design/multivariate-filter.md, section 9, check 3, Table 4's revision test, in kind: the paper's US data need
    their Consensus Economics expectations (proprietary), so here the data are simulated from the model at the paper's
    posterior modes. As in the paper (section III.C.2, p. 13, footnote 12), each end's estimate is from the same data cut
    at that end (quasi-real time), with the parameters held. Written: MVF 0.71, 0.85, 0.83 against HP 1.09, 1.96, 1.93
    (the paper: 0.365 against 1.242)."""
    ratios = []
    for seed in (1, 2, 3):
        _, data = simulate(benes, seed=seed)
        mvf = real_time(benes, data, ("1980Q1", "2010Q2"))
        hp = real_time(HP(1600), data, ("1980Q1", "2010Q2"), variable="obs_l_gdp")
        mae = {k: float(np.mean(np.abs(r.final - r.real))) for k, r in (("mvf", mvf), ("hp", hp))}
        assert mae["mvf"] < mae["hp"], (seed, mae)
        ratios.append(mae["mvf"] / mae["hp"])
    assert np.mean(ratios) < 0.75, ratios


@pytest.mark.slow  # about a minute: one estimation of 27 parameters
def test_check_3_in_kind_the_posterior_mode(benes):
    """Check 3's estimation step, in kind: from Table 3's priors, on one sample of US length simulated at Table 3's
    posterior modes, the posterior mode is found (the paper's regularised maximum likelihood: the log posterior there at
    least as high as at the truth) and the smoothed gap at it follows the true one."""
    truth, data = simulate(benes, seed=11)
    fit = templates.mvf(variant="quarterly").estimate(data)
    assert fit.method == "posterior mode" and fit.provenance.converged and set(fit.params.names) == set(TABLE_3)
    at_truth = [POSTERIOR[n] if n in POSTERIOR else POSTERIOR_SD[n[3:]] for n in fit.params.names]
    assert fit.log_posterior(np.asarray(fit.params.values, float)) >= fit.log_posterior(np.asarray(at_truth, float))
    smoothed = fit.system.filter(data)
    assert np.corrcoef(smoothed["y_gap"].to_numpy(float), truth["y_gap"].to_numpy(float))[0, 1] > 0.6  # 0.72 when written


# the paper's public US series, made by scripts/make_benes_us.py; PYMETRIX_BENES_US names another CSV of the same form
BENES_DATA = os.environ.get("PYMETRIX_BENES_US") or str(Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "benes_us_2010.csv")


@pytest.mark.reference("templates", ref="Benes et al. (2010): the US output gap in the text (pp. 14-16) and Table 4 (p. 26)",
                       what="the smoothed gap, NAIRU and Table 4's revision test at the paper's posterior modes, on the "
                            "public US series as of December 2010, long-term expectations unobserved",
                       tol="gap troughs within 1 (2001) and 1.5 (2009) points; NAIRU's 2001 trough within 0.75; MAE below HP's")
def test_check_3_on_the_papers_us_data(benes):
    """docs/design/multivariate-filter.md, section 9, check 3, on the paper's data (tests/fixtures/benes_us_2010.csv,
    made once by scripts/make_benes_us.py; pymetrix downloads nothing in its tests). The CSV has a column ``time``
    (quarters, 1967Q1 to 2010Q2) and the observed series made from ALFRED's vintages of 6 December 2010 (Table 2,
    p. 24): ``obs_l_gdp`` = 100*log(GDPC1), ``obs_pi4`` = the year-on-year percentage change of CPILFESL (quarterly
    averages), ``obs_u`` = UNRATE and ``obs_c`` = CUMFNS (quarterly averages; its earliest vintage in ALFRED, May 2014). Long-term inflation expectations are left out (Consensus Economics',
    proprietary; decision 2), so the results are compared with the paper's in kind: the US gap's troughs, about -1.5 in
    2001 and about -5 in 2009 (pp. 14-15), the NAIRU's trough of about 5 in 2001 (p. 16), and Table 4's revision test
    (the MVF's mean absolute end-point revision 0.365 against HP's 1.242), from 1980Q1."""
    frame = pd.read_csv(BENES_DATA)
    frame.index = pd.PeriodIndex(frame.pop("time"), freq="Q", name="time")
    data = Dataset.from_frame(frame.loc["1967Q1":"2010Q2", ["obs_l_gdp", "obs_pi4", "obs_u", "obs_c"]])
    growth = 400 * np.diff(data.frame["obs_l_gdp"].to_numpy(float)) / 100
    q = templates.mvf(variant="quarterly", ss_prior_sd=float(np.std(growth, ddof=1)) / 3, shock_sd=POSTERIOR_SD, **POSTERIOR)
    smoothed = q.system().filter(data).frame
    assert smoothed.loc["2001Q1":"2002Q4", "y_gap"].min() == pytest.approx(-1.5, abs=1.0)
    assert smoothed.loc["2008Q3":"2010Q2", "y_gap"].min() == pytest.approx(-5.0, abs=1.5)
    assert smoothed.loc["2000Q1":"2002Q4", "u_bar"].min() == pytest.approx(5.0, abs=0.75)
    mvf = real_time(q, data, ("1980Q1", "2010Q2"))
    hp = real_time(HP(1600), data, ("1980Q1", "2010Q2"), variable="obs_l_gdp")
    assert float(np.mean(np.abs(mvf.final - mvf.real))) < float(np.mean(np.abs(hp.final - hp.real)))


TO_FILE = {"l_gdp": "L_GDP", "l_gdp_bar": "L_GDP_BAR", "y_gap": "L_GDP_GAP", "g_bar": "G", "pi4": "PIE4", "pi4_lte": "PIE4_LTE",
           "u": "UNR", "u_bar": "UNR_BAR", "u_gap": "UNR_GAP", "g_u_bar": "G_UNR_BAR", "c": "CU", "c_bar": "CU_BAR", "c_gap": "CU_GAP",
           "g_c_bar": "G_CU_BAR"}
SHOCKS_TO_FILE = {"e_y_gap": "RES_Y", "e_l_gdp_bar": "RES_LGDP_BAR", "e_g_bar": "RES_G", "e_pi4": "RES_PIE4",
                  "e_pi4_lte": "RES_PIE4_LTE", "e_u_gap": "RES_UNR_GAP", "e_u_bar": "RES_UNR_BAR", "e_g_u_bar": "RES_G_UNR_BAR",
                  "e_c_gap": "RES_CU_GAP", "e_c_bar": "RES_CU_BAR", "e_g_c_bar": "RES_G_CU_BAR"}
OBS_TO_FILE = {"obs_l_gdp": "OBS_L_GDP", "obs_pi4": "OBS_PIE4", "obs_u": "OBS_UNR", "obs_c": "OBS_CU", "obs_pi4_lte": "OBS_PIE4_LTE"}


@pytest.mark.reference("templates", "read_iris", ref="the model written from Benes's equations 1-15 in IRIS's syntax "
                                                     "(pymetrix_macro/data/mvf_quarterly.model)",
                       what="impulse responses of every variable to every shock, shock sizes, the growth path, the smoothed "
                            "variables and their variances on simulated data", tol="1e-10 (responses), 1e-8 (smoothed), 1e-7 (variances)")
def test_the_model_file_reads_back_as_the_template():
    """mvf_quarterly.model is the same model, with the long-term expectations observed and the steady-state prior as a
    measurement equation whose data are SS_G in every quarter (the template knows it, as potential growth less g_ss
    observed as 0)."""
    q = templates.mvf(variant="quarterly", expectations=True)
    read = read_iris(templates.model_file("mvf_quarterly"), growth=True)
    assert "Benes" in read.description and read.growth
    assert {SHOCKS_TO_FILE[s]: sd for s, sd in q.shock_sd.items()} == read.shock_sd
    assert read.measurement.errors == {"OBS_DLGDP_BAR_SS": 1.0}
    mine, theirs = q.steady_state(), read.steady_state()
    assert {TO_FILE[k]: v for k, v in mine.growth.items()} == pytest.approx(theirs.growth, abs=1e-10)
    a, b = q.solve().irf(30), read.solve().irf(30)
    for v, w in TO_FILE.items():
        for s, t in SHOCKS_TO_FILE.items():
            np.testing.assert_allclose(a.values[:, list(a.responses).index(v), list(a.shocks).index(s)],
                                       b.values[:, list(b.responses).index(w), list(b.shocks).index(t)], rtol=0, atol=1e-10)
    _, data = simulate(q, 120)
    renamed = data.frame.rename(columns=OBS_TO_FILE).assign(OBS_DLGDP_BAR_SS=2.14)
    one, other = q.system().filter(data, se=True), read.system().filter(Dataset.from_frame(renamed), se=True)
    for v, w in TO_FILE.items():
        if v in ("pi4", "pi4_lte", "c", "c_bar"):  # levels undetermined in the steady state: different starting guesses
            continue
        np.testing.assert_allclose(one[v].to_numpy(float), other[w].to_numpy(float), rtol=0, atol=1e-8, err_msg=v)
        np.testing.assert_allclose(one[f"{v}_se"].to_numpy(float) ** 2, other[f"{w}_se"].to_numpy(float) ** 2, rtol=0, atol=1e-7,
                                   err_msg=v)  # variances: the square roots of rounding errors near zero differ by more


def test_in_the_template_model_dialog():
    from pymetrix.commands import LoadTemplate, Session

    s = Session()
    s.run(LoadTemplate("mvf_quarterly", params="capacity=0, expectations=1, g_ss=2.5", name="q"))
    made = s.objects["q"]
    assert made.measurement.observables == ("obs_l_gdp", "obs_pi4", "obs_u", "obs_pi4_lte", "prior_g_bar")
    assert made.model.parameters.values()["g_ss"] == 2.5
    assert "templates.mvf(variant='quarterly', g_ss=2.5, capacity=False, expectations=True)" in s.history[-1].command.to_code()
    s.run(LoadTemplate("mvf", params="consensus=1", name="a"))
    assert s.objects["a"].measurement.observables[-1] == "obs_pi_c1"
    assert "templates.mvf(consensus='both')" in s.history[-1].command.to_code()


def test_smoothed_bands_with_parameter_uncertainty():
    """Posterior.smoothed: at posterior draws, the smoothed variables' normal distributions pooled. With one draw the band
    is the smoother's own (the normal quantiles of its standard error); with filter_uncertainty=False and every draw
    the same, it has no width; with many draws it is wider than the filter's band at the mode, and the same in two
    processes as in one."""
    from scipy import stats

    m = templates.mvf()
    _, data = _annual(m)
    fit = m.estimate(data)
    post = fit.mcmc(draws=300, chains=1, burn=300, seed=2)
    one = post.smoothed(draws=1, coverage=0.9, variables=["y_gap"]).frame
    at = post._subsample(1)[0]
    filtered = fit.evaluate(at)[2].filter(data, se=True).frame
    z = stats.norm.ppf(0.95)
    np.testing.assert_allclose(one["y_gap_lo90"].to_numpy(float), (filtered["y_gap"] - z * filtered["y_gap_se"]).to_numpy(float), atol=1e-8)
    np.testing.assert_allclose(one["y_gap"].to_numpy(float), filtered["y_gap"].to_numpy(float), atol=1e-8)
    flat = post.smoothed(draws=1, coverage=0.9, variables=["y_gap"], filter_uncertainty=False).frame
    assert np.allclose(flat["y_gap_lo90"], flat["y_gap_hi90"])
    bands = post.smoothed(draws=40, variables=["y_gap", "u_bar"])
    assert list(bands.frame.columns[:7]) == ["y_gap", "y_gap_lo30", "y_gap_hi30", "y_gap_lo60", "y_gap_hi60", "y_gap_lo90", "y_gap_hi90"]
    lows = bands.frame[["y_gap_lo30", "y_gap_lo60", "y_gap_lo90"]].to_numpy(float)
    assert (np.diff(lows, axis=1) <= 1e-12).all() and (bands.frame["y_gap_hi90"] > bands.frame["y_gap_lo90"]).all()
    mode = fit.system.filter(data, se=True).frame
    assert (bands.frame["y_gap_hi90"] - bands.frame["y_gap_lo90"]).mean() > (2 * z * mode["y_gap_se"]).mean()
    again = post.smoothed(draws=40, variables=["y_gap", "u_bar"], workers=2)
    np.testing.assert_allclose(again.frame.to_numpy(float), bands.frame.to_numpy(float), rtol=0, atol=1e-12)
    with pytest.raises(SpecificationError, match="not variables"):
        post.smoothed(variables=["gap"])
    with pytest.raises(SpecificationError, match="between 0 and 1"):
        post.smoothed(coverage=90)


def _annual(template) -> tuple[pd.DataFrame, Dataset]:
    rng = np.random.default_rng(3)
    periods = pd.period_range("1980", periods=40, freq="Y", name="time")
    span = (str(periods[0]), str(periods[-1]))
    shocks = {s: {str(p): v for p, v in zip(periods, rng.normal(0, sd, 40))} for s, sd in template.shock_sd.items()}
    truth = template.solve().solve(None, span, Scenario(set=shocks, unanticipated=list(shocks))).frame.loc[span[0]:span[1]]
    return truth, Dataset.from_frame(pd.DataFrame({"obs_l_gdp": truth["l_gdp"], "obs_pi": truth["pi"], "obs_u": truth["u"]}))
