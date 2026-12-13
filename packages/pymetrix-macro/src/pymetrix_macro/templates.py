"""Template models: small, standard models to learn from, check and copy.

    from pymetrix.models import templates
    nk = templates.new_keynesian()               # three equations: output gap, inflation, policy rate
    nk.check()                                   # steady state and Blanchard-Kahn
    solution = nk.solve()                        # decision rules, impulse responses, simulations
    system = nk.system()                         # state-space form, with the template's measurement equations
    system.filter(data)                          # the unobserved variables, from data
    templates.new_keynesian(phi=1.2).model       # change a parameter; .model is an ordinary Model to edit

Templates are examples, not classes to inherit: each is a ``Model`` of ordinary equations with calibrated
parameters, the shocks, their sizes, a starting guess for the steady state, and measurement equations that
link the model to the kind of data it is usually fitted to. Copy the equations to start a model of your own.

- ``new_keynesian``: the textbook three-equation model (Galí 2015, chapter 3), variables in percent
  deviations from the steady state, quarterly. Observed: annualised inflation, the policy rate, GDP growth
  (``observe_gap=True``: the output gap instead); ``rho_d`` and ``rho_u`` make the demand and cost-push shocks AR(1).
- ``rbc``: the stochastic growth model with log utility, full depreciation of the time endowment and a
  technology shock (King, Plosser and Rebelo 1988), as in the Dynare examples. Variables in levels.
- ``gap_model``: a small semi-structural model of the kind used in central banks' quarterly projection
  systems (Berg, Karam and Laxton 2006): output gap, inflation with forward- and backward-looking terms, a
  policy rule, and the real interest rate. Observed: inflation and the policy rate; the output gap is
  unobserved, which is what the Kalman filter estimates.
- ``qpm``: the quarterly projection model of Berg, Karam and Laxton (2006) for a small open economy, as in the
  IMF's forecasting and policy analysis systems: IS curve, Phillips curve, uncovered interest parity and a
  forward-looking policy rule in gaps, the trends behind them (potential output and growth, the equilibrium real
  interest rate and real exchange rate, the inflation target) and a foreign block. Real GDP, the CPI and the nominal
  exchange rate are levels (100*log) on a balanced growth path (``Template.growth``), observed as they are, with the
  foreign output gap, CPI and interest rate and the policy rate. ``qpm(open=False)``: the closed economy.

    q = templates.qpm()                          # BKL's calibration for Canada (their how-to guide, Table 1)
    q = templates.qpm(unemployment=True)         # with the multivariate filter's labour block: Okun's law, a NAIRU
    q.steady_state().growth                      # 100*log GDP grows by g_ss/4 a quarter, the CPI by pi_ss/4
    smoothed = q.system().filter(data)           # gaps and trends from the levels
    q.solve().solve(smoothed, ("2025Q1", "2027Q4"), Scenario(shift={"e_rs": {"2025Q1": 1.0}}))   # a policy scenario

The QPM's equations, with BKL's (how-to guide, IMF WP/06/81; the overview is WP/06/80, equations 1-5), in percent
(levels 100*log, rates and inflation a year):

    IS (eq. 1; App. II.A):  y_gap = beta_ld y_gap[+1] + beta_lag y_gap[-1] - beta_rrgap rr_gap[-1] + beta_zgap z_gap[-1]
                                    + beta_rw y_gap_rw + e_y_gap
    Phillips (eq. 2):       pi = alpha_pild pi4[+4] + (1 - alpha_pild) pi4[-1] + alpha_ygap y_gap[-1]
                                 + alpha_z (z - z[-1] - dz_bar/4) + e_pi
    UIP (eqs. 3-4):         z = delta_z z[+1] + (1 - delta_z)(z[-1] + dz_bar/2) - (rr - rr_rw - prem)/4 + e_z
    policy rule (eq. 5):    rs = gamma_rslag rs[-1] + (1 - gamma_rslag)(rr_bar + pi4 + gamma_pi (pi4[+4] - pi_tar[+4])
                                 + gamma_ygap y_gap) + e_rs
    premium (App. II.B):    prem = 4 (z_bar - z_bar[+1]) + rr_bar - rr_bar_rw
    potential (App. II.B):  4 (l_gdp_bar - l_gdp_bar[-1]) = g_bar + e_l_gdp_bar; g_bar, rr_bar, pi_tar: AR(1) to their
                            steady states; z_bar = z_bar[-1] + dz_bar/4 + e_z_bar, dz_bar AR(1)
    identities (App. II.C): l_gdp = l_gdp_bar + y_gap, rr = rs - pi[+1], pi = 4 (l_cpi - l_cpi[-1]), pi4 = l_cpi - l_cpi[-4],
                            z = l_s + l_cpi_rw - l_cpi, rr_gap = rr - rr_bar, z_gap = z - z_bar
    foreign: y_gap_rw, pi_rw, rs_rw and rr_bar_rw AR(1); rr_rw = rs_rw - pi_rw[+1]

The terms in dz_bar keep the path balanced when the equilibrium real exchange rate trends (BKL's footnote 16 notes the
issue); with ``dz_ss = 0`` and no trend shock they vanish and the equations are BKL's. BKL's Appendix II has the
equilibrium real exchange rate stationary around a constant; here it is a random walk with drift, as in later QPMs.

``qpm(unemployment=True)`` adds the multivariate filter's labour block (Blagrave et al.'s equations 6-9 below, a
quarter at a time) and observes the unemployment rate, so the filtered gap answers to unemployment as the MVF's does.
Both models ship in IRIS's syntax, ``model_file("qpm")`` and ``model_file("qpm_unemployment")``.

- ``mvf``: a multivariate filter for potential output, the annual model of Blagrave, Garcia-Saltos, Laxton and Zhang
  (2015, IMF Working Paper 15/79): potential output with level and growth shocks, an output gap that must also explain
  CPI inflation (a Phillips curve) and the unemployment rate (Okun's law around a time-varying NAIRU). Observed: real
  GDP (100*log), CPI inflation and the unemployment rate, annual. ``variant="quarterly"``: the quarterly model of
  Benes et al. (2010, below), with capacity utilisation and hysteresis. The same models, written in IRIS's syntax,
  ship as ``model_file("mvf_annual")`` and ``model_file("mvf_quarterly")``.

    m = templates.mvf(g_ss=1.8, u_ss=7.0)                # Blagrave's priors; Table B2's shock sizes, advanced economies
    fit = m.estimate(data)                               # the posterior mode (their regularised maximum likelihood)
    gap = fit.system.filter(data, se=True)               # y_gap and y_gap_se, l_gdp_bar, g_bar, u_bar ...
    bands = fit.mcmc(draws=5000).smoothed()              # bands with parameter uncertainty too
    q = templates.mvf(variant="quarterly")               # Benes et al.'s priors for the United States

Blagrave et al.'s equations (section III, equations 1-9, pp. 6-8), in percent (levels 100*log; growth, inflation and
unemployment in percent a year):

    (1)  y_gap = l_gdp - l_gdp_bar                                     the output gap
    (2)  l_gdp_bar = l_gdp_bar[-1] + g_bar + e_l_gdp_bar                potential output: level shocks
    (3)  g_bar = theta g_ss + (1 - theta) g_bar[-1] + e_g_bar           potential growth, back to g_ss
    (4)  y_gap = phi y_gap[-1] + e_y_gap                                demand shocks
    (5)  pi = lambda_ pi[+1] + (1 - lambda_) pi[-1] + beta y_gap + e_pi  the Phillips curve
    (6)  u_bar = tau4 u_ss + (1 - tau4) u_bar[-1] + g_u_bar + e_u_bar   the NAIRU
    (7)  g_u_bar = (1 - tau3) g_u_bar[-1] + e_g_u_bar                   the NAIRU's trend
    (8)  u_gap = tau2 u_gap[-1] + tau1 y_gap + e_u_gap                  Okun's law
    (9)  u_gap = u_bar - u                                              the unemployment gap

``inflation=False`` drops (5) and ``unemployment=False`` (6)-(9), the steps of their Figure 2. With both dropped,
``theta=0``, ``phi=0`` and no level shock, (1)-(4) are the Hodrick-Prescott filter's state-space form, its lambda the
ratio of the gap's shock variance to the growth shock's. Their equations 10-11, consensus forecasts of growth (the
year and the five after it) and inflation (the year and the next) as observations of the model's expectations then,
each with an estimated error, come with ``consensus="growth"``, ``"inflation"`` or ``"both"``, from series the user
supplies (``obs_growth_c0`` ... ``obs_growth_c5``, ``obs_pi_c0``, ``obs_pi_c1``): Consensus Economics' forecasts are
proprietary, and pymetrix neither ships nor downloads them.

    (10) obs_pi_c<j> = E_t pi(t+j) + error, j = 0, 1;   (11) obs_growth_c<j> = E_t growth(t+j) + error, j = 0, ..., 5

``mvf(variant="quarterly")``: the quarterly model of Benes, Clinton, Garcia-Saltos, Johnson, Laxton, Manchev and
Matheson (2010, IMF Working Paper 10/285), with capacity utilisation, hysteresis in the NAIRU and their steady-state
prior. Its equations (section II, equations 1-15, pp. 6-12), in percent (levels 100*log, growth rates a year):

    (1)-(3) y_gap = l_gdp - l_gdp_bar;  u_gap = u_bar - u;  c_gap = c - c_bar
    (4)  pi4 = pi4[-1] + beta y_gap + omega (y_gap - y_gap[-1]) + e_pi4               core inflation, year on year
    (5)  u_gap = phi1 u_gap[-1] + phi2 y_gap + e_u_gap                                dynamic Okun's law
    (6)  c_gap = kappa1 c_gap[-1] + kappa2 y_gap + e_c_gap                            capacity utilisation
    (7)  u_bar = u_bar[-1] + g_u_bar - omega_u/100 y_gap[-1] - lambda_/100 (u_bar[-1] - u_ss) + e_u_bar   hysteresis
    (8)  g_u_bar = (1 - alpha) g_u_bar[-1] + e_g_u_bar
    (9)  l_gdp_bar = l_gdp_bar[-1] - theta (u_bar - u_bar[-1]) - (1 - theta)(u_bar[-1] - u_bar[-20])/19 + g_bar/4 + e_l_gdp_bar
    (10) g_bar = tau g_ss + (1 - tau) g_bar[-1] + e_g_bar
    (11)-(12) c_bar = c_bar[-1] + g_c_bar + e_c_bar;  g_c_bar = (1 - delta) g_c_bar[-1] + e_g_c_bar
    (13) pi4_lte = pi4_lte[-1] + e_pi4_lte                                            long-term inflation expectations
    (14) y_gap = rho1 y_gap[-1] - rho2/100 (pi4[-1] - pi4_lte[-1]) + e_y_gap
    (15) 4 (l_gdp_bar - l_gdp_bar[-1]) = g_ss + error                                 the steady-state prior

The paper writes the speed limit in (4) as capital omega and the hysteresis in (7) as small omega: here ``omega`` and
``omega_u``. Observed: ``obs_l_gdp``, ``obs_pi4``, ``obs_u``, ``obs_c`` and, with ``expectations=True``, ``obs_pi4_lte``
(the paper's are Consensus Economics', so a series the user supplies; without it the expectations are unobserved).
(15) is the observed series ``prior_g_bar``, potential growth less ``g_ss``, known to be 0 in every quarter
(``MeasurementMap(..., constants=)``), with the error ``ss_prior_sd``. The defaults are the paper's priors for the
United States (Table 3, p. 25; Table 1's steady states, p. 23), and every parameter and shock size is estimated, with
normal priors truncated to the bounds, their dispersions the priors' standard deviations, as the paper's regularised
maximum likelihood (appendix, pp. 19-20). ``model_file("mvf_quarterly")`` is the same model in IRIS's syntax.
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from pymetrix.extension import api
from pymetrix.errors import SpecificationError
from pymetrix.estimation import Equation
from pymetrix.metadata import Param, Role
from .measurement import MeasurementMap
from pymetrix import Model
from pymetrix.extension import (Template, regimes_within as _within)  # noqa: F401 - the class is the core's (pymetrix.models.template_base)

__all__ = ["Template", "gap_model", "model_file", "mvf", "new_keynesian", "qpm", "rbc"]


def _bounded(name: str, low: float, high: float) -> Param:
    return Param(name, bounds=(low, high))


@api("pymetrix:templates.new_keynesian")
def new_keynesian(sigma: float = 1.0, beta: float = 0.99, kappa: float = 0.1, rho: float = 0.8, phi_pi: float = 1.5,
                  phi_y: float = 0.5, pi_ss: float = 2.0, r_ss: float = 1.0, growth: float = 2.0,
                  shock_sd: Mapping[str, float] | None = None, lower_bound: float | None = None,
                  rho_d: float | None = None, rho_u: float | None = None, observe_gap: bool = False,
                  gap_ss: float = 0.0) -> Template:
    """The three-equation New Keynesian model. ``phi_pi`` above one satisfies the Taylor principle;
    below one the solution is not unique (``check()`` says so). ``lower_bound`` (percent a year, e.g. 0) puts an
    effective lower bound on the policy rate: ``i ~ max(rule, i_floor)``, solved by ``occbin``. ``rho_d`` (0 to 1)
    makes the demand shock persistent: ey moves a demand shifter ``d ~ rho_d*d[-1] + ey`` that enters the IS curve
    in its place (a fall in the natural rate of interest that lasts, as in Eggertsson and Woodford 2003); without it,
    ey is serially uncorrelated. ``rho_u`` does the same for the cost-push shock: epi moves ``u ~ rho_u*u[-1] + epi``
    in the Phillips curve (Galí 2015, chapter 5's AR(1) cost-push shock). With both, the disturbances are AR(1) as in
    Smets and Wouters (2007). ``observe_gap=True`` observes the output gap itself, ``gap = gap_ss + y`` (percent of
    potential, such as 100*log(GDPC1/GDPPOT) with the CBO's potential), in place of GDP growth."""
    params = {"sigma": sigma, "beta": beta, "kappa": kappa, "rho": rho, "phi_pi": phi_pi, "phi_y": phi_y}
    rule = "rho*i[-1] + (1 - rho)*(phi_pi*pi + phi_y*y) + ei"
    policy_params: list[Any] = [_bounded("rho", 0, 1), "phi_pi", "phi_y"]
    if lower_bound is not None:  # the annual rate r_ss + pi_ss + 4 i is at least lower_bound
        params["i_floor"] = (lower_bound - r_ss - pi_ss) / 4
        rule = f"max({rule}, i_floor)"
        policy_params.append("i_floor")
    demand = []
    if rho_d is not None:  # a persistent demand shifter in place of the serially uncorrelated shock
        params["rho_d"] = rho_d
        demand = [Equation("d ~ rho_d*d[-1] + ey", params=[_bounded("rho_d", 0, 1)], name="demand")]
    cost_push = []
    if rho_u is not None:  # a persistent cost-push shifter in place of the serially uncorrelated shock
        params["rho_u"] = rho_u
        cost_push = [Equation("u ~ rho_u*u[-1] + epi", params=[_bounded("rho_u", 0, 1)], name="cost_push")]
    model = Model([
        Equation(f"y ~ y[+1] - (1/sigma)*(i - pi[+1]) + {'d' if demand else 'ey'}", params=[_bounded("sigma", 0, 1e9)], name="IS"),
        Equation(f"pi ~ beta*pi[+1] + kappa*y + {'u' if cost_push else 'epi'}",
                 params=[_bounded("beta", 0, 1), _bounded("kappa", 0, 1e9)], name="Phillips"),
        Equation(f"i ~ {rule}", params=policy_params, name="policy"),
        *demand,
        *cost_push,
    ], params=params, roles={"ey": Role.SHOCK, "epi": Role.SHOCK, "ei": Role.SHOCK})
    if observe_gap:  # the output gap observed, in place of GDP growth
        output, output_params = "gap = gap_ss + y", {"gap_ss": gap_ss}
        output_units, output_labels = {"gap": "percent of potential"}, {"gap": "output gap"}
    else:
        output, output_params = "growth = g + 4*(y - y[-1])", {"g": growth}
        output_units, output_labels = {"growth": "percent a year"}, {"growth": "GDP growth"}
    measurement = MeasurementMap(
        ["infl = pi_ss + 4*pi", "rate = r_ss + pi_ss + 4*i", output],
        params={"pi_ss": pi_ss, "r_ss": r_ss, **output_params},
        units={"infl": "percent a year", "rate": "percent a year", **output_units},
        labels={"infl": "inflation", "rate": "policy interest rate", **output_labels},
    )
    return Template("new_keynesian", model, ("ey", "epi", "ei"), dict(shock_sd or {"ey": 0.5, "epi": 0.3, "ei": 0.2}), measurement,
                    description="Output gap, inflation and the policy rate in percent deviations; quarterly.")


@api("pymetrix:templates.rbc")
def rbc(alpha: float = 0.33, beta: float = 0.99, delta: float = 0.025, shock_sd: Mapping[str, float] | None = None) -> Template:
    """The stochastic growth model: consumption, capital (end of period) and output, with a technology shock."""
    model = Model([
        Equation("c ~ c[+1] / (beta*(1 + alpha*k^(alpha - 1) - delta))", params=["alpha", "beta", "delta"], name="Euler"),
        Equation("y ~ exp(e)*k[-1]^alpha", params=["alpha"], name="production"),
        Equation("k ~ y + (1 - delta)*k[-1] - c", params=["delta"], name="capital"),
    ], params={"alpha": alpha, "beta": beta, "delta": delta}, roles={"e": Role.SHOCK})
    k = ((1 / beta - 1 + delta) / alpha) ** (1 / (alpha - 1))
    guess = {"k": k, "y": k**alpha, "c": k**alpha - delta * k}
    measurement = MeasurementMap(["log_y = log(y)", "log_c = log(c)"], labels={"log_y": "log output", "log_c": "log consumption"})
    return Template("rbc", model, ("e",), dict(shock_sd or {"e": 0.01}), measurement, guess,
                    description="Consumption, capital and output in levels, with a technology shock.")


@api("pymetrix:templates.gap_model")
def gap_model(a1: float = 0.75, a2: float = 0.1, a3: float = 0.1, b1: float = 0.25, b2: float = 0.2, g1: float = 0.7,
              g2: float = 1.5, g3: float = 0.5, rr_bar: float = 1.0, pi_target: float = 2.0,
              shock_sd: Mapping[str, float] | None = None) -> Template:
    """A small semi-structural projection model: output gap, inflation (percent a year), policy rate, real rate."""
    params = {"a1": a1, "a2": a2, "a3": a3, "b1": b1, "b2": b2, "g1": g1, "g2": g2, "g3": g3, "rr_bar": rr_bar, "pi_target": pi_target}
    model = Model([
        Equation("y_gap ~ a1*y_gap[-1] + a2*y_gap[+1] - a3*(rr[-1] - rr_bar) + e_y", params=["a1", "a2", "a3", "rr_bar"], name="aggregate demand"),
        Equation("pi ~ b1*pi[+1] + (1 - b1)*pi[-1] + b2*y_gap + e_pi", params=["b1", "b2"], name="Phillips"),
        Equation("i ~ g1*i[-1] + (1 - g1)*(rr_bar + pi[+1] + g2*(pi[+1] - pi_target) + g3*y_gap) + e_i",
                 params=["g1", "g2", "g3", "rr_bar", "pi_target"], name="policy"),
        Equation("rr = i - pi[+1]", name="real rate"),
    ], params=params, roles={"e_y": Role.SHOCK, "e_pi": Role.SHOCK, "e_i": Role.SHOCK})
    measurement = MeasurementMap(["infl = pi", "rate = i"], errors={"infl": 0.1},
                                 labels={"infl": "inflation, percent a year", "rate": "policy interest rate"})
    guess = {"y_gap": 0.0, "pi": pi_target, "i": rr_bar + pi_target, "rr": rr_bar}
    return Template("gap_model", model, ("e_y", "e_pi", "e_i"), dict(shock_sd or {"e_y": 0.5, "e_pi": 0.6, "e_i": 0.3}),
                    measurement, guess, description="Output gap (unobserved), inflation, policy rate and real rate.")


# The QPM's parameters: name -> (bounds, description). "BKL" is Berg, Karam and Laxton (2006b), the how-to guide, whose
# Table 1 (p. 51) gives the behavioural values for Canada; the steady-state values are close to the end of its baseline
# (Table 3, p. 52: Canadian inflation 2, GDP growth about 3, short rate 4.7; US inflation 2.5, short rate 4.8). The
# persistence of the trends and the foreign block, and the shock sizes, are pymetrix's: BKL publish none.
_QPM_PARAMS: dict[str, tuple[tuple[float, float], str]] = {
    "beta_ld": ((0, 1), "IS curve: lead of the output gap (BKL Table 1: 0.10)"),
    "beta_lag": ((0, 1), "IS curve: lag of the output gap (BKL Table 1: 0.85)"),
    "beta_rrgap": ((0, 1e9), "IS curve: lagged real interest-rate gap (BKL Table 1: 0.10)"),
    "beta_zgap": ((0, 1e9), "IS curve: lagged real exchange-rate gap (BKL Table 1: 0.05)"),
    "beta_rw": ((0, 1e9), "IS curve: foreign output gap (BKL Table 1: 0.25)"),
    "alpha_pild": ((0, 1), "Phillips curve: weight on year-on-year inflation four quarters ahead (BKL Table 1: 0.20)"),
    "alpha_ygap": ((0, 1e9), "Phillips curve: lagged output gap (BKL Table 1: 0.30)"),
    "alpha_z": ((0, 1e9), "Phillips curve: change in the real exchange rate, imported inflation (BKL Table 1: 0.10)"),
    "delta_z": ((0, 1), "UIP: weight on the model-consistent expected exchange rate (BKL Table 1: 0.50)"),
    "gamma_rslag": ((0, 1), "policy rule: lagged policy rate (BKL Table 1: 0.50)"),
    "gamma_pi": ((0, 1e9), "policy rule: inflation gap four quarters ahead, year on year (BKL Table 1: 2.0)"),
    "gamma_ygap": ((0, 1e9), "policy rule: output gap (BKL Table 1: 0.50)"),
    "pi_ss": ((-1e9, 1e9), "inflation target in the steady state, percent a year"),
    "g_ss": ((-1e9, 1e9), "potential output growth in the steady state, percent a year"),
    "rr_bar_ss": ((-1e9, 1e9), "equilibrium real interest rate in the steady state, percent a year"),
    "dz_ss": ((-1e9, 1e9), "trend real depreciation in the steady state, percent a year"),
    "rho_g": ((0, 1), "persistence of potential output growth"),
    "rho_rr_bar": ((0, 1), "persistence of the equilibrium real interest rate"),
    "rho_pi_tar": ((0, 1), "persistence of the inflation target"),
    "rho_dz_bar": ((0, 1), "persistence of the trend in the equilibrium real exchange rate"),
    "rho_y_rw": ((0, 1), "persistence of the foreign output gap (as BKL Table 2's lag of the US gap, 0.85)"),
    "rho_pi_rw": ((0, 1), "persistence of foreign inflation"),
    "rho_rs_rw": ((0, 1), "persistence of the foreign interest rate"),
    "rho_rr_bar_rw": ((0, 1), "persistence of the foreign equilibrium real interest rate"),
    "pi_rw_ss": ((-1e9, 1e9), "foreign inflation in the steady state, percent a year"),
    "rr_bar_rw_ss": ((-1e9, 1e9), "foreign equilibrium real interest rate in the steady state, percent a year"),
    "tau1": ((0, 1e9), "Okun's law: output gap (Blagrave eq. 8, quarterly; pymetrix's 0.10, a long-run Okun coefficient of 0.4)"),
    "tau2": ((0, 1), "Okun's law: persistence of the unemployment gap (Blagrave eq. 8, quarterly; pymetrix's 0.75)"),
    "tau3": ((0, 1), "NAIRU trend: speed back to zero (Blagrave eq. 7, quarterly; their annual 0.1 is about 0.025 a quarter)"),
    "tau4": ((0, 1), "NAIRU: speed back to u_ss (Blagrave eq. 6, quarterly; their annual 0.1 is about 0.025 a quarter)"),
    "u_ss": ((-1e9, 1e9), "NAIRU in the steady state, percent"),
}
_QPM_UNEMPLOYMENT = ("tau1", "tau2", "tau3", "tau4", "u_ss")
_QPM_OPEN_ONLY = ("beta_zgap", "beta_rw", "alpha_z", "delta_z", "dz_ss", "rho_dz_bar", "rho_y_rw", "rho_pi_rw", "rho_rs_rw",
                  "rho_rr_bar_rw", "pi_rw_ss", "rr_bar_rw_ss")
_QPM_SHOCKS = {  # shock -> (standard deviation, open economy only)
    "e_y_gap": (0.5, False), "e_pi": (1.0, False), "e_rs": (0.5, False), "e_z": (2.0, True),
    "e_l_gdp_bar": (0.5, False), "e_g_bar": (0.1, False), "e_rr_bar": (0.1, False), "e_pi_tar": (0.1, False),
    "e_z_bar": (0.5, True), "e_dz_bar": (0.2, True),
    "e_y_gap_rw": (0.5, True), "e_pi_rw": (1.0, True), "e_rs_rw": (0.5, True), "e_rr_bar_rw": (0.1, True),
}
_QPM_UNEMPLOYMENT_SHOCKS = {"e_u_gap": 0.2, "e_u_bar": 0.1, "e_g_u_bar": 0.04}  # pymetrix's: Blagrave's Table B2 a quarter
_QPM_LABELS = {
    "y_gap": "output gap, percent of potential", "l_gdp": "real GDP, 100*log", "l_gdp_bar": "potential output, 100*log",
    "g_bar": "potential output growth, percent a year", "pi": "CPI inflation, quarter on quarter, percent a year",
    "pi4": "CPI inflation, year on year, percent", "l_cpi": "CPI, 100*log", "pi_tar": "inflation target, percent a year",
    "rs": "policy interest rate, percent a year", "rr": "real interest rate, percent a year",
    "rr_bar": "equilibrium real interest rate, percent a year", "rr_gap": "real interest-rate gap, percentage points",
    "z": "real exchange rate, 100*log (up: depreciation)", "z_bar": "equilibrium real exchange rate, 100*log",
    "dz_bar": "trend real depreciation, percent a year", "z_gap": "real exchange-rate gap, percent",
    "prem": "equilibrium risk premium, percent a year", "l_s": "nominal exchange rate, 100*log (domestic per foreign)",
    "y_gap_rw": "foreign output gap, percent", "pi_rw": "foreign inflation, percent a year", "l_cpi_rw": "foreign CPI, 100*log",
    "rs_rw": "foreign interest rate, percent a year", "rr_rw": "foreign real interest rate, percent a year",
    "rr_bar_rw": "foreign equilibrium real interest rate, percent a year",
    "dl_gdp": "real GDP growth, quarter on quarter, percent a year",
    "dl_s": "nominal depreciation, quarter on quarter, percent a year",
    "u": "unemployment rate, percent", "u_bar": "NAIRU, percent",
    "u_gap": "unemployment gap (NAIRU less unemployment), percentage points",
    "g_u_bar": "change in the NAIRU's trend, percentage points a quarter",
}


@api("pymetrix:templates.qpm")
def qpm(open: bool = True, beta_ld: float = 0.10, beta_lag: float = 0.85, beta_rrgap: float = 0.10, beta_zgap: float = 0.05,
        beta_rw: float = 0.25, alpha_pild: float = 0.20, alpha_ygap: float = 0.30, alpha_z: float = 0.10, delta_z: float = 0.50,
        gamma_rslag: float = 0.50, gamma_pi: float = 2.0, gamma_ygap: float = 0.50, pi_ss: float = 2.0, g_ss: float = 3.0,
        rr_bar_ss: float = 2.7, dz_ss: float = 0.0, rho_g: float = 0.9, rho_rr_bar: float = 0.9, rho_pi_tar: float = 0.9,
        rho_dz_bar: float = 0.9, rho_y_rw: float = 0.85, rho_pi_rw: float = 0.8, rho_rs_rw: float = 0.8,
        rho_rr_bar_rw: float = 0.9, pi_rw_ss: float = 2.5, rr_bar_rw_ss: float = 2.3, unemployment: bool = False,
        tau1: float = 0.10, tau2: float = 0.75, tau3: float = 0.025, tau4: float = 0.025, u_ss: float = 5.0,
        shock_sd: Mapping[str, float] | None = None) -> Template:
    """The quarterly projection model (QPM) of Berg, Karam and Laxton (2006), for a small open economy: an IS curve, a
    Phillips curve, uncovered interest parity with partly backward-looking expectations and a forward-looking policy
    rule, in gaps from the trends (potential output and its growth, the equilibrium real interest rate, the equilibrium
    real exchange rate and its trend, the inflation target), with a foreign block (output gap, inflation, interest rate).
    Real GDP, the CPI and the nominal exchange rate are levels (100*log) on a balanced growth path, observed as they are.
    ``open=False`` is the closed economy: no exchange rate and no foreign block. Defaults: BKL's calibration for Canada.

    ``unemployment=True`` adds the multivariate filter's labour block (Blagrave et al. 2015, equations 6-9, in quarterly
    form): Okun's law ``u_gap = tau2*u_gap[-1] + tau1*y_gap + e_u_gap``, the NAIRU ``u_bar`` drifting back to ``u_ss``
    with a trend ``g_u_bar``, and ``u = u_bar - u_gap``, with the unemployment rate observed (``obs_u``), so the filtered
    output gap must also explain unemployment, as the MVF's does. Its values are pymetrix's quarterly translation of
    Blagrave's annual ones (Okun's long-run coefficient tau1/(1 - tau2) = 0.4); set ``u_ss`` to the country's NAIRU."""
    values = {k: v for k, v in locals().items() if k in _QPM_PARAMS}
    if not open:
        values = {k: v for k, v in values.items() if k not in _QPM_OPEN_ONLY}
    if not unemployment:
        values = {k: v for k, v in values.items() if k not in _QPM_UNEMPLOYMENT}
    used: set[str] = set()

    def eq(text: str, name: str, *params: str) -> Equation:
        listed: list[Any] = [p if p in used else Param(p, label=_QPM_PARAMS[p][1], bounds=_QPM_PARAMS[p][0]) for p in params]
        used.update(params)  # each parameter's description given once
        return Equation(text, params=listed, name=name)

    foreign = " + beta_zgap*z_gap[-1] + beta_rw*y_gap_rw" if open else ""
    imported = " + alpha_z*(z - z[-1] - dz_bar/4)" if open else ""
    eqs = [
        eq(f"y_gap ~ beta_ld*y_gap[+1] + beta_lag*y_gap[-1] - beta_rrgap*rr_gap[-1]{foreign} + e_y_gap", "IS curve",
           "beta_ld", "beta_lag", "beta_rrgap", *(("beta_zgap", "beta_rw") if open else ())),
        eq(f"pi ~ alpha_pild*pi4[+4] + (1 - alpha_pild)*pi4[-1] + alpha_ygap*y_gap[-1]{imported} + e_pi", "Phillips curve",
           "alpha_pild", "alpha_ygap", *(("alpha_z",) if open else ())),
        eq("rs ~ gamma_rslag*rs[-1] + (1 - gamma_rslag)*(rr_bar + pi4 + gamma_pi*(pi4[+4] - pi_tar[+4]) + gamma_ygap*y_gap) + e_rs",
           "policy rule", "gamma_rslag", "gamma_pi", "gamma_ygap"),
        Equation("rr = rs - pi[+1]", name="real interest rate"),
        Equation("rr_gap = rr - rr_bar", name="real interest-rate gap"),
        Equation("l_gdp = l_gdp_bar + y_gap", name="output"),
        Equation("l_gdp_bar = l_gdp_bar[-1] + (g_bar + e_l_gdp_bar)/4", name="potential output"),
        eq("g_bar ~ rho_g*g_bar[-1] + (1 - rho_g)*g_ss + e_g_bar", "potential growth", "rho_g", "g_ss"),
        eq("rr_bar ~ rho_rr_bar*rr_bar[-1] + (1 - rho_rr_bar)*rr_bar_ss + e_rr_bar", "equilibrium real rate", "rho_rr_bar", "rr_bar_ss"),
        eq("pi_tar ~ rho_pi_tar*pi_tar[-1] + (1 - rho_pi_tar)*pi_ss + e_pi_tar", "inflation target", "rho_pi_tar", "pi_ss"),
        Equation("l_cpi = l_cpi[-1] + pi/4", name="CPI"),
        Equation("pi4 = (pi + pi[-1] + pi[-2] + pi[-3])/4", name="year-on-year inflation"),
    ]
    if open:
        eqs += [
            eq("z ~ delta_z*z[+1] + (1 - delta_z)*(z[-1] + dz_bar/2) - (rr - rr_rw - prem)/4 + e_z", "UIP", "delta_z"),
            Equation("z_gap = z - z_bar", name="real exchange-rate gap"),
            Equation("z_bar = z_bar[-1] + dz_bar/4 + e_z_bar", name="equilibrium real exchange rate"),
            eq("dz_bar ~ rho_dz_bar*dz_bar[-1] + (1 - rho_dz_bar)*dz_ss + e_dz_bar", "trend real depreciation", "rho_dz_bar", "dz_ss"),
            Equation("prem = 4*(z_bar - z_bar[+1]) + rr_bar - rr_bar_rw", name="equilibrium risk premium"),
            Equation("l_s = z + l_cpi - l_cpi_rw", name="nominal exchange rate"),
            eq("y_gap_rw ~ rho_y_rw*y_gap_rw[-1] + e_y_gap_rw", "foreign output gap", "rho_y_rw"),
            eq("pi_rw ~ rho_pi_rw*pi_rw[-1] + (1 - rho_pi_rw)*pi_rw_ss + e_pi_rw", "foreign inflation", "rho_pi_rw", "pi_rw_ss"),
            eq("rr_bar_rw ~ rho_rr_bar_rw*rr_bar_rw[-1] + (1 - rho_rr_bar_rw)*rr_bar_rw_ss + e_rr_bar_rw", "foreign equilibrium real rate",
               "rho_rr_bar_rw", "rr_bar_rw_ss"),
            eq("rs_rw ~ rho_rs_rw*rs_rw[-1] + (1 - rho_rs_rw)*(rr_bar_rw + pi_rw_ss) + e_rs_rw", "foreign interest rate", "rho_rs_rw", "pi_rw_ss"),
            Equation("rr_rw = rs_rw - pi_rw[+1]", name="foreign real interest rate"),
            Equation("l_cpi_rw = l_cpi_rw[-1] + pi_rw/4", name="foreign CPI"),
        ]
    if unemployment:
        eqs += [
            eq("u_gap ~ tau2*u_gap[-1] + tau1*y_gap + e_u_gap", "Okun's law", "tau2", "tau1"),
            eq("u_bar ~ tau4*u_ss + (1 - tau4)*u_bar[-1] + g_u_bar + e_u_bar", "NAIRU", "tau4", "u_ss"),
            eq("g_u_bar ~ (1 - tau3)*g_u_bar[-1] + e_g_u_bar", "NAIRU trend", "tau3"),
            Equation("u = u_bar - u_gap", name="unemployment gap"),
        ]
    shocks = tuple(s for s, (_, open_only) in _QPM_SHOCKS.items() if open or not open_only)
    shocks += tuple(_QPM_UNEMPLOYMENT_SHOCKS) if unemployment else ()
    model = Model(eqs, params=values, roles={s: Role.SHOCK for s in shocks})
    observed = {"obs_l_gdp": "l_gdp", "obs_l_cpi": "l_cpi", "obs_rs": "rs"}
    reported = {"dl_gdp": "4*(l_gdp - l_gdp[-1])"}
    if open:
        observed.update(obs_l_s="l_s", obs_y_gap_rw="y_gap_rw", obs_l_cpi_rw="l_cpi_rw", obs_rs_rw="rs_rw")
        reported["dl_s"] = "4*(l_s - l_s[-1])"
    if unemployment:
        observed["obs_u"] = "u"
    measurement = MeasurementMap([f"{o} = {v}" for o, v in observed.items()], reported=[f"{k} = {v}" for k, v in reported.items()],
                                 labels={**{o: _QPM_LABELS[v] for o, v in observed.items()}, **{k: _QPM_LABELS[k] for k in reported}})
    rr_rw, pi_rw = values.get("rr_bar_rw_ss", 0.0), values.get("pi_rw_ss", 0.0)
    guess = {"y_gap": 0.0, "l_gdp": 0.0, "l_gdp_bar": 0.0, "g_bar": g_ss, "pi": pi_ss, "pi4": pi_ss, "l_cpi": 0.0, "pi_tar": pi_ss,
             "rs": rr_bar_ss + pi_ss, "rr": rr_bar_ss, "rr_bar": rr_bar_ss, "rr_gap": 0.0}
    if open:
        guess.update(z=0.0, z_bar=0.0, z_gap=0.0, dz_bar=dz_ss, prem=rr_bar_ss - rr_rw - dz_ss, l_s=0.0, y_gap_rw=0.0, pi_rw=pi_rw,
                     rs_rw=rr_rw + pi_rw, rr_rw=rr_rw, rr_bar_rw=rr_rw, l_cpi_rw=0.0)
    if unemployment:
        guess.update(u=u_ss, u_bar=u_ss, u_gap=0.0, g_u_bar=0.0)
    sd = {s: _QPM_SHOCKS[s][0] if s in _QPM_SHOCKS else _QPM_UNEMPLOYMENT_SHOCKS[s] for s in shocks}
    sd.update(shock_sd or {})
    labels = {k: v for k, v in _QPM_LABELS.items() if k in model.endogenous}
    return Template("qpm", model, shocks, sd, measurement, guess, labels=labels, growth=True,
                    description=f"Berg, Karam and Laxton's quarterly projection model, {'open' if open else 'closed'} economy"
                                + (", with the multivariate filter's labour block" if unemployment else "")
                                + ": gaps, trends and levels; quarterly.")


# The annual multivariate filter of Blagrave, Garcia-Saltos, Laxton and Zhang (2015), "Blagrave": name -> (bounds, prior,
# description). The values are their Table B1's prior modes (p. 24), the same for every country, and Table B2's tau3 and
# tau4 (p. 25); the priors' dispersions are pymetrix's, since the paper gives none: normal priors truncated to the bounds,
# as the regularised maximum likelihood they cite (Benes et al. 2010, appendix) is. lambda_ is kept below 1/2: above it
# the Phillips curve's solution is not unique.
_MVF_PARAMS: dict[str, tuple[tuple[float, float], Any, str]] = {
    "theta": ((0, 1), (0.1, 0.05), "potential growth: speed back to g_ss (Blagrave eq. 3; Table B1 prior 0.1)"),
    "phi": ((0, 1), (0.6, 0.1), "output gap: persistence (Blagrave eq. 4; Table B1 prior 0.6)"),
    "lambda_": ((0, 0.5), (0.25, 0.1), "Phillips curve: weight on next year's inflation (Blagrave eq. 5, lambda; Table B1 prior 0.25)"),
    "beta": ((0, 1), (0.25, 0.1), "Phillips curve: output gap (Blagrave eq. 5; Table B1 prior 0.25)"),
    "tau1": ((0, 1), (0.2, 0.1), "Okun's law: output gap (Blagrave eq. 8; Table B1 prior 0.1-0.3)"),
    "tau2": ((0, 1), (0.2, 0.1), "Okun's law: persistence of the unemployment gap (Blagrave eq. 8; Table B1 prior 0.1-0.3)"),
    "tau3": ((0, 1), None, "NAIRU trend: speed back to zero (Blagrave eq. 7; Table B2: 0.1)"),
    "tau4": ((0, 1), None, "NAIRU: speed back to u_ss (Blagrave eq. 6; Table B2: 0.1)"),
    "g_ss": ((-1e9, 1e9), None, "potential output growth in the steady state, percent a year"),
    "u_ss": ((-1e9, 1e9), None, "NAIRU in the steady state, percent"),
}
_MVF_INFLATION = ("lambda_", "beta")
_MVF_UNEMPLOYMENT = ("tau1", "tau2", "tau3", "tau4", "u_ss")
# Table B2 (p. 25): the shock sizes, calibrated: advanced economies (the middle of its ranges) and emerging markets. The
# Phillips curve's shock is not in the table; its size is estimated, from pymetrix's starting value.
_MVF_SHOCKS = {  # shock -> (advanced, emerging, block, Table B2's name)
    "e_y_gap": (0.9, 1.0, "", "RES_Y"), "e_l_gdp_bar": (0.25, 0.5, "", "RES_LGDP_BAR"), "e_g_bar": (0.3, 0.5, "", "RES_G"),
    "e_pi": (1.0, 1.0, "inflation", ""), "e_u_gap": (0.4, 0.8, "unemployment", "RES_UNR_GAP"),
    "e_u_bar": (0.2, 0.3, "unemployment", "RES_UNR_BAR"), "e_g_u_bar": (0.15, 0.3, "unemployment", "RES_G_UNR_BAR"),
}
_MVF_LABELS = {
    "l_gdp": "real GDP, 100*log", "l_gdp_bar": "potential output, 100*log", "y_gap": "output gap, percent of potential",
    "g_bar": "potential output growth, percent a year", "pi": "CPI inflation, percent a year", "u": "unemployment rate, percent",
    "u_bar": "NAIRU, percent", "u_gap": "unemployment gap (NAIRU less unemployment), percentage points",
    "g_u_bar": "change in the NAIRU's trend, percentage points a year", "dl_gdp": "real GDP growth, percent a year",
}
# Consensus forecasts as observations of the annual model's expectations (Blagrave eqs. 10-11, pp. 8-9): the series
# are the user's own (Consensus Economics' are proprietary; pymetrix neither ships nor downloads them). Each
# horizon j is an observed series of its own, obs_<what>_c<j>: the forecast made in year t of year t + j, observed in
# year t as the model's expectation then of that year's value, with an error whose size is estimated. The priors on the
# errors' sizes are pymetrix's (the paper gives none): normal, truncated at zero.
_CONSENSUS = {  # what -> (horizons, model variable, prior mode and dispersion of the error's size, description)
    "growth": (range(6), "growth", (1.0, 0.5), "real GDP growth"),
    "inflation": (range(2), "pi", (0.5, 0.25), "CPI inflation"),
}

# The quarterly multivariate filter of Benes, Clinton, Garcia-Saltos, Johnson, Laxton, Manchev and Matheson (2010),
# "Benes": name -> (bounds, (prior mode, dispersion), description). The values are their Table 3 priors for the United
# States (p. 25) and Table 1's steady states (p. 23); the prior is normal with that dispersion as its standard
# deviation, truncated to the bounds (the paper's regularised maximum likelihood with p = 1, appendix pp. 19-20). The
# bounds are pymetrix's: the paper states none.
_MVFQ_PARAMS: dict[str, tuple[tuple[float, float], tuple[float, float], str]] = {
    "g_ss": ((-1e9, 1e9), (2.14, 0.3), "potential output growth in the steady state, percent a year (Benes eq. 10; Table 1, US 2.14)"),
    "u_ss": ((0, 100), (5.8, 0.3), "NAIRU in the steady state, percent (Benes eq. 7; Table 1, US 5.80)"),
    "theta": ((0, 1), (0.7, 0.03), "labour share: the NAIRU's effect on potential output (Benes eq. 9; Table 1, US 0.70)"),
    "beta": ((0, 1e9), (0.4, 0.3), "Phillips curve: output gap (Benes eq. 4; Table 3 prior 0.4)"),
    "omega": ((0, 1e9), (0.5, 0.3), "Phillips curve: change in the output gap, the speed limit (Benes eq. 4, Omega; Table 3 prior 0.5)"),
    "phi1": ((0, 1), (0.8, 0.15), "Okun's law: persistence of the unemployment gap (Benes eq. 5; Table 3 prior 0.8)"),
    "phi2": ((0, 1e9), (0.3, 0.15), "Okun's law: output gap (Benes eq. 5; Table 3 prior 0.3)"),
    "kappa1": ((0, 1), (0.1, 0.6), "capacity utilisation gap: persistence (Benes eq. 6; Table 3 prior 0.1)"),
    "kappa2": ((0, 1e9), (1.5, 1.5), "capacity utilisation gap: output gap (Benes eq. 6; Table 3 prior 1.5)"),
    "omega_u": ((0, 1e9), (3.0, 1.5), "NAIRU: hysteresis, the lagged output gap (Benes eq. 7, omega; Table 3 prior 3.0)"),
    "lambda_": ((0, 100), (2.0, 3.0), "NAIRU: speed back to u_ss, percent a quarter (Benes eq. 7, lambda; Table 3 prior 2.0)"),
    "alpha": ((0, 1), (0.9, 0.15), "NAIRU's trend: speed back to zero (Benes eq. 8; Table 3 prior 0.9)"),
    "tau": ((0, 1), (0.1, 0.15), "potential growth: speed back to g_ss (Benes eq. 10; Table 3 prior 0.1)"),
    "delta": ((0, 1), (0.5, 0.15), "equilibrium capacity utilisation's trend: speed back to zero (Benes eq. 12; Table 3 prior 0.5)"),
    "rho1": ((0, 1), (0.8, 0.15), "output gap: persistence (Benes eq. 14; Table 3 prior 0.8)"),
    "rho2": ((0, 1e9), (5.0, 3.0), "output gap: inflation's deviation from long-term expectations (Benes eq. 14; Table 3 prior 5.0)"),
}
_MVFQ_CAPACITY = ("kappa1", "kappa2", "delta")
_MVFQ_INFLATION = ("beta", "omega", "rho2")
_MVFQ_UNEMPLOYMENT = ("u_ss", "theta", "phi1", "phi2", "omega_u", "lambda_", "alpha")
# Table 3's shocks (p. 25): shock -> (prior mode, dispersion, block, the paper's symbol)
_MVFQ_SHOCKS = {
    "e_y_gap": (1.0, 0.3, "", "epsilon^y"), "e_l_gdp_bar": (0.25, 0.1, "", "epsilon^Ybar"),
    "e_g_bar": (1.0, 0.3, "", "epsilon^GYbar"), "e_pi4": (0.5, 0.3, "inflation", "epsilon^pi4"),
    "e_pi4_lte": (0.3, 0.3, "inflation", "epsilon^pi4LTE"), "e_u_gap": (0.5, 0.3, "unemployment", "epsilon^u"),
    "e_u_bar": (0.1, 0.15, "unemployment", "epsilon^Ubar"), "e_g_u_bar": (0.1, 0.15, "unemployment", "epsilon^GUbar"),
    "e_c_gap": (0.4, 0.3, "capacity", "epsilon^c"), "e_c_bar": (0.25, 0.15, "capacity", "epsilon^Cbar"),
    "e_g_c_bar": (0.075, 0.03, "capacity", "epsilon^GCbar"),
}
_MVFQ_LABELS = {
    "l_gdp": "real GDP, 100*log", "l_gdp_bar": "potential output, 100*log", "y_gap": "output gap, percent of potential",
    "g_bar": "trend growth of potential output, percent a year", "pi4": "core inflation, year on year, percent",
    "pi4_lte": "long-term inflation expectations, percent", "u": "unemployment rate, percent", "u_bar": "NAIRU, percent",
    "u_gap": "unemployment gap (NAIRU less unemployment), percentage points",
    "g_u_bar": "persistent change in the NAIRU, percentage points a quarter", "c": "capacity utilisation, percent",
    "c_bar": "equilibrium capacity utilisation, percent", "c_gap": "capacity utilisation gap, percentage points",
    "g_c_bar": "persistent change in equilibrium capacity utilisation, percentage points a quarter",
    "dl_gdp_bar_dev": "potential output growth less g_ss, percent a year (the steady-state prior, Benes eq. 15)",
    "dl_gdp": "real GDP growth, quarter on quarter, percent a year",
    "dl_gdp_bar": "potential output growth, quarter on quarter, percent a year",
}
_MODEL_FILES = {"mvf_annual": "mvf_annual.model", "mvf_quarterly": "mvf_quarterly.model", "qpm": "qpm.model",
                "qpm_unemployment": "qpm_unemployment.model"}


def model_file(name: str) -> Path:
    """The path of a model file that ships with pymetrix, in IRIS's syntax (``read_iris(model_file("mvf_annual"),
    growth=True)``): ``mvf_annual``, Blagrave et al.'s annual multivariate filter, and ``mvf_quarterly``, Benes et al.'s
    quarterly one, the models ``mvf()`` builds; ``qpm``, Berg, Karam and Laxton's quarterly projection model, the model
    ``qpm()`` builds; ``qpm_unemployment``, the same with the multivariate filter's labour block,
    ``qpm(unemployment=True)``."""
    if name not in _MODEL_FILES:
        from pymetrix.errors import NotFoundError

        raise NotFoundError(f"no model file {name!r}; there are {', '.join(sorted(_MODEL_FILES))}")
    return Path(__file__).parent / "data" / _MODEL_FILES[name]


_ANNUAL_DEFAULTS = {"theta": 0.1, "phi": 0.6, "lambda_": 0.25, "beta": 0.25, "tau1": 0.2, "tau2": 0.2, "tau3": 0.1, "tau4": 0.1,
                    "g_ss": 2.0, "u_ss": 5.0}


@api("pymetrix:templates.mvf")
def mvf(variant: str = "annual", inflation: bool = True, unemployment: bool = True, emerging: bool = False,
        theta: float | None = None, phi: float | None = None, lambda_: float | None = None, beta: float | None = None,
        tau1: float | None = None, tau2: float | None = None, tau3: float | None = None, tau4: float | None = None,
        g_ss: float | None = None, u_ss: float | None = None, shock_sd: Mapping[str, float] | None = None,
        capacity: bool | None = None, expectations: bool = False, consensus: Any = None, ss_prior_sd: float | None = 1.0,
        omega: float | None = None, phi1: float | None = None, phi2: float | None = None, kappa1: float | None = None,
        kappa2: float | None = None, omega_u: float | None = None, alpha: float | None = None, tau: float | None = None,
        delta: float | None = None, rho1: float | None = None, rho2: float | None = None) -> Template:
    """A multivariate filter for potential output, in two published variants.

    ``variant="annual"``: the model of Blagrave, Garcia-Saltos, Laxton and Zhang (2015, IMF Working Paper 15/79).
    Potential output has level shocks and a growth rate that reverts to ``g_ss``; the output gap is autoregressive, and
    must also explain CPI inflation (a Phillips curve with next year's and last year's inflation) and the unemployment
    rate (Okun's law around a NAIRU that drifts back to ``u_ss``). Observed, annual: real GDP (``obs_l_gdp``, 100*log),
    CPI inflation (``obs_pi``, percent) and the unemployment rate (``obs_u``, percent). ``emerging``: Table B2's shock
    sizes for emerging-market economies (default: advanced economies, the middle of its ranges). The defaults are their
    priors (Table B1) and calibration (Table B2); set ``g_ss`` and ``u_ss`` to the country's. ``estimate`` frees what they
    estimated: ``theta``, ``phi``, ``lambda_``, ``beta``, ``tau1``, ``tau2`` and the Phillips curve's shock size.
    ``consensus="growth"``, ``"inflation"`` or ``"both"`` (or True): their equations 10-11, consensus forecasts as
    observations of the model's expectations, from series you supply: ``obs_growth_c0`` to ``obs_growth_c5`` (the
    growth forecast made in each year for that year and the five after it) and ``obs_pi_c0``, ``obs_pi_c1``; each with
    an estimated error. Leave a series blank where there is no forecast (often all but the last year).

    ``variant="quarterly"``: the model of Benes, Clinton, Garcia-Saltos, Johnson, Laxton, Manchev and Matheson (2010,
    IMF Working Paper 10/285). Year-on-year core inflation on its lag and the output gap's level and change; dynamic
    Okun's law; a capacity utilisation gap (``capacity``, on by default); a NAIRU with hysteresis (the lagged output
    gap moves it, ``omega_u``) that reverts to ``u_ss``; potential output moved by the NAIRU through the labour share
    ``theta`` and by a trend growth rate that reverts to ``g_ss``; an output gap that closes when inflation is above
    long-term expectations; and their steady-state prior, potential growth observed as ``g_ss`` in every quarter with an
    error of ``ss_prior_sd`` (they set it to the standard deviation of GDP growth over 3; None leaves it out). Observed,
    quarterly: ``obs_l_gdp`` (100*log real GDP), ``obs_pi4`` (core inflation, year on year), ``obs_u`` (unemployment
    rate) and ``obs_c`` (capacity utilisation, percent); ``expectations=True`` adds ``obs_pi4_lte``, long-term inflation
    expectations from a series you supply (else they are unobserved, a random walk the filter estimates). The defaults
    are their Table 3 priors for the United States, with Table 1's steady states; ``estimate`` frees every parameter
    and shock size of Table 3, as they estimated them.

    ``inflation=False`` or ``unemployment=False`` leaves out the inflation or the unemployment block (in the annual
    variant, the steps of Blagrave's Figure 2). A parameter of the other variant is refused."""
    if variant not in ("annual", "quarterly"):
        raise SpecificationError(f"variant={variant!r}: the multivariate filter has variant='annual' (Blagrave et al. 2015) "
                                 "or 'quarterly' (Benes et al. 2010)")
    given = {k: v for k, v in locals().items() if v is not None and (k in _ANNUAL_DEFAULTS or k in _MVFQ_PARAMS)}
    if variant == "quarterly":
        other = sorted(k for k in given if k not in _MVFQ_PARAMS)
        if other or emerging or consensus:
            names = other + (["emerging"] if emerging else []) + (["consensus"] if consensus else [])
            raise SpecificationError(f"{', '.join(names)} belong to the annual variant (Blagrave et al.); the quarterly one "
                                     f"(Benes et al.) has {', '.join(_MVFQ_PARAMS)}")
        return _mvf_quarterly(given, inflation, unemployment, True if capacity is None else bool(capacity), bool(expectations),
                              ss_prior_sd, shock_sd)
    other = sorted(k for k in given if k not in _ANNUAL_DEFAULTS)
    if other or capacity or expectations:
        names = other + (["capacity"] if capacity else []) + (["expectations"] if expectations else [])
        raise SpecificationError(f"{', '.join(names)} belong to the quarterly variant (Benes et al.); the annual one "
                                 f"(Blagrave et al.) has {', '.join(_ANNUAL_DEFAULTS)}")
    return _mvf_annual({**_ANNUAL_DEFAULTS, **given}, inflation, unemployment, emerging, _consensus(consensus), shock_sd)


def _consensus(consensus: Any) -> tuple[str, ...]:
    if consensus in (None, False, "", "none"):
        return ()
    if consensus is True or consensus == "both":
        return ("growth", "inflation")
    wanted = (consensus,) if isinstance(consensus, str) else tuple(consensus)
    unknown = [w for w in wanted if w not in _CONSENSUS]
    if unknown:
        raise SpecificationError(f"consensus={consensus!r}: 'growth', 'inflation' or 'both'")
    return tuple(w for w in _CONSENSUS if w in wanted)


def _mvf_annual(params: Mapping[str, float], inflation: bool, unemployment: bool, emerging: bool, consensus: tuple[str, ...],
                shock_sd: Mapping[str, float] | None) -> Template:
    from pymetrix.estimation import priors as _priors_module
    InvGamma1 = _priors_module.InvGamma1
    Normal = _priors_module.Normal

    if "inflation" in consensus and not inflation:
        raise SpecificationError("consensus forecasts of inflation need the Phillips curve: inflation=True")
    values = {k: v for k, v in params.items() if k in _MVF_PARAMS}
    if not inflation:
        values = {k: v for k, v in values.items() if k not in _MVF_INFLATION}
    if not unemployment:
        values = {k: v for k, v in values.items() if k not in _MVF_UNEMPLOYMENT}
    g_ss, u_ss = values["g_ss"], values.get("u_ss", 5.0)

    def eq(text: str, name: str, *params: str) -> Equation:
        def spec(p: str) -> Param:
            bounds, prior, label = _MVF_PARAMS[p]
            return Param(p, label=label, bounds=bounds, prior=Normal(*prior) if prior else None)

        return Equation(text, params=[spec(p) for p in params], name=name)

    eqs = [
        Equation("l_gdp = l_gdp_bar + y_gap", name="output gap (1)"),
        Equation("l_gdp_bar = l_gdp_bar[-1] + g_bar + e_l_gdp_bar", name="potential output (2)"),
        eq("g_bar ~ theta*g_ss + (1 - theta)*g_bar[-1] + e_g_bar", "potential growth (3)", "theta", "g_ss"),
        eq("y_gap ~ phi*y_gap[-1] + e_y_gap", "output gap dynamics (4)", "phi"),
    ]
    if inflation:
        eqs.append(eq("pi ~ lambda_*pi[+1] + (1 - lambda_)*pi[-1] + beta*y_gap + e_pi", "Phillips curve (5)", "lambda_", "beta"))
    if unemployment:
        eqs += [
            eq("u_bar ~ tau4*u_ss + (1 - tau4)*u_bar[-1] + g_u_bar + e_u_bar", "NAIRU (6)", "tau4", "u_ss"),
            eq("g_u_bar ~ (1 - tau3)*g_u_bar[-1] + e_g_u_bar", "NAIRU trend (7)", "tau3"),
            eq("u_gap ~ tau2*u_gap[-1] + tau1*y_gap + e_u_gap", "Okun's law (8)", "tau2", "tau1"),
            Equation("u = u_bar - u_gap", name="unemployment gap (9)"),
        ]
    # (10)-(11): the model's expectation in year t of year t + j, through variables defined by leads (the rational-
    # expectations solution makes x_e1 = x[+1] the expectation E_t x(t+1), and x_e2 = x_e1[+1] that of x(t+2))
    expected: dict[str, str] = {}  # observed series -> the model variable it observes
    labels_c: dict[str, str] = {}
    for what in consensus:
        horizons, base, _, description = _CONSENSUS[what]
        if base == "growth":
            eqs.append(Equation("growth = l_gdp - l_gdp[-1]", name="real GDP growth (for consensus forecasts)"))
        for j in horizons:
            if j:
                eqs.append(Equation(f"{base}_e{j} = {base if j == 1 else f'{base}_e{j - 1}'}[+1]",
                                    name=f"expected {description}, {j} year{'s' if j > 1 else ''} ahead ({'11' if base == 'growth' else '10'})"))
            short = "growth" if base == "growth" else "pi"
            expected[f"obs_{short}_c{j}"] = base if j == 0 else f"{base}_e{j}"
            labels_c[f"obs_{short}_c{j}"] = (f"consensus forecast of {description} for the same year, percent" if j == 0 else
                                             f"consensus forecast of {description} {j} year{'s' if j > 1 else ''} ahead, percent")
    blocks = {"", *(("inflation",) if inflation else ()), *(("unemployment",) if unemployment else ())}
    shocks = tuple(s for s, (_, _, block, _) in _MVF_SHOCKS.items() if block in blocks)
    sd = {s: _MVF_SHOCKS[s][1 if emerging else 0] for s in shocks}
    sd.update(shock_sd or {})
    specs = [Param(f"sd_{s}", label=f"standard deviation of {s}" + (f" (Blagrave Table B2, {_MVF_SHOCKS[s][3]})" if _MVF_SHOCKS[s][3] else ""),
                   prior=InvGamma1(sd[s], float("inf")) if s == "e_pi" and sd[s] > 0 else None) for s in shocks]
    errors: dict[str, float] = {}
    for what in consensus:
        horizons, base, (mode, dispersion), description = _CONSENSUS[what]
        short = "growth" if base == "growth" else "pi"
        for j in horizons:
            o = f"obs_{short}_c{j}"
            errors[o] = mode
            specs.append(Param(f"sd_{o}", label=f"standard deviation of the error of the consensus forecast of {description}, "
                                                 f"{j} year{'s' if j != 1 else ''} ahead (Blagrave eq. {'11' if short == 'growth' else '10'}; "
                                                 "the prior is pymetrix's)",
                               bounds=(0, float("inf")), prior=Normal(mode, dispersion)))
    model = Model(eqs, params=values, roles={s: Role.SHOCK for s in shocks}, specs=specs)
    observed = {"obs_l_gdp": "l_gdp", **({"obs_pi": "pi"} if inflation else {}), **({"obs_u": "u"} if unemployment else {}), **expected}
    obs_labels = {o: labels_c.get(o) or _MVF_LABELS[v] for o, v in observed.items()}
    measurement = MeasurementMap([f"{o} = {v}" for o, v in observed.items()], errors=errors, reported=["dl_gdp = l_gdp - l_gdp[-1]"],
                                 labels={**obs_labels, "dl_gdp": _MVF_LABELS["dl_gdp"]})
    guess = {"l_gdp": 0.0, "l_gdp_bar": 0.0, "y_gap": 0.0, "g_bar": g_ss, "pi": 2.0, "u": u_ss, "u_bar": u_ss, "u_gap": 0.0, "g_u_bar": 0.0,
             "growth": g_ss, **{f"growth_e{j}": g_ss for j in range(1, 6)}, "pi_e1": 2.0}
    guess = {k: v for k, v in guess.items() if k in model.endogenous}
    estimated = tuple(p for p in ("theta", "phi", "lambda_", "beta", "tau1", "tau2") if p in values)
    estimated += ("sd_e_pi",) if inflation else ()
    estimated += tuple(f"sd_{o}" for o in errors)
    labels = {k: v for k, v in _MVF_LABELS.items() if k in model.endogenous}
    labels.update({v: f"expected {_CONSENSUS['growth' if v.startswith('growth') else 'inflation'][3]}, "
                      f"{v.rsplit('_e', 1)[1]} year(s) ahead, percent" for v in model.endogenous if "_e" in v and v.rsplit("_e", 1)[1].isdigit()})
    if "growth" in model.endogenous:
        labels["growth"] = "real GDP growth, percent a year"
    parts = ["output", *(("inflation",) if inflation else ()), *(("unemployment",) if unemployment else ()),
             *(f"consensus {w}" for w in consensus)]
    return Template("mvf", model, shocks, sd, measurement, guess, labels=labels, growth=True, estimated=estimated,
                    description=f"Blagrave et al.'s multivariate filter for potential output ({', '.join(parts)}); annual.")


def _mvf_quarterly(given: Mapping[str, float], inflation: bool, unemployment: bool, capacity: bool, expectations: bool,
                   ss_prior_sd: float | None, shock_sd: Mapping[str, float] | None) -> Template:
    """Benes et al.'s quarterly model (section II, equations 1-15, pp. 6-12)."""
    from pymetrix.estimation import priors as _priors_module
    Normal = _priors_module.Normal

    if expectations and not inflation:
        raise SpecificationError("long-term inflation expectations go with the inflation block: inflation=True")
    dropped = (*(() if capacity else _MVFQ_CAPACITY), *(() if inflation else _MVFQ_INFLATION),
               *(() if unemployment else _MVFQ_UNEMPLOYMENT))
    values = {k: given.get(k, prior[0]) for k, (_, prior, _) in _MVFQ_PARAMS.items() if k not in dropped}
    used: set[str] = set()

    def eq(text: str, name: str, *params: str) -> Equation:
        def spec(p: str) -> Any:
            if p in used:
                return p
            used.add(p)
            bounds, prior, label = _MVFQ_PARAMS[p]
            return Param(p, label=label, bounds=bounds, prior=Normal(*prior))

        return Equation(text, params=[spec(p) for p in params], name=name)

    nairu = " - theta*(u_bar - u_bar[-1]) - (1 - theta)*(u_bar[-1] - u_bar[-20])/19" if unemployment else ""
    eqs = [
        Equation("l_gdp = l_gdp_bar + y_gap", name="output gap (1)"),
        eq(f"l_gdp_bar {'~' if unemployment else '='} l_gdp_bar[-1]{nairu} + g_bar/4 + e_l_gdp_bar", "potential output (9)",
           *(("theta",) if unemployment else ())),
        eq("g_bar ~ tau*g_ss + (1 - tau)*g_bar[-1] + e_g_bar", "trend growth of potential (10)", "tau", "g_ss"),
    ]
    if inflation:
        eqs += [
            eq("y_gap ~ rho1*y_gap[-1] - rho2/100*(pi4[-1] - pi4_lte[-1]) + e_y_gap", "output gap (14)", "rho1", "rho2"),
            eq("pi4 ~ pi4[-1] + beta*y_gap + omega*(y_gap - y_gap[-1]) + e_pi4", "Phillips curve (4)", "beta", "omega"),
            Equation("pi4_lte = pi4_lte[-1] + e_pi4_lte", name="long-term inflation expectations (13)"),
        ]
    else:
        eqs.append(eq("y_gap ~ rho1*y_gap[-1] + e_y_gap", "output gap (14)", "rho1"))
    if unemployment:
        eqs += [
            eq("u_gap ~ phi1*u_gap[-1] + phi2*y_gap + e_u_gap", "dynamic Okun's law (5)", "phi1", "phi2"),
            Equation("u = u_bar - u_gap", name="unemployment gap (2)"),
            eq("u_bar ~ u_bar[-1] + g_u_bar - omega_u/100*y_gap[-1] - lambda_/100*(u_bar[-1] - u_ss) + e_u_bar", "NAIRU, with hysteresis (7)",
               "omega_u", "lambda_", "u_ss"),
            eq("g_u_bar ~ (1 - alpha)*g_u_bar[-1] + e_g_u_bar", "NAIRU's persistent shocks (8)", "alpha"),
        ]
    if capacity:
        eqs += [
            eq("c_gap ~ kappa1*c_gap[-1] + kappa2*y_gap + e_c_gap", "capacity utilisation gap (6)", "kappa1", "kappa2"),
            Equation("c = c_bar + c_gap", name="capacity utilisation gap (3)"),
            Equation("c_bar = c_bar[-1] + g_c_bar + e_c_bar", name="equilibrium capacity utilisation (11)"),
            eq("g_c_bar ~ (1 - delta)*g_c_bar[-1] + e_g_c_bar", "its persistent shocks (12)", "delta"),
        ]
    prior = ss_prior_sd is not None and ss_prior_sd > 0
    if prior:  # (15) 4*(Y_bar - Y_bar[-1]) = GY_ss + error: potential growth less g_ss observed as zero in every quarter
        eqs.append(eq("dl_gdp_bar_dev ~ 4*(l_gdp_bar - l_gdp_bar[-1]) - g_ss", "steady-state prior (15)", "g_ss"))
    blocks = {"", *(("inflation",) if inflation else ()), *(("unemployment",) if unemployment else ()), *(("capacity",) if capacity else ())}
    shocks = tuple(s for s, (_, _, block, _) in _MVFQ_SHOCKS.items() if block in blocks)
    sd = {s: _MVFQ_SHOCKS[s][0] for s in shocks}
    sd.update(shock_sd or {})
    specs = [Param(f"sd_{s}", label=f"standard deviation of {s} (Benes Table 3, {_MVFQ_SHOCKS[s][3]}; prior {_MVFQ_SHOCKS[s][0]:g})",
                   bounds=(0, float("inf")), prior=Normal(_MVFQ_SHOCKS[s][0], _MVFQ_SHOCKS[s][1])) for s in shocks]
    model = Model(eqs, params=values, roles={s: Role.SHOCK for s in shocks}, specs=specs)
    observed = {"obs_l_gdp": "l_gdp", **({"obs_pi4": "pi4"} if inflation else {}), **({"obs_u": "u"} if unemployment else {}),
                **({"obs_c": "c"} if capacity else {}), **({"obs_pi4_lte": "pi4_lte"} if expectations else {})}
    obs_labels = {o: _MVFQ_LABELS[v] for o, v in observed.items()}
    if prior:
        observed["prior_g_bar"] = "dl_gdp_bar_dev"
        obs_labels["prior_g_bar"] = "the steady-state prior: potential growth less g_ss, observed as 0 (Benes eq. 15)"
    reported = {"dl_gdp": "4*(l_gdp - l_gdp[-1])", "dl_gdp_bar": "4*(l_gdp_bar - l_gdp_bar[-1])"}
    measurement = MeasurementMap([f"{o} = {v}" for o, v in observed.items()], reported=[f"{k} = {v}" for k, v in reported.items()],
                                 errors={"prior_g_bar": float(ss_prior_sd)} if prior else {},
                                 constants={"prior_g_bar": 0.0} if prior else {},
                                 labels={**obs_labels, **{k: _MVFQ_LABELS[k] for k in reported}})
    g_ss, u_ss = values["g_ss"], values.get("u_ss", 5.8)
    guess = {"l_gdp": 0.0, "l_gdp_bar": 0.0, "y_gap": 0.0, "g_bar": g_ss, "pi4": 2.0, "pi4_lte": 2.0, "u": u_ss, "u_bar": u_ss,
             "u_gap": 0.0, "g_u_bar": 0.0, "c": 80.0, "c_bar": 80.0, "c_gap": 0.0, "g_c_bar": 0.0, "dl_gdp_bar_dev": 0.0}
    guess = {k: v for k, v in guess.items() if k in model.endogenous}
    estimated = tuple(values) + tuple(f"sd_{s}" for s in shocks)
    labels = {k: v for k, v in _MVFQ_LABELS.items() if k in model.endogenous}
    parts = ["output", *(("inflation",) if inflation else ()), *(("unemployment",) if unemployment else ()),
             *(("capacity utilisation",) if capacity else ()), *(("expectations observed",) if expectations else ()),
             *(("steady-state prior",) if prior else ())]
    return Template("mvf", model, shocks, sd, measurement, guess, labels=labels, growth=True, estimated=estimated,
                    description=f"Benes et al.'s multivariate filter for potential output ({', '.join(parts)}); quarterly.")
