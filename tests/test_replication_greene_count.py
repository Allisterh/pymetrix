"""Replication: count models for doctor visits on the German health care data (Riphahn, Wambach and Million 2003)
and for the number of children on Mroz's (1987) data (examples/replications/greene_count.ipynb).

Against Greene (2008), Economics Letters 99, Table 2 (Poisson, NB1, NB2 and NBP for men, coefficients and t ratios),
and against Greene's NLOGIT output in his lecture slides (data/published/greene_count.json, kept as printed): Poisson,
NB2 and NBP on all person-years, with average partial effects for the first two; Vuong's statistic for NB2 against
NB1 in the paper's text; the Poisson with three regressors and its likelihood ratio and Wald
tests; Poissons for men and women apart; and a Poisson for the number of children on Mroz's data, with the logit of
participation that takes its fitted count as a regressor and Murphy and Topel's corrected standard errors. Each is compared to
half a unit in its last printed digit, but Table 2, to a unit: several of its values lie just past a rounding boundary
from pymetrix's (the widest, NB2's HSAT coefficient, -0.239271 against -0.2392, and its AGESQ t ratio, 4.7768
against 4.77), as the small differences in the data below would make them. NLOGIT's NB2 standard errors (and the paper's t ratios) are the outer product
of the scores, pymetrix's ``ML(cov="opg")``. The log likelihoods on the health care data are compared to 5e-5:
pymetrix's are 1e-5 to 2e-5 below the printed ones at the printed estimates (the archive's file and Greene's Table
F7.1 may round some imputed values differently; the readme notes imputed values). The paper's t ratio for the
Poisson constant, 28.85, is not compared (pymetrix's, 26.85, differs in one digit, with every other as printed), nor
its t ratio for NBP's WORKING, -0.20, which its own coefficient and the column's standard errors rule out (pymetrix's
is -0.027). NBP's t ratio for PUBLIC, printed 1.50, is compared to two units: pymetrix's is 1.489, with the
coefficient as printed and the column's other t ratios within 0.6 of a unit.

The health care data may be used only for scientific studies (the archive's readme) and Table F5.1 states no licence
to redistribute: the notebook downloads both into ~/.cache/pymetrix/replications/ (pinned by SHA-256), and this test
reads them from there, never from the network, and is skipped without them. The negative binomial fits take a few
seconds each, the module about forty: ``slow``.
"""

import importlib.util
import sys
from decimal import Decimal

import numpy as np
import pytest

from _replications import FOLDER, gallery
from pymetrix import ML, Dataset, Equation, Logit, Poisson, murphy_topel, vuong
from pymetrix.estimation import NegativeBinomial


def _load(name):
    spec = importlib.util.spec_from_file_location(f"replication_{name}", FOLDER / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


jae, greene = _load("jae"), _load("greene")
NAMES = {"const": "Constant", "alpha": "Alpha"}
FORMS = {"negbin1": "nb1", "negbin2": "nb2", "negbinp": "nbp"}
POOLED = "DOCVIS ~ AGE + EDUC + FEMALE + MARRIED + HHNINC + HHKIDS"
YEARS = (1985, 1986, 1987, 1988, 1991, 1994)
TABLE_2 = ("DOCVIS ~ AGE + AGESQ + HSAT + HANDDUM + HANDPER + MARRIED + EDUC + HHNINC + HHKIDS + SELF + CIVIL + BLUEC"
           " + WORKING + PUBLIC + ADDON + " + " + ".join(f"Y{y}" for y in YEARS))
LOGLIKE = 5e-5


def printed(text: str) -> tuple[float, float]:
    """A number as printed and half a unit in its last printed digit."""
    value = Decimal(text)
    return float(value), 0.5 * 10.0 ** value.as_tuple().exponent


def check(reference: dict, ours: dict, units: float = 0.5) -> None:
    for name, text in reference.items():
        value, half = printed(text)
        assert ours[name] == pytest.approx(value, abs=2 * units * half * (1 + 1e-9)), name


def table(fit, what: str = "values") -> dict:
    v = {"values": fit.params.values, "se": fit.params.se, "t": np.asarray(fit.params.values) / np.asarray(fit.params.se)}
    return {NAMES.get(n, n): x for n, x in zip(fit.params.names, v[what])}


@pytest.fixture(scope="module")
def health():
    if not jae.available("rwm"):
        pytest.skip("Riphahn, Wambach and Million's data are not downloaded: run the notebook (their use is restricted "
                    "to scientific studies, so they are not kept here)")
    frame = jae.rwm()
    for year in YEARS:
        frame[f"Y{year}"] = (frame["YEAR"] == year).astype(int)
    return frame


@pytest.fixture(scope="module")
def published():
    return gallery.published("greene_count")


def fit(frame, equation, family, cov="classic"):
    return Equation(equation, family=family).fit(Dataset.from_frame(frame.reset_index(drop=True), entity="obs"),
                                                 method=ML(cov=cov))


def apes(model) -> dict:
    effects = model.marginal_effects(at="average").to_frame()
    return effects["effect"].to_dict()


@pytest.mark.reference("Equation", ref="Greene's NLOGIT output, Discrete Choice Modeling slides, part 6 (German health care data)",
                       what="Poisson (family=Poisson(), method=ML()): log likelihoods, coefficients, standard errors, "
                            "average partial effects of the continuous regressors",
                       tol="half a unit in the last printed digit; log likelihoods 5e-5")
def test_poisson_pooled(health, published):
    ref = published["slides_pooled"]["poisson"]
    model = fit(health, POOLED, Poisson())
    restricted = fit(health, "DOCVIS ~ 1", Poisson())
    assert model.stats["loglike"] == pytest.approx(float(ref["loglike"]), abs=LOGLIKE)
    assert restricted.stats["loglike"] == pytest.approx(float(ref["restricted_loglike"]), abs=LOGLIKE)
    check(ref["values"], table(model))
    check(ref["standard_errors"], table(model, "se"))
    check(ref["average_partial_effects"], apes(model))


@pytest.mark.slow
@pytest.mark.reference("NegativeBinomial", ref="Greene's NLOGIT output, Discrete Choice Modeling slides, part 6 (German health care data)",
                       what="NB2 (method=ML(cov='opg')): log likelihood, coefficients, alpha, BHHH standard errors, "
                            "average partial effects of the continuous regressors",
                       tol="half a unit in the last printed digit; log likelihood 5e-5")
def test_negbin2_pooled(health, published):
    ref = published["slides_pooled"]["negbin2"]
    model = fit(health, POOLED, NegativeBinomial(), cov="opg")
    assert model.stats["loglike"] == pytest.approx(float(ref["loglike"]), abs=LOGLIKE)
    check(ref["values"], table(model))
    check(ref["standard_errors"], table(model, "se"))
    check(ref["average_partial_effects"], apes(model))


@pytest.mark.slow
@pytest.mark.reference("NegativeBinomial", ref="Greene's NLOGIT output, Discrete Choice Modeling slides, part 6, slide 20 (German health care data)",
                       what="NBP (NegativeBinomial(form='nbp'), ML(cov='opg')): log likelihood, coefficients, alpha "
                            "and P, BHHH standard errors",
                       tol="half a unit in the last printed digit; log likelihood 5e-5")
def test_negbinp_pooled(health, published):
    ref = published["slides_pooled"]["negbinp"]
    model = fit(health, POOLED, NegativeBinomial(form="nbp"), cov="opg")
    assert model.stats["loglike"] == pytest.approx(float(ref["loglike"]), abs=LOGLIKE)
    check(ref["values"], table(model))
    check(ref["standard_errors"], table(model, "se"))


@pytest.mark.slow
@pytest.mark.parametrize("name", ["poisson", "negbin1", "negbin2", "negbinp"])
@pytest.mark.reference("NegativeBinomial", ref="Greene (2008), Economics Letters 99, Table 2 (men, German health care data)",
                       what="Poisson, NB1, NB2 and NBP (ML(), NegativeBinomial(form=...) by ML(cov='opg')): "
                            "coefficients, t ratios, theta, kappa and P, P's standard error, log likelihoods; the "
                            "Poisson constant's and NBP WORKING's t ratios are not compared (misprints)",
                       tol="a unit in the last printed digit")
def test_table_2(health, published, name):
    men = health[health["FEMALE"] == 0]
    ref = published["table_2"][name]
    family = Poisson() if name == "poisson" else NegativeBinomial(form=FORMS[name])
    model = fit(men, TABLE_2, family, cov="classic" if name == "poisson" else "opg")
    ours, t, se = table(model), table(model, "t"), table(model, "se")
    t_ratios = dict(ref["t_ratios"])
    if name == "poisson":
        assert t["Constant"] == pytest.approx(26.85, abs=0.005)  # printed 28.85
        del t_ratios["Constant"]
    else:  # theta = 1 / kappa and kappa = alpha share alpha's t ratio
        alpha = ours.pop("Alpha")
        ours |= {"theta": 1 / alpha, "kappa": alpha}
        t |= {"theta": alpha / se["Alpha"], "kappa": alpha / se["Alpha"]}
    if name == "negbinp":
        assert t["WORKING"] == pytest.approx(-0.027, abs=0.0005)  # printed -0.20
        del t_ratios["WORKING"]
        check({"PUBLIC": t_ratios.pop("PUBLIC")}, t, units=2)  # 1.489 against 1.50; its coefficient is as printed
        check(ref["standard_errors"], se)
    check(ref["values"], ours, units=1)
    check(t_ratios, t, units=1)
    check({"loglike": ref["loglike"]}, {"loglike": model.stats["loglike"]})


@pytest.mark.slow
@pytest.mark.reference("vuong", ref="Greene (2008), Economics Letters 99, section 3 (men, German health care data)",
                       what="Vuong's statistic for NB2 against NB1 (eq. 2-16), the Table 2 specification",
                       tol="half a unit in the last printed digit")
def test_vuong_nb2_against_nb1(health, published):
    men = health[health["FEMALE"] == 0]
    nb2, nb1 = (fit(men, TABLE_2, NegativeBinomial(form=form)) for form in ("nb2", "nb1"))
    result = vuong(nb2, nb1)
    check({"V": published["table_2"]["vuong"]["nb2_against_nb1"]}, {"V": result.statistic})
    assert result.details["favours"] == "the second" and not result.reject()


@pytest.mark.reference("Equation", ref="Greene's NLOGIT output, Econometrics I slides, part 20 (German health care data)",
                       what="Poisson: the likelihood ratio and Wald tests that three slopes are zero; Poissons for men "
                            "and women apart and pooled",
                       tol="half a unit in the last printed digit; log likelihoods 5e-5")
def test_tests_and_groups(health, published):
    ref = published["econometrics_i"]["three_regressors"]
    model = fit(health, "DOCVIS ~ FEMALE + HHNINC + EDUC", Poisson())
    restricted = fit(health, "DOCVIS ~ 1", Poisson())
    check({k: ref[k] for k in ("loglike", "restricted_loglike")},
          {"loglike": model.stats["loglike"], "restricted_loglike": restricted.stats["loglike"]})
    check(ref["values"], table(model))
    lr = 2 * (model.stats["loglike"] - restricted.stats["loglike"])
    wald = model.wald("FEMALE = 0, HHNINC = 0, EDUC = 0").statistic
    check({"lr": ref["lr"], "wald": ref["wald"]}, {"lr": lr, "wald": wald})

    groups = published["econometrics_i"]["by_sex"]
    for group, rows in (("pooled", health), ("male", health[health["FEMALE"] == 0]),
                        ("female", health[health["FEMALE"] == 1])):
        model = fit(rows, "DOCVIS ~ AGE + EDUC + HSAT + HHNINC + HHKIDS", Poisson())
        assert model.stats["loglike"] == pytest.approx(float(groups["loglike"][group]), abs=LOGLIKE), group
        check(groups["values"][group], table(model))
        check(groups["standard_errors"][group], table(model, "se"))


@pytest.mark.reference("Equation", ref="Greene's NLOGIT output, Econometrics I slides, part 20 (Mroz's data)",
                       what="Poisson for the number of children: log likelihood, coefficients, standard errors",
                       tol="half a unit in the last printed digit")
def test_mroz_children(published):
    if not greene.available("mroz"):
        pytest.skip("Greene's Table F5.1 is not downloaded: run the notebook (no licence to keep it here is stated)")
    frame = greene.mroz()
    frame["KIDS_N"] = frame["KL6"] + frame["K618"]
    frame["INCOME"], frame["WIFEINC"] = frame["FAMINC"] / 10000, frame["WW"] * frame["WHRS"] / 1000
    ref = published["econometrics_i"]["mroz_kids"]
    model = fit(frame, "KIDS_N ~ WA + WE + INCOME + WIFEINC", Poisson())
    check({"loglike": ref["loglike"]}, {"loglike": model.stats["loglike"]})
    check(ref["values"], table(model))
    check(ref["standard_errors"], table(model, "se"))


@pytest.mark.reference("murphy_topel", ref="Greene's NLOGIT output, Econometrics I slides, part 20 (Mroz's data)",
                       what="Two-step logit with the Poisson's fitted count: estimates, standard errors and Murphy-Topel "
                            "corrected standard errors",
                       tol="half a unit in the last printed digit")
def test_mroz_two_step(published):
    if not greene.available("mroz"):
        pytest.skip("Greene's Table F5.1 is not downloaded: run the notebook (no licence to keep it here is stated)")
    frame = greene.mroz().reset_index(drop=True)
    frame["KIDS_N"] = frame["KL6"] + frame["K618"]
    frame["INCOME"], frame["WIFEINC"] = frame["FAMINC"] / 10000, frame["WW"] * frame["WHRS"] / 1000
    data = Dataset.from_frame(frame, entity="obs")
    kids = Equation("KIDS_N ~ WA + WE + INCOME + WIFEINC", family=Poisson()).fit(data, method=ML())
    data = data.with_series(LAMBDA=kids.fitted)
    lfp = Equation("LFP ~ WA + WE + HA + HE + INCOME + LAMBDA", family=Logit()).fit(data, method=ML())
    corrected = murphy_topel(kids, lfp, generated="LAMBDA")
    ref = published["econometrics_i"]["mroz_two_step"]
    check({"loglike": ref["loglike"]}, {"loglike": lfp.stats["loglike"]})
    check(ref["values"], table(lfp))
    check(ref["standard_errors"], table(lfp, "se"))
    check(ref["corrected_standard_errors"], table(corrected, "se"))
