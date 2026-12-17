"""EViews programs translated: the estimators the other tests do not run (qreg, count, ordered, binary's extreme-value
link, heckit, gmm, arch's options), each estimate checked against statsmodels or a computation written here, and the
options that are refused or left out with their reasons."""

import numpy as np
import pandas as pd
import pytest

from pymetrix_eviews import translate_program

N = 120
INDEX = pd.period_range("1990Q1", periods=N, freq="Q", name="time")


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    rng = np.random.default_rng(20261217)
    x, z, w = rng.standard_normal(N), rng.standard_normal(N), rng.standard_normal(N)
    y = 1 + 2 * x - 0.5 * z + rng.standard_normal(N)
    sel = (0.3 + z + 0.5 * w + rng.standard_normal(N) > 0).astype(float)
    frame = pd.DataFrame({
        "time": INDEX.astype(str), "y": y, "x": x, "z": z, "w": w,
        "cnt": rng.negative_binomial(3, 3 / (3 + np.exp(0.4 + 0.5 * x))).astype(float),
        "ordv": np.digitize(y + rng.logistic(size=N), [0.0, 2.5]).astype(float),
        "d": (rng.gumbel(size=N) < 0.2 + x).astype(float),
        "sel": sel, "ys": np.where(sel == 1, y, np.nan)})
    path = tmp_path_factory.mktemp("estimators") / "ev.csv"
    frame.to_csv(path, index=False)
    out = frame.drop(columns="time")
    out.index = INDEX
    return path, out


def _run(lines, path):
    t = translate_program("wfopen ev\n" + "\n".join(lines) + "\n", bundle=path, read_options={"time": "time", "freq": "Q"})
    return t, t.run()["session"]


def _X(f, *names):
    return np.column_stack([np.ones(len(f)), *[f[n] for n in names]])


def test_estimators_against_statsmodels(data):
    sm = pytest.importorskip("statsmodels.api")
    from statsmodels.miscmodels.ordinal_model import OrderedModel
    from statsmodels.regression.quantile_regression import QuantReg

    path, f = data
    t, s = _run(["equation q1.qreg(quant=0.25) y c x z", "equation q2.qreg y c x", "equation p1.count(d=n) cnt c x",
                 "equation p2.count cnt c x", "equation o1.ordered(d=l) ordv c x", "equation b1.binary(d=x) d c x"], path)
    assert t.report.line(2).python.endswith("method=Quantile(q=0.25))") and t.report.line(3).python.endswith("method=Quantile())")
    np.testing.assert_allclose(s["q1"].params.values, QuantReg(f["y"], _X(f, "x", "z")).fit(q=0.25).params, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(s["q2"].params.values, QuantReg(f["y"], _X(f, "x")).fit(q=0.5).params, rtol=1e-5, atol=1e-6)
    # count(d=n): the negative binomial NB2, its dispersion estimated
    nb = sm.NegativeBinomial(f["cnt"], _X(f, "x"), loglike_method="nb2").fit(disp=0)
    np.testing.assert_allclose(s["p1"].params.values[:2], nb.params[:2], rtol=1e-4)
    assert "negative binomial" in t.report.line(4).reason
    np.testing.assert_allclose(s["p2"].params.values, sm.Poisson(f["cnt"], _X(f, "x")).fit(disp=0).params, rtol=1e-6)
    # ordered(d=l): the ordered logit, its constant dropped (the cut points stand for it)
    assert 'Equation("ordv ~ x", family=OrderedLogit()' in t.report.line(6).python
    assert "the constant is dropped" in t.report.line(6).reason
    om = OrderedModel(f["ordv"], f[["x"]], distr="logit").fit(method="bfgs", disp=0)
    assert float(s["o1"].params.values[0]) == pytest.approx(om.params["x"], rel=1e-4)
    # binary(d=x): EViews's extreme-value link F(v) = 1 - exp(-exp(v)), the complementary log-log
    glm = sm.GLM(f["d"], _X(f, "x"), family=sm.families.Binomial(sm.families.links.CLogLog())).fit()
    np.testing.assert_allclose(s["b1"].params.values, glm.params, rtol=1e-5)


def test_heckit_two_steps_by_hand(data):
    sm = pytest.importorskip("statsmodels.api")
    from scipy import stats

    path, f = data
    t, s = _run(["equation h1.heckit(2step) ys c x @ sel c z w", "equation h2.heckit ys c x @ sel c z w"], path)
    assert 'Heckman(selection="sel ~ z + w", estimator="twostep")' in t.report.line(2).python
    assert "maximum likelihood, EViews's default for heckit" in t.report.line(3).reason
    # Heckman's two steps: a probit of selection, then least squares with the inverse Mills ratio on the selected
    g = sm.Probit(f["sel"], _X(f, "z", "w")).fit(disp=0).params.to_numpy()
    index = _X(f, "z", "w") @ g
    mills = stats.norm.pdf(index) / stats.norm.cdf(index)
    chosen = f["sel"].to_numpy() == 1
    X = np.column_stack([_X(f, "x"), mills])[chosen]
    b = np.linalg.lstsq(X, f["ys"].to_numpy()[chosen], rcond=None)[0]
    np.testing.assert_allclose(s["h1"].params.values[:2], b[:2], rtol=1e-5)
    assert s["h2"].params.values[1] == pytest.approx(b[1], abs=0.3)  # ML near the two-step estimate


def test_gmm_just_identified_is_iv(data):
    path, f = data
    t, s = _run(["equation g1.gmm y c x @ c z", "equation g2.gmm(instwgt=hac) y c x @ c z"], path)
    assert t.report.line(2).python.endswith('method=GMM(instruments=("z",)))')
    assert 'cov="hac"' in t.report.line(3).python and "Newey-West" in t.report.line(3).reason
    # one instrument for one regressor: GMM is IV whatever the weights, b = (Z'X)^-1 Z'y
    Z, X = _X(f, "z"), _X(f, "x")
    b = np.linalg.solve(Z.T @ X, Z.T @ f["y"].to_numpy())
    np.testing.assert_allclose(s["g1"].params.values, b, rtol=1e-8)
    np.testing.assert_allclose(s["g2"].params.values, b, rtol=1e-8)


@pytest.mark.parametrize("line, python", [
    ("equation g.arch(1,1) y c x", 'variance=GARCH(arch=1, garch=1)'),
    ("equation g.arch(2,1) y c x", 'variance=GARCH(arch=2, garch=1)'),
    ("equation g.arch(tdist) y c x", 'variance=GARCH(arch=1, garch=1, dist="t")'),
    ("equation g.arch(egarch, dist=ged) y c x", 'variance=EGARCH(arch=1, garch=1, dist="ged")'),
    ("equation g.arch(thrsh=1) y c x", 'variance=GARCH(arch=1, garch=1, asym=1)'),
    ("equation o.ordered(d=x) ordv x", 'Equation("ordv ~ x - 1", family=OrderedCLogLog()'),
    ("equation t.censored(l=0, r=9) y c x", 'family=Tobit(left=0.0, right=9.0)'),
    ("equation t.censored y c x", 'family=Tobit(left=0.0)'),
    ("equation b.binary d c x", 'family=Probit()'),
    ("equation l.ls(h) y c x", 'method=OLS(cov="white")'),
    ("equation l.ls(n) y c x", 'method=OLS(cov="hac")'),
    ("equation l.ls(cov=ordinary) y c x", 'Equation("y ~ x", name="l").fit(ev)'),
    ("equation l.ls y c x ar(1) ma(1)", 'errors=ARMA(ar=1, ma=1)'),
    ("equation l.liml(cov=white) y c x @ c z", 'method=LIML(endog=("x",), instruments=("z",), cov="white")'),
])
def test_options_translated(data, line, python):
    path, _ = data
    t = translate_program(f"wfopen ev\n{line}\n", bundle=path, read_options={"time": "time", "freq": "Q"})
    row = t.report.line(2)
    assert row.status in ("translated", "translated with a note"), row.reason
    assert python in row.python


@pytest.mark.parametrize("line, status, words", [
    ("equation q.qreg(quant=abc) y c x", "left out", "qreg(quant=abc) is not a number"),
    ("equation p.count(d=b) cnt c x", "left out", "count(d=b) is not translated"),
    ("equation o.ordered(d=q) ordv x", "left out", "ordered(d=q) is not translated"),
    ("equation b.binary(d=q) d c x", "left out", "binary(d=q) is not translated"),
    ("equation t.censored(d=l) y c x", "left out", "logistic and extreme-value errors are a gap"),
    ("equation t.censored(i) y c x", "left out", "limits given as series (i) or truncation (t)"),
    ("equation t.censored(l=lo) y c x", "left out", "censoring limits given as series"),
    ("equation g.arch(dist=xx) y c x", "left out", "arch(dist=xx) is not translated"),
    ("equation g.gmm(instwgt=foo) y c x @ c z", "left out", "gmm(instwgt=foo) is not translated"),
    ("equation l.ls(cov=foo) y c x", "left out", "cov=foo is not translated"),
    ("equation l.ls(wgt=1) y c x", "left out", "ls's option wgt is not translated"),
    ("equation l.ls(cov=hac) y c x ma(1)", "left out", "HAC standard errors with ARMA terms"),
    ("equation l.ls y c x @ z", "left out", "ls with @ in its specification"),
    ("equation l.tsls y = c(1) + c(2)*x @ c z", "left out", "tsls with an expression specification"),
    ("equation h.heckit ys c x @ sel", "error", "heckit's selection equation is"),
    ("equation i.tsls y c x z", "error", "tsls takes the specification, then @"),
    ("equation e.foo y c x", "left out", "foo is not an estimation method translated here"),
    ("equation e.ls", "error", "ls needs a specification"),
])
def test_options_refused_say_why(data, line, status, words):
    path, _ = data
    t = translate_program(f"wfopen ev\n{line}\n", bundle=path, read_options={"time": "time", "freq": "Q"})
    row = t.report.line(2)
    assert row.status == status and words in row.reason, (row.status, row.reason)


def test_instruments_without_c_say_so(data):
    path, _ = data
    t = translate_program("wfopen ev\nequation i.tsls y c x @ z\n", bundle=path, read_options={"time": "time", "freq": "Q"})
    assert "the instruments have no c" in t.report.line(2).reason
