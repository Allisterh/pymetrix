"""The task pages ("How do I…", src/pymetrix/howto): each follows the template, its code runs as written and gives the
numbers it quotes, its steps in the app give the same results as its code (each step run as the dialog's command,
with the fields as the page names them), its links resolve, and the help, the Help menu and Ctrl+K reach it.

Independent checks: Breusch-Godfrey against statsmodels' on the same regression built by hand; Engle-Granger's
statistic against statsmodels' coint; the rational-expectations solution substituted back into the model's equations
(its expectations from the decision rules), and the IRIS file's solution against the Dynare file's; the connectors'
series against the recorded responses read by hand (no page's test uses the network); the VAR against statsmodels' VAR
(coefficients, the Cholesky factor, the forecast); the conditional forecast against the least-norm shocks worked out
by hand; the seasonal factors against the pattern the series was made from and statsmodels' STL; the EViews model's
impact multiplier against 1 / (1 - c(2)) and its program's estimates against least squares by NumPy; the AR(1)
backtest against forecasts made by hand at each origin; the reconciliation against the same constrained least-squares
problem solved through its KKT system; the translated EViews program's equation against least squares by NumPy on
the CSV file; the factor model with blocks against statsmodels' DynamicFactorMQ called directly, and its nowcast's
interval against statsmodels' conf_int."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import re
import textwrap
import warnings
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
import pytest

from pymetrix import help as hp
from pymetrix import howto
from pymetrix.commands.project import ProjectTrustWarning

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT / "docs" / "how-do-i" / "README.md"
PAGES = {p.path.stem: p for p in howto.pages()}
SECTIONS = ["Before you start", "In the app", "In code", "Check the result", "Pitfalls", "See also"]


def _flat(text: str) -> str:
    """The page's prose as one line, without Markdown's backticks and bold: for finding what it names."""
    return re.sub(r"\s+", " ", text.replace("`", "").replace("**", ""))


def _files(text: str) -> dict[str, str]:
    """The files the page shows in ```text <name> fences (indented in a list item or not), as written."""
    out = {}
    for m in re.finditer(r"^([ \t]*)```text ([^\s`]+)[ \t]*\n(.*?)^\1```", text, flags=re.M | re.S):
        out[m.group(2)] = textwrap.dedent(m.group(3))
    return out


def _code(text: str) -> list[str]:
    return re.findall(r"^```python\n(.*?)^```", text, flags=re.M | re.S)


FIXTURES = ROOT / "tests" / "fixtures" / "connectors"
ROUTES = [  # (a pattern in the URL, the recorded response): the first that matches answers; as the connectors' tests
    ("ecb.europa.eu/service/dataflow/ECB/EXR/latest?references=all", "search/ecb_exr_structure.xml"),
    ("ecb.europa.eu/service/dataflow/ECB", "search/ecb_dataflows.xml"),
    ("/categoryscheme/", "search/sdmx_no_flow.xml"),
    ("data-api.ecb.europa.eu/service/data/", "ecb_exr.csv"),
    ("fredgraph.csv?id=GDPC1", "fred_gdpc1.csv"),
    ("fredgraph.csv?id=UNRATE", "fred_unrate.csv"),
    ("worldbank.org/v2/sources?", "search/wb_sources.json"),
    ("worldbank.org/v2/source/2/indicator", "search/wb_source2_indicators_p{page}.json"),
    ("worldbank.org/v2/topic?", "search/wb_topics.json"),
    ("worldbank.org/v2/country?", "search/wb_countries.json"),
    ("worldbank.org/v2/country/WSM;TON/indicator/NY.GDP.MKTP.CD", "wb_page{page}.json"),
    ("pacificdata.org/rest/data/DF_CPI/A.FJ.INF._T", "pdh_cpi.csv"),
    ("api.db.nomics.world/v22/series?series_ids=IMF/CPI/M.FJ.PCPI_IX&", "dbnomics/series_observations.json"),
    ("data.api.abs.gov.au/rest/data/CPI/1.10001.10.50.Q", "abs_cpi.csv"),
    ("sdmx.ilo.org/rest/data/DF_UNE_2EAP_SEX_AGE_RT/AUS+NZL.A.UNE_2EAP_RT.SEX_T.AGE_YTHADULT_YGE15", "ilo_une.csv"),
]


def _recorded(url: str, headers=None) -> bytes:
    """A connector's request answered from the recorded responses (tests/fixtures/connectors): never the network
    (``headers``, such as the Accept header some SDMX providers are asked with, do not change the answer)."""
    page = re.search(r"[?&]page=(\d+)", url)
    for pattern, name in ROUTES:
        if pattern in url:
            return (FIXTURES / name.format(page=page.group(1) if page else 1)).read_bytes()
    raise AssertionError(f"a task page asked for {url}, which has no recorded response")


@contextlib.contextmanager
def _offline(home: Path):
    """The connectors answered from the recorded responses, with a cache and settings of their own."""
    from pymetrix import connectors
    from pymetrix.ext import connectors as ext

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(ext, "_get", _recorded)
        mp.setenv("PYMETRIX_HOME", str(home))
        mp.delenv("FRED_API_KEY", raising=False)
        connectors.set_api_key("fred", None)
        yield


def _has_plugin(page) -> bool:
    """The page's plugin is installed: importable, and loaded as a plugin (the core-only run has neither)."""
    if not page.plugin:
        return True
    from pymetrix.plugins import plugins

    return (importlib.util.find_spec(page.plugin.replace("-", "_")) is not None
            and page.plugin in {getattr(p, "name", "") for p in plugins()})


def _run(stem: str, folder: Path) -> dict:
    """The page's code blocks in order, as one script, in ``folder`` with the page's files written out."""
    page = PAGES[stem]
    for name, content in _files(page.text).items():
        (folder / name).write_text(content, encoding="utf-8")
    scope: dict = {"__name__": f"howto_{stem}"}
    here = os.getcwd()
    os.chdir(folder)
    try:
        with warnings.catch_warnings(), _offline(folder / "home"):
            warnings.simplefilter("ignore", FutureWarning)
            warnings.simplefilter("ignore", ProjectTrustWarning)  # the page opens a project without trusting it
            for i, block in enumerate(_code(page.text), 1):
                exec(compile(block, f"{page.path.name}, block {i}", "exec"), scope)  # noqa: S102 - our own page
    finally:
        os.chdir(here)
        import matplotlib.pyplot as plt

        plt.close("all")
    scope["__folder__"] = folder
    return scope


@pytest.fixture(scope="module")
def ran(tmp_path_factory) -> dict:
    """Every page run once; a page whose plugin is not installed (the core-only run) is not run."""
    return {stem: _run(stem, tmp_path_factory.mktemp(stem)) for stem, page in PAGES.items() if _has_plugin(page)}


def _ran(ran: dict, stem: str) -> dict:
    if stem not in ran:
        pytest.skip(f"{PAGES[stem].plugin} is not installed")
    return ran[stem]


# -- the template ------------------------------------------------------------------------------------------------------


ORDER = ["estimate-and-test-an-equation", "load-data-with-browse-series", "estimate-a-var", "bring-in-an-iris-or-dynare-model",
         "run-a-forecast-round", "save-and-share-a-project", "cointegration-in-a-short-sample", "seasonally-adjust-a-series",
         "bring-in-an-eviews-model", "run-a-script-in-the-app", "make-a-report", "check-a-forecasts-record",
         "solve-a-large-backward-looking-model", "reconcile-components-to-a-total", "translate-an-eviews-program",
         "nowcast-gdp", "estimate-the-effect-of-a-policy-change", "check-whether-a-result-survives", "make-a-surveillance-heatmap",
         "evaluate-early-warning-signals",
         "assess-debt-sustainability", "build-a-qpm-forecast", "estimate-a-policy-effect-with-treated-and-comparison-groups",
         "take-potential-output-into-a-qpm-round", "measure-central-bank-communication", "build-a-financial-conditions-index"]


def test_the_pages_are_there_in_the_plans_order():
    assert list(PAGES) == ORDER
    assert [p.order for p in PAGES.values()] == list(range(1, len(ORDER) + 1))  # the plan's numbers
    plan = PLAN.read_text(encoding="utf-8")
    rows = re.findall(r"^\| (\d+) \| ([^|]+?) \|.*\| (\w[\w ()]*) \|$", plan, flags=re.M)
    assert [title for _, title, _ in rows] == [p.title + (f" (the `{p.plugin}` plugin)" if p.plugin else "")
                                              for p in PAGES.values()]
    assert {status for _, _, status in rows} == {"written"}
    assert [p.plugin for p in PAGES.values() if p.plugin] == ["pymetrix-macro", "pymetrix-eviews", "pymetrix-fiscal", "pymetrix-macro",
                                                                      "pymetrix-macro", "pymetrix-text"]


@pytest.mark.parametrize("stem", sorted(PAGES))
def test_each_page_follows_the_template(stem):
    page = PAGES[stem]
    meta = hp._front_matter(page.path.read_text(encoding="utf-8"))[0]
    assert {"summary", "audience", "order"} <= set(meta) and page.summary and page.audience
    lines = page.text.splitlines()
    assert lines[0].startswith("# ") and lines[0][2:] == page.title
    goal = page.text.split("\n\n")[1]
    assert not goal.startswith("#") and len(goal.split()) >= 15  # the goal, before the first section
    headings = re.findall(r"^## (.+)$", page.text, flags=re.M)
    assert headings == SECTIONS
    steps = page.text.split("## In the app")[1].split("\n## ")[0]
    assert re.search(r"^1\. ", steps, flags=re.M) and "→" in steps  # numbered steps with menu paths
    assert _code(page.text), "a page has code"
    pitfalls = page.text.split("## Pitfalls")[1].split("\n## ")[0]
    assert all(item.startswith("- **") for item in re.findall(r"^- .*", pitfalls, flags=re.M))


def test_the_plan_lists_every_page_and_the_template():
    plan = PLAN.read_text(encoding="utf-8")
    for page in PAGES.values():
        assert f"](../../src/pymetrix/howto/{page.path.name})" in plan and page.title in plan
    for section in SECTIONS:
        assert f"**{section}**" in plan
    rows = re.findall(r"^\| (\d+) \|", plan, flags=re.M)
    assert len(rows) >= 10 and rows == [str(k) for k in range(1, len(rows) + 1)]  # 10 to 15 tasks, in priority order


# -- the code runs and gives the numbers the pages quote -------------------------------------------------------------


def test_estimate_and_test_an_equation(ran):
    text = _flat(PAGES["estimate-and-test-an-equation"].text)
    s = ran["estimate-and-test-an-equation"]
    fit, bg, ecm, white = s["fit"], s["bg"], s["ecm"], s["ecm_white"]
    assert (round(bg.statistic, 2), round(bg.p_value, 4)) == (23.46, 0.0001) and bg.reject(0.05)
    assert "23.46 and 0.0001" in text and "p-value 0.0001" in text
    assert round(fit.correlogram(lags=8).to_frame()["AC"].iloc[0], 2) == -0.40 and "-0.40" in text
    table = ecm.diagnostics().to_frame().set_index("test")["p-value"]
    assert round(table["Breusch-Godfrey LM"], 2) == 0.78 and round(table["Jarque-Bera"], 3) == 0.053
    assert round(table["Breusch-Pagan (Koenker)"], 4) == 0.0007 and table["RESET"] > 0.05
    assert "Breusch-Godfrey 0.78, Jarque-Bera 0.053; Breusch-Pagan 0.0007" in text
    assert "no longer rejects (0.78), nor do Jarque-Bera (0.053) and RESET; Breusch-Pagan does (0.0007)" in text
    assert not ecm.test("breusch_godfrey", lags=4).reject(0.05) and ecm.test("breusch_pagan").reject(0.05)
    assert (len(fit.resid), len(ecm.resid)) == (98, 99) and "98 observations" in text and "99 for ecm" in text
    assert [str(p) for p in fit.provenance.sample] == ["2000Q3", "2024Q4"] and [str(p) for p in ecm.provenance.sample] == ["2000Q2", "2024Q4"]
    np.testing.assert_allclose(white.params.values, ecm.params.values, rtol=1e-12)  # White: the same coefficients
    assert (round(ecm.params["log(c[-1])"], 2), round(ecm.params["log(y[-1])"], 2)) == (-0.75, 0.72) and "-0.75" in text
    k = list(ecm.params.names).index("log(c[-1])")
    assert (round(white.params.se[k], 3), round(ecm.params.se[k], 3)) == (0.137, 0.097) and "0.137 against 0.097" in text
    assert "White (HC1) standard errors" in str(white.summary())


def test_breusch_godfrey_is_statsmodels_on_the_same_regression(ran):
    sm = pytest.importorskip("statsmodels.api")
    from statsmodels.stats.diagnostic import acorr_breusch_godfrey

    frame = ran["estimate-and-test-an-equation"]["data"].frame
    dlc, dly = np.log(frame["c"]).diff(), np.log(frame["y"]).diff()
    rows = pd.concat([dlc, dly, dlc.shift()], axis=1).dropna()
    by_hand = sm.OLS(rows.iloc[:, 0], sm.add_constant(rows.iloc[:, 1:])).fit()
    stat, p = acorr_breusch_godfrey(by_hand, nlags=4)[:2]
    bg = ran["estimate-and-test-an-equation"]["bg"]
    assert bg.statistic == pytest.approx(stat, rel=1e-9) and bg.p_value == pytest.approx(p, rel=1e-9)


def test_bring_in_an_iris_or_dynare_model(ran):
    text = _flat(PAGES["bring-in-an-iris-or-dynare-model"].text)
    s = _ran(ran, "bring-in-an-iris-or-dynare-model")
    nk, sol, mod, irf = s["nk"], s["sol"], s["mod"], s["irf"]
    assert nk.check().ok and (sol.n_stable, sol.n_predetermined) == (1, 1)
    assert "Blanchard-Kahn: stable roots 1 (unit roots included), predetermined variables 1" in str(sol.roots())
    assert "Blanchard-Kahn: stable roots 1 (unit roots included), predetermined variables 1" in text
    assert "0.5406    stable" in str(sol.roots()) and "The stable root is 0.54" in text
    rules = sol.rules().to_frame().set_index("")
    assert round(rules.loc["y", "ei"], 2) == -1.97 and "-1.97" in text
    assert round(irf.to_frame()["y <- ei"].iloc[0], 3) == -0.394 and "-0.394" in text
    assert irf.to_frame()["y <- ei"].iloc[0] == pytest.approx(0.2 * rules.loc["y", "ei"], rel=1e-12)  # one s.d.: 0.2
    assert all(abs(v) < 1e-12 for v in nk.steady_state().values.values())
    assert mod.commands == ("steady", "check", "stoch_simul(order=1, irf=20) y pi i") and str(mod.commands) in text
    assert nk.shock_sd == mod.shock_sd == {"ey": 0.5, "epi": 0.3, "ei": 0.2}
    from pymetrix.models import ModelError

    with pytest.raises(ModelError, match=r"no values for the parameters \['phi'\]"):  # what the page says of phi
        from pymetrix import read_iris

        read_iris(str(s["__folder__"] / "nk.model"))
    with pytest.raises(ModelError, match="not unique"):  # phi=0.8: indeterminacy, as the page says
        read_iris(str(s["__folder__"] / "nk.model"), params={"phi": 0.8}).solve()
    assert "phi=0.8" in text and "The solution is not unique" in text


def test_the_solution_satisfies_the_models_equations(ran):
    """The decision rules substituted into the three equations, with the expectations they imply, leave nothing."""
    s = _ran(ran, "bring-in-an-iris-or-dynare-model")
    rules = s["sol"].rules().to_frame().set_index("")
    sig, bet, kap, rho, phi = 1, 0.99, 0.1, 0.8, 1.5
    rng = np.random.default_rng(0)
    for _ in range(5):
        lag, e = rng.normal(), dict(zip(("ey", "epi", "ei"), rng.normal(size=3)))
        x = {v: rules.loc[v, "i[-1]"] * lag + sum(rules.loc[v, k] * e[k] for k in e) for v in ("y", "pi", "i")}
        ahead = {v: rules.loc[v, "i[-1]"] * x["i"] for v in ("y", "pi")}  # E_t x_{t+1}: the shocks' mean is zero
        assert x["y"] == pytest.approx(ahead["y"] - sig * (x["i"] - ahead["pi"]) + e["ey"], abs=1e-12)
        assert x["pi"] == pytest.approx(bet * ahead["pi"] + kap * x["y"] + e["epi"], abs=1e-12)
        assert x["i"] == pytest.approx(rho * lag + (1 - rho) * (phi * x["pi"] + 0.5 * x["y"]) + e["ei"], abs=1e-12)
    np.testing.assert_allclose(s["dyn"].irf(20).values, s["sol"].irf(20).values, atol=1e-12)


def test_cointegration_in_a_short_sample(ran):
    text = _flat(PAGES["cointegration-in-a-short-sample"].text)
    s = ran["cointegration-in-a-short-sample"]
    annual, eg, mk, adf_ly, adf_lc = s["annual"], s["eg"], s["eg_mackinnon"], s["adf_ly"], s["adf_lc"]
    assert len(annual.frame) == 25 and str(annual.frame.index[0]) == "2000" and str(annual.frame.index[-1]) == "2024"
    assert (round(eg.statistic, 2), eg.p_value) == (-5.40, 0.007) and "-5.40 and 0.007" in text
    assert round(eg.critical_values["5%"], 2) == -4.48 and round(mk.critical_values["5%"], 2) == -4.20
    assert "-4.48 against -4.20" in text and eg.distribution == "simulated for this sample" and mk.distribution == "MacKinnon"
    assert round(adf_ly.p_value, 2) == 0.87 and adf_lc.p_value > 0.1 and "0.87" in text
    assert round(adf_ly.critical_values["5%"], 2) == -3.96 and "-3.96 against -3.61" in text
    assert round(annual.test("adf", "ly", trend="ct", max_lags=1).critical_values["5%"], 2) == -3.61
    assert round(eg.details["p-value MCSE"], 3) == 0.002 and "0.007 and 0.002" in text
    note = "simulated for this sample: 2000 draws of 2 independent Gaussian random walks of 25 observations, trend ct"
    assert note in eg.details["note"] and note in text
    other = annual.test("engle_granger", "ly, lc", trend="ct", max_lags=1, critical_values="simulated")
    assert (round(other.statistic, 2), round(other.p_value, 3)) == (-5.29, 0.009) and "-5.29, p-value 0.009" in text
    assert eg.provenance.seed == 0 and eg.provenance.method["simulation"]["draws"] == 2000
    import statsmodels.tsa.stattools as st  # the statistic is statsmodels' coint's

    frame = annual.frame
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref = st.coint(frame["lc"].to_numpy(), frame[["ly"]].to_numpy(), trend="ct", maxlag=1, autolag="aic")
    assert eg.statistic == pytest.approx(ref[0], rel=1e-9) and mk.p_value == pytest.approx(ref[1], rel=1e-9)
    assert int(np.ceil(12 * (25 / 100) ** 0.25)) == 9 and "up to 9 lags" in text  # statsmodels' default largest lag


def test_load_data_with_browse_series(ran):
    """The connectors' series are the recorded responses, read by hand; the script's address reads them again."""
    text = _flat(PAGES["load-data-with-browse-series"].text)
    s = ran["load-data-with-browse-series"]
    assert [f.code for f in s["flows"]] == ["ECB/EXR"] and s["flows"][0].title == "Exchange Rates"
    assert s["address"] == "sdmx://ECB/EXR/M.USD+GBP.EUR.SP00.A" and f"'{s['address']}'" in text
    assert [d.id for d in s["exr"].dimensions] == ["FREQ", "CURRENCY", "CURRENCY_DENOM", "EXR_TYPE", "EXR_SUFFIX"]
    fx, gdp, wb = s["fx"], s["gdp"], s["wb"]
    raw = pd.read_csv(FIXTURES / "ecb_exr.csv")
    for code, name in (("USD", "usd"), ("GBP", "gbp")):
        rows = raw[raw["CURRENCY"] == code]
        np.testing.assert_allclose(fx[name].to_numpy(), rows["OBS_VALUE"].to_numpy(), rtol=1e-12)
        assert [str(p) for p in fx.frame.index] == list(rows["TIME_PERIOD"])
    assert fx.frame.index.freqstr.startswith("M") and gdp.frame.index.freqstr.startswith("Q") and wb.kind == "panel"
    assert fx.variables["usd"].label == "US dollar/Euro ECB reference exchange rate" and fx.variables["usd"].label in text
    assert fx.variables["usd"].source == "ECB SDMX: EXR/M.USD+GBP.EUR.SP00.A" and fx.variables["usd"].source in text
    assert gdp.variables["gdpc1"].source == "FRED, Federal Reserve Bank of St. Louis: GDPC1" and gdp.variables["gdpc1"].source in text
    raw = pd.read_csv(FIXTURES / "fred_gdpc1.csv")
    np.testing.assert_allclose(gdp["gdpc1"].to_numpy(), raw["GDPC1"].to_numpy(), rtol=1e-12)
    assert sorted(wb.frame.index.get_level_values("country").unique()) == ["TON", "WSM"]
    assert wb.variables["ny_gdp_mktp_cd"].vintage.released is not None  # the World Bank says when it last updated
    assert s["connectors"].to_frame(s["found"])["code"].iloc[0] == "NY.GDP.MKTP.CD"
    inflation, cpi = s["inflation"], s["cpi"]
    assert list(inflation["df_cpi"])[:3] == [-1.7, 1.5, 6.1] and "Pacific Data Hub" in inflation.meta.license
    source = cpi.variables["m_fj_pcpi_ix"].source
    assert source == "International Monetary Fund (IMF) / CPI via DBnomics: M.FJ.PCPI_IX" and f"'{source}'" in text
    assert cpi.meta.license.startswith("International Monetary Fund (IMF) terms of use") and "Fiji" in text
    from pymetrix import Dataset

    assert Dataset.read(str(s["__folder__"] / "fx.parquet")).frame.equals(fx.frame)  # the values as loaded, kept
    with pytest.raises(ValueError, match="different frequencies"), _offline(s["__folder__"] / "home"):  # the pitfall
        Dataset.read("fred://GDPC1,UNRATE")


def test_get_data_as_the_page_uses_it(tmp_path):
    """Data → Get data…: the Source and its facet, the search, the dataflow's dimensions, the codes found by words and
    chosen, the key line, the basket, Dataset and Read, as the page says them; what it reads is the page's address,
    recorded as Dataset.read. The World Bank's countries, chosen in their list, become the address's option."""
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix import Dataset
    from pymetrix.commands import LoadFromConnector, Session
    from pymetrix import catalogues as K
    from pymetrix.ui.get_data_qt import get_data

    text = _flat(PAGES["load-data-with-browse-series"].text)
    with _offline(tmp_path):
        s = Session()
        g = get_data(s)
        g.set_source("sdmx")
        g.wait()
        labels = {w.text().replace("&", "") for w in g.dialog.findChildren(QtWidgets.QLabel)} | {
            w.text().replace("&", "") for w in g.dialog.findChildren(QtWidgets.QPushButton)}
        assert {"Source", "Search", "Dataset", "Read", "Add key to basket"} <= labels
        assert f"Source: {g.source.currentText()}" in text and "Source facet beside the search box ECB" in text
        assert g.chosen_facets() == {"source": "ECB"}
        g.search("exchange rates")
        g.wait()
        row = next(i for i, d in enumerate(g.results) if d.code == "ECB/EXR")
        assert g.results[row].title == "Exchange Rates" and "Exchange Rates (Code: ECB/EXR)" in text
        g.select_rows([row])
        g.wait()
        assert list(g.pickers) == ["FREQ", "CURRENCY", "CURRENCY_DENOM", "EXR_TYPE", "EXR_SUFFIX"]
        assert ("CURRENCY", "GBP") in [(d, c) for d, c, _ in g.find_codes("pound")] and "(pound finds GBP)" in text
        g.find_codes("")
        for dim, codes in (("FREQ", ["M"]), ("CURRENCY", ["USD", "GBP"]), ("CURRENCY_DENOM", ["EUR"]), ("EXR_TYPE", ["SP00"]),
                           ("EXR_SUFFIX", ["A"])):
            g.choose(dim, codes)
            assert f"{dim}: {' and '.join(codes)}" in text
        g.wait()
        assert g.key_preview.text() == "sdmx://ECB/EXR/M.GBP+USD.EUR.SP00.A" and g.key_preview.text() in text
        g.add_key()
        g.wait()
        g.name.setText("fx")
        g.set_short_name(0, "fx_key")  # a key of several series keeps the reader's names whatever is typed
        assert g.read() == ["fx"], g.last_error
        assert "fx = Dataset.read('sdmx://ECB/EXR/M.GBP+USD.EUR.SP00.A', vintage='latest')" in s.script()
        assert "fx = Dataset.read('sdmx://ECB/EXR/M.GBP+USD.EUR.SP00.A', vintage='latest')" in text
        assert sorted(s["fx"].names) == ["gbp", "usd"]
        assert s["fx"].frame.sort_index(axis=1).equals(Dataset.read("sdmx://ECB/EXR/M.USD+GBP.EUR.SP00.A").frame.sort_index(axis=1))
        g.set_source("worldbank")
        g.wait()
        assert g.rows_box.title() == "Countries (none: all)" and "Countries list" in text
        g.basket.clear()  # read: the next series in a basket of their own
        g.add([K.Description("worldbank", "NY.GDP.MKTP.CD", title="GDP (current US$)")])
        g.choose_rows(["WSM", "TON"])
        g.name.setText("wb")
        assert g.commands() == [LoadFromConnector("worldbank", "NY.GDP.MKTP.CD", name="wb", options="country=TON;WSM")]
        g.dialog.close()

def test_estimate_a_var(ran):
    """The VAR against statsmodels' on the same series: coefficients, the Cholesky factor of the residual covariance
    (the responses on impact) and the forecast."""
    text = _flat(PAGES["estimate-a-var"].text)
    s = ran["estimate-a-var"]
    var, irf, fc, data = s["var"], s["irf"], s["fc"], s["data"]
    assert var.lags == 1 and var.is_stable and round(max(abs(var.roots)), 2) == 0.33 and "largest root is 0.33" in text
    assert var.provenance.sample == ("2000Q3", "2024Q4") and len(var.resid) == 98 and "2000Q3 to 2024Q4, 98 observations" in text
    frame = irf.to_frame()
    assert round(frame["dli <- dly"].iloc[0], 2) == 0.64 and "0.64: investment's response" in text
    assert round(frame["dly <- dly"].iloc[0], 2) == 1.07 and frame["dly <- dli"].iloc[0] == 0 and "1.07" in text
    f = fc.to_frame()
    assert round(f["dly"].iloc[0], 2) == 0.63 and round(f["dly"].iloc[-1], 2) == 0.87 and "0.63 per cent in 2025Q1, then towards 0.87" in text
    assert round(data.frame["dly"].mean(), 2) == 0.88 and "sample's 0.88" in text
    sm = pytest.importorskip("statsmodels.tsa.api")
    rows = data.frame[["dly", "dli"]].dropna()
    ref = sm.VAR(rows.to_numpy()).fit(1)
    np.testing.assert_allclose([frame["dly <- dly"].iloc[0], frame["dli <- dly"].iloc[0], frame["dli <- dli"].iloc[0]],
                               np.linalg.cholesky(ref.sigma_u)[[0, 1, 1], [0, 0, 1]], rtol=1e-10)
    np.testing.assert_allclose(f[["dly", "dli"]].to_numpy(), ref.forecast(rows.to_numpy()[-1:], 8), rtol=1e-10)
    summary = str(var.summary())
    for row, values in (("const", ref.params[0]), ("dly[-1]", ref.params[1]), ("dli[-1]", ref.params[2])):
        line = next(x for x in summary.splitlines() if x.startswith(row))
        numbers = [float(v) for v in line.split()[1:]]
        np.testing.assert_allclose(numbers[0::2], values, atol=5e-5)  # the summary's 4 decimals
    assert "var v.ls 1 1 dly dli" in text


def test_run_a_forecast_round(ran):
    """The judgement's arithmetic, the store's files, and the scenario against the least-norm shocks worked out by
    hand (Waggoner and Zha: the most likely structural shocks that meet the conditions)."""
    text = _flat(PAGES["run-a-forecast-round"].text)
    s = ran["run-a-forecast-round"]
    base, scenario, var, fc, data = s["baseline"], s["scenario"], s["var"], s["fc"], s["data"]
    paths = base.to_frame()
    model = fc.to_frame()["dly"]
    assert paths["dly"].iloc[0] == pytest.approx(model.iloc[0] - 0.3) and paths["dly"].iloc[1] == pytest.approx(model.iloc[1] - 0.1)
    assert (round(model.iloc[0], 2), round(paths["dly"].iloc[0], 2)) == (0.63, 0.33) and "0.33: the model's 0.63, less 0.3" in text
    assert round(model.iloc[1], 2) == 0.92 and round(paths["dly"].iloc[1], 2) == 0.82 and "from 0.92 to 0.82" in text
    assert base.base["dly"].iloc[0] == pytest.approx(model.iloc[0]) and str(base.data_end) == "2024Q4" and "2024Q4" in text
    judged = base.judgement().to_frame()
    assert len(judged) == 2 and set(judged["reason"]) == {"a strike in January"}
    sc = scenario.base  # the scenario's paths before its judgement
    assert (sc["dli"].iloc[:4] == -2).all() and round(sc["dli"].iloc[4], 2) == 1.72 and "1.72 in 2026Q1" in text
    assert round(sc["dly"].iloc[0], 2) == -0.79 and "-0.79" in text
    # like for like first: the scenario against the model's baseline it was solved from, both before judgement
    effect = s["effect"]
    assert effect.iloc[0] == pytest.approx(sc["dly"].iloc[0] - model.iloc[0]) and round(effect.iloc[0], 2) == -1.42
    assert "-1.42" in text and "takes 1.42 points off" in text
    # the same judgement in the scenario: -1.09, and the revisions keep the like-for-like effect
    judged_sc = scenario.to_frame()["dly"]
    assert judged_sc.iloc[0] == pytest.approx(sc["dly"].iloc[0] - 0.3) and round(judged_sc.iloc[0], 2) == -1.09 and "-1.09" in text
    assert set(scenario.judgement().to_frame()["reason"]) == {"a strike in January"}
    rev = s["revisions"].to_frame()
    np.testing.assert_allclose(rev["dly revision"].to_numpy(), effect.to_numpy(), atol=1e-12)
    assert round(rev["dly revision"].iloc[0], 2) == -1.42 and "dly's revision in 2025Q1 is -1.42" in text
    # the mix the first pitfall warns of: the model's scenario against the adjusted baseline
    assert round(sc["dly"].iloc[0] - paths["dly"].iloc[0], 2) == -1.12 and "-1.12" in text
    # the fan chart: judgement recentres it, and its width is the model's (both edges of the 90% band move by -0.3)
    from pymetrix import ForecastRound
    from pymetrix.figures import Fan

    def band90(rnd):
        fan = next(layer for layer in rnd.plot(variables=["dly"]).panels[0].layers if isinstance(layer, Fan))
        i = list(fan.coverages).index(0.9)
        return fan.lower[i].loc["2025Q1"], fan.upper[i].loc["2025Q1"]

    model_round = ForecastRound.from_forecast("model", fc, data=data)
    np.testing.assert_allclose(np.subtract(band90(base), band90(model_round)), [-0.3, -0.3], atol=1e-10)
    assert ("Judgement recentres the fan chart on the adjusted path. Its width still comes from the model's forecast "
            "standard errors") in text
    folder = s["__folder__"] / "forecasts"
    assert sorted(p.name for p in folder.iterdir()) == ["2025Q1_baseline.json", "2025Q1_baseline.parquet",
                                                         "2025Q1_weak_investment.json", "2025Q1_weak_investment.parquet"]
    assert "2025Q1_baseline.parquet" in text and (s["__folder__"] / "round.html").stat().st_size > 0
    # the scenario by hand: x_t = c + A x_{t-1} + P e_t; the shocks e (8 of them) of least norm meeting dli = -2 in 2025
    B = np.asarray(var.params.values).reshape(2, 3)  # by equation: the constant, dly[-1], dli[-1]
    assert var.params.names[:3] == ("dly: const", "dly: dly[-1]", "dly: dli[-1]")
    c, A = B[:, 0], B[:, 1:]
    P = np.linalg.cholesky(np.asarray(var.sigma))
    last = data.frame[["dly", "dli"]].iloc[-1].to_numpy()
    free = [last]
    for _ in range(8):
        free.append(c + A @ free[-1])
    free = np.array(free[1:])
    M = np.zeros((8, 2, 8, 2))  # response of period t, variable i to shock j in period k
    for t in range(8):
        for k in range(t + 1):
            M[t, :, k, :] = np.linalg.matrix_power(A, t - k) @ P
    rows = M[:4, 1].reshape(4, 16)  # dli in 2025Q1 to 2025Q4
    e = np.linalg.pinv(rows) @ (-2 - free[:4, 1])
    path = free + np.einsum("tikj,kj->ti", M, e.reshape(8, 2))
    np.testing.assert_allclose(sc[["dly", "dli"]].to_numpy(), path, atol=1e-8)


def test_save_and_share_a_project(ran):
    text = _flat(PAGES["save-and-share-a-project"].text)
    s = ran["save-and-share-a-project"]
    mine, theirs, session = s["mine"], s["theirs"], s["session"]
    assert round(session["speed"], 2) == 0.75 and "0.75" in text
    assert set(mine.objects) == {"data", "ecm", "speed"} and mine["speed"] == session["speed"]
    np.testing.assert_array_equal(mine["ecm"].params.values, session["ecm"].params.values)
    assert set(theirs.objects) == {"data", "ecm"} and "speed" not in theirs.objects
    from pymetrix.commands.project import project_code

    assert project_code(s["__folder__"] / "consumption.pymx").steps == ("speed = -float(ecm.params['log(c[-1])'])",)
    script = (s["__folder__"] / "consumption.py").read_text(encoding="utf-8")
    line = "ecm = Equation('dlog(c) ~ dlog(y) + log(c)[-1] + log(y)[-1]').fit(data, method=OLS())"
    assert line in script and line in text


def test_seasonally_adjust_a_series(ran):
    """The factors against the pattern the series was made from, and against statsmodels' STL of its log."""
    text = _flat(PAGES["seasonally-adjust-a-series"].text)
    s = ran["seasonally-adjust-a-series"]
    data = s["data"]
    factors = data["sales_seasonal"]
    means = factors.groupby(factors.index.quarter).mean().round(3).tolist()
    assert means == [0.939, 1.003, 0.981, 1.085] and "0.939, 1.003, 0.981 and 1.085" in text
    np.testing.assert_allclose(means, [0.94, 1.00, 0.98, 1.08], atol=0.006)  # the pattern the series was made from
    np.testing.assert_allclose(data["sales_sa"], data["sales"] / factors, rtol=1e-12)
    assert round(data["sales_sa"]["2023Q4"], 1) == 119.2 and "119.2" in text
    made = data.variables["sales_sa"].derived_from  # the Variables tab's account of how it was made
    assert made == "sales seasonally adjusted (STL(seasonal=7, robust))" and made in text
    assert round(s["left"].test("wald", "seasonal[Q2] = 0, seasonal[Q3] = 0, seasonal[Q4] = 0").p_value, 2) == 0.47
    from pymetrix import Equation

    raw = Equation("dlog(sales) ~ seasonal()").fit(data).test("wald", "seasonal[Q2] = 0, seasonal[Q3] = 0, seasonal[Q4] = 0")
    assert raw.p_value < 1e-6 and "it rejects at any level" in text
    stl = pytest.importorskip("statsmodels.tsa.seasonal").STL
    ref = stl(np.log(data["sales"].to_numpy()), period=4, seasonal=7, robust=True).fit()
    np.testing.assert_allclose(np.exp(ref.seasonal), factors.to_numpy(), rtol=1e-10)
    assert not s["steadier"]["sales_seasonal"].equals(factors)


def test_bring_in_an_eviews_model(ran):
    """The scenario's impact against the multiplier 1 / (1 - c(2)); the program's estimates against least squares by
    NumPy on its sample; the text's coefficients are those estimates, rounded."""
    text = _flat(PAGES["bring-in-an-eviews-model"].text)
    s = ran["bring-in-an-eviews-model"]
    macro, data, base, effect = s["macro"], s["data"], s["base"], s["effect"]
    assert macro.model.params == {"c_1": 11.468, "c_2": 0.75145, "c_3": 4.9437, "c_4": 0.10745, "c_5": -0.06499}
    assert s["model"].check(data, ("2020Q1", "2024Q4")).ok
    assert effect["2020Q1"] == pytest.approx(5 / (1 - 0.75145), rel=1e-9) and round(effect["2020Q1"], 1) == 20.1
    assert round(1 / (1 - 0.75145), 2) == 4.02 and "4.02: 20.1" in text
    assert (round(base.solved()["y"]["2024Q4"], 1), round(data["y"]["2024Q4"], 1)) == (593.3, 584.3) and "593.3" in text
    frame = data.frame.loc["2001Q1":"2019Q4"]
    X = np.column_stack([np.ones(len(frame)), frame["y"]])
    cons = np.linalg.lstsq(X, frame["cons"].to_numpy(), rcond=None)[0]
    lagged = data.frame.shift().loc["2001Q1":"2019Q4"]
    X = np.column_stack([np.ones(len(frame)), lagged["y"], lagged["inv"]])
    inv = np.linalg.lstsq(X, frame["inv"].to_numpy(), rcond=None)[0]
    fitted = [np.asarray(eq.params.values) for eq in s["fitted"].model.equations[:2]]
    np.testing.assert_allclose(fitted[0], cons, rtol=1e-9)
    np.testing.assert_allclose(fitted[1], inv, rtol=1e-9)
    text_values = [11.468, 0.75145, 4.9437, 0.10745, -0.06499]
    np.testing.assert_allclose(np.concatenate([cons, inv]), text_values, rtol=5e-4)  # the text: the estimates, rounded
    from pymetrix.models.source import ModelSource

    problems = [d.message for d in ModelSource(_files(PAGES["bring-in-an-eviews-model"].text)["macro.prg"], "eviews").check().diagnostics]
    assert any("is estimated: give data" in p for p in problems) and "is estimated: give data" in text


def test_run_a_script_in_the_app(ran):
    text = _flat(PAGES["run-a-script-in-the-app"].text)
    s = ran["run-a-script-in-the-app"]
    session, found = s["session"], s["found"]
    assert round(found["speed"], 2) == 0.75 and session["speed"] == found["speed"] and "speed of adjustment: 0.75" in text
    assert sorted(session.objects) == ["data", "ecm", "speed"] and "['data', 'ecm', 'speed']" in text
    script = session.script()
    assert script.startswith("from pymetrix import *") and 'ecm = Equation("dlog(c) ~ dlog(y) + log(c)[-1] + log(y)[-1]").fit(data)' in script
    ns: dict = {}
    exec(script, ns)  # noqa: S102 - View → Script, run as it is
    assert ns["speed"] == found["speed"]


def test_make_a_report(ran):
    """Both reports, from code and from the outline, have the page's headings, caption, tables and appendix."""
    s = ran["make-a-report"]
    text = _flat(PAGES["make-a-report"].text)
    pages = [(s["__folder__"] / name).read_text(encoding="utf-8") for name in ("consumption.html", "outline.html")]
    for html in pages:
        headings = re.findall(r"<h[1-3][^>]*>(.*?)</h", html)
        assert headings == ["Consumption", "The consumption function", "Appendix: where the numbers come from"]
        plain = re.sub(r"<[^>]+>", " ", html)
        assert "Tests of the residuals" in plain and "Breusch-Godfrey" in plain and "Consumption returns" in plain
        assert re.search(r"OLS\s+2000Q2 to 2024Q4\s+99", plain) and "Forecasting team" in plain
    assert round(s["ecm"].params["log(c[-1])"], 2) == -0.75 and "-0.75" in text
    assert "report.save('outline.html')" in s["session"].script() and "report.save('outline.html')" in text
    assert len(s["session"].report_outline) == 4


def test_check_a_forecasts_record(ran):
    """The AR(1)'s one-step forecasts made by hand at each origin, by least squares on the data to that origin."""
    text = _flat(PAGES["check-a-forecasts-record"].text)
    s = ran["check-a-forecasts-record"]
    bt_var, bt_ar, dm, data = s["bt_var"], s["bt_ar"], s["dm"], s["data"]
    acc_var, acc_ar = bt_var.accuracy().to_frame(), bt_ar.accuracy().to_frame()
    assert (acc_var["n"] == 32).all() and round(acc_var.loc["dly, h=1", "RMSE"], 3) == 0.833 and "RMSE 0.833" in text
    assert round(acc_ar.loc["dly, h=1", "RMSE"], 3) == 0.829 and "RMSE 0.829" in text and "0.829" in text
    assert round(acc_var.loc["dly, h=1", "mean error"], 2) == -0.25 and "mean error -0.25" in text
    assert (round(dm.statistic, 2), round(dm.p_value, 2)) == (0.37, 0.71) and "statistic 0.37, p-value 0.71" in text
    assert round(bt_var.efficiency("dly", 1).p_value, 2) == 0.19 and "p-value 0.19" in text
    errors = bt_ar.errors
    assert np.allclose(errors["error"], errors["actual"] - errors["forecast"])  # the outcome less the forecast
    dly = data.frame["dly"].dropna()
    by_hand = []
    for origin in pd.period_range("2015Q1", "2022Q4", freq="Q"):
        y = dly.loc[:origin]
        X = np.column_stack([np.ones(len(y) - 1), y.to_numpy()[:-1]])
        b = np.linalg.lstsq(X, y.to_numpy()[1:], rcond=None)[0]
        by_hand.append(dly[origin + 1] - (b[0] + b[1] * y.iloc[-1]))
    one = errors[errors["horizon"] == 1]
    np.testing.assert_allclose(one["error"].to_numpy(), by_hand, rtol=1e-9)
    assert np.sqrt(np.mean(np.square(by_hand))) == pytest.approx(acc_ar.loc["dly, h=1", "RMSE"], rel=1e-12)


def test_reconcile_components_to_a_total(ran):
    """The reconciliation against the same problem solved through its KKT system: proportional Denton's criterion,
    the components adding to the total every quarter, each free component's annual totals, gov held."""
    text = _flat(PAGES["reconcile-components-to-a-total"].text)
    s = ran["reconcile-components-to-a-total"]
    rec, q = s["rec"], s["q"]
    files = _files(PAGES["reconcile-components-to-a-total"].text)
    raw = pd.read_csv(pd.io.common.StringIO(files["quarterly.csv"]), index_col=0)
    annual = pd.read_csv(pd.io.common.StringIO(files["annual.csv"]), index_col=0)
    gap = raw[["cons", "inv", "gov"]].sum(axis=1) - raw["gdp"]
    assert round(gap.abs().max(), 1) == 5.2 and "5.2" in text
    table = rec.diagnostics().to_frame()
    assert table.loc["gdp (sum of components)", "largest gap after"] < 1e-9
    assert round(rec.adjustments["cons"]["2021Q4"], 2) == -4.85 and "-4.85" in text
    np.testing.assert_allclose(q.frame[["cons", "inv", "gov"]].sum(axis=1), raw["gdp"].to_numpy(), atol=1e-9)
    for c in ("cons", "inv"):
        np.testing.assert_allclose(q[c].groupby(q.frame.index.year).sum().to_numpy(), annual[c].to_numpy(), atol=1e-9)
    np.testing.assert_array_equal(q["gov"].to_numpy(), raw["gov"].to_numpy())
    assert "607.2 and 166.8 in 2021" in text
    # by hand: minimise sum_c || D diag(1/p_c) (x_c - p_c) ||^2 subject to the constraints, through the KKT system
    n, p = 12, np.concatenate([raw["cons"].to_numpy(), raw["inv"].to_numpy()])
    D = (np.eye(n) - np.eye(n, k=-1))[1:]
    blocks = [D @ np.diag(1 / raw[c].to_numpy()) for c in ("cons", "inv")]
    Q = np.zeros((2 * n, 2 * n))
    Q[:n, :n], Q[n:, n:] = blocks[0].T @ blocks[0], blocks[1].T @ blocks[1]
    years = np.kron(np.eye(3), np.ones(4))
    G = np.vstack([np.hstack([np.eye(n), np.eye(n)]), np.hstack([years, np.zeros((3, n))]), np.hstack([np.zeros((3, n)), years])])
    g = np.concatenate([raw["gdp"].to_numpy() - raw["gov"].to_numpy(), annual["cons"].to_numpy(), annual["inv"].to_numpy()])
    K = np.block([[2 * Q, G.T], [G, np.zeros((len(g), len(g)))]])
    rhs = np.concatenate([2 * Q @ p, g])
    x = np.linalg.lstsq(K, rhs, rcond=None)[0][: 2 * n]
    np.testing.assert_allclose(rec.series["cons"].to_numpy(), x[:n], atol=1e-8)
    np.testing.assert_allclose(rec.series["inv"].to_numpy(), x[n:], atol=1e-8)


def test_estimate_the_effect_of_a_policy_change(ran):
    """The series made as the page says; the effect path by hand from the estimates, and the forecast's effect too."""
    text = _flat(PAGES["estimate-the-effect-of-a-policy-change"].text)
    s = ran["estimate-the-effect-of-a-policy-change"]
    sat, tf, effects, fc, data = s["sat"], s["tf"], s["effects"], s["fc"], s["data"]
    found = sat.retained
    assert found.loc['step("2021Q1")', "coefficient"].round(2) == 0.92 and 'step("2021Q1") 0.92' in text
    impulses = found[found["kind"] == "impulse"]
    assert list(impulses["date"]) == [str(p) for p in pd.period_range("2021Q1", "2022Q3", freq="Q")]
    assert (impulses["coefficient"].iloc[0].round(2), impulses["coefficient"].iloc[-1].round(2)) == (1.93, 0.68)
    assert "from 1.93 to 0.68" in text
    p, se = tf.params.as_dict(), dict(zip(tf.params.names, tf.params.se))
    delta, pulse, step = p['pulse("2021Q1"): delta1'], p['pulse("2021Q1"): omega0'], p['step("2021Q1"): omega0']
    assert (round(delta, 3), round(se['pulse("2021Q1"): delta1'], 3), round(pulse, 2), round(step, 2), round(se['step("2021Q1"): omega0'], 2)) \
        == (0.874, 0.04, 2.39, 0.35, 0.34)
    assert "decay 0.874 (se 0.040), impact of the pulse 2.39, the step 0.35 (se 0.34)" in text
    assert round(np.log(0.5) / np.log(delta), 1) == 5.1 and "5.1 quarters" in text
    k = np.arange(len(effects))
    np.testing.assert_allclose(effects["effect"].to_numpy(), step + pulse * delta**k, rtol=1e-10)  # by hand
    assert (round(effects.loc["2021Q1", "effect"], 2), round(effects.loc["2024Q4", "effect"], 2)) == (2.74, 0.67)
    assert round(effects.loc["2024Q4", "temporary"], 2) == 0.32 and "0.32 still unwinding" in text
    f = fc.frame
    assert (round(f["forecast"].iloc[0], 2), round(f["forecast"].iloc[-1], 2)) == (2.59, 2.43) and "2.59 in 2025Q1 down to 2.43" in text
    assert (round(f["effect"].iloc[0], 2), round(f["effect"].iloc[-1], 2)) == (0.63, 0.46)
    np.testing.assert_allclose(f["effect"].to_numpy(), step + pulse * delta ** np.arange(16, 24), rtol=1e-10)
    assert (round(f["counterfactual"].min(), 2), round(f["counterfactual"].max(), 2)) == (1.97, 1.98)
    assert round(data["infl"].loc[:"2020Q4"].mean(), 2) == 1.98 and "averages 1.98" in text


def test_estimate_a_policy_effect_with_treated_and_comparison_groups(ran):
    """The numbers the page quotes; difference-in-differences against the two-by-two of means and against Callaway and
    Sant'Anna's effect plus its leads (their bases differ), the clustered standard error against an OLS fit with
    independent errors, the sample in the report, and the staggered panel's estimates against the effects it was made
    with."""
    from pymetrix import Dataset

    stem = "estimate-a-policy-effect-with-treated-and-comparison-groups"
    text = _flat(PAGES[stem].text)
    s = ran[stem]
    full = Dataset.example("policy_panel")
    assert list(full.frame.index.names) == ["state", "year"] and "['state', 'year']" in text
    assert s["adopted"].value_counts().to_dict() == {10: 25, 0: 25}
    dd, plain, event, cs, sa, dd_2014 = s["dd"], s["plain"], s["event"], s["cs"], s["sa"], s["dd_2014"]
    assert (round(dd.estimate, 2), round(dd.se, 2), dd.provenance.nobs) == (2.12, 0.17, 1000)
    assert "2.12 with a standard error of 0.17, clustered by state, from 1000 observations" in text
    m = dd.means
    assert dd.estimate == pytest.approx((m.loc["treated", "after"] - m.loc["treated", "before"])
                                        - (m.loc["control", "after"] - m.loc["control", "before"]), abs=1e-10)
    assert plain.params.as_dict()["d"] == pytest.approx(dd.estimate, abs=1e-10)
    assert round(dict(zip(plain.params.names, plain.params.se))["d"], 2) == 0.14 and "0.17 clustered by state against 0.14" in text
    leads = event.fit.params.as_dict()
    assert [round(leads[f"rel_m{k}"], 2) for k in (5, 4, 3, 2)] == [-0.23, -0.12, -0.24, -0.84]
    assert "-0.23, -0.12, -0.24 and -0.84" in text
    lead_se = dict(zip(event.fit.params.names, event.fit.params.se))
    from scipy.stats import norm

    p_values = [2 * norm.sf(abs(leads[f"rel_m{k}"] / lead_se[f"rel_m{k}"])) for k in (5, 4, 3, 2)]
    assert min(p_values) > 0.05 and round(p_values[-1], 3) == 0.052 and "p-value 0.052" in text
    lags = [leads[f"rel_{k}"] for k in range(6)]
    assert (round(min(lags), 2), round(max(lags), 2)) == (1.75, 2.02) and "from 1.75 to 2.02" in text
    assert list(cs.cohorts.index.astype(str)) == ["2010"] and cs.control == "never"
    o = cs.overall()
    assert (round(o["ATT"], 2), round(o["se"], 2)) == (1.86, 0.34) and "1.86 (standard error 0.34" in text
    assert sa.control == "never" and round(sa.overall()["ATT"], 2) == 1.86
    # one cohort: the not-yet-treated comparison is the never treated, and Sun and Abraham's equals Callaway and Sant'Anna's
    from pymetrix import staggered_did

    assert staggered_did(full, "y", "d", control="notyet").overall()["ATT"] == pytest.approx(o["ATT"], abs=1e-10)
    assert sa.overall()["ATT"] == pytest.approx(o["ATT"], abs=1e-10)
    with pytest.raises(Exception, match="not-yet-treated controls are Callaway and Sant'Anna's"):
        staggered_did(full, "y", "d", method="sun_abraham", control="notyet")
    # the two bases: DiD measures from the ten years before adoption, Callaway and Sant'Anna from 2009
    pre = cs.event.loc[:-2, "estimate"]
    assert len(pre) == 9 and round(pre.sum() / 10, 2) == -0.26 and "average -0.26" in text
    assert dd.estimate == pytest.approx(o["ATT"] - pre.sum() / 10, abs=1e-10)
    # the sample: the provenance and the report's appendix
    assert (round(dd_2014.estimate, 2), round(dd_2014.se, 2), dd_2014.provenance.nobs) == (2.15, 0.19, 750)
    assert tuple(dd_2014.provenance.sample) == ("2000", "2014") and tuple(dd.provenance.sample) == ("2000", "2019")
    assert "2.15 (standard error 0.19) from 750 observations, 2000 to 2014" in text
    html = (s["__folder__"] / "did.html").read_text(encoding="utf-8")
    assert "Where the numbers come from" in html and "2000 to 2014" in html and "2000 to 2019" in html
    # the staggered panel: the effects it was made with, and what each estimator gives
    panel = s["panel"]
    rows = s["rows"]
    assert dict(rows.groupby("state")["adopt"].first().value_counts()) == {0: 25, 2008: 12, 2012: 13}
    truth = {g: np.mean([1 + 0.5 * (t - g) for t in range(g, 2020)]) for g in (2008, 2012)}
    cells = [(1 + 0.5 * (t - g), n) for g, n in ((2008, 12), (2012, 13)) for t in range(g, 2020)]
    true_att = sum(v * n for v, n in cells) / sum(n for _, n in cells)
    assert (round(truth[2008], 2), round(truth[2012], 2), round(true_att, 2)) == (3.75, 2.75, 3.33)
    assert "true 3.75 and 2.75" in text and "true average effect of 3.33" in text
    st, ny, sun, twfe, bacon = s["staggered"], s["notyet"], s["sun"], s["twfe"], s["bacon"]
    assert round(twfe.estimate, 2) == 2.81 and "2.81" in text
    assert [round(v, 2) for v in st.cohorts["ATT"]] == [3.59, 2.55] and "2008: 3.59, 2012: 2.55" in text
    assert (round(st.overall()["ATT"], 2), round(st.overall()["se"], 2)) == (3.16, 0.34) and "3.16 (se 0.34)" in text
    assert round(ny.overall()["ATT"], 2) == 3.14 and ny.control == "notyet" and "3.14" in text
    assert sun.control == "never" and sun.overall()["ATT"] == pytest.approx(st.overall()["ATT"], abs=1e-10)
    by = bacon.by_type()
    assert bacon.twfe == pytest.approx(twfe.estimate, abs=1e-10)
    assert (round(by.loc["treated vs never treated", "weight"], 2), round(by.loc["treated vs never treated", "average estimate"], 2)) == (0.86, 3.22)
    assert (round(by.loc["later vs earlier treated", "weight"], 2), round(by.loc["later vs earlier treated", "average estimate"], 2)) == (0.07, -0.52)
    assert "weight 0.86, 3.22" in text and "-0.52" in text
    assert panel.frame.index.names == ["state", "year"]


def test_make_a_surveillance_heatmap(ran):
    """The numbers the page quotes; the ranks against the formula function, the composite by hand, the clusters against
    scikit-learn where it is installed."""
    import importlib.util

    text = _flat(PAGES["make-a-surveillance-heatmap"].text)
    s = ran["make-a-surveillance-heatmap"]
    choice, regimes, heatmap, monthly, z = s["choice"], s["regimes"], s["heatmap"], s["monthly"], s["z"]
    t = choice.to_frame()
    assert (round(t.loc[2, "silhouette"], 3), round(t.loc[3, "silhouette"], 3)) == (0.281, 0.223) and choice.best == 2
    assert (round(t.loc[3, "fall in within SS"]), round(t.loc[4, "fall in within SS"])) == (140, 85)
    assert "silhouette 0.281 at k = 2, 0.223 at 3; within SS falls 140, then 85" in text
    assert list(regimes.sizes) == [148, 73, 81] and regimes.dropped == ("2000-01",) and "148, 73 and 81 months" in text
    c = regimes.centres.round(1)
    assert (c.loc[2, "gip"], c.loc[2, "gr"], c.loc[2, "pmi"], c.loc[3, "gip"], c.loc[3, "gr"], c.loc[3, "pmi"]) == (16.0, 10.4, 52.1, -3.1, -1.4, 46.6)
    assert list(regimes.labels.loc["2025-02":]) == [3, 3] and round(regimes.mean_silhouette, 3) == 0.223
    latest = heatmap.latest
    assert (round(latest.loc["gr", "normalised"], 1), round(latest.loc["gr", "value"], 1), round(latest.loc["pmi", "normalised"], 1),
            round(latest.loc["Composite", "normalised"], 1)) == (93.3, -9.8, 83.3, 64.7)
    assert latest.loc["gy", "date"] == "2024-12" and round(latest.loc["gy", "normalised"], 1) == 5.0
    assert "retail 93.3 (growth -9.8), PMI 83.3, composite 64.7; GDP 5.0 in 2024Q4" in text
    # by hand: the flipped percentile rank is 100 - movpctrank over 60 months; 56 of the 60 were higher
    assert latest.loc["gr", "normalised"] == pytest.approx(100 - monthly.eval("movpctrank(gr, 60)").iloc[-1], abs=1e-12)
    window = monthly.frame["gr"].iloc[-60:]
    assert (window > window.iloc[-1]).sum() == 56 and "lower than in 56 of the 60 months" in text
    # the composite: the average of the three groups' averages
    h = heatmap.history
    groups = pd.concat([h["activity (average)"], h["labour (average)"], h["surveys (average)"]], axis=1).mean(axis=1)
    np.testing.assert_allclose(h["Composite"].to_numpy(), groups.to_numpy(), equal_nan=True)
    shown = heatmap.values.loc["Composite"]
    assert round(shown.max(), 1) == 92.2 and str(shown.idxmax()) == "2023-12" and "92.2, in December 2023" in text
    assert list(heatmap.values.index)[1:4] == ["gr", "gip", "gy"]  # clustered within the activity group
    assert heatmap.values.loc["gy", pd.Period("2025-01", "M"):].isna().all()  # hatched: GDP ends in 2024Q4
    assert heatmap.bands.loc["clusters"].equals(regimes.labels.reindex(heatmap.values.columns).astype(float).rename("clusters"))
    pd.testing.assert_frame_equal(s["again"].values, heatmap.values)
    assert round(float(z["gr"].iloc[-1]), 2) == -1.94 and "-1.94 against the 2010s" in text
    assert "background:" in (s["__folder__"] / "surveillance.html").read_text(encoding="utf-8")
    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score

        f = monthly.frame[["gip", "gr", "gemp", "pmi"]].dropna()
        X = ((f - f.mean()) / f.std()).to_numpy()
        sk = KMeans(3, n_init=10, random_state=0).fit(X)
        assert (pd.crosstab(regimes.labels.to_numpy(), sk.labels_) > 0).sum(axis=1).eq(1).all()
        assert abs(silhouette_score(X, regimes.labels.to_numpy()) - regimes.mean_silhouette) < 1e-10


def test_evaluate_early_warning_signals(ran):
    """The numbers the page quotes; the counts and the usefulness by hand, the AUROC against scikit-learn's."""
    import importlib.util

    text = _flat(PAGES["evaluate-early-warning-signals"].text)
    s = ran["evaluate-early-warning-signals"]
    ew, cls, w, model, klr, by_country = s["ew"], s["cls"], s["w"], s["model"], s["klr"], s["by_country"]
    r = ew.ranking
    assert ew.indicators == ["credit_gap", "house_gap", "dsr", "reserves", "spread"] and r.loc["reserves", "direction"] == "below"
    cg = r.loc["credit_gap"]
    assert (round(cg["AUROC"], 3), round(cg["AUROC lower"], 3), round(cg["AUROC upper"], 3)) == (0.855, 0.828, 0.882)
    assert (round(cg["threshold"], 2), round(cg["hit rate"], 3), round(cg["false-alarm rate"], 3)) == (2.43, 0.912, 0.334)
    assert "AUROC 0.855 (0.828 to 0.882), threshold 2.43, hit rate 0.912, false alarms 0.334" in text
    assert (round(r.loc["spread", "AUROC"], 3), round(r.loc["spread", "AUROC lower"], 3), round(r.loc["spread", "AUROC upper"], 3)) == (0.505, 0.453, 0.556)
    assert "0.505, its interval, 0.453 to 0.556" in text and (r["p-value against the best"].dropna() < 0.001).all()
    assert (cls.tp, cls.fn, cls.fp, cls.tn) == (124, 12, 350, 698) and "124 pre-crisis quarters signalled, 12 missed; 350 false alarms" in text
    rates = cls.rates().round(3)
    assert tuple(rates.loc["hit rate (sensitivity)", ["value", "lower", "upper"]]) == (0.912, 0.852, 0.949) and "hit rate 0.912 (0.852 to 0.949)" in text
    counts = w["status"].value_counts()
    assert dict(counts) == {"calm": 1048, "pre-event": 136, "event": 104, "unknown": 84, "post-event": 68}
    assert "1048 calm, 136 pre-event, 104 in a crisis, 68 post-crisis, 84 unknown" in text and w["onset"].sum() == 17
    # the usefulness by hand (Sarlin 2013)
    p1, t1, t2 = 136 / 1184, 12 / 136, 350 / 1048
    loss, base = 0.9 * t1 * p1 + 0.1 * t2 * (1 - p1), min(0.9 * p1, 0.1 * (1 - p1))
    assert cg["relative usefulness"] == pytest.approx((base - loss) / base, abs=1e-12) and round((base - loss) / base, 3) == 0.563
    assert (round(loss, 3), round(base, 3)) == (0.039, 0.089) and "a relative usefulness of 0.563" in text
    assert cg["events called"] == 17 and round(cg["average lead time"], 1) == 7.6 and "all 17 crises, on average 7.6 quarters ahead" in text
    c = klr.chosen
    assert (round(c["threshold"], 2), round(c["hit rate"], 3), round(c["false-alarm rate"], 3), round(c["noise-to-signal"], 3)) == (6.07, 0.397, 0.067, 0.168)
    assert "threshold 6.07: hit rate 0.397, false alarms 0.067, noise-to-signal 0.168" in text
    nsr = s["early_warning"](s["panel"], ["credit_gap"], "crisis", horizon=8, post=4, criterion="noise_to_signal").ranking.loc["credit_gap"]
    assert (nsr["events called"], round(nsr["average lead time"], 1)) == (15, 6.0) and "15 of the 17 crises called, 6.0 quarters ahead" in text
    assert (round(by_country.lower, 3), round(by_country.upper, 3)) == (0.789, 0.912) and "0.789 to 0.912" in text
    m = model.ranking
    assert model.indicators[0] == "p_crisis" and round(m.loc["p_crisis", "AUROC"], 3) == 0.865
    assert round(m.loc["credit_gap", "p-value against the best"], 3) == 0.011 and "the logit 0.865 against the credit gap's 0.855; DeLong's p-value 0.011" in text
    assert len(ew.leads["credit_gap"].query("entity == 'C05'")) == 3  # "three crises" in C05
    # out of sample, and thresholds by country
    comp = s["judged"].out_of_sample.comparison.round(3)
    lg, gap = comp.loc["logit model"], comp.loc["credit_gap"]
    assert (lg["in-sample AUROC"], lg["out-of-sample AUROC"], lg["out-of-sample AUROC lower"], lg["out-of-sample AUROC upper"]) == (0.865, 0.813, 0.776, 0.851)
    assert "the logit 0.865 and 0.813 (0.776 to 0.851)" in text and "the credit gap 0.855 and 0.841" in text
    assert (gap["in-sample AUROC"], gap["out-of-sample AUROC"], gap["in-sample relative usefulness"], gap["out-of-sample relative usefulness"]) == (0.855, 0.841, 0.563, 0.388)
    assert "its relative usefulness 0.563 and 0.388" in text and "0.813 against the credit gap's 0.841, from 80 quarters" in text
    assert (gap["in-sample hit rate"], gap["out-of-sample hit rate"], gap["in-sample false-alarm rate"], gap["out-of-sample false-alarm rate"]) == (0.912, 0.693, 0.334, 0.249)
    assert "hit rate 0.693 against 0.912" in text and "0.249 against 0.334" in text and comp.loc["credit_gap", "periods scored"] == 80
    path = s["judged"].out_of_sample.thresholds["credit_gap"]
    assert path.mean() > ew.thresholds["credit_gap"].threshold  # "on average a little higher than in sample"
    levels = s["own"].thresholds["credit_gap"].levels.round(2)
    assert s["own"].thresholds["credit_gap"].threshold == 0.76 and (levels.idxmin(), levels.min(), levels.idxmax(), levels.max()) == ("C10", 1.6, "C12", 4.9)
    assert "76th percentile: from 1.60 (C10) to 4.90 (C12)" in text
    from pymetrix.views import sections

    assert [t for t, _ in sections(ew)][:8] == ["Ranking", "ROC curves", "Signals", "Thresholds", "Classification", "Counts", "Events",
                                                "Trade-off"]
    if importlib.util.find_spec("sklearn") is not None:
        from sklearn.metrics import roc_auc_score

        keep = w["include"]
        assert roc_auc_score(w.loc[keep, "target"], s["panel"].frame.loc[keep, "credit_gap"]) == pytest.approx(cg["AUROC"], abs=1e-12)


def test_build_a_financial_conditions_index(ran):
    """The numbers the page quotes; the EM fill against statsmodels' PCA(missing="fill-em"), the contributions adding
    up, and the adjusted index purged of current activity."""
    from pymetrix.views import sections

    text = _flat(PAGES["build-a-financial-conditions-index"].text)
    s = ran["build-a-financial-conditions-index"]
    fci, world, gar, panel = s["fci"], s["world"], s["gar"], s["panel"]
    share = fci.explained.round(2)
    assert (share.loc["price_of_risk"].min(), share.loc["price_of_risk"].idxmin(), share.loc["price_of_risk"].max(),
            share.loc["price_of_risk"].idxmax()) == (0.76, "C02", 0.83, "C01")
    assert (share.loc["leverage"].min(), share.loc["leverage"].max()) == (0.88, 0.95)
    assert "the price of risk: 0.76 (C02) to 0.83 (C01) of the variance; leverage 0.88 to 0.95" in text
    assert (round(fci.explained.min().min(), 2), round(fci.explained.max().max(), 2)) == (0.76, 0.95) and "(0.76 to 0.95 here)" in text
    load = fci.loadings["C05"].loc["price_of_risk"].round(3)
    assert tuple(load) == (0.469, 0.459, 0.468, 0.452, -0.382)
    assert "corp_spread 0.469, bank_spread 0.459, equity_vol 0.468, sov_spread 0.452, equity_ret -0.382" in text
    seen = fci.observed.xs("C05", level=0)["price_of_risk"]
    assert set(seen.loc[:"1999Q4"]) == {4} and set(seen.loc["2000Q1":]) == {5}
    assert set(fci.observed.xs("C08", level=0)["leverage"].loc[:"2004Q4"]) == {1}
    assert round(float(world.explained.iloc[0, 0]), 3) == 0.741 and "0.741: one global financial cycle" in text
    w = world.loadings["loading"].round(2)
    assert (w.min(), w.max()) == (0.34, 0.36) and "(0.34 to 0.36)" in text
    vix = panel.frame.xs("C01", level=0)["vix"]
    assert round(np.corrcoef(world.indices["global"].to_numpy(), vix.to_numpy())[0, 1], 2) == 0.87 and "(correlation 0.87)" in text
    b = {q: gar.fits[(1, q)].params.values[0] for q in gar.levels}
    assert (round(b[0.05], 2), round(b[0.5], 2), round(b[0.95], 2)) == (-1.09, -1.01, -0.67)
    assert "-1.09 at the 5% quantile, -1.01 at the median, -0.67 at the 95%" in text
    assert round(b[0.25], 1) == -1.2 and round(b[0.05], 1) == -1.1 and "fall by 1.1 to 1.2" in text
    row = s["c"].loc["2024Q4"].round(3)
    assert tuple(row) == (0.549, -0.311, 0.022, -0.145, 0.116)
    assert "effect 0.549, price_of_risk -0.311, leverage 0.022, external -0.145: quantile 0.116" in text
    assert row["quantile"] == round(gar.quantiles(1, entity="C03").loc["2024Q4", 0.05], 3)  # no crossing to rearrange here
    # the scenarios
    what_if = s["what_if"]
    stress, imf = what_if["stress"].risk().round(3), what_if["imf"].risk().round(3)
    base = what_if["baseline"].risk().round(3)
    assert (stress.loc[1, "lower at risk"], base.loc[1, "lower at risk"], stress.loc[1, "P(< 0)"], base.loc[1, "P(< 0)"]) == (-2.062, 0.116, 0.442, 0.041)
    assert "h=1: at risk -2.062 (0.116 in the baseline), P(< 0) 0.442 (0.041)" in text
    assert (base.loc[4, "lower at risk"], stress.loc[4, "lower at risk"], imf.loc[1, "lower at risk"]) == (0.929, -0.584, -0.039)
    assert "from 0.116 to -2.062 and the chance of a contraction from 4% to 44%; a year ahead, from 0.929 to -0.584" in text
    assert "0.116 to -0.039" in text
    moved = what_if["stress"].conditions.loc[1, "price_of_risk"]
    assert (round(what_if["stress"].baseline_conditions["price_of_risk"], 2), round(moved, 2)) == (0.29, 2.29) and "(0.29 to 2.29)" in text
    assert round(s["shocked"].risk().loc[1, "lower at risk"], 3) == -2.981 and "at risk -2.981 a quarter ahead" in text
    assert "Densities, h=1" in [t for t, _ in sections(what_if)] and "Impact" in [t for t, _ in sections(what_if)]
    # the EM fill: statsmodels' PCA(missing="fill-em") on one country's price-of-risk series
    from statsmodels.multivariate.pca import PCA as SMPCA

    from pymetrix.fci import _first_component

    cols = ["corp_spread", "bank_spread", "equity_vol", "sov_spread", "equity_ret"]
    raw = panel.frame.xs("C05", level=0)[cols]
    sm = SMPCA(raw.to_numpy(), ncomp=1, missing="fill-em", tol_em=5e-8, max_em_iter=500)
    np.testing.assert_allclose(_first_component(raw, True, "em", None, 500, 5e-8, "C05").filled.to_numpy(), sm._adjusted_data, atol=1e-10)
    # the NFCI-style index
    nfci, index, adjusted, monthly = s["nfci"], s["index"], s["adjusted"], s["monthly"]
    assert (nfci.loadings["factor 1"] > 0).all() and round(nfci.loadings.loc["corp_spread", "factor 1"], 3) == 0.328
    ip = monthly.frame["ip_growth"]
    assert (round(index.corr(ip), 2), round(adjusted.corr(ip), 2)) == (-0.69, -0.03) and "-0.69 and -0.03" in text
    pca = s["partitions"](monthly, {"nfci_pca": s["names"]}, sign={"nfci_pca": "hy_spread"})
    assert round(np.corrcoef(index.to_numpy(), pca.indices["nfci_pca"].to_numpy())[0, 1], 2) == 1.0
    assert [t for t, _ in sections(fci)][:6] == ["Summary", "Graph", "Indices", "Loadings", "Variance explained", "Observed"]
    assert "Contributions graph, h=1" in [t for t, _ in sections(gar)]


def test_check_whether_a_result_survives(ran):
    """The grid's numbers as the page quotes them; each cell against its VAR fitted directly; the shares by hand."""
    from pymetrix import VAR, Cholesky

    text = _flat(PAGES["check-whether-a-result-survives"].text)
    s = ran["check-whether-a-result-survives"]
    var, grid, paths, data = s["var"], s["grid"], s["paths"], s["data"]
    assert (var.lags, var.provenance.sample, var.provenance.nobs) == (2, ("2001Q4", "2024Q4"), 93)
    assert "BIC: 2 lags; 93 observations, 2001Q4 to 2024Q4" in text
    base = var.irf(12, draws=0)["gap", "rate"]
    assert (round(base[1], 2), round(base[2], 2)) == (-0.24, -0.30) and "-0.24 after one quarter, -0.30 after two" in text
    assert len(grid) == 30 and grid.ok.all() and grid.base == 24
    est = grid.estimates
    k = 0
    for p in (1, 2, 3, 4, "bic"):
        for span in ((None, None), ("2005Q1", None), (None, "2019Q4")):
            for order in (["gap", "infl", "rate"], ["rate", "gap", "infl"]):
                fit = VAR(["gap", "infl", "rate"], lags=p).fit(data, span=None if span == (None, None) else span)
                direct = fit.identify(Cholesky(order)).irf(2, draws=200)
                np.testing.assert_allclose([est[k], grid.lower[k], grid.upper[k]],
                                           [direct.values[2, 0, 2], direct.lower[2, 0, 2], direct.upper[2, 0, 2]], rtol=1e-12)
                k += 1
    significant = (grid.upper < 0) | (grid.lower > 0)
    r = grid.robustness()
    assert (est < 0).all() and r["same sign"] == 1.0 and r["significant"] == significant.mean() == 25 / 30
    assert (round(r["median"], 2), round(r["base"], 2), round(est.min(), 2), round(est.max(), 2)) == (-0.24, -0.30, -0.34, -0.07)
    assert "all negative, 83% significant; median -0.24, from -0.34 to -0.07" in text and "25 of them (83%)" in text
    shares = grid.dimension_shares()
    assert [round(100 * shares[d]) for d in ("lags", "identification", "sample")] == [71, 10, 1]
    assert "lags: 71% of the variance (one lag: -0.09 on average); ordering 10%; sample 1%" in text
    frame = grid.frame()
    by_lags = frame.groupby("lags")["estimate"].mean().round(2)
    assert by_lags["1"] == -0.09 and (by_lags[["2", "3", "4"]].max(), by_lags[["2", "3", "4"]].min()) == (-0.27, -0.29)
    assert frame[frame["lags"] == "1"]["significant"].mean() == 0.5 and frame[frame["lags"].isin(["2", "3", "4"])]["significant"].all()
    one = frame[frame["lags"] == "1"]
    assert one[one["sample"] != "start–2019Q4"]["diagnostics"].eq("fail").all()
    short = frame[(frame["lags"] == "bic") & (frame["sample"] != "all") & (frame["identification"] == "Cholesky: gap, infl, rate")]
    assert short["estimate"].round(2).tolist() == [-0.12, -0.12] and "there (-0.12)" in text
    first = frame[frame["identification"] == "Cholesky: rate, gap, infl"]
    last = frame[frame["identification"] == "Cholesky: gap, infl, rate"]
    assert (round(first["estimate"].mean(), 2), round(last["estimate"].mean(), 2)) == (-0.19, -0.25)
    assert round(first["significant"].mean(), 2) == 0.67 and last["significant"].all()
    assert paths.is_path and np.allclose(paths.estimates[paths.base], base.to_numpy(), rtol=1e-12)
    assert round(float(data.frame["er"].std()), 1) == 0.4  # drawn with standard deviation 0.5


def test_translate_an_eviews_program(ran):
    """The report's rows and counts, the script against the steps, and the equation against least squares by NumPy on
    the CSV file the page gives."""
    s = _ran(ran, "translate-an-eviews-program")
    text = _flat(PAGES["translate-an-eviews-program"].text)
    t, session, made = s["t"], s["session"], s["made"]
    assert t.report.counts() == {"translated": 5, "translated with a note": 3, "left out": 1, "error": 0}
    assert "translated (5), translated with a note (3), left out (1), error (0)" in text and "nine rows" in text
    assert [r.status for r in t.report][5] == "translated with a note" and "HAC" in t.report.line(6).reason
    assert t.report.line(9).status == "left out" and "Data → Plot series" in t.report.line(9).reason
    assert sorted(session.objects) == ["eq_c", "eq_c_auto", "macro"]
    eq = session["eq_c"]
    assert eq.provenance.sample == ("2018Q2", "2023Q4") and len(eq.resid) == 23 and "23 quarters" in text
    assert [round(v, 2) for v in eq.params.values] == [-0.03, 1.00] and "-0.03 and 1.00" in text
    assert made["mpc"] == eq.params["dly"] and round(made["mpc"], 2) == 1.00
    frame = pd.read_csv(s["__folder__"] / "macro.csv", index_col=0)
    dlc, dly = (100 * np.log(frame["cons"]).diff()).iloc[1:], (100 * np.log(frame["inc"]).diff()).iloc[1:]
    b = np.linalg.lstsq(np.column_stack([np.ones(len(dly)), dly]), dlc.to_numpy(), rcond=None)[0]
    np.testing.assert_allclose(eq.params.values, b, rtol=1e-9)
    ns: dict = {}
    here = os.getcwd()
    os.chdir(s["__folder__"])
    try:
        exec(t.script, ns)  # noqa: S102 - the script runs on its own and gives what the steps give
    finally:
        os.chdir(here)
    np.testing.assert_array_equal(ns["eq_c"].params.values, eq.params.values)
    assert ns["eq_c_auto"].statistic == session["eq_c_auto"].statistic and ns["mpc"] == made["mpc"]
    assert (s["__folder__"] / "pymetrix_export.prg").exists()
    assert "pip install -e packages/pymetrix-eviews" in text and "pip install --pre pymetrix-eviews" in text


def test_the_eviews_pages_dialogs(ran):
    """The plugin's dialogs, as the page names their fields; the panel's buttons and filters."""
    _ran(ran, "translate-an-eviews-program")
    from pymetrix.forms import form_spec
    from pymetrix_eviews.app import ImportEViews, TranslateEViewsProgram
    from pymetrix_eviews.program import STATUSES

    text = _flat(PAGES["translate-an-eviews-program"].text)
    specs = {s.label: s for s in form_spec(ImportEViews)}
    what = specs["Import"]
    assert [what.display(c) for c in what.choices] == ["Workfile bundle", "Get the export program (experimental)"]
    for shown in ("Import: Get the export program (experimental)", "Import: Workfile bundle", "Bundle: macro.evbundle"):
        assert shown in text
    assert {"Save the program as", "Bundle"} <= set(specs)
    assert {"Program", "Workfile data", "Date column", "Frequency", "Program arguments"} == {s.label for s in form_spec(TranslateEViewsProgram)}
    assert list(STATUSES) == ["translated", "translated with a note", "left out", "error"]
    pytest.importorskip("PySide6.QtWidgets")
    from PySide6 import QtWidgets

    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.commands import Session
    from pymetrix.extension import AppInterface
    from pymetrix_eviews.panel import create_panel

    s = Session()
    panel = create_panel(AppInterface(lambda: s, lambda: None, lambda cls, initial: None, s.run, lambda m: None))
    assert {"Copy", "Copy script", "Run as steps"} <= {b.text() for b in panel.findChildren(QtWidgets.QPushButton)}
    for word in ("Copy script", "Run as steps", "Copy"):
        assert word in text
    panel.deleteLater()


def test_assess_debt_sustainability(ran):
    """The numbers the page quotes, from its code; the projection's decomposition adds up; the identity's check
    flags 2020 only. (The plugin's own tests check the method against the Debt Dynamics Tool manual's example and an
    independent calculation in levels.)"""
    s = _ran(ran, "assess-debt-sustainability")
    text = _flat(PAGES["assess-debt-sustainability"].text)
    check = s["check"].to_frame()
    assert list(check.index[check["flagged"] == "yes"]) == ["2020"] and round(check.loc["2020", "residual"], 1) == 2.0
    base = s["baseline"]
    assert (round(base.debt.max(), 1), str(base.debt.idxmax()), round(base.debt.iloc[-1], 1)) == (59.4, "2027", 56.6)
    assert round(base.frame["primary_balance"].iloc[-1], 1) == 0.5 and round(base.stabilising_balance.iloc[-1], 2) == -0.52
    assert "peaks at 59.4 per cent of GDP in 2027 and falls to 56.6 by 2031" in text and "(-0.52)" in text
    np.testing.assert_allclose(s["parts"].drop(columns=["change"]).sum(axis=1), s["parts"]["change"], atol=1e-12)
    debt = s["stress"].indicator("debt")
    assert round(debt["Historical"].iloc[-1], 1) == 67.7 and debt.iloc[-1].idxmax() == "Historical"
    assert round(debt["Constant primary balance"].iloc[-1], 1) == 65.0
    assert round(debt["Growth shock"].max(), 1) == 63.4
    shocks = [c for c in debt.columns if c.endswith("shock")]
    assert debt[shocks].max().idxmax() == "Growth shock"
    assert "to 67.7 per cent of GDP in 2031" in text and "65.0" in text and "(63.4 at its peak)" in text
    assert "pip install -e packages/pymetrix-fiscal" in text and "not an IMF or World Bank product" in text


def test_measure_central_bank_communication(ran):
    """The numbers the page quotes, from its code: tone and topics by policy decision, conceptual complexity by year,
    the equation's planted coefficient and the local projection (the plugin's own tests check tf-idf against
    scikit-learn, the topic models against tomotopy and gensim, coherence against gensim's and conceptual complexity
    against a corpus worked by hand)."""
    s = _ran(ran, "measure-central-bank-communication")
    text = _flat(PAGES["measure-central-bank-communication"].text)
    statements = s["statements"]
    decision = pd.Series({d.id: d.meta["decision"] for d in statements})
    net = s["tone_index"].frame["net"].groupby(decision).mean()
    assert (round(net["raise"], 2), round(net["cut"], 2)) == (1.00, -0.97)
    assert "1.00 on average for the statements that raised Bank Rate and -0.97" in text
    shares = s["topic_shares"].frame[["topic_0", "topic_1", "topic_2"]].groupby(decision).mean()
    assert (round(shares.loc["raise", "topic_0"], 2), round(shares.loc["cut", "topic_2"], 2),
            round(shares.loc["hold", "topic_1"], 2)) == (0.99, 0.93, 0.54)
    assert "takes 0.99 of the statements" in text and "weak demand 0.93" in text and "steady takes 0.54" in text
    terms = s["topics"].top_terms(3)
    assert [list(terms[terms["topic"] == t]["term"]) for t in range(3)] == [
        ["raise", "output", "pressures"], ["remain", "maintain", "close"], ["demand", "economy", "growth"]]
    assert "raise, output, pressures, ...; remain, maintain, close, ...; demand, economy, growth" in text
    cc = s["conceptual"].frame
    by_year = cc.groupby([d.year for d in cc["date"]])[["conceptual_complexity", "jargon_share"]].mean()
    assert round(by_year.loc[2022, "conceptual_complexity"], 3) == 0.240
    assert round(by_year["conceptual_complexity"].drop(2022).max(), 3) == 0.038
    assert round(by_year.loc[2022, "jargon_share"], 3) == 0.125
    assert "0.240 in 2022 against at most 0.038" in text and "jargon share of 0.125" in text
    eq = s["eq"]
    coef = dict(zip(eq.params.names, eq.params.values))
    se = dict(zip(eq.params.names, eq.params.se))
    assert (round(coef["net"], 3), round(se["net"], 3), eq.provenance.nobs) == (0.110, 0.018, 38)
    assert "net: 0.110 (standard error 0.018), 38 months" in text and "the 38 months" in text
    response = s["lp"].irf["response"]
    assert (round(response.iloc[0], 2), round(response.iloc[6], 2)) == (0.36, 0.96)
    assert "0.36 higher on impact and 0.96 higher six months on" in text
    assert "pip install -e packages/pymetrix-text" in text and {"lda_topic_0", "net", "yield_10y"} <= set(s["data"].names)


def test_build_a_qpm_forecast(ran):
    """The numbers the page quotes, from its code; the scenario's effect against the model's impulse response computed
    on its own (tests/test_qpm.py checks the model against BKL's equations, an independent IRIS file and gap_model)."""
    from pymetrix.views import sections

    s = _ran(ran, "build-a-qpm-forecast")
    text = _flat(PAGES["build-a-qpm-forecast"].text)
    filtered, fc = s["filtered"], s["fc"]
    end = filtered.frame.loc["2024Q4"]
    assert (round(end["y_gap"], 2), round(end["z_gap"], 2)) == (1.90, -8.01)
    assert "1.90 percent above potential" in text and "(z_gap -8.01)" in text and "# 1.90: output above potential" in text
    np.testing.assert_allclose(filtered["obs_l_s_fitted"].loc["2000Q1":"2024Q4"], s["data"]["obs_l_s"], atol=1e-6)
    path = fc.frame
    assert round(path.loc["2025Q4", "y_gap"], 2) == 0.12 and path["y_gap"].loc["2027Q4"] < 0
    assert (round(path["pi4"].max(), 2), str(path["pi4"].idxmax()), round(path.loc["2027Q4", "pi4"], 2)) == (2.62, "2025Q4", 2.01)
    assert "(0.12 in 2025Q4)" in text and "peaks at 2.62 in 2025Q4 and is back at 2.01 by 2027Q4" in text
    effect = s["effect"]
    assert round(effect.loc["2025Q1", "rs"], 2) == 0.93 and round(effect.loc["2025Q1", "z_gap"], 2) == -0.42
    assert (round(effect["y_gap"].min(), 2), str(effect["y_gap"].idxmin())) == (-0.20, "2025Q3")
    assert (round(effect["pi4"].min(), 2), str(effect["pi4"].idxmin())) == (-0.10, "2026Q4")
    assert "rs +0.93 in 2025Q1; y_gap -0.20 by 2025Q3; pi4 -0.10 by 2026Q4" in text
    assert "0.93 points higher in 2025Q1" in text and "(z_gap -0.42)" in text and "by 0.20 at the trough, in 2025Q3" in text
    irf = s["sol"].irf(12)
    for v in ("y_gap", "pi4", "rs", "z_gap"):  # the scenario's effect is the impulse response, whatever the data
        np.testing.assert_allclose(effect[v].to_numpy(float), irf.values[:, list(irf.responses).index(v), list(irf.shocks).index("e_rs")][:12],
                                   atol=1e-10)
    ss = s["qpm"].steady_state()
    assert (ss["pi"], ss["rr"], ss["rs"], ss.growth["l_gdp"]) == pytest.approx((2.0, 2.7, 4.7, 0.75), abs=1e-9)
    assert s["qpm_round"].data_end == "2024Q4" and list(s["qpm_round"].variables) == ["y_gap", "pi4", "rs", "z_gap"]
    assert [t for t, _ in sections(s["qpm"])] == ["Equations", "Parameters", "Measurement", "Shocks"]
    assert "Less the baseline" in [t for t, _ in sections(s["comparison"])]


def test_take_potential_output_into_a_qpm_round(ran):
    """The numbers the page quotes, from its code; the tunes are soft observations of g_bar in the fourth quarters (their
    standard errors the filter's own), the contributions add up to the gap, and the round is in the store."""
    from pymetrix import ForecastStore

    s = _ran(ran, "take-potential-output-into-a-qpm-round")
    text = _flat(PAGES["take-potential-output-into-a-qpm-round"].text)
    est = dict(zip(s["mvf_fit"].params.names, s["mvf_fit"].params.values))
    assert [round(est[k], 2) for k in ("theta", "phi", "lambda_", "beta")] == [0.12, 0.53, 0.24, 0.19]
    assert "theta 0.12, phi 0.53, lambda_ 0.24 and beta 0.19" in text
    potential = s["potential"].frame
    assert [round(potential.loc[y, "g_bar"], 2) for y in ("2022", "2023", "2024")] == [2.84, 3.03, 3.25]
    assert [round(potential.loc[y, "g_bar_se"], 2) for y in ("2022", "2023", "2024")] == [0.30, 0.33, 0.38]
    assert round(potential.loc["2024", "y_gap"], 2) == 0.62
    assert "2.84 percent in 2022, 3.03 in 2023 and 3.25 in 2024" in text and "annual output gap of 0.62 in 2024" in text
    assert "standard errors (g_bar_se) of 0.30, 0.33 and 0.38" in text
    assert s["tunes"] == {"g_bar": {"2022Q4": 2.84, "2023Q4": 3.03, "2024Q4": 3.25}}  # as the dialog's Tunes type them
    assert s["tune_sd"] == {"g_bar": {"2022Q4": 0.30, "2023Q4": 0.33, "2024Q4": 0.38}}
    assert "Tunes: g_bar[2022Q4]=2.84, g_bar[2023Q4]=3.03, g_bar[2024Q4]=3.25" in text
    assert "Tune standard deviations: g_bar[2022Q4]=0.30, g_bar[2023Q4]=0.33, g_bar[2024Q4]=0.38" in text
    plain = s["system"].filter(s["data"]).frame.loc["2024Q4"]
    tuned = s["filtered"].frame.loc["2024Q4"]
    assert (round(plain["g_bar"], 2), round(tuned["g_bar"], 2)) == (3.15, 3.14)
    assert (round(plain["y_gap"], 2), round(tuned["y_gap"], 2)) == (1.90, 1.95)
    assert "potential growth at 3.15 at the end of 2024; with the filter's view it is 3.14" in text
    assert "2024Q4 is 1.95 (1.90 without the tunes)" in text
    parts = s["moved"].contributions["y_gap"].loc["2024Q4"]
    assert parts.sum() == pytest.approx(tuned["y_gap"] - 0.0, abs=1e-8)  # the parts add up to the gap (its steady state 0)
    assert [round(parts[k], 2) for k in ("obs_l_gdp", "obs_l_cpi", "obs_l_s", "g_bar (tune)")] == [2.39, -0.54, 0.16, -0.02]
    assert "obs_l_gdp 2.39, obs_l_cpi -0.54, obs_l_s 0.16, g_bar (tune) -0.02" in text
    path = s["fc"].frame
    assert round(path.loc["2025Q4", "y_gap"], 2) == 0.14 and path.loc["2026Q1", "y_gap"] < 0
    assert (round(path.loc["2027Q4", "pi4"], 2), round(path.loc["2027Q4", "rs"], 2)) == (2.02, 4.03)
    assert "(0.14 in 2025Q4)" in text and "2.02 by 2027Q4 and the policy rate 4.03" in text
    assert s["qpm_round"].data_end == "2024Q4"
    assert ForecastStore(s["__folder__"] / "rounds").names() == ["2025Q1 QPM, MVF potential"]
    assert "Tune sources: g_bar=potential" in text
    tunes = s["qpm_round"].provenance.method["forecast"]["data"]["lineage"]["tunes"]  # each tune with its source, in the round
    assert [(t["period"], round(t["value"], 2), t["source"]["object"]) for t in tunes] == [
        ("2022Q4", 2.84, "potential"), ("2023Q4", 3.03, "potential"), ("2024Q4", 3.25, "potential")]


def _em_then_ml(model, maxiter=500):
    """What DynamicFactor does by default: EM from statsmodels' start (each step from the stationary state), then the
    likelihood maximised by L-BFGS from EM's estimates."""
    em = model.fit(disp=False, maxiter=maxiter, em_initialization=False)
    return model.fit(start_params=em.params, method="lbfgs", maxiter=1000, disp=False)


def test_nowcast_gdp(ran):
    """The block factor model against statsmodels' DynamicFactorMQ called directly on the same data and blocks, and
    the band against its own prediction interval."""
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    text = _flat(PAGES["nowcast-gdp"].text)
    s = ran["nowcast-gdp"]
    dfm, band, news, april = s["dfm"], s["band"], s["news"], s["april"]
    frame = band.to_frame().round(2)
    assert list(frame.index.astype(str)) == ["2025Q1"]
    assert tuple(frame.iloc[0]) == (8.48, 2.82, 3.84, 13.13) and "2025Q1: 8.48, standard error 2.82" in text
    assert "90% interval 3.84 to 13.13" in text and "interval from 3.84 to 13.13" in text
    # after is 4.675 to the last digit a platform gives: the page says "about 4.7"
    assert (round(news.before, 2), round(news.after, 1), round(news.after - news.before, 2)) == (8.48, 4.7, -3.81)
    np.testing.assert_allclose([news.before, news.after, news.after - news.before], [8.484, 4.675, -3.809], atol=2e-3)
    assert "8.48 before, about 4.7 after" in text and "falls by 3.81, from 8.48 to about 4.7" in text and news.revisions == 0
    by_series = news.by_series.round(2).to_dict()
    assert by_series == {"gr": -1.77, "gip": -1.36, "pmi": -0.73, "gemp": 0.05}
    assert "gr -1.77, gip -1.36, pmi -0.73, gemp +0.05" in text
    later = april.nowcast_density("gy").to_frame().round(2).iloc[0]
    assert (later["se"], later["lower"], later["upper"]) == (2.41, 0.7, 8.65)
    assert "standard error 2.41, interval 0.70 to 8.65" in text and "2.41 in April against 2.82 in February" in text
    blocks = s["blocks"]
    month = s["feb"].frame[["gr", "gip", "gemp", "pmi"]].loc["2000-02":]
    direct = _em_then_ml(DynamicFactorMQ(month, endog_quarterly=s["data"].frame[["gy"]], factors=blocks, factor_orders=2,
                                         idiosyncratic_ar1=True))
    np.testing.assert_allclose(dfm.result.params.to_numpy(), direct.params.to_numpy(), rtol=1e-8)
    interval = direct.get_prediction(end="2025-03", information_set="smoothed").conf_int(alpha=0.1).iloc[-1]
    np.testing.assert_allclose([band.lower.iloc[0], band.upper.iloc[0]], [interval["lower gy"], interval["upper gy"]], rtol=1e-8)
    assert np.isnan(dfm.loadings.loc["pmi", "Real"]) and np.isnan(dfm.loadings.loc["gip", "Soft"])
    assert "February 2000" in text and str(dfm.provenance.sample[0]) == "2000-02"
    from pymetrix.views import sections

    assert {"Summary", "Factors", "Nowcast"} <= {t for t, _ in sections(dfm)}
    assert [t for t, _ in sections(news)] == ["News", "By series", "Provenance"]
    bnews = s["bnews"]  # a bridge equation's news, figure by figure (tests/test_nowcast_news.py checks it step by step)
    assert (round(bnews.before, 2), round(bnews.after, 2)) == (6.53, 1.09) and "6.53 before, 1.09 after" in text
    assert bnews.details["impact"].sum() + bnews.revisions == pytest.approx(bnews.after - bnews.before, abs=1e-12)
    first = bnews.details.iloc[0]
    assert (first["series"], first["period"], first["released"], round(first["impact"], 2)) == ("pmi", "2025-02", "2025-03-01", -2.66)
    assert bnews.by_series.round(2).to_dict() == {"gr": -2.59, "pmi": -2.85} and "gr -2.59, pmi -2.85" in text
    free = s["free"].shapley  # order-free: no revisions and no interaction between series, so the ordered impacts
    np.testing.assert_allclose(free["shapley"], free["ordered"], atol=1e-10)
    assert round(free["shapley"].iloc[0], 2) == -2.66 and "all 6 orders" in s["free"].shapley_method
    assert "4 releases, all 6 orders: the same -2.66" in text
    masked = s["masked"]
    frame = masked.nowcast_density("gy").to_frame().round(2).iloc[0]
    assert (frame["forecast"], frame["se"]) == (8.55, 2.84) and "2025Q1: 8.55, standard error 2.84" in text
    assert len(masked.masked) == 70 and "70 values: 16 months of each indicator, 6 quarters of GDP" in text
    assert masked.masked.groupby("series").size().to_dict() == {"gemp": 16, "gip": 16, "gr": 16, "gy": 6, "pmi": 16}
    removed = s["feb"].frame[["gr", "gip", "gemp", "pmi"]].loc["2000-02":].copy()
    removed.loc["2020-03":"2021-06"] = np.nan
    quarterly = s["data"].frame[["gy"]].copy()
    quarterly.loc["2020Q1":"2021Q2"] = np.nan
    direct = _em_then_ml(DynamicFactorMQ(removed, endog_quarterly=quarterly, factors=blocks, factor_orders=2,
                                         idiosyncratic_ar1=True))
    np.testing.assert_allclose(masked.result.params.to_numpy(), direct.params.to_numpy(), rtol=1e-8)
    assert "Masked" in {t for t, _ in sections(masked)}
    assert str(s["cal"].release_date("ip", "2025-01").date()) == "2025-03-17" and "17 March 2025" in text
    assert s["raw"].frame.equals(__import__("pymetrix").Dataset.example("sample_monthly").as_of("2025-02-15").frame)
    # growth at risk now: each quantile against statsmodels' QuantReg on the complete quarters' averages
    from statsmodels.regression.quantile_regression import QuantReg

    from pymetrix.stats.predictive import skewt_quantiles

    qb, now, risk, bt = s["qb"], s["now"], s["risk"], s["bt"]
    m = s["feb"].frame[["gr", "gip", "pmi"]]
    means = m.groupby(m.index.asfreq("Q")).mean()[m.groupby(m.index.asfreq("Q")).count().min(axis=1) == 3]
    both = pd.concat([s["data"].frame["gy"], means], axis=1).dropna()
    X = np.column_stack([np.ones(len(both)), both[["gr", "gip", "pmi"]].to_numpy()])
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        np.testing.assert_allclose(qb.params[q].to_numpy(), QuantReg(both["gy"].to_numpy(), X).fit(q=q).params, rtol=1e-8)
    row = now.predicted.round(2).iloc[0]
    assert (row[0.05], row[0.5], row[0.95]) == (4.59, 5.8, 8.02)
    assert "5% quantile 4.59, median 5.80, 95% quantile 8.02" in text and "5% quantile at 4.59, its median at 5.80" in text
    skew = now.skewt.iloc[0].round(2).to_dict()
    assert skew == {"xi": 5.24, "omega": 1.14, "alpha": 1.46, "nu": 5.93} and "location 5.24, scale 1.14, shape 1.46, 5.93" in text
    np.testing.assert_allclose(skewt_quantiles([0.05, 0.25, 0.75, 0.95], *now.skewt.iloc[0]),
                               now.predicted.iloc[0][[0.05, 0.25, 0.75, 0.95]], atol=1e-6)
    r = risk.round(2).iloc[0]
    assert (r["growth at risk"], r["expected shortfall"], r["median"]) == (4.59, 4.15, 5.98)
    assert "growth at risk 4.59, expected shortfall 4.15" in text and "Its median, 5.98" in text
    qs, ds = bt.quantile_scores().round(2), bt.density_scores().round(2)
    assert list(qs["n"]) == [14, 14] and "14 quarters from 2021Q3" in text
    assert list(qs["pinball (mean)"]) == [0.68, 0.45] and list(ds["CRPS"]) == [1.48, 1.02]
    assert "pinball loss 0.68 a month before the quarter ends, 0.45" in text and "CRPS 1.48 and 1.02" in text
    assert qs.loc[0, "below 0.05"] == 0.07 and "7% of the outturns fell below the 5%" in text
    # bottom up: each component its bridge equation alone, the shares from the levels by hand, the band g' D R D g
    from pymetrix import Bridge, ComponentBridge

    bottom, known, feb, cbt, track = s["bottom"], s["known"], s["feb"], s["cbt"], s["track"]
    agg = bottom.aggregate.round(2)
    assert list(agg.index.astype(str)) == ["2024Q4", "2025Q1"] and tuple(agg) == (7.54, 7.06)
    assert "2024Q4: 7.54; 2025Q1: 7.06, standard error 2.44" in text and round(float(bottom.se.iloc[1]), 2) == 2.44
    q1 = bottom.components.iloc[1]
    for c, formula in (("gc", "gc ~ gr + gemp"), ("gi", "gi ~ gip + pmi"), ("gg", "gg ~ gemp")):
        alone = Bridge(formula).fit(s["comp"], feb).nowcast(known, feb)
        assert alone.iloc[-1] == q1[c] and np.isclose(alone.iloc[0], bottom.components[c].iloc[0], rtol=0, atol=0)
    assert tuple(q1.round(2)) == (7.01, 3.54, 10.38) and "2025Q1 at 7.01, investment's at 3.54" in text and "government's at 10.38" in text
    levels = known.frame.loc["2024Q3", ["c", "i", "g"]].to_numpy(float) * np.exp(bottom.components.iloc[0].to_numpy(float) / 400)
    shares = levels / levels.sum()
    assert tuple(shares.round(2)) == (0.77, 0.11, 0.12) and "(0.77, 0.11 and 0.12" in text
    assert abs(float(bottom.aggregate.iloc[1]) - float(shares @ q1.to_numpy(float))) < 1e-12
    assert tuple(bottom.contributions.iloc[1].round(2)) == (5.4, 0.38, 1.29) and "consumption 5.40, investment 0.38, government 1.29" in text
    band = bottom.interval().round(2).iloc[1]
    assert (band["lower"], band["upper"]) == (3.06, 11.07) and "interval 3.06 to 11.07" in text
    d = shares * bottom.component_se.iloc[1].to_numpy(float)
    R = bottom.correlation.to_numpy(float)
    assert abs(float(bottom.se.iloc[1]) - np.sqrt(d @ R @ d)) < 1e-12 and round(R[0, 1], 2) == -0.29 and "(-0.29 between" in text
    assert round(float(s["comp"].frame.loc["2024Q4", "gy"]), 2) == 7.24 and "published 7.24" in text
    chained = ComponentBridge(s["parts"], levels={"gc": "c", "gi": "i", "gg": "g"}, aggregation="chained").fit(s["comp"], feb)
    gap = float(chained.nowcast_components(known, feb).aggregate.iloc[1] - bottom.aggregate.iloc[1])
    assert round(gap, 3) == 0.003 and "second-order term, 0.003 points" in text
    scores = cbt.scores().round(2)
    assert list(scores["RMSE"]) == [2.85, 1.94] and scores.loc[0, "relative RMSE"] == 0.53
    assert "from 2.85 a month before each quarter ends to 1.94 at" in text and "(0.53 of the AR(1)'s)" in text
    parts = cbt.component_scores().round(2).loc[0]
    assert (parts["RMSE gc"], parts["RMSE gg"]) == (2.03, 8.18) and "consumption 2.03, government 8.18" in text
    p = track.path["nowcast"].round(2)
    assert (p.iloc[0], p.iloc[-1], str(track.path.index[-1])) == (3.40, 6.17, "2024-12-31") and "from 3.40 to 6.17 by 31 December" in text
    assert track.by_group().round(2).to_dict() == {"gc": 1.89, "gi": 0.12, "gg": 0.75} and track.discrepancy < 1e-10
    assert "consumption +1.89, investment +0.12, government +0.75" in text
    # the news flow: each week's bars add up to its step; the totals, the largest move, the views
    flow = s["flow"]
    p, days = flow.path["nowcast"], flow.path.index.astype(str)
    assert (round(p.iloc[0], 2), round(p.iloc[-1], 2), days[0], days[-1]) == (5.5, 4.66, "2025-01-06", "2025-04-28")
    assert "from 5.50 on 6 January to 4.66 on 28 April (-0.84)" in text and round(p.iloc[-1] - p.iloc[0], 2) == -0.84
    totals = flow.contributions().sum().round(2).to_dict()
    assert totals == {"pmi": -0.82, "gr": 1.0, "gip": -1.0, "gemp": 0.04, "gy": -0.06}
    assert "industrial production -1.00, retail sales +1.00, the PMI -0.82, employment +0.04 and GDP's own figure for 2024Q4 -0.06" in text
    assert "5.50 to 4.66: gip -1.00, gr +1.00, pmi -0.82, gemp +0.04, gy -0.06" in text
    bars = [layer.y for layer in flow.plot_news_flow().panels[0].layers if type(layer).__name__ == "Bars"]
    np.testing.assert_allclose(pd.concat(bars, axis=1).iloc[1:].sum(axis=1).to_numpy(float), flow.path["change"].iloc[1:].to_numpy(float),
                               rtol=0, atol=1e-10)
    table = flow.contributions_table().to_frame()
    assert table.loc["2025-03-03", "moved most"] == "pmi" and table["change"].iloc[1:-1].abs().idxmax() == "2025-03-03"
    pmi = flow.news[(flow.news["series"] == "pmi") & (flow.news["period"].astype(str) == "2025-02")].iloc[0]
    assert (round(pmi["news"], 2), round(pmi["weight"], 2), round(pmi["impact"], 2)) == (-4.45, 0.42, -1.86)
    assert "4.45 points below what the model expected, with a weight of 0.42, it took 1.86 off" in text
    assert round(p.loc["2025-02-17"], 2) == 8.44 and "The nowcast of 17 February, 8.44, is not the 8.48 above" in text
    assert set(flow.contributions(by="kind").columns) == {"news"}  # parameters estimated once: all news
    assert {"News flow", "Waterfall", "Contributions table"} <= {t for t, _ in sections(flow)}


def test_nowcast_gdp_with_your_own_vintage_archive(ran):
    """The simulated vintage file: the as-of data the page quotes, a historical vintage, and masking on top of it."""
    from pymetrix.nowcast import cutoff_text

    text = _flat(PAGES["nowcast-gdp"].text)
    s = ran["nowcast-gdp"]
    archive, aug, augm = s["archive"], s["aug"], s["augm"]
    counts = archive.provenance["counts"]
    assert (counts["observations"], counts["releases"], counts["warnings"]) == (15, 6, 0) and "15 values, 6 release dates" in text
    assert aug.frame["gdp"].round(1).iloc[:4].tolist() == [548.6, 546.8, 550.7, 559.6] and aug.frame["gdp"].iloc[4:].isna().all()
    assert "2024Q1 is 550.7, its second estimate (549.9 came out on 30 April, 551.1 on 30 October), 2024Q2 559.6" in text
    assert aug.meta.vintage["policy"] == "as_of" and "as published on 2024-08-15 (historical vintage" in text
    assert archive["gdp"].first_release().round(1).tolist() == [548.0, 546.0, 549.9, 559.6, 572.4, 584.3]
    assert "unpublished observations masked in the vintage" in cutoff_text(augm.meta.vintage)


# -- the steps in the app: the dialogs' commands, with the fields as the page names them ------------------------------

# Each page's steps (pymetrix.howto.steps.STEPS, which the walkthroughs are made from too): the command, the page's
# "Label: value" for each field (labels as the dialog shows them; True for a box the page says is ticked), and the
# fields of its settings sub-form (Test settings, Method settings, Newton's) the same way. "{folder}" is the folder of
# the page's files. A step "@name" is not a dialog: steps.RAW[name] does it, as the page says.
from pymetrix.howto.steps import DEFAULTS, STEPS, field_values, run_raw  # noqa: E402

# what the pages say is under Advanced settings (Newton's Convergence and Refresh are, in the Solver settings section)
ADVANCED = {"Maximum lags", "Other parameters", "Ordering", "Fallback", "Convergence", "Refresh", "Bootstrap draws", "Estimated model", "Keep each series' full history"}
def _said(label: str, shown, text: str) -> None:
    """The page names the field as the dialog shows it: "Label: value", or "Label ticked"."""
    if shown is True:
        assert f"{label} ticked" in text or f"{label} stays ticked" in text, f"the page says {label} is ticked"
    elif shown is False:
        assert f"{label} unticked" in text, f"the page says {label} is unticked"
    elif (label, shown) not in DEFAULTS:
        named = Path(shown).name if shown.startswith("{folder}") else shown
        assert f"{label}: {named}" in text, f"the page names {label}: {named}"


def _command(cls, fields: dict, sub: dict, session, folder: Path, text: str):
    """The step's command, built as the walkthroughs build it, after checking that each field is the dialog's, under
    Advanced settings where the page says, and named on the page as the dialog shows it."""
    from pymetrix.forms import form_spec
    from pymetrix.plugins import registry

    specs = {s.label: s for s in form_spec(cls)}
    for label, shown in fields.items():
        assert label in specs, (cls.__name__, label, sorted(specs))
        assert specs[label].advanced == (label in ADVANCED), (cls.__name__, label)
        _said(label, shown, text)
    values = field_values(cls, fields, sub, folder)
    if sub:  # the settings sub-form of the choice made (the test, the method, the solver)
        options = next(s for s in specs.values() if s.kind == "options")
        owner = registry(options.source or "tests").get(values.get(options.depends_on) or next(
            s for s in specs.values() if s.name == options.depends_on).default).obj
        subspecs = {s.label: s for s in form_spec(owner)}
        for label, shown in sub.items():
            assert label in subspecs, (owner.__name__, label, sorted(subspecs))
            assert subspecs[label].advanced == (label in ADVANCED), (owner.__name__, label)
            _said(label, shown, text)
    return cls(**values)


def _same(key: str, obj, mine) -> None:
    """A result of the steps in the app equals the code's of the same name."""
    from pymetrix import Dataset, DynareModel, FittedEquation, Model, Scenario
    from pymetrix.models.linear import LinearSolution
    from pymetrix.models.templates import Template
    from pymetrix.reconciliation import Reconciliation
    from pymetrix.stats.base import TestResult

    assert type(obj) is type(mine), key
    if isinstance(obj, FittedEquation):
        np.testing.assert_allclose(obj.params.values, mine.params.values, rtol=1e-12)
        np.testing.assert_allclose(obj.params.se, mine.params.se, rtol=1e-12)
    elif isinstance(obj, TestResult):
        assert (obj.statistic, obj.p_value, obj.critical_values) == (mine.statistic, mine.p_value, mine.critical_values), key
    elif isinstance(obj, LinearSolution):
        np.testing.assert_allclose(obj.irf(20).values, mine.irf(20).values, atol=1e-12)
    elif isinstance(obj, Dataset):
        pd.testing.assert_frame_equal(obj.frame[list(mine.frame.columns)], mine.frame, check_freq=False)
    elif isinstance(obj, DynareModel) or (isinstance(obj, Template) and obj.shock_sd):
        assert obj.shock_sd == mine.shock_sd and obj.solve().rules().to_frame().equals(mine.solve().rules().to_frame())
    elif isinstance(obj, Template):  # a backward-looking model's text: the same equations and coefficients
        assert repr(obj.model) == repr(mine.model), key
    elif hasattr(obj, "solved"):  # a model's solution
        pd.testing.assert_frame_equal(obj.solved().frame, mine.solved().frame, check_freq=False, rtol=1e-10)
    elif isinstance(obj, Reconciliation):
        pd.testing.assert_frame_equal(obj.series, mine.series, check_freq=False, rtol=1e-12)
    elif isinstance(obj, (list, tuple, dict, str, int, float, Model, Scenario)):  # typed code's own objects
        assert repr(obj) == repr(mine), key
    elif isinstance(obj, (pd.DataFrame, pd.Series, pd.Index)):
        assert obj.equals(mine), key
    else:  # rounds, forecasts, responses, backtests, tables: their numbers
        pd.testing.assert_frame_equal(obj.to_frame(), mine.to_frame(), check_freq=False, rtol=1e-12)


# objects the steps make that the page's code does not (its check, its data under another name), by page
UNMATCHED = {"cointegration-in-a-short-sample": {"data"}, "bring-in-an-eviews-model": {"model_check"},
             "solve-a-large-backward-looking-model": {"model_check"}}


@pytest.mark.parametrize("stem", sorted(STEPS))
def test_the_steps_in_the_app_give_the_codes_results(stem, ran, tmp_path):
    from pymetrix.commands import COMMANDS, Session

    code = dict(_ran(ran, stem))
    if isinstance(code.get("session"), Session):  # the page's own session: its objects too
        code.update({k: v for k, v in code["session"].objects.items() if k not in code})
    by_name = {i.cls.__name__: i.cls for i in COMMANDS.values()}
    if PAGES[stem].plugin:
        from pymetrix_eviews.app import TranslateEViewsProgram

        by_name["TranslateEViewsProgram"] = TranslateEViewsProgram
    text = _flat(PAGES[stem].text)
    for name, content in _files(PAGES[stem].text).items():
        (tmp_path / name).write_text(content, encoding="utf-8")
    session = Session()
    here = os.getcwd()
    os.chdir(tmp_path)  # what the steps write (a store, a report) goes here
    try:
        with warnings.catch_warnings(), _offline(tmp_path / "home"):
            warnings.simplefilter("ignore", FutureWarning)
            for name, fields, sub in STEPS[stem]:
                if name.startswith("@"):
                    run_raw(name, session, tmp_path)
                else:
                    session.run(_command(by_name[name], fields, sub, session, tmp_path, text))
            unmatched = set()
            for key, obj in session.objects.items():
                if key in code:
                    _same(key, obj, code[key])
                else:
                    unmatched.add(key)
            assert unmatched == UNMATCHED.get(stem, set())
            ns = dict(session.initial)
            exec(session.script(), ns)  # noqa: S102 - the script the steps recorded replays
            assert set(session.objects) <= set(ns)
    finally:
        os.chdir(here)


def test_what_the_pages_say_of_the_windows_and_dialogs(ran):
    """The views and lists the pages tell readers to look at are the app's."""
    from pymetrix.commands import COMMANDS, Session
    from pymetrix.forms import form_spec
    from pymetrix.views import sections

    s1, s2 = ran["estimate-and-test-an-equation"], _ran(ran, "bring-in-an-iris-or-dynare-model")
    views = [t for t, _ in sections(s1["fit"])]
    assert {"Summary", "Diagnostics", "Correlogram", "Q-Q plot", "Residuals"} <= set(views)
    assert list(s1["fit"].diagnostics().to_frame()["test"]) == ["Breusch-Godfrey LM", "Breusch-Pagan (Koenker)", "Jarque-Bera", "RESET"]
    assert [t for t, _ in sections(s2["nk"])] == ["Equations", "Parameters", "Measurement", "Shocks"]
    assert [t for t, _ in sections(s2["sol"])] == ["Decision rules", "Graph", "Steady state", "Roots", "Provenance"]
    assert "Commands" in [t for t, _ in sections(s2["mod"])]
    from pymetrix.ui.next_steps import NEXT_STEPS

    assert ("Test…", "RunTest", "source", "estimate") in NEXT_STEPS["FittedEquation"]  # Next ▸ → Test…
    # Check model… takes an imported model (the page once had a pitfall saying it did not)
    session = Session()
    session.objects.update(nk=s2["nk"], mod=s2["mod"])
    check = next(i.cls for i in COMMANDS.values() if i.cls.__name__ == "CheckModel")
    equations = next(spec for spec in form_spec(check) if spec.name == "equations")
    assert session.choices(equations, {}) == ["mod", "nk"]
    solve = next(i.cls for i in COMMANDS.values() if i.cls.__name__ == "SolveRationalExpectations")
    assert session.choices(next(spec for spec in form_spec(solve) if spec.name == "equations"), {}) == ["mod", "nk"]
    pytest.importorskip("PySide6")  # the model editor's syntax names are in its Qt module
    from pymetrix.ui.model_editor_qt import LABELS

    assert {"IRIS (.model)", "Dynare (.mod)"} <= set(LABELS.values())


def test_what_the_new_pages_say_of_the_windows(ran):
    """The views the later pages tell readers to read are the results' own."""
    from pymetrix.views import sections

    def views(stem, name):
        return [t for t, _ in sections(ran[stem][name])]

    assert {"Summary", "Roots", "Residuals", "Residual correlogram"} <= set(views("estimate-a-var", "var"))
    assert views("estimate-a-var", "irf")[0] == "Graph" and "Graph" in views("estimate-a-var", "fc")
    assert views("run-a-forecast-round", "baseline") == ["Paths", "Graph", "Judgement", "Provenance"]
    assert {"Accuracy", "Forecasts and outturns", "Graph", "Tests", "Forecasts"} <= set(views("check-a-forecasts-record", "bt_var"))
    assert {"Summary", "Graph", "Series", "Adjustments"} <= set(views("reconcile-components-to-a-total", "rec"))
    assert {"Convergence", "Graph", "Data"} <= set(views("bring-in-an-eviews-model", "base"))
    assert "Diagnostics" in views("make-a-report", "ecm")
    from pymetrix.commands import COMMANDS
    from pymetrix.forms import form_spec

    report = next(i.cls for i in COMMANDS.values() if i.cls.__name__ == "ExportReport")
    specs = {s.label: s for s in form_spec(report)}
    assert specs["Provenance appendix"].advanced and specs["Date"].advanced and not specs["Use the report outline"].advanced
    var = next(i.cls for i in COMMANDS.values() if i.cls.__name__ == "FitVAR")
    assert {s.label: s for s in form_spec(var)}["Maximum lags"].default == 8  # "up to Maximum lags (8, ...)"
    irf = {s.label: s for s in form_spec(next(i.cls for i in COMMANDS.values() if i.cls.__name__ == "ImpulseResponse"))}
    assert irf["Draws or replications"].default is None and irf["Draws or replications"].advanced and irf["Orthogonalised shocks"].advanced
    backtest = {s.label: s for s in form_spec(next(i.cls for i in COMMANDS.values() if i.cls.__name__ == "RunBacktest"))}
    assert backtest["Vintages"].advanced and backtest["Window (0 = expanding)"].advanced
    reconcile = {s.label: s for s in form_spec(next(i.cls for i in COMMANDS.values() if i.cls.__name__ == "Reconcile"))}
    assert reconcile["Component weights"].advanced and reconcile["Replace the components in the data"].default is True
    method = reconcile["Method"]
    assert {"Denton (additive)", "Weighted least squares (in proportion to the weights)"} <= {method.display(c) for c in method.choices}


def test_the_windows_the_pages_name(window, tmp_path):
    """The Code window's Run and Run selection, the model editor's syntax, name and tabs, the Report panel's buttons,
    a result window's Add to report, and the project trust dialog's buttons, as the pages name them."""
    from PySide6 import QtWidgets

    app = QtWidgets.QApplication.instance()
    files = _files(PAGES["run-a-script-in-the-app"].text)
    (tmp_path / "consumption.py").write_text(files["consumption.py"], encoding="utf-8")
    session = window.state["session"]
    editor = window.open_editor(path=str(tmp_path / "consumption.py"))
    assert [a.text() for a in editor.actions_by_name.values()][:2] == ["▶ Run", "Run selection"]
    assert editor.actions_by_name["run"].shortcut().toString() == "F5" and editor.actions_by_name["run_selection"].shortcut().toString() == "F9"
    assert editor.title.startswith("consumption.py")
    editor.run_all()  # ▶ Run: the script's statements, through the Immediate window
    for _ in range(200):
        app.processEvents()
        if "speed" in session.objects:
            break
    assert round(session["speed"], 2) == 0.75 and {"data", "ecm"} <= set(session.objects)
    assert [r.command.source for r in session.history[-3:]] == ["editor"] * 3  # a step each
    editor.parentWidget().close()
    from pymetrix.ui.model_editor_qt import LABELS, ModelEditorWindow

    assert LABELS["eviews"] == "EViews (.prg / model text)"
    model_editor = ModelEditorWindow(text=_files(PAGES["bring-in-an-eviews-model"].text)["macro.txt"], syntax="eviews", name="macro")
    tabs = [model_editor.sidecars.tabText(i) for i in range(model_editor.sidecars.count())]
    assert tabs[:2] == ["Problems", "Symbols"] and model_editor.apply_action.text() == "Apply"
    assert {w.text().strip() for w in model_editor.findChildren(QtWidgets.QLabel)} >= {"Syntax", "Name"}
    rows = [model_editor.problems.topLevelItem(i).text(0) for i in range(model_editor.problems.topLevelItemCount())]
    assert len(rows) == 1 and rows[0].startswith("No problems")  # the text reads
    symbols = {model_editor.symbols.topLevelItem(i).text(0) for i in range(model_editor.symbols.topLevelItemCount())}
    assert {"c_1", "c_2", "c_3", "c_4", "c_5"} <= symbols
    assert model_editor.command().syntax == "eviews" and model_editor.command().name == "macro"
    model_editor.close()
    from pymetrix.ui.report_qt import report_panel

    panel = report_panel(lambda: session, lambda: None)
    assert [panel.buttons[k].text() for k in ("up", "down", "remove", "heading", "text", "export")] == \
        ["Up", "Down", "Remove", "Heading…", "Text…", "Export…"]
    panel.deleteLater()
    import inspect

    from pymetrix.ui import qt as ui

    source = inspect.getsource(ui)
    assert 'Qt.QPushButton("Add to report")' in source
    assert '"Run the code and trust this project"' in source and '"Open without running the code"' in source


# -- links, the help, the menu and Ctrl+K -----------------------------------------------------------------------------


def _anchor(heading: str) -> str:
    """GitHub's anchor for a heading."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("stem", sorted(PAGES))
def test_every_link_resolves(stem):
    page = PAGES[stem]
    for label, target in re.findall(r"\[([^\]]*)\]\(([^)\s]+)\)", page.text):
        if target.startswith("pymetrix:topic/"):
            hp.topic(target.removeprefix("pymetrix:topic/"))  # raises if there is no such topic
            continue
        assert "://" not in target, target  # no web links: the repository is not public yet
        file, _, anchor = target.partition("#")
        # the links are relative to the page's place in the repository, also when the tests import an installed wheel
        path = (ROOT / "src" / "pymetrix" / "howto" / page.path.name).parent.joinpath(file).resolve()
        assert path.exists(), target
        if anchor:
            headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), flags=re.M)
            assert anchor in {_anchor(h) for h in headings}, target
    shown = hp.topic(page.id).text
    targets = re.findall(r"\]\(([^)\s]+)\)", shown)
    assert targets and all(t.startswith("pymetrix:") for t in targets)  # the help follows every link it keeps
    assert "../" not in shown and not shown.startswith("# ")  # repository links became their text; the title is the topic's


def test_the_help_lists_the_pages_first():
    hp._load_all()
    index = hp.topic(howto.INDEX)
    assert index.title == "How do I…"
    for page in PAGES.values():
        assert f"[{page.title}](pymetrix:topic/{page.id}): {page.summary}" in index.text
        assert hp.topic(page.id).title == page.title
    sections = hp.contents()
    title, pages = sections[0]
    assert title == "How do I…" and pages[0] == ("How do I…", "pymetrix:topic/how-do-i")
    assert [u for _, u in pages[1:]] == [f"pymetrix:topic/{p.id}" for p in PAGES.values()]
    background = dict(sections)["Background"]
    assert not [u for _, u in background if "howto-" in u or u.endswith("/how-do-i")]  # listed once
    assert "pymetrix:topic/how-do-i" in hp.home_markdown()
    found = [obj.id for kind, _, obj in hp.search("cointegration short annual") if kind == "topic"]
    assert found[0] == "howto-cointegration-in-a-short-sample"
    assert "## Pitfalls" in hp.page_for_link("pymetrix:topic/howto-estimate-and-test-an-equation")


@pytest.fixture(scope="module")
def window():
    QtWidgets = pytest.importorskip("PySide6.QtWidgets")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from pymetrix.commands import Session
    from pymetrix.ui.qt import main_window

    w = main_window(Session())
    yield w
    w.state["session"].dirty = False
    w.close()


def test_help_how_do_i_opens_the_index(window):
    from PySide6.QtWidgets import QWidget

    actions = {a.text().replace("&", ""): a for a in window.help_menu.actions()}
    actions["How do I…"].trigger()
    helps = [w for w in window.findChildren(QWidget) if w.windowTitle() == "PyMetrix help" and hasattr(w, "view") and w.isVisible()]
    assert helps and helps[0].view.current() == "pymetrix:topic/how-do-i"
    assert "Test for cointegration in a short annual sample" in helps[0].view.text.toPlainText()
    helps[0].close()


def test_ctrl_k_finds_each_page(window):
    from pymetrix.ui.palette import rank

    entries = window.palette_entries()
    for words, stem in (("residuals", "estimate-and-test-an-equation"), ("cointegration short", "cointegration-in-a-short-sample"),
                        ("dynare model", "bring-in-an-iris-or-dynare-model"), ("iris", "bring-in-an-iris-or-dynare-model"),
                        ("get data", "load-data-with-browse-series"), ("forecast round", "run-a-forecast-round"),
                        ("backtest", "check-a-forecasts-record"), ("seasonally adjust", "seasonally-adjust-a-series"),
                        ("translate eviews program", "translate-an-eviews-program"), ("reconcile", "reconcile-components-to-a-total")):
        found = [e for e in rank(entries, words) if e.kind == "Help" and e.title == PAGES[stem].title]
        assert found and found[0].detail == "How do I…", words
    titles = [e.title for e in rank(entries, "how do i")]
    assert "Help → How do I…" in titles and "How do I…" in titles
    assert rank(entries, "var")[0].title == "Estimate → VARs and local projections → VAR…"  # menu items still lead


def test_a_dialogs_help_lists_the_task_pages_that_open_it():
    """A dialog's help page ends its description with the task pages whose steps in the app open it (found from the
    menu paths each page writes), and leaves out the dialog the pages open only to have example data."""
    from pymetrix.commands import FitVAR, LoadExample, Reconcile, RunBacktest
    from pymetrix.help import help_page
    from pymetrix.howto import dialogs, pages, pages_for_dialog

    by_id = {p.id: p for p in pages()}
    assert "FitVAR" in dialogs(by_id["howto-estimate-a-var"]) and "Reconcile" in dialogs(by_id["howto-reconcile-components-to-a-total"])
    assert [p.id for p in pages_for_dialog("RunBacktest")] == ["howto-check-a-forecasts-record"]
    assert {p.id for p in pages_for_dialog("FitVAR")} >= {"howto-estimate-a-var", "howto-run-a-forecast-round"}
    text = help_page(FitVAR).to_markdown()
    assert "## How do I…" in text and "(pymetrix:topic/howto-estimate-a-var)" in text
    assert "(pymetrix:topic/howto-reconcile-components-to-a-total)" in help_page(Reconcile).to_markdown()
    assert "(pymetrix:topic/howto-check-a-forecasts-record)" in help_page(RunBacktest).to_markdown()
    assert pages_for_dialog("LoadExample") == [] and "How do I…" not in help_page(LoadExample).to_markdown()
    for p in pages():  # every dialog a page opens is a dialog of the app
        assert all(d for d in dialogs(p)), p.id
