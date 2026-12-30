"""One object of each kind that has a window in the desktop app, built from the public API on example data: what
tests/test_result_windows.py opens tab by tab. Each builder is independent, so one failing to build is reported on
its own."""

from __future__ import annotations

import functools
import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd


def _two_returns():
    """Two correlated daily returns, 400 days: enough for a multivariate GARCH."""
    from pymetrix import Dataset

    rng = np.random.default_rng(0)
    r = rng.multivariate_normal([0, 0], [[1e-4, 4e-5], [4e-5, 1e-4]], size=400)
    return Dataset.from_frame(pd.DataFrame(r, columns=["x", "y"], index=pd.period_range("2001-01-01", periods=400, freq="D", name="time")))


def _three_returns():
    """Three correlated daily returns, 400 days: a vine's smallest interesting case."""
    from pymetrix import Dataset

    rng = np.random.default_rng(1)
    cov = [[1e-4, 4e-5, 3e-5], [4e-5, 1e-4, 5e-5], [3e-5, 5e-5, 1e-4]]
    r = rng.multivariate_normal([0, 0, 0], cov, size=400)
    return Dataset.from_frame(pd.DataFrame(r, columns=["x", "y", "z"], index=pd.period_range("2001-01-01", periods=400, freq="D", name="time")))


def _quotes():
    """Calls at five strikes and two expiries, priced with a smile."""
    from pymetrix import Dataset
    from pymetrix_finance.options import black_scholes

    K, T = np.tile([80.0, 90, 100, 110, 120], 2), np.repeat([0.25, 1.0], 5)
    price = black_scholes(100, K, T, 0.02, 0.2 + 0.1 * (K / 100 - 1) ** 2)
    return Dataset.from_frame(pd.DataFrame({"quote": [f"q{i}" for i in range(10)], "price": price, "strike": K, "expiry": T}), entity="quote")


def _yields():
    """Nelson-Siegel yields at six maturities, monthly, with a little noise."""
    from pymetrix import Dataset
    from pymetrix_finance.yields import loadings

    rng = np.random.default_rng(0)
    F = np.column_stack([5 + np.cumsum(rng.normal(0, 0.1, 120)), -1 + np.cumsum(rng.normal(0, 0.1, 120)), rng.normal(0, 1, 120)])
    Y = F @ loadings([0.25, 1, 2, 5, 10, 30], 0.6).T + rng.normal(0, 0.01, (120, 6))
    cols = ["m3", "y1", "y2", "y5", "y10", "y30"]
    return Dataset.from_frame(pd.DataFrame(Y, columns=cols, index=pd.period_range("2010-01", periods=120, freq="M", name="time")))


def _intraday():
    """Five-minute returns, 78 a day for 80 trading days, with a persistent daily variance."""
    from pymetrix import Dataset

    rng = np.random.default_rng(0)
    lv = np.log(1e-4) + np.cumsum(rng.normal(0, 0.1, 80)) * 0.5
    r = rng.normal(0, 1, (80, 78)) * np.sqrt(np.exp(lv)[:, None] / 78)
    days = pd.bdate_range("2020-01-02", periods=80)
    idx = pd.PeriodIndex([pd.Period(d + pd.Timedelta(minutes=570 + 5 * j), "5min") for d in days for j in range(78)], name="time")
    return Dataset.from_frame(pd.DataFrame({"r": r.ravel()}, index=idx))


def _merton():
    """A firm whose equity is a call on simulated assets."""
    from pymetrix import Dataset, merton
    from pymetrix_finance.options import black_scholes

    rng = np.random.default_rng(0)
    V = 100 * np.exp(np.cumsum(rng.normal(0, 0.3 / np.sqrt(252), 120)))
    E = black_scholes(V, 70.0, 1.0, 0.02, 0.3)
    idx = pd.PeriodIndex(pd.bdate_range("2020-01-01", periods=120), freq="D", name="time")
    return merton(Dataset.from_frame(pd.DataFrame({"mcap": E, "debt": 70.0}, index=idx)), "mcap", "debt", rate=0.02, periods_per_year=252)


def _gar_data():
    """Growth whose downside widens with financial conditions, quarterly."""
    from pymetrix import Dataset

    rng = np.random.default_rng(0)
    x = rng.normal(0, 1, 100)
    y = 2 - 0.5 * np.roll(x, 1) + (1 + 0.4 * np.abs(np.roll(x, 1))) * rng.normal(size=100)
    return Dataset.from_frame(pd.DataFrame({"g": y, "nfci": x}, index=pd.period_range("1990Q1", periods=100, freq="Q", name="time")))


def _ma_sim(theta, shocks):
    return shocks[1:] + theta[0] * shocks[:-1]


def _simulation():
    import numpy as np

    from pymetrix import indirect_inference

    e = np.random.default_rng(0).normal(size=201)
    return indirect_inference(e[1:] + 0.5 * e[:-1], _ma_sim, lambda z: __import__("pymetrix").simulation_estimators.ar_coefficients(z, 2)[1:3], [0.2], paths=5)


def _partially_linear():
    import numpy as np
    import pandas as pd

    from pymetrix import Dataset, partially_linear

    rng = np.random.default_rng(0)
    z = rng.uniform(-2, 2, 120)
    x = 0.5 * z + rng.normal(size=120)
    frame = pd.DataFrame({"id": range(120), "y": 1.5 * x + np.sin(z) + rng.normal(size=120) * 0.5, "x": x, "z": z})
    return partially_linear(Dataset.from_frame(frame, entity="id"), "y", ["x"], ["z"], bandwidth=0.4)


def _semiparametric_garch():
    import numpy as np
    import pandas as pd

    from pymetrix import Dataset, semiparametric_garch

    r = np.random.default_rng(0).standard_t(6, 300) * 0.8
    return semiparametric_garch(Dataset.from_frame(pd.DataFrame({"r": r}, index=pd.period_range("2000-01-03", periods=300, freq="D"))), "r", rounds=1)


def _inar():
    import numpy as np
    import pandas as pd

    from pymetrix import Dataset, inar

    rng = np.random.default_rng(0)
    y = [3]
    for _ in range(119):
        y.append(rng.binomial(y[-1], 0.5) + rng.poisson(1.5))
    return inar(Dataset.from_frame(pd.DataFrame({"y": y}, index=pd.period_range("2000-01", periods=120, freq="M"))), "y")


def _staggered_block():
    import numpy as np
    import pandas as pd

    from pymetrix import Dataset

    rng = np.random.default_rng(0)
    rows = [(i, 2000 + t, rng.normal() + 0.1 * t + (1.0 if i >= 10 and t >= 6 else 0.0), float(i >= 10 and t >= 6))
            for i in range(14) for t in range(9)]
    return Dataset.from_frame(pd.DataFrame(rows, columns=["unit", "year", "y", "d"]), entity="unit", time="year", freq="Y")


def _favar():
    import numpy as np
    import pandas as pd

    from pymetrix import Dataset, favar

    rng = np.random.default_rng(0)
    f = np.cumsum(rng.normal(size=(120, 2)), axis=0) * 0.2
    cols = {f"x{i}": f @ rng.normal(size=2) + rng.normal(size=120) * 0.5 for i in range(12)}
    cols["r"] = 0.5 * f[:, 0] + rng.normal(size=120) * 0.3
    data = Dataset.from_frame(pd.DataFrame(cols, index=pd.period_range("1990-01", periods=120, freq="M")))
    return favar(data, [f"x{i}" for i in range(12)], ["r"], factors=2, lags=1)


def _spatial():
    import numpy as np
    import pandas as pd

    from pymetrix import Dataset, knn_weights, spatial_regression

    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 10, (60, 2))
    data = Dataset.from_frame(pd.DataFrame({"id": range(60), "y": rng.normal(size=60), "x": rng.normal(size=60), "lon": xy[:, 0], "lat": xy[:, 1]}),
                              entity="id")
    return spatial_regression(data, "y", ["x"], knn_weights(data, ["lon", "lat"], k=4))


def _proxy():
    """A proxy SVAR on a simulated VAR whose first shock a noisy proxy measures."""
    from pymetrix import VAR, Dataset

    rng = np.random.default_rng(0)
    eps = rng.normal(size=(300, 2))
    y = np.zeros((300, 2))
    for t in range(1, 300):
        y[t] = 0.5 * y[t - 1] + np.array([[1.0, 0.3], [0.5, 1.0]]) @ eps[t]
    frame = pd.DataFrame({"r": y[:, 0], "x": y[:, 1], "z": eps[:, 0] + rng.normal(size=300)},
                         index=pd.period_range("1990-01", periods=300, freq="M", name="time"))
    data = Dataset.from_frame(frame)
    return VAR(["r", "x"], lags=1).fit(data).proxy_svar(data, "z", periods=6, draws=50)


def _staggered():
    """A balanced panel with adoption in three cohorts and effects that grow after it."""
    from pymetrix import Dataset

    rng = np.random.default_rng(0)
    cohort = rng.choice([3, 5, 7, np.inf], 60)
    rows = [{"unit": i, "year": 2000 + t, "d": float(t >= cohort[i]),
             "y": i % 5 + 0.2 * t + (1 + 0.5 * (t - cohort[i]) if t >= cohort[i] else 0.0) + rng.normal(0, 0.5)}
            for i in range(60) for t in range(10)]
    return Dataset.from_frame(pd.DataFrame(rows), entity="unit", time="year", freq="Y")


def _macro():
    from pymetrix import Dataset

    return Dataset.example("sample_macro")


def _falls():
    """sample_macro with fall: 1 in the quarters whose growth of y is below its median."""
    data = _macro()
    growth = np.log(data.frame["y"]).diff()
    return data.with_series(fall=(growth < growth.median()).astype(float).where(growth.notna()))


def _nk():
    from pymetrix import templates

    return templates.new_keynesian()


def _solution():
    nk = _nk()
    return nk.model.linearize(nk.model.steady_state(), shocks=nk.shocks).solve()


def _dsge_var():
    """A DSGE-VAR of the New Keynesian template on its own simulated data, lambda chosen on a small grid."""
    from pymetrix import Dataset
    from pymetrix.estimation.priors import Beta

    nk = _nk()
    sim = nk.solve().simulate(100, nk.shock_sd, seed=2)
    sim.index = pd.period_range("1990Q1", periods=100, freq="Q", name="time")
    return nk.dsge_var(nk.measurement.apply(Dataset.from_frame(sim)), lags=1, lambda_="grid", lambdas=[0.5, 1, 2],
                       estimate=["rho"], priors={"rho": Beta(0.7, 0.1)})


def _particle_filter():
    """The bootstrap particle filter on the New Keynesian template's second-order solution, with measurement errors."""
    from pymetrix import Dataset

    nk = _nk()
    m = nk.measurement.with_errors({o: 1.0 for o in nk.measurement.observables})
    path = nk.solve().simulate(40, nk.shock_sd, seed=3)
    path.index = pd.period_range("2000Q1", periods=40, freq="Q", name="time")
    return nk.solve(order=2).particle_filter(m.apply(Dataset.from_frame(path)), m, particles=200, seed=1)


_EVIEWS = __import__("pathlib").Path(__file__).parent / "fixtures" / "eviews"
_SSPACE = """sspace ss
ss.append @signal y = trend + cycle + [var = c(3)^2]
ss.append @state trend = trend(-1) + [var = c(1)^2]
ss.append @state cycle = c(4)*cycle(-1) + ecyc
ss.append @ename ecyc
ss.append @evar var(ecyc) = c(2)^2
c(1) = 0.3
c(2) = 0.8
c(3) = 0.5
c(4) = 0.7
"""


def _frbus():
    """The FRB/US excerpt in tests/fixtures/eviews and its data, the add factor series at zero."""
    from pymetrix import Dataset
    from pymetrix.models.eviews import read_eviews_xml

    read = read_eviews_xml(_EVIEWS / "frbus_excerpt.xml")
    frame = pd.read_csv(_EVIEWS / "frbus_longbase_excerpt.csv", comment="#")
    frame.index = pd.PeriodIndex(frame.pop("obs"), freq="Q", name="time")
    missing = [v for v in read.model.exogenous if v.endswith("_aerr") and v not in frame.columns]
    return read, Dataset.from_frame(pd.concat([frame, pd.DataFrame(0.0, index=frame.index, columns=missing)], axis=1))


def _optimal_control():
    from pymetrix import optimal_control

    read, data = _frbus()
    return optimal_control(read.model, data, ("2026Q2", "2027Q4"), ["rff"], {"zdivgr": 1.0, "delrff": 1.0},
                           desired={"zdivgr": 0.05}, control=("2026Q2", "2027Q2"))


def _var():
    from pymetrix import VAR

    data = _macro()
    return VAR(["c", "y", "i"], lags=2).fit(data)


def _monthly_quarterly():
    from pymetrix import Dataset

    rng = np.random.default_rng(3)
    months = pd.period_range("2010-01", periods=120, freq="M", name="time")
    quarters = pd.period_range("2010Q1", periods=40, freq="Q", name="time")
    m = pd.DataFrame({"pmi": rng.normal(50, 2, 120), "gr": rng.normal(0.2, 0.5, 120)}, index=months)
    q = pd.DataFrame({"gy": rng.normal(0.5, 0.6, 40)}, index=quarters)
    return Dataset.from_frame(m), Dataset.from_frame(q)


_FIXTURES = __import__("pathlib").Path(__file__).parent / "fixtures"


def _backward_solution():
    from test_models import _economy

    model, data = _economy()
    return model.solve(data, span=("2005Q1", "2010Q4"))


def _model_plan():
    from pymetrix import Scenario
    from test_models import _economy

    model, data = _economy()
    return model.plan(data, ("2005Q1", "2010Q4"), scenario=Scenario(hold={"y": {"2005Q1": 120.0, "2005Q2": 121.0}}, free=["g"], partial=True))


def _scenarios():
    from pymetrix import Scenario, compare_solutions
    from test_models import _economy

    model, data = _economy()
    span = ("2005Q1", "2010Q4")
    return compare_solutions(base=model.solve(data, span=span), shocked=model.solve(data, span=span, scenario=Scenario(shift={"g": 1.0})))


def _news():
    from pymetrix import DynamicFactor

    monthly, quarterly = _monthly_quarterly()
    q_early = quarterly.select(span=("2010Q1", "2018Q4"))  # the quarter after is nowcast from monthly figures
    first = DynamicFactor(monthly=["gr", "pmi"], quarterly=["gy"]).fit(q_early, monthly.select(span=("2010-01", "2019-01")))
    return first.update(q_early, monthly.select(span=("2010-01", "2019-03"))).news(first, "gy")


def _vintages():
    """Ten quarters revised over five vintages, each adding a quarter (as ALFRED's vintages of GDP do)."""
    from pymetrix import VintageTable

    rng = np.random.default_rng(4)
    index = pd.period_range("2015Q1", periods=10, freq="Q")
    days = pd.date_range("2017-05-01", periods=5, freq="91D")
    values = pd.DataFrame(np.nan, index=index, columns=days)
    truth = rng.normal(2, 1, 10)
    for j in range(5):
        values.iloc[:6 + j, j] = truth[:6 + j] + rng.normal(0, 0.3 / (1 + j), 6 + j)
    return VintageTable("g", values, "example")


def _vintage_archive():
    """An archive of two quarterly series in a long vintage file (series, quarter, release date, value), read from
    its contents: four releases, each publishing a quarter and revising the ones before."""
    from pymetrix.vintage_files import from_bytes

    rows = ["series,quarter,vintage,value"]
    releases = ["2024-01-30", "2024-04-30", "2024-07-30", "2024-10-30"]
    quarters = ["2023Q2", "2023Q3", "2023Q4", "2024Q1", "2024Q2", "2024Q3"]
    for name, level in (("gdp", 550.0), ("cons", 380.0)):
        for j, released in enumerate(releases):
            for i, quarter in enumerate(quarters[:3 + j]):
                rows.append(f"{name},{quarter},{released},{level * (1 + 0.01 * i) + 0.4 * j:.1f}")
    return from_bytes(("\n".join(rows) + "\n").encode(), "vintages.csv")


def _refresh():
    """Two refreshes of a bridge equation's nowcast, a store in a folder of their own."""
    import tempfile
    from pathlib import Path

    from pymetrix.nowcast_refresh import nowcast_refresh

    spec = {"variable": "gy", "quarterly": {"example": "sample_macro", "derive": {"gy": "400*dlog(y)"}},
            "monthly": {"example": "sample_monthly", "derive": {"gr": "1200*dlog(retail)"}},
            "model": {"type": "Bridge", "name": "bridge", "formula": "gy ~ gr + pmi"}}
    store = Path(tempfile.mkdtemp(prefix="pymetrix-refresh-")) / "nowcasts.csv"
    nowcast_refresh(spec, store, day="2025-02-15")
    return nowcast_refresh(spec, store, day="2025-03-15")


def _quantile_bridge():
    """A quantile bridge equation on the small monthly and quarterly example."""
    from pymetrix import QuantileBridge

    monthly, quarterly = _monthly_quarterly()
    return QuantileBridge("gy ~ gr + pmi").fit(quarterly.select(span=("2010Q1", "2018Q4")), monthly.select(span=("2010-01", "2019-01")))


def _quantile_nowcast():
    monthly, quarterly = _monthly_quarterly()
    q, m = quarterly.select(span=("2010Q1", "2018Q4")), monthly.select(span=("2010-01", "2019-01"))
    return _quantile_bridge().nowcast_quantiles(q, m)


def _targeted():
    from pymetrix import TargetedPredictors

    monthly, quarterly = _monthly_quarterly()
    return TargetedPredictors("gy", candidates=("gr", "pmi"), threshold=0.0, model="bridge").fit(quarterly.select(span=("2010Q1", "2018Q4")), monthly)


def _mfbvar():
    """A small mixed-frequency BVAR: two monthly series and a quarterly one, few draws."""
    from pymetrix import MixedFrequencyBVAR

    monthly, quarterly = _monthly_quarterly()
    return MixedFrequencyBVAR(monthly=("gr", "pmi"), quarterly=("gy",), lags=1, draws=20, burn=5).fit(
        quarterly.select(span=("2010Q1", "2018Q4")), monthly.select(span=("2010-01", "2019-02")))


def _component_data():
    """The bundled quarterly economy's components (y = c + i + g) and monthly indicators, as growth rates."""
    from pymetrix import Dataset

    q = Dataset.example("sample_macro").with_series(gc="400*dlog(c)", gi="400*dlog(i)", gg="400*dlog(g)", gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").with_series(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m


def _component_bridge():
    """A component bridge of three bridge equations (consumption, investment, government) aggregated by shares."""
    from pymetrix import Bridge, ComponentBridge

    q, m = _component_data()
    return ComponentBridge({"gc": Bridge("gc ~ gr + gemp"), "gi": Bridge("gi ~ gip + pmi"), "gg": Bridge("gg ~ gemp")},
                           levels={"gc": "c", "gi": "i", "gg": "g"}, name="gy").fit(q, m)


def _component_nowcast():
    q, m = _component_data()
    return _component_bridge().nowcast_components(q, m)


def _session_with_loops():
    from pymetrix.commands import FitEach, SelectSeries, Session

    s = Session()
    s.objects["data"] = _macro()
    s.run(SelectSeries(series="c, i", patterns="g*", name="spend"))
    s.run(FitEach("{s} ~ {s}[-1]", selection="spend"))
    return s



def _occbin_filter():
    """The OccBin filter on data simulated with the floor binding."""
    import numpy as np
    import pandas as pd

    from pymetrix import Dataset, occbin, occbin_filter, templates
    from pymetrix.models import MeasurementMap

    zlb = templates.new_keynesian(lower_bound=0.0)
    rng = np.random.default_rng(1)
    shocks = {s: {t + 1: float(v) for t, v in enumerate(rng.normal(0, zlb.shock_sd[s], 40))} for s in zlb.shocks}
    shocks["ey"].update({20: -10.0, 21: -10.0})
    frame = occbin(zlb, shocks, periods=40).frame[["y", "pi", "i"]]
    frame.index = pd.period_range("2010Q1", periods=40, freq="Q", name="time")
    return occbin_filter(zlb, Dataset.from_frame(frame), MeasurementMap.direct(["y", "pi", "i"]))

def _incomes():
    """A survey of 500 households: income, its parents' income and a survey weight."""
    import pandas as pd
    from pymetrix import Dataset

    rng = np.random.default_rng(0)
    z = rng.multivariate_normal([0, 0], [[1, 0.4], [0.4, 1]], size=500)
    frame = pd.DataFrame({"household": range(500), "income": np.exp(10 + 0.7 * z[:, 1]), "parent": np.exp(10 + 0.7 * z[:, 0]),
                          "weight": rng.uniform(0.5, 3, 500)})
    return Dataset.from_frame(frame, entity="household")


def _rating_panel():
    """200 firms' credit ratings over 10 years, drawn from a chain with an absorbing default."""
    import pandas as pd
    from pymetrix import Dataset, MarkovChain

    truth = MarkovChain([[0.90, 0.08, 0.02], [0.10, 0.80, 0.10], [0.0, 0.0, 1.0]], states=["A", "B", "D"])
    frames = [truth.simulate(10, initial="A" if f % 2 else "B", seed=f).assign(firm=f, year=range(2010, 2020)) for f in range(200)]
    firms = pd.concat(frames).rename(columns={"state": "rating"})
    return Dataset.from_frame(firms[["firm", "year", "rating"]], time="year", entity="firm", freq="Y")


def _micro_regions():
    """300 regions with exposure shares to 12 industries, a shift-share shock and a treatment it moves."""
    from pymetrix import Dataset

    rng = np.random.default_rng(0)
    S = rng.dirichlet(np.full(12, 0.5), size=300)
    g = rng.normal(size=12)
    u = rng.normal(size=300)
    x = S @ g + 0.5 * u + rng.normal(size=300)
    frame = pd.DataFrame(S, columns=[f"s{k}" for k in range(12)]).assign(x=x, y=2 * x + u, w=rng.normal(size=300), id=range(300))
    return Dataset.from_frame(frame, entity="id"), dict(zip([f"s{k}" for k in range(12)], g))


def _factor_panel():
    """40 units over 20 years with one common factor that also drives the regressor."""
    from pymetrix import Dataset

    rng = np.random.default_rng(0)
    F, L = rng.normal(size=20), rng.normal(size=40)
    x = np.outer(L, F) + rng.normal(size=(40, 20))
    y = x + np.outer(L, F) + rng.normal(size=(40, 20))
    frame = pd.DataFrame({"unit": np.repeat([f"u{i:02d}" for i in range(40)], 20), "year": np.tile(np.arange(2000, 2020), 40), "y": y.ravel(), "x": x.ravel()})
    return Dataset.from_frame(frame, entity="unit", time="year", freq="Y")


def _choices():
    """200 trips choosing among three modes, by cost."""
    from pymetrix import Dataset

    rng = np.random.default_rng(0)
    cost = rng.normal(5, 2, size=(200, 3))
    u = -0.5 * cost + np.array([0.0, 0.3, -0.2]) + rng.gumbel(size=(200, 3))
    chosen = (u == u.max(axis=1, keepdims=True)).astype(float)
    frame = pd.DataFrame({"trip": np.repeat(np.arange(200), 3), "mode": np.tile(["bus", "car", "train"], 200), "cost": cost.ravel(), "chosen": chosen.ravel()})
    return Dataset.from_frame(frame, entity=["trip", "mode"])


def _spells():
    """120 durations in weeks, about a quarter censored, the hazard higher with age and lower when treated."""
    from pymetrix import Dataset

    rng = np.random.default_rng(0)
    age, treated = rng.normal(0, 1, 120), (rng.random(120) < 0.5).astype(float)
    t = rng.exponential(10 * np.exp(-(0.4 * age - 0.6 * treated)))
    c = rng.uniform(5, 40, 120)
    frame = pd.DataFrame({"id": np.arange(120), "weeks": np.ceil(np.minimum(t, c)), "event": (t <= c).astype(float), "age": age, "treated": treated})
    return Dataset.from_frame(frame, entity=["id"])


def _policy_rules() -> Any:
    """Policy rule benchmarks on a small simulated economy: the policy rate, inflation and the output gap."""
    from pymetrix import Dataset, policy_rules

    rng = np.random.default_rng(3)
    T = 40
    gap = np.cumsum(rng.normal(0, 0.6, T)) * 0.5
    infl = 2 + 0.3 * gap + rng.normal(0, 0.3, T)
    rate = np.maximum(2 + infl + 0.5 * (infl - 2) + 0.5 * gap + rng.normal(0, 0.5, T), 0.125)
    frame = pd.DataFrame({"rate": rate, "infl": infl, "gap": gap}, index=pd.period_range("2015Q1", periods=T, freq="Q", name="time"))
    return policy_rules(Dataset.from_frame(frame), rate="rate", inflation="infl", gap="gap", neutral_rate=0.5)


BUILDERS: dict[str, Callable[[], Any]] = {
    "Equation": lambda: __import__("pymetrix").Equation("c ~ y + c[-1]"),
    "Series": lambda: _macro()["c"],
    "DataFrame": lambda: _macro().frame,  # a pandas frame in the workspace, as a typed step leaves one
    "Table": lambda: _macro().summary() if hasattr(_macro(), "summary") else __import__("pymetrix").Table(["a"], [[1.0]]),
    "Figure": lambda: _macro().plot(["c", "y"]),
    "Sample": lambda: __import__("pymetrix").Sample(("2005Q1", "2020Q4")),
    "TestResult": lambda: __import__("pymetrix").stats.run_test(_macro(), "adf", variable="c"),
    "FittedARDL": lambda: __import__("pymetrix").ARDL("c ~ y + i", lags=2, order=2).fit(_macro()),
    "FittedVAR": _var,
    "IRF": lambda: _var().irf(12),
    "FEVD": lambda: _var().fevd(12),
    "FittedVECM": lambda: __import__("pymetrix").VECM(["c", "y"], lags=2, rank=1).fit(_macro()),
    "FittedLocalProjection": lambda: __import__("pymetrix").LocalProjection("y", shock="i", horizons=8, lags=2).fit(_macro()),
    "CoefficientBootstrap": lambda: __import__("pymetrix").Equation("c ~ y").fit(_macro()).bootstrap("wild", draws=50),
    "FittedMarkovSwitching": lambda: __import__("pymetrix").MarkovSwitching("g ~ 1").fit(_macro()),
    "FittedSystem": lambda: __import__("pymetrix").System([__import__("pymetrix").Equation("c ~ y"), __import__("pymetrix").Equation("i ~ y")]).fit(_macro(), method=__import__("pymetrix").SUR()),
    "FittedStateSpace": lambda: __import__("pymetrix").UnobservedComponents("y", trend="local linear trend", cycle=0).fit(_macro()),
    "FittedPCA": lambda: __import__("pymetrix").PCA(["c", "y", "i", "g"]).fit(_macro()),
    "Partitions": lambda: __import__("pymetrix").partitions(_macro(), {"demand": ["c", "i", "g"]}, sign={"demand": "c"}),
    "FittedFactorModel": lambda: __import__("pymetrix").FactorModel(["educ", "motheduc", "fatheduc", "huseduc", "age", "exper"], 2,
                                                                     rotation="promax").fit(__import__("pymetrix").Dataset.example("mroz")),
    "RollingFit": lambda: __import__("pymetrix").Equation("c ~ y").fit_rolling(_macro(), 40),
    "Backtest": lambda: __import__("pymetrix").backtest(__import__("pymetrix").Equation("c ~ y").fit(_macro()), _macro(), ("2018Q1", "2021Q4"), horizon=2),
    "FanChart": lambda: __import__("pymetrix").fan_chart(
        __import__("pymetrix").VAR(["c", "y"], lags=2).fit(_macro()).forecast(_macro(), ("2025Q1", "2026Q4")), "y",
        uncertainty=[0.5 + 0.1 * h for h in range(8)], skew=0.2, thresholds=[600.0], data=_macro()),
    "QuantileProcess": lambda: __import__("pymetrix").quantile_process(__import__("pymetrix").Equation("c ~ y"), _macro()),
    "FittedMIDAS": lambda: (lambda mq: __import__("pymetrix").MIDAS("gy ~ pmi", lags=3).fit(mq[1], mq[0]))(_monthly_quarterly()),
    "FittedBridge": lambda: (lambda mq: __import__("pymetrix").Bridge("gy ~ gr + pmi").fit(mq[1], mq[0]))(_monthly_quarterly()),
    "FittedDynamicFactor": lambda: (lambda mq: __import__("pymetrix").DynamicFactor(monthly=["gr", "pmi"], quarterly=["gy"]).fit(mq[1], mq[0]))(_monthly_quarterly()),
    "FittedDisaggregation": lambda: __import__("pymetrix").TemporalDisaggregation("c ~ y").fit(_macro().to_freq("Y", how="sum").keep("c"), _macro()),
    "Reconciliation": lambda: __import__("pymetrix").reconcile(_macro().with_series(cg="c + g"), ["c", "g"], "cg", _macro().to_freq("Y", how="sum").keep("c")),
    "Paths": lambda: __import__("pymetrix").TemporalDisaggregation("c ~ y").fit(_macro().to_freq("Y", how="sum").keep("c"), _macro()).draws(50, seed=1),
    "PathAggregation": lambda: __import__("pymetrix").TemporalDisaggregation("c ~ y").fit(_macro().to_freq("Y", how="sum").keep("c"), _macro()).draws(50, seed=1).aggregate("Y", "sum", partial="drop"),
    "FittedJointDisaggregation": lambda: __import__("pymetrix").JointDisaggregation(["c ~ g", "i ~ g"]).fit(_macro().to_freq("Y", how="sum").keep("c", "i"), _macro()),
    "DisaggregationAverage": lambda: __import__("pymetrix").average_disaggregations([__import__("pymetrix").TemporalDisaggregation("c ~ y"), __import__("pymetrix").TemporalDisaggregation("c ~ y", method="fernandez")], _macro().to_freq("Y", how="sum").keep("c"), _macro()),
    "DisaggregationStudy": lambda: __import__("pymetrix").pseudo_disaggregation(_macro(), [__import__("pymetrix").TemporalDisaggregation("c ~ y")]),
    "PathSensitivity": lambda: __import__("pymetrix").TemporalDisaggregation("c ~ y").fit(_macro().to_freq("Y", how="sum").keep("c"), _macro()).draws(20, parameters=True, seed=1).propagate("c ~ y", _macro()),
    "LinearSolution": _solution,
    "FittedDSGEVAR": _dsge_var,
    "SteadyState": lambda: _nk().model.steady_state(),
    "Moments": lambda: _solution().moments(_nk().shock_sd) if hasattr(_solution(), "moments") else None,
    "ParameterSet": lambda: _nk().model.compile().parameters,
    "ModelSystem": lambda: _nk().model.compile(),
    "ModelCheck": lambda: _nk().model.check(),
    "ModelPlan": _model_plan,
    "MeasurementMap": lambda: _nk().measurement,
    "StateSpaceSystem": lambda: _solution().system(_nk().measurement, _nk().shock_sd),
    "ScenarioSet": _scenarios,
    "Calibration": lambda: __import__("pymetrix").templates.rbc().model.calibrate({"k/y": 10}, ["beta"]),
    "Solution": _backward_solution,
    "DynareModel": lambda: __import__("pymetrix").read_mod(str(_FIXTURES / "dynare" / "rbc_order2.mod")),
    "News": _news,
    "ReleaseCalendar": lambda: __import__("pymetrix").ReleaseCalendar.from_lags(_monthly_quarterly()[0], lags={"pmi": 1, "gr": 15}),
    "VintageTable": _vintages,
    "VintageArchive": _vintage_archive,
    "NowcastRefresh": _refresh,
    "RevisionAnalysis": lambda: __import__("pymetrix").revision_analysis(_vintages(), releases=3),
    "RealTimeEstimates": lambda: __import__("pymetrix").real_time(__import__("pymetrix").HP(), _macro().derive(ly="100*log(y)"),
                                                                   ("2020Q1", "2024Q4"), variable="ly"),
    "NowcastDensity": lambda: (lambda mq: __import__("pymetrix").Bridge("gy ~ gr + pmi").fit(mq[1], mq[0]).nowcast_density(
        mq[1].select(span=("2010Q1", "2018Q4")), mq[0].select(span=("2010-01", "2019-01"))))(_monthly_quarterly()),
    "NowcastBacktest": lambda: (lambda mq: __import__("pymetrix").nowcast_backtest(
        __import__("pymetrix").Bridge("gy ~ gr + pmi"), mq[1], mq[0], "gy", quarters=("2018Q2", "2018Q4"), days=(-60, 20), step=20))(_monthly_quarterly()),
    "NowcastTracking": lambda: (lambda mq: __import__("pymetrix").nowcast_tracking(
        __import__("pymetrix").DynamicFactor(monthly=["gr", "pmi"], quarterly=["gy"]), mq[1], mq[0], "gy", "2018Q4", days=(-60, 0), step=30,
        groups={"surveys": ["pmi"]}))(_monthly_quarterly()),
    "SurveillanceHeatmap": lambda: (lambda mq: __import__("pymetrix").surveillance_heatmap(
        list(mq), ["gy", "pmi", "gr"], normalise="pctrank", window=24, higher_is_worse={"gy": False, "pmi": False},
        groups={"activity": ["gy", "gr"], "surveys": ["pmi"]}, order="cluster", last=24,
        regimes=__import__("pymetrix").kmeans(mq[0], ["pmi", "gr"], k=2, starts=2)))(_monthly_quarterly()),
    "KMeansClusters": lambda: __import__("pymetrix").kmeans(_monthly_quarterly()[0], ["pmi", "gr"], k=3, starts=2),
    "PolicyRules": _policy_rules,
    "CycleDating": lambda: __import__("pymetrix").date_cycles(__import__("pymetrix").Dataset.example("sample_macro").derive(ly="100*log(y)"),
                                                              "ly", detrend="hp"),
    "EarlyWarning": lambda: __import__("pymetrix").early_warning(__import__("pymetrix").Dataset.example("crisis_panel"),
                                                                 ["credit_gap", "dsr", "reserves"], "crisis", horizon=8, post=4, mu=0.9,
                                                                 model="logit", origins="2005Q1"),
    "ROCAnalysis": lambda: __import__("pymetrix").roc_analysis("credit_gap", "crisis", data=__import__("pymetrix").Dataset.example("crisis_panel"),
                                                               method="bootstrap", draws=200, partial=0.2),
    "ThresholdChoice": lambda: __import__("pymetrix").choose_threshold("dsr", "crisis", data=__import__("pymetrix").Dataset.example("crisis_panel"),
                                                                       criterion="youden"),
    "ClassificationTable": lambda: __import__("pymetrix").classification_table("credit_gap", "crisis", threshold=3.0,
                                                                               data=__import__("pymetrix").Dataset.example("crisis_panel")),
    "KMeansChoice": lambda: __import__("pymetrix").kmeans_k(_monthly_quarterly()[0], ["pmi", "gr"], k=range(2, 5), starts=2),
    "FittedQuantileBridge": _quantile_bridge,
    "QuantileNowcast": _quantile_nowcast,
    "FittedTargetedPredictors": _targeted,
    "FittedMixedFrequencyBVAR": _mfbvar,
    "FittedComponentBridge": _component_bridge,
    "ComponentNowcast": _component_nowcast,
    "Validation": lambda: _macro().validate(),
    "ndarray": lambda: np.arange(12.0).reshape(3, 4),
    "Selection": lambda: _session_with_loops()["spend"],
    "Results": lambda: next(o for o in _session_with_loops().objects.values() if type(o).__name__ == "Results"),
    "FittedExponentialSmoothing": lambda: __import__("pymetrix").ExponentialSmoothing("c", trend="add", damped=True).fit(_macro()),
    "DiD": lambda: __import__("pymetrix").did(__import__("pymetrix").Dataset.example("policy_panel"), "y", "d"),
    "EventStudy": lambda: __import__("pymetrix").event_study(__import__("pymetrix").Dataset.example("policy_panel"), "y", "d", window=(-3, 3)),
    "RDD": lambda: __import__("pymetrix").rdd(__import__("pymetrix").Dataset.example("rd_sample"), "y", "score", bandwidth=0.5),
    "TreatmentEffect": lambda: __import__("pymetrix").treatment_effect(__import__("pymetrix").Dataset.example("policy_panel"), "y", "treated", ["x"], draws=20),
    "SyntheticControl": lambda: __import__("pymetrix").synthetic_control(__import__("pymetrix").Dataset.example("synth_panel"), "y", 1, 2005),
    "FittedMGARCH": lambda: __import__("pymetrix").mgarch(_two_returns(), ["x", "y"], model="ccc"),
    "Performance": lambda: __import__("pymetrix").performance(_two_returns(), ["x", "y"], benchmark="y"),
    "FactorModel": lambda: __import__("pymetrix").factor_model(_two_returns(), ["x"], ["y"]),
    "Portfolio": lambda: __import__("pymetrix").optimize_portfolio(_two_returns(), ["x", "y"], objective="max_sharpe"),
    "OptionValuation": lambda: __import__("pymetrix").option_price(100, 95, 0.5, 0.03, 0.2),
    "VolatilitySmile": lambda: __import__("pymetrix").implied_volatility(_quotes(), "price", "strike", "expiry", spot=100, rate=0.02),
    "YieldCurve": lambda: __import__("pymetrix").yield_curve(_yields(), ["m3", "y1", "y2", "y5", "y10", "y30"], [0.25, 1, 2, 5, 10, 30]),
    "RiskContributions": lambda: __import__("pymetrix").risk_contributions(_two_returns(), ["x", "y"], [0.6, 0.4]),
    "BlackLittermanPosterior": lambda: __import__("pymetrix").black_litterman(_two_returns().cov(["x", "y"]), [0.6, 0.4], views=[[1, -1]], q=[0.0002]),
    "AbnormalReturns": lambda: __import__("pymetrix").abnormal_returns(_two_returns(), {"x": ["2001-09-11", "2001-12-03"]}, market="y",
                                                                      estimation=(-200, -11)),
    "FittedHAR": lambda: __import__("pymetrix").har(__import__("pymetrix").realized_measures(_intraday(), "r"), series="rv"),
    "StrategyBacktest": lambda: __import__("pymetrix").backtest_strategy(_two_returns(), ["x", "y"], window=100, rebalance=20),
    # 20 iterations: a third of the time of 50; the windows show the fit, converged or not
    "FittedDNS": lambda: __import__("pymetrix").dynamic_nelson_siegel(_yields(), ["m3", "y1", "y2", "y5", "y10", "y30"], [0.25, 1, 2, 5, 10, 30],
                                                                   maxiter=20),
    "FittedCopula": lambda: __import__("pymetrix").copula(_two_returns(), ["x", "y"], family="t"),
    "FittedVine": lambda: __import__("pymetrix").vine_copula(_three_returns(), ["x", "y", "z"]),
    "FittedTVCopula": lambda: __import__("pymetrix").tv_copula(_two_returns(), ["x", "y"]),
    "FittedDCCCopula": lambda: __import__("pymetrix").dcc_copula(_three_returns(), ["x", "y", "z"]),
    "CDSCurve": lambda: __import__("pymetrix").cds_curve([1, 3, 5], [0.008, 0.011, 0.014]),
    "MertonModel": lambda: _merton(),
    "FittedVolSurface": lambda: __import__("pymetrix").vol_surface(_quotes(), "price", "strike", "expiry", spot=100, rate=0.02, model="sabr"),
    "RiskForecast": lambda: __import__("pymetrix").value_at_risk(__import__("pymetrix").Dataset.example("sample_macro").with_series(gy="dlog(y)"), "gy", method="normal", window=40),
    "AtRisk": lambda: __import__("pymetrix").at_risk(_gar_data(), "g", ["nfci"], horizons=(1,)),
    "ScenarioDensity": lambda: __import__("pymetrix").at_risk(_gar_data(), "g", ["nfci"], horizons=(1,), fit="normal").scenario(shift={"nfci": 1.0}),
    "FittedSmoothTransitionAR": lambda: __import__("pymetrix").SmoothTransitionAR("g", lags=1).fit(_gar_data()),
    "ProxySVAR": lambda: _proxy(),
    "SimulationEstimate": lambda: _simulation(),
    "MinimumDistance": lambda: __import__("pymetrix").minimum_distance([0.5, 0.26, 0.12], [[0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]], lambda th: [th[0], th[0] ** 2, th[0] ** 3], [0.4]),
    "HeteroskedasticitySVAR": lambda: __import__("pymetrix").VAR(["g", "nfci"], lags=1).fit(_gar_data()).heteroskedasticity_svar(
        [str(_gar_data().frame.index[60])]),
    "StructuralEstimate": lambda: __import__("pymetrix").VAR(["g", "nfci"], lags=1).fit(_gar_data()).identify(
        __import__("pymetrix").AB(A=[[1, 0], ["*", 1]], B=[["*", 0], [0, "*"]])).structural(),
    "KernelDensity": lambda: __import__("pymetrix").kde(_gar_data(), "g"),
    "KernelRegression": lambda: __import__("pymetrix").kernel_regression(_gar_data(), "g", ["nfci"], bandwidth=0.5),
    "PartiallyLinear": lambda: _partially_linear(),
    "SemiparametricGARCH": lambda: _semiparametric_garch(),
    "SeriesModel": lambda: _inar(),
    "CointegratingRegression": lambda: __import__("pymetrix").cointegrating_regression(__import__("pymetrix").Dataset.example("sample_macro"), "c", ["y"]),
    "PanelMeanGroup": lambda: __import__("pymetrix").mean_group(__import__("pymetrix").Dataset.example("grunfeld"), "invest", ["value", "capital"]),
    "PooledMeanGroup": lambda: __import__("pymetrix").pooled_mean_group(__import__("pymetrix").Dataset.example("grunfeld"), "invest", ["value"]),
    "SyntheticDiD": lambda: __import__("pymetrix").synthetic_did(_staggered_block(), "y", "d"),
    "FittedThresholdVAR": lambda: __import__("pymetrix").threshold_var(_gar_data(), ["g", "nfci"], lags=1),
    "FittedVARMA": lambda: __import__("pymetrix").varma(_gar_data(), ["g", "nfci"], p=1, q=1),
    "FittedBVARSV": lambda: __import__("pymetrix").BVARSV(["g", "nfci"], lags=1).fit(_gar_data(), draws=20, burn=10),
    "FittedFAVAR": lambda: _favar(),
    "FittedMSVAR": lambda: __import__("pymetrix").MSVAR(["g"], lags=1).fit(_gar_data(), starts=2),
    "Spectrum": lambda: __import__("pymetrix").spectrum(_gar_data(), "g"),
    "CrossSpectrum": lambda: __import__("pymetrix").cross_spectrum(_gar_data(), "g", "nfci"),
    "FittedARFIMA": lambda: __import__("pymetrix").arfima(_gar_data(), "nfci"),
    "FittedQuantileVAR": lambda: __import__("pymetrix").QuantileVAR(["g", "nfci"], lags=1, quantile=0.1).fit(_gar_data()),
    "SpatialModel": lambda: _spatial(),
    "FittedTVPVAR": lambda: __import__("pymetrix").TVPVAR(["g", "nfci"], lags=1).fit(_gar_data(), draws=20, burn=10, training=20),
    "StaggeredDiD": lambda: __import__("pymetrix").staggered_did(_staggered(), "y", "d", draws=20),
    "BaconDecomposition": lambda: __import__("pymetrix").bacon_decomposition(_staggered(), "y", "d"),
    "FittedSmoothLocalProjection": lambda: __import__("pymetrix").LocalProjection("g", "nfci", horizons=6, lags=1).fit_smooth(_gar_data()),
    "FittedPanelVAR": lambda: __import__("pymetrix").VAR(["lwage", "hours"], lags=1, by="nr").fit(__import__("pymetrix").Dataset.example("wage_panel")),
    "PanelDecomposition": lambda: __import__("pymetrix").VAR(["lwage", "hours"], lags=1, by="nr").fit(
        __import__("pymetrix").Dataset.example("wage_panel")).historical_decomposition(draws=20),
    "StructuralBreaks": lambda: __import__("pymetrix").Equation("dlog(c) ~ dlog(y)").fit(_macro()).breaks(max_breaks=2),
    "Matrix": lambda: __import__("pymetrix").Matrix.cov(__import__("pymetrix").Equation("c ~ y + i").fit(_macro())),
    "SVD": lambda: __import__("pymetrix").Matrix.cov(__import__("pymetrix").Equation("c ~ y + i").fit(_macro())).svd(),
    "QR": lambda: __import__("pymetrix").Matrix.cov(__import__("pymetrix").Equation("c ~ y + i").fit(_macro())).qr(),
    "LU": lambda: __import__("pymetrix").Matrix.cov(__import__("pymetrix").Equation("c ~ y + i").fit(_macro())).lu(),
    "Eig": lambda: __import__("pymetrix").Matrix([[0.5, -0.8], [0.9, 0.3]], ["a", "b"], ["a", "b"]).eig(),
    "Schur": lambda: __import__("pymetrix").Matrix([[0.5, -0.8], [0.9, 0.3]], ["a", "b"], ["a", "b"]).schur(),
    "QZ": lambda: __import__("pymetrix").Matrix([[0.5, -0.8], [0.9, 0.3]]).qz([[1.0, 0.2], [0.0, 1.0]]),
    "FittedSARIMA": lambda: __import__("pymetrix").SARIMA("c", (1, 1, 0), (0, 0, 1)).fit(_macro()),
    "GetsSelection": lambda: __import__("pymetrix").gets("c ~ c[-1] + c[-2] + y + y[-1] + i + g", _macro()),
    "SpecificationResults": lambda: __import__("pymetrix").specification_grid(
        "c ~ c[-1] + y", _macro(), vary={"lags": [1, 2], "sample": [(None, None), ("2005Q1", None)]}, quantity="y"),
    "IndicatorSaturation": lambda: __import__("pymetrix").isat("c ~ c[-1] + y", _macro(), iis=True, sis=True, t_pval=0.01),
    "FittedTransferFunction": lambda: __import__("pymetrix").TransferFunction(
        "c", inputs=['step("2010Q1")', 'temporary("2010Q1", decay=0.5)'], order=(1, 1, 0)).fit(_macro()),
    "FittedTheta": lambda: __import__("pymetrix").Theta("c").fit(_macro()),
    "FittedSTLForecast": lambda: __import__("pymetrix").STLForecast("c").fit(_macro()),
    "FittedBMA": lambda: __import__("pymetrix").BMA("dlog(c)", ["dlog(y)", "dlog(i)", "dlog(c)[-1]"]).fit(_macro()),
    "FittedThresholdAR": lambda: __import__("pymetrix").ThresholdAR("g", lags=1).fit(_macro()),
    "GeneralisedIRF": lambda: __import__("pymetrix").ThresholdAR("g", lags=1).fit(_macro()).girf(size=(1, -1), periods=4, draws=10, bands=3),
    "FittedBayesARMA": lambda: __import__("pymetrix").Equation("g ~ 1", errors="arma(1,1)").fit(
        _macro(), method=__import__("pymetrix").Bayes(draws=30, burn=20, chains=2)),
    **({"FittedLearner": lambda: __import__("pymetrix").Equation("dlog(c) ~ dlog(y) + dlog(c)[-1]").fit(
        _macro(), method=__import__("pymetrix").GradientBoosting(trees=50))} if __import__("importlib.util").util.find_spec("sklearn") else {}),
    **({"FittedClassifier": lambda: __import__("pymetrix").Equation("fall ~ dlog(y)[-1] + dlog(c)[-1] + dlog(i)[-1]").fit(
        _falls(), method=__import__("pymetrix").DecisionTreeClassifier(max_depth=3)),
        "LearnerTuning": lambda: __import__("pymetrix").tune_learner(
            "dlog(c) ~ dlog(y) + dlog(c)[-1]", _macro(), __import__("pymetrix").ExtraTrees(trees=20), {"min_leaf": [3, 10]})}
       if __import__("importlib.util").util.find_spec("sklearn") else {}),
    **({"ShapValues": lambda: __import__("pymetrix").Equation("dlog(c) ~ dlog(y) + dlog(c)[-1]").fit(
        _macro(), method=__import__("pymetrix").GradientBoosting(trees=50)).shap()}
       if __import__("importlib.util").util.find_spec("shap") and __import__("importlib.util").util.find_spec("sklearn") else {}),
    "MarkovChain": lambda: __import__("pymetrix").rouwenhorst(7, rho=0.9, sigma=0.1),
    "FittedTransitionMatrix": lambda: __import__("pymetrix").transition_matrix(_rating_panel(), "rating", homogeneity="period"),
    "FittedInequality": lambda: __import__("pymetrix").inequality(_incomes(), "income", weights="weight", draws=20),
    "FittedMobility": lambda: __import__("pymetrix").mobility(_incomes(), "parent", "income", weights="weight", draws=20),
    "ShapleyR2": lambda: __import__("pymetrix").shapley_r2(__import__("pymetrix").Equation("dlog(c) ~ dlog(y) + dlog(i) + dlog(c)[-1]").fit(_macro())),
    **({"SelectionStability": lambda: __import__("pymetrix").selection_stability(
        __import__("pymetrix").Equation("dlog(c) ~ dlog(y) + dlog(i) + dlog(g) + dlog(c)[-1]").fit(_macro(), method=__import__("pymetrix").Lasso()),
        draws=5, folds=5)} if __import__("importlib.util").util.find_spec("sklearn") else {}),
    "RoundingDiagnostics": lambda: __import__("pymetrix").rounding_diagnostics(_macro().derive(gr="round(g, 0)"), "gr", bases=(5, 10)),
    "LearnerRace": lambda: __import__("pymetrix").learner_race(
        "g ~ g[-1] + y[-1]", _macro(), ("2019Q1", "2021Q4"),
        learners={"ols": None, "AR(1)": __import__("pymetrix").SARIMA(series="g")}, horizon=2, mcs=False),
    "StationarityTable": lambda: __import__("pymetrix").stationarity_table(_macro(), ["c", "y", "g"], log=["c", "y"]),
    "ConformalIntervals": lambda: __import__("pymetrix").conformal(
        __import__("pymetrix").Equation("dlog(c) ~ dlog(y) + dlog(c)[-1]").fit(_macro(), span=("2000Q1", "2021Q4")), _macro(),
        ("2022Q1", "2024Q4")),
    "ThirdOrderSolution": lambda: __import__("pymetrix").read_mod(
        __import__("pathlib").Path(__file__).parent / "fixtures" / "dynare" / "rbc_order3.mod").solve(order=3),
    "StabilityMapping": lambda: __import__("pymetrix").stability_mapping(
        _nk(), draws=60, seed=1, priors={"phi_pi": __import__("pymetrix.estimation.priors", fromlist=["x"]).Uniform(0, 3)}),
    "OccBinFilter": _occbin_filter,
    "ParticleFilter": _particle_filter,
    "Translation": lambda: __import__("pymetrix").export_model(_nk(), "dynare"),
    "EViewsXmlModel": lambda: _frbus()[0],
    "StateSpace": lambda: __import__("pymetrix.models.eviews", fromlist=["x"]).read_eviews_sspace(_SSPACE),
    "OptimalControl": _optimal_control,
    "dict": lambda: {"price": 101.2, "duration": 4.3, "convexity": 21.0},  # a plain result of a recorded call (bond measures)
    "tuple": lambda: (np.array([0.05, 0.07]), np.array([[0.04, 0.01], [0.01, 0.09]])),  # a plain tuple of arrays (a mean and a covariance)
    **({"FittedCausalForest": lambda: __import__("pymetrix").causal_forest(_micro_regions()[0], "y", "x", ["w", "s0", "s1"], trees=50, folds=3,
                                                                           learner="ols")}
       if __import__("importlib.util").util.find_spec("sklearn") else {}),  # its trees are scikit-learn's
    "FittedDoubleML": lambda: __import__("pymetrix").double_ml(_micro_regions()[0], "y", "x", ["w", "s0", "s1"], folds=3, repeats=2),
    "DoubleMLSensitivity": lambda: __import__("pymetrix").double_ml(_micro_regions()[0], "y", "x", ["w", "s0", "s1"], folds=3, repeats=2).sensitivity(
        benchmark=["w"], data=_micro_regions()[0]),
    "FittedShiftShare": lambda: __import__("pymetrix").shift_share(_micro_regions()[0], "y", "x", [f"s{k}" for k in range(12)], _micro_regions()[1]),
    "FittedInteractiveFE": lambda: __import__("pymetrix").interactive_fe(_factor_panel(), "y", ["x"], factors="auto", max_factors=3),
    "FittedConditionalLogit": lambda: __import__("pymetrix").choice_logit(_choices(), "chosen", ["cost"], alternative_constants=True),
    "ConditionalLogitEffects": lambda: __import__("pymetrix").choice_logit(_choices(), "chosen", ["cost"], alternative_constants=True).marginal_effects(),
    "FittedNestedLogit": lambda: __import__("pymetrix").nested_logit(_choices(), "chosen", ["cost"], nests={"road": ["bus", "car"], "rail": ["train"]},
                                                                      alternative_constants=True),
    "FittedMixedLogit": lambda: __import__("pymetrix").mixed_logit(_choices(), "chosen", ["cost"], random={"cost": "normal"}, alternative_constants=True,
                                                                    draws=50),
    "FittedKaplanMeier": lambda: __import__("pymetrix").kaplan_meier(_spells(), "weeks", "event", group="treated"),
    "FittedCoxPH": lambda: __import__("pymetrix").cox_ph(_spells(), "weeks", "event", ["treated", "age"]),
    "CoxSurvivalCurves": lambda: __import__("pymetrix").cox_ph(_spells(), "weeks", "event", ["treated", "age"]).survival_curves(
        at={"treated": [0, 1]}),
    "FittedDurationModel": lambda: __import__("pymetrix").duration_model(_spells(), "weeks", "event", ["treated", "age"], dist="weibull"),
    "DurationCurves": lambda: __import__("pymetrix").duration_model(_spells(), "weeks", "event", ["treated", "age"]).curves(at={"treated": [0, 1]}),
    "FittedCumulativeIncidence": lambda: __import__("pymetrix").cumulative_incidence(
        _spells().with_series(cause="event * (1 + (age > 0))"), "weeks", "cause", group="treated"),
    "SavedResult": lambda: __import__("pymetrix.saved", fromlist=["x"]).result_from_bytes(
        __import__("pymetrix.saved", fromlist=["x"]).result_bytes(__import__("pymetrix").Equation("c ~ y").fit(_macro()), "cons")),
}

# the finance plugin's results, only where the plugin is installed (the core-only run has none of them)
FINANCE = ("RiskForecast", "FittedMGARCH", "Performance", "FactorModel", "Portfolio", "OptionValuation", "VolatilitySmile",
           "YieldCurve", "RiskContributions", "AbnormalReturns", "FittedHAR", "StrategyBacktest", "FittedDNS", "FittedCopula",
           "FittedVine", "FittedTVCopula", "FittedDCCCopula", "MertonModel", "CDSCurve", "FittedVolSurface", "BlackLittermanPosterior")
if __import__("importlib.util").util.find_spec("pymetrix_finance") is None:
    for _name in FINANCE:
        BUILDERS.pop(_name, None)


# the results built with the DSGE layer (the pymetrix-macro plugin; the engine's ModelSystem, ModelCheck,
# ParameterSet and StateSpaceSystem are built here from its templates too), only where the plugin is installed
MACRO = ("LinearSolution", "FittedDSGEVAR", "SteadyState", "Moments", "ParameterSet", "ModelSystem", "ModelCheck",
         "MeasurementMap", "StateSpaceSystem", "Calibration", "DynareModel", "ThirdOrderSolution", "StabilityMapping",
         "OccBinFilter", "ParticleFilter", "Translation", "OptimalControl")
if __import__("importlib.util").util.find_spec("pymetrix_macro") is None:
    for _name in MACRO:
        BUILDERS.pop(_name, None)


# the heterogeneous-agent plugin's results, where it and sequence-jacobian (with numba) are installed: Krusell-Smith on
# a small grid, so the steady state takes a second
_HA_READY = all(__import__("importlib.util").util.find_spec(m) is not None for m in ("pymetrix_ha", "sequence_jacobian", "numba"))


@functools.cache
def _ha_linear() -> Any:
    from pymetrix_ha.examples import krusell_smith

    ks = krusell_smith(nA=40, nE=3, horizon=40)
    return ks.linearize(ks.steady_state())


if _HA_READY:
    BUILDERS.update({
        "HASteadyState": lambda: _ha_linear().steady,
        "HALinear": _ha_linear,
        "HADecomposition": lambda: _ha_linear().distribution_response(groups=5, periods=12),
        "HATransition": lambda: _ha_linear().model.solve(steady=_ha_linear().steady),
    })


# the fiscal plugin's results, where it is installed: the example country's profile, baseline and stress tests
@functools.cache
def _fiscal_dsa() -> Any:
    from pymetrix_fiscal import DSA, Assumptions, DebtProfile, layout

    path = layout.example_file()
    return DSA(DebtProfile.read(path, name="example"), Assumptions.read(path))


if __import__("importlib.util").util.find_spec("pymetrix_fiscal") is not None:
    BUILDERS.update({
        "DebtProfile": lambda: _fiscal_dsa().profile,
        "DebtPath": lambda: _fiscal_dsa().project(),
        "StressTestResult": lambda: _fiscal_dsa().stress(),
        "CyclicalAdjustment": lambda: _fiscal_cab(),
    })


def _fiscal_cab() -> Any:
    """The fiscal plugin's cyclical adjustment of its example budget (pymetrix-fiscal), the gap from an HP filter."""
    from pymetrix import Dataset
    from pymetrix_fiscal import cyclically_adjusted_balance

    return cyclically_adjusted_balance(Dataset.example("cab_example"), revenue="revenue", expenditure="expenditure",
                                       interest="interest", one_offs="one_offs", real_gdp="real_gdp")


# the official-statistics plugin's results, where it is installed: the example CPI, its classification and weights
@functools.cache
def _example_cpi() -> Any:
    from pymetrix import Dataset
    from pymetrix_official_stats import PriceIndexSpec, price_index
    from pymetrix_official_stats.datasets import example_classification, example_weights

    return price_index(PriceIndexSpec(example_classification(), aggregation="young"), Dataset.example("cpi_quotes_example"),
                       example_weights(), name="example")


@functools.cache
def _example_qna() -> Any:
    """The official-statistics plugin's example QNA round compiled on its example data."""
    from pymetrix import Dataset
    from pymetrix_official_stats import compile_qna
    from pymetrix_official_stats.datasets import example_qna_round

    return compile_qna(example_qna_round(), Dataset.example("qna_annual_example"), Dataset.example("qna_quarterly_example"),
                       release="2026-02-15", name="example")


def _example_qna_revisions() -> Any:
    """The example round against a flash estimate made before 2025Q4's construction output was in."""
    from pymetrix import Dataset
    from pymetrix_official_stats import compile_qna, qna_revisions
    from pymetrix_official_stats.datasets import example_qna_round

    early = Dataset.example("qna_quarterly_example").frame.copy()
    early.loc[early.index[-1], "construction"] = float("nan")
    flash = compile_qna(example_qna_round(), Dataset.example("qna_annual_example"), early, release="2026-01-30", flash=True)
    return qna_revisions([flash, _example_qna()], series="GDP")


if __import__("importlib.util").util.find_spec("pymetrix_official_stats") is not None:
    BUILDERS.update({
        "QNARound": lambda: __import__("pymetrix_official_stats.datasets").datasets.example_qna_round(),
        "QNAResult": _example_qna,
        "QNARevisions": _example_qna_revisions,
        "PriceIndex": _example_cpi,
        "Classification": lambda: _example_cpi().classification,
        "WeightSet": lambda: _example_cpi().weights,
        "QualityAdjustment": lambda: __import__("pymetrix_official_stats").QualityAdjustment(
            "hedonic", equation={"const": 4.776, "capacity": 0.174}),
    })


# the text plugin's objects and results, where it is installed: its example corpus of a fictional central bank
@functools.cache
def _text_corpus() -> Any:
    from pymetrix_text import Corpus

    return Corpus.example("fictional_mpc")


@functools.cache
def _text_topics() -> Any:
    from pymetrix_text import TopicModel

    return TopicModel(topics=4, seed=1, iterations=50).fit(_text_corpus().where(kind="statement").clean().terms(
        min_df=2, max_df=0.9))


if __import__("importlib.util").util.find_spec("pymetrix_text") is not None:
    BUILDERS.update({
        "Corpus": _text_corpus,
        "DocumentTermMatrix": lambda: _text_corpus().where(kind="statement").clean().terms().tfidf(),
        "Dictionary": lambda: __import__("pymetrix_text").Dictionary.example("hawkish_dovish"),
        "ToneResult": lambda: __import__("pymetrix_text").tone(
            _text_corpus().where(kind="statement"), __import__("pymetrix_text").Dictionary.example("hawkish_dovish"),
            negation=3),
        "ComplexityResult": lambda: __import__("pymetrix_text").complexity(_text_corpus().where(kind="statement")),
        "SimilarityResult": lambda: __import__("pymetrix_text").similarity(
            _text_corpus().where(role="answer"), _text_corpus().where(role="question"), pair_by="event"),
        "ConceptualComplexityResult": lambda: __import__("pymetrix_text").conceptual_complexity(
            _text_corpus().where(kind="statement"), __import__("pymetrix_text").Dictionary.example("jargon")),
        "TopicModel": lambda: __import__("pymetrix_text").TopicModel(topics=4, seed=1),
        "FittedTopicModel": _text_topics,
        "TopicShares": lambda: _text_topics().shares(),
        "TopicComparison": lambda: __import__("pymetrix_text").TopicModel(seed=1, iterations=20).compare(
            _text_corpus().where(kind="statement").clean().terms(min_df=2, max_df=0.9), topics=(2, 3)),
    })


# the mixed-frequency plugin's results, where it is installed: its simulated example data, kept small
@functools.cache
def _mixedfreq_fit() -> Any:
    from pymetrix_mixedfreq import MixedFrequencyRegression, example_data

    return MixedFrequencyRegression("cons ~ income + remit", lags=1).fit(*example_data(years=12))


@functools.cache
def _mixedfreq_dfm() -> Any:
    from pymetrix_mixedfreq import AnnualTargetDFM, example_economy

    annual, quarterly, _ = example_economy(years=10, indicators=3)
    return AnnualTargetDFM(["cons", "inv", "gov"], ["x1", "x2", "x3"], total="gdp", errors="white").fit(annual, quarterly)


if __import__("importlib.util").util.find_spec("pymetrix_mixedfreq") is not None:
    BUILDERS.update({
        "FittedMixedFrequency": _mixedfreq_fit,
        "BootstrapResult": lambda: _mixedfreq_fit().bootstrap(5, seed=1),
        "AggregatedARMA": lambda: __import__("pymetrix_mixedfreq").aggregate_arma(ar=[0.8], ma=[0.3], k=4),
        "AggregatedVAR": lambda: __import__("pymetrix_mixedfreq").aggregate_var([[0.5, 0.1], [0.0, 0.3]], np.eye(2), k=3),
        "RecoveryExperiment": lambda: __import__("pymetrix_mixedfreq").recovery_experiment(
            replications=2, years=12, methods=("annual", "direct"), seed=1),
        "FittedAnnualTargetDFM": _mixedfreq_dfm,
        "FittedMultiCountryBVAR": lambda: __import__("pymetrix_mixedfreq").MultiCountryBVAR(
            ["gdp", "inflation"], draws=60, burn=20).fit(__import__("pymetrix_mixedfreq").example_countries(countries=3, years=10)),
    })


def build(name: str) -> Any:
    return BUILDERS[name]()


@functools.cache
def every_object() -> dict[str, Any]:
    """One of each gallery kind, then each demo project's objects of other kinds, by kind: built once per test process.

    test_result_views.py and test_saved_results.py check the same objects and only read them (views, text, saving),
    so they share one set; building it takes some 30 s. Callers take a copy of the dict, never change an object."""
    from pymetrix import demo

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence chatter from small examples
        found = {name: build(name) for name in BUILDERS}
        for project in ("consumption", "forecast_round", "nk_estimation", "policy_and_nonlinear"):
            for obj in demo(project).objects.values():
                found.setdefault(type(obj).__name__, obj)
    return found
