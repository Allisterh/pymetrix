"""Masked periods and outliers in the nowcasting models: the factor model against statsmodels' DynamicFactorMQ on the
same data with those values set to missing; bridge equations and MIDAS against least squares without those quarters."""

import numpy as np
import pandas as pd
import pytest

from pymetrix import Bridge, Dataset, DynamicFactor, MIDAS
from pymetrix.codec import decode, encode
from pymetrix.errors import PyMetrixError, SpecificationError
from pymetrix.nowcast_masks import mask_ranges, masked_rows, normalise_mask, outlier_rows


@pytest.fixture(scope="module")
def data():
    q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
    return q, m


def _em_then_ml(model, maxiter):
    """What DynamicFactor does by default: EM from statsmodels' start (each step from the stationary state), then the
    likelihood maximised by L-BFGS from EM's estimates."""
    em = model.fit(disp=False, maxiter=maxiter, em_initialization=False)
    return model.fit(start_params=em.params, method="lbfgs", maxiter=1000, disp=False)


def _direct(spec, q, m, removed):
    """DynamicFactorMQ called directly, on the data with the values ``removed`` (series, period) set to NaN."""
    from statsmodels.tsa.statespace.dynamic_factor_mq import DynamicFactorMQ

    month = m.frame[list(spec.monthly)].astype(float).loc["2000-02":].copy()
    quarter = q.frame[list(spec.quarterly)].astype(float).copy()
    for series, period in removed:
        (month if series in month.columns else quarter).loc[period, series] = np.nan
    quarter = quarter[quarter.index >= month.index[0].asfreq("Q")]
    return _em_then_ml(DynamicFactorMQ(month, endog_quarterly=quarter, factors=spec.factors, factor_orders=spec.factor_order,
                                       idiosyncratic_ar1=True), spec.max_iter)


def test_a_masked_range_equals_the_values_set_to_missing(data):
    q, m = data
    spec = DynamicFactor(monthly=["gr", "gip", "pmi"], quarterly=["gy"], mask={"2020-03": "2021-06"}, max_iter=50)
    fit = spec.fit(q, m)
    months = [str(p) for p in pd.period_range("2020-03", "2021-06", freq="M")]
    quarters = [str(p) for p in pd.period_range("2020Q1", "2021Q2", freq="Q")]  # any month masked: the quarter is
    removed = [(s, p) for s in ("gr", "gip", "pmi") for p in months] + [("gy", p) for p in quarters]
    assert sorted(zip(fit.masked["series"], fit.masked["period"])) == sorted(removed)
    assert set(fit.masked["reason"]) == {"mask"}
    direct = _direct(spec, q, m, removed)
    np.testing.assert_allclose(fit.result.params.to_numpy(), direct.params.to_numpy(), rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(fit.nowcast("gy").to_numpy(), direct.get_prediction(end="2025-03", information_set="smoothed")
                               .predicted_mean["gy"].iloc[-1:].to_numpy(), rtol=1e-8)
    record = fit.provenance.spec
    assert record["mask"] == {"2020-03": "2021-06"}
    assert record["masked"]["gr"] == [["2020-03", "2021-06", "mask"]] and record["masked"]["gy"] == [["2020Q1", "2021Q2", "mask"]]
    notes = " ".join(fit.summary().notes)
    assert "Masked (set to missing for estimation): 54 value(s)" in notes and "gy 6" in notes


def test_per_series_masks_and_lists_of_periods(data):
    q, m = data
    spec = DynamicFactor(monthly=["gr", "pmi"], quarterly=["gy"], mask={"gr": ["2020-04", "2020-05"], "pmi": {"2020-03": "2020-06"}},
                         max_iter=30)
    fit = spec.fit(q, m)
    assert list(zip(fit.masked["series"], fit.masked["period"])) == [("gr", "2020-04"), ("gr", "2020-05"), ("pmi", "2020-03"),
                                                                      ("pmi", "2020-04"), ("pmi", "2020-05"), ("pmi", "2020-06")]
    direct = _direct(spec, q, m, list(zip(fit.masked["series"], fit.masked["period"])))
    np.testing.assert_allclose(fit.result.params.to_numpy(), direct.params.to_numpy(), rtol=1e-10, atol=1e-12)
    every = DynamicFactor(monthly=["gr", "pmi"], mask=["2020-04", "2020Q3"], max_iter=5).fit(None, m)
    assert sorted(set(every.masked["period"])) == ["2020-04", "2020-07", "2020-08", "2020-09"]


def test_outliers_by_iqr_and_mad(data):
    q, m = data
    frame = m.frame.copy()
    frame.loc["2010-05", "gr"] = 300.0  # a gross outlier
    shocked = Dataset.from_frame(frame, variables=m.variables)
    spec = DynamicFactor(monthly=["gr", "pmi"], quarterly=["gy"], outliers=6, max_iter=30)
    fit = spec.fit(q, shocked)
    x = shocked.frame["gr"].loc["2000-02":].dropna()
    q1, q3 = np.percentile(x, [25, 75])
    by_hand = x[np.abs(x - x.median()) > 6 * (q3 - q1)]
    found = fit.masked[fit.masked["series"] == "gr"]
    assert list(found["period"]) == [str(p) for p in by_hand.index] and "2010-05" in set(found["period"])
    assert found["reason"].iloc[0] == "outlier (IQR > 6)"
    direct = _direct(spec, q, shocked, list(zip(fit.masked["series"], fit.masked["period"])))
    np.testing.assert_allclose(fit.result.params.to_numpy(), direct.params.to_numpy(), rtol=1e-10, atol=1e-12)
    mad = 1.4826 * np.median(np.abs(x - x.median()))
    flags = outlier_rows(x, 4.0, "mad")
    assert list(x.index[flags]) == list(x.index[np.abs(x - x.median()) > 4 * mad])
    assert "Outliers: values more than 6 IQRs" in " ".join(fit.summary().notes)


def test_the_mask_carries_to_update_and_news(data):
    q, m = data
    spec = DynamicFactor(monthly=["gr", "pmi"], quarterly=["gy"], mask={"2020-03": "2020-06"}, max_iter=20)
    feb = spec.fit(q, m.as_of("2025-02-15")).update(q, m.as_of("2025-02-15"))  # the states of the estimates kept
    apr = feb.update(q, m.as_of("2025-04-15"))
    assert len(apr.masked) == len(feb.masked) and apr.provenance.spec["mask"] == {"2020-03": "2020-06"}
    news = apr.news(feb, "gy")
    assert abs(news.after - news.before - news.details["impact"].sum() - news.revisions) < 1e-8


def test_the_default_is_unchanged(data):
    q, m = data
    plain = DynamicFactor(monthly=["gr", "pmi"], quarterly=["gy"], max_iter=10)
    assert plain.mask is None and plain.outliers is None and plain.outlier_method == "iqr"
    fit = plain.fit(q, m)
    assert fit.masked is None and "mask" not in fit.provenance.spec and "masked" not in fit.provenance.spec
    assert not any("Masked" in n for n in fit.summary().notes)
    assert Bridge("gy ~ gr").mask is None and MIDAS("gy ~ gr").mask is None


def test_masks_are_checked_and_saved_as_written():
    assert normalise_mask({"2020-03": "2021-06"}) == {"2020-03": "2021-06"}
    assert normalise_mask(("2020-03", "2020-04")) == ["2020-03", "2020-04"]
    assert normalise_mask("2020Q2") == ["2020Q2"] and normalise_mask([]) is None
    assert normalise_mask({"gr": ("2020-03",)}, ["gr"]) == {"gr": ["2020-03"]}
    with pytest.raises(SpecificationError, match="neither periods nor the model's series"):
        DynamicFactor(monthly=["gr"], mask={"gx": "2020-03"})
    with pytest.raises(SpecificationError, match="earlier to the later"):
        normalise_mask({"2021-06": "2020-03"})
    with pytest.raises(SpecificationError, match="outliers is a number"):
        DynamicFactor(monthly=["gr"], outliers=-1)
    with pytest.raises(PyMetrixError, match="outlier_method"):
        DynamicFactor(monthly=["gr"], outliers=5, outlier_method="sd")
    spec = DynamicFactor(monthly=["gr", "pmi"], mask={"gr": {"2020-03": "2020-06"}}, outliers=8.0, outlier_method="mad")
    assert decode(encode(spec)) == spec
    index = pd.period_range("2019Q4", "2021Q4", freq="Q")
    assert list(index[masked_rows(index, mask_ranges({"2020-03": "2021-06"}))].astype(str)) == [
        "2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1", "2021Q2"]


def test_bridge_mask_leaves_the_quarters_out_of_the_sample(data):
    import statsmodels.api as sm

    q, m = data
    fit = Bridge("gy ~ gr + pmi + gy[-1]", mask={"2020Q1": "2021Q2"}).fit(q, m)
    assert fit.masked == ("2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1", "2021Q2")
    frame = Bridge("gy ~ gr")._quarterly(q, m).frame.copy()
    frame["lag"] = frame["gy"].shift(1)  # the masked quarters' values still serve as lags
    keep = frame.dropna(subset=["gy", "gr", "pmi", "lag"])
    keep = keep[(keep.index < pd.Period("2020Q1")) | (keep.index > pd.Period("2021Q2"))]
    ols = sm.OLS(keep["gy"], sm.add_constant(keep[["gr", "pmi", "lag"]])).fit()
    np.testing.assert_allclose(np.asarray(fit.params.values, float), ols.params.to_numpy(), rtol=1e-10)
    assert "Masked (left out of the sample): 2020Q1 to 2021Q2; 6 quarter(s)" in " ".join(fit.summary().notes)
    assert np.isfinite(fit.nowcast(q, m.as_of("2025-02-15")).iloc[0])
    assert np.isfinite(fit.nowcast_density(q, m.as_of("2025-02-15")).se.iloc[0])


def test_midas_mask_leaves_the_quarters_out_of_the_sample(data):
    q, m = data
    fit = MIDAS("gy ~ gr", lags=6, weights="unrestricted", mask={"2020Q1": "2021Q2"}).fit(q, m)
    full = MIDAS("gy ~ gr", lags=6, weights="unrestricted").fit(q, m)
    gone = full.resid.index.difference(fit.resid.index)
    assert list(gone.astype(str)) == ["2020Q1", "2020Q2", "2020Q3", "2020Q4", "2021Q1", "2021Q2"]
    lo, X = fit.spec.design(q, m)
    rows = [lo.get_loc(p) for p in fit.resid.index]
    Z = np.column_stack([np.ones(len(rows)), X["gr"][rows]])
    beta = np.linalg.lstsq(Z, q.frame["gy"].reindex(fit.resid.index).to_numpy(float), rcond=None)[0]
    np.testing.assert_allclose(np.asarray(fit.params.values, float), beta, rtol=1e-10)
    assert fit.provenance.method["mask"] == {"2020Q1": "2021Q2"}
    assert "Masked (left out of the sample): 2020Q1 to 2021Q2" in fit.summary().notes


def test_bridge_and_midas_dialogs_take_masked_periods(data, tmp_path):
    """The Masked periods field of the bridge and MIDAS dialogs, written as the factor model's: the generated code
    replayed equals the call with mask=, and an empty field leaves the call (and its code) as before."""
    from pymetrix.commands import FitBridge, FitMIDAS, Session
    from pymetrix.testing import check_project

    q, m = data
    s = Session()
    s.objects["quarterly"], s.objects["monthly"] = q, m
    bridge = FitBridge("gy ~ gr + pmi", low="quarterly", high="monthly", mask="2020-03 to 2021-06")
    assert bridge.validate(s) == []
    check_project(s, bridge, tmp_path)
    assert "mask={'2020-03': '2021-06'}" in bridge.to_code()
    direct = Bridge("gy ~ gr + pmi", mask={"2020-03": "2021-06"}).fit(q, m)
    np.testing.assert_allclose(np.asarray(s["bridge"].params.values, float), np.asarray(direct.params.values, float), rtol=1e-12)
    assert s["bridge"].masked == direct.masked and direct.masked[0] == "2020Q1"
    assert "mask" not in FitBridge("gy ~ gr + pmi", low="quarterly", high="monthly").to_code()
    midas = FitMIDAS("gy ~ gr", "quarterly", high="monthly", lags=6, weights="unrestricted", mask="2020Q1 to 2021Q2; 2022Q1")
    assert midas.validate(s) == []
    check_project(s, midas, tmp_path)
    direct = MIDAS("gy ~ gr", lags=6, weights="unrestricted", mask={"2020Q1": "2021Q2", "2022Q1": "2022Q1"}).fit(q, m)
    np.testing.assert_allclose(np.asarray(s["midas"].params.values, float), np.asarray(direct.params.values, float), rtol=1e-12)
    assert FitMIDAS("gy ~ gr", "quarterly", high="monthly", mask="2020-13").validate(s)[0].startswith("masked periods:")
    assert FitBridge("gy ~ gr", low="quarterly", high="monthly", mask="soon").validate(s)[0].startswith("masked periods:")
