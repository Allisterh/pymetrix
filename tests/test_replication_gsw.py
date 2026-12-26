"""Replication: Gürkaynak, Sack and Wright (2007), the Federal Reserve Board's Treasury yield curve
(examples/replications/gsw_2007.ipynb).

Ten days of the Board's published curve (examples/replications/data/gsw_yield_curve.csv). From the published Svensson
parameters, the finance plugin's zero-coupon yields, instantaneous forwards and par coupons (semi-annual) against the
published SVENY, SVENF and SVENPY at 1 to 30 years: within 5e-5, half a unit in the fourth decimal published (rounding
in print). Fitted to the published yields with the published decays, the factors against the published BETAs: 1e-3,
on the days whose two decays differ (TAU2 / TAU1 above 1.05); where they nearly coincide the curvature terms are
collinear and rounded yields cannot separate them (the notebook shows it), so only the fitted yields are checked there.
"""

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from _replications import gallery
from pymetrix import Dataset

pytest.importorskip("pymetrix_finance")
from pymetrix_finance import yield_curve  # noqa: E402

TABLE = pd.read_csv(gallery.DATA / "gsw_yield_curve.csv", comment="#")
BETAS = ["BETA0", "BETA1", "BETA2", "BETA3"]
DAYS = list(TABLE["Date"])


def _curve(row):
    n = [k for k in range(1, 31) if pd.notna(row[f"SVENY{k:02d}"])]
    names = [f"SVENY{k:02d}" for k in n]
    day = pd.Period(row["Date"], "D")
    data = Dataset.from_frame(pd.DataFrame([row[names].astype(float).to_numpy()], columns=names, index=pd.PeriodIndex([day])))
    svensson = row["TAU2"] > 0
    yc = yield_curve(data, names, n, model="svensson" if svensson else "nelson_siegel", lam=1 / row["TAU1"],
                     lam2=1 / row["TAU2"] if svensson else None)
    return yc, n, day


def _published(row, kind, n):
    return row[[f"{kind}{k:02d}" for k in n]].to_numpy(float)


@pytest.mark.reference("pymetrix_finance.yield_curve", ref="Published: Federal Reserve Board, the GSW (2007) Treasury yield curve (feds200628.csv)",
                       what="zero-coupon yields, instantaneous forwards and par yields from the published Svensson parameters, ten days 1961-2026",
                       tol="5e-5 (half a unit in the fourth, last published decimal)")
@pytest.mark.parametrize("day", DAYS)
def test_the_published_curves_from_the_published_parameters(day):
    row = TABLE.set_index("Date").loc[day].copy()
    row["Date"] = day
    yc, n, period = _curve(row)
    k = len(yc.factors.columns)
    yc = replace(yc, factors=pd.DataFrame([row[BETAS[:k]].to_numpy(float)], index=yc.factors.index, columns=yc.factors.columns))
    assert np.abs(yc.curve(period, n).to_numpy() - _published(row, "SVENY", n)).max() <= 5e-5
    assert np.abs(yc.forwards(n, period).to_numpy() - _published(row, "SVENF", n)).max() <= 5e-5
    par = np.array([yc.par_coupon(m, period=period) for m in n])
    assert np.abs(par - _published(row, "SVENPY", n)).max() <= 5e-5


@pytest.mark.reference("pymetrix_finance.yield_curve", ref="Published: Federal Reserve Board, the GSW (2007) Treasury yield curve (feds200628.csv)",
                       what="the Svensson (Nelson-Siegel before 1980) factors fitted to the published yields with the published decays",
                       tol="1e-3 where TAU2 / TAU1 > 1.05; fitted yields 1.5e-4")
@pytest.mark.parametrize("day", DAYS)
def test_the_parameters_back_from_the_published_yields(day):
    row = TABLE.set_index("Date").loc[day].copy()
    row["Date"] = day
    yc, n, _ = _curve(row)
    assert np.nanmax(np.abs(yc.residuals.to_numpy())) <= 1.5e-4
    if row["TAU2"] < 0 or row["TAU2"] / row["TAU1"] > 1.05:
        k = len(yc.factors.columns)
        assert np.abs(yc.factors.iloc[0].to_numpy() - row[BETAS[:k]].to_numpy(float)).max() <= 1e-3
