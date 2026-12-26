"""Three within-quarter GDP information sets, twelve monthly price horizons, on simulated data.

A production refresh reads the data as known on each day it runs. Here the quarter is 2025Q1 and the days are the
last of each of its months, so the first information set has December's monthly figures and little of January, the
third most of the quarter. On each day:

1. the GDP growth nowcast of 2025Q1 comes from one bridge equation estimated on the first day and then held, its
   coefficients and the autoregressions that fill the months not yet published (``update(freeze_fills=True)``);
2. a monthly inflation equation, estimated once on the first day's data, forecasts the twelve months after the last
   month published, with GDP growth held at the day's nowcast over the horizon.

The data are the simulated example economy (``sample_macro``, ``sample_monthly``) and a monthly inflation rate made
here from its GDP growth with seed 0, published 12 days after each month ends. Run it as a script to print the table.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from pymetrix import Bridge, Dataset
from pymetrix.estimation import Equation

DAYS = {"month 1": "2025-01-31", "month 2": "2025-02-28", "month 3": "2025-03-31"}
HORIZONS = range(1, 13)


def data() -> tuple[Dataset, Dataset]:
    """The quarterly and monthly data: GDP growth gy; retail sales growth gr, the survey pmi and inflation infl."""
    from dataclasses import replace

    quarterly = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
    monthly = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)")
    growth = quarterly.frame["gy"].reindex(monthly.frame.index.asfreq("Q")).to_numpy(float)  # each month its quarter's growth
    rng = np.random.default_rng(0)
    infl = np.empty(len(growth))
    infl[0] = 2.0
    for t in range(1, len(infl)):
        g = growth[t] if np.isfinite(growth[t]) else 2.0  # 2025Q1's growth is not in the quarterly data: its average
        infl[t] = 0.4 + 0.7 * infl[t - 1] + 0.05 * g + rng.normal(0, 0.25)
    monthly = monthly.with_series(infl=pd.Series(infl, index=monthly.frame.index))
    variables = {**monthly.variables, "infl": replace(monthly.variables["infl"], release_lag=12)}
    return quarterly, Dataset(monthly.frame, monthly.axes, variables, monthly.flags, monthly.meta)


def main() -> pd.DataFrame:
    """One row per information set and horizon: the day, the GDP nowcast, the month forecast and its inflation."""
    quarterly, monthly = data()
    first = DAYS["month 1"]
    bridge = Bridge("gy ~ gr + pmi").fit(quarterly.as_of(first), monthly.as_of(first)).update(
        quarterly, monthly, freeze_fills=True)  # coefficients and fill models held from the first day
    known = monthly.as_of(first)
    frame = known.frame[["infl"]].copy()
    frame["g"] = quarterly.as_of(first).frame["gy"].reindex(frame.index.asfreq("Q")).to_numpy(float)
    prices = Equation("infl ~ infl[-1] + g").fit(Dataset.from_frame(frame.dropna()))
    a, b, c = (float(prices.params[n]) for n in ("const", "infl[-1]", "g"))
    rows = []
    for name, day in DAYS.items():
        lo, hi = quarterly.as_of(day), monthly.as_of(day)
        nowcast = float(bridge.nowcast(lo, hi, through="2025Q1").loc["2025Q1"])
        last = hi.frame["infl"].last_valid_index()
        value = float(hi.frame.at[last, "infl"])
        for h in HORIZONS:
            value = a + b * value + c * nowcast
            rows.append({"information set": name, "day": day, "GDP nowcast": nowcast, "horizon": h, "month": str(last + h),
                         "inflation": value})
    return pd.DataFrame(rows)


if __name__ == "__main__":  # pragma: no cover
    with pd.option_context("display.width", 120, "display.max_rows", 40):
        print(main().round(3))
