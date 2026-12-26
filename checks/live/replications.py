"""Published at-risk results rebuilt from the live data (checks 4 and 5 of docs/design/growth-at-risk.md): the data are
read from FRED (with FRED_API_KEY) and the Federal Reserve Board, never committed, and the estimates are held to what
the papers state. The current vintages are revised from the papers', so the checks assert the papers' findings with
margins, not their digits; docs/validation.md records the numbers of a run.

- Adrian, Boyarchenko and Giannone (2019), "Vulnerable growth": real GDP growth (GDPC1, 400 dlog) averaged over the next
  h quarters on the NFCI (its weekly values averaged within each quarter, as the paper does) and current growth,
  1973Q1 to 2015Q4. The paper prints no coefficients; it states that the NFCI's slope varies strongly across quantiles
  while the upper quantiles stay stable over time.
- Lopez-Salido and Loria (2020), "Inflation at risk", figure 2: core CPI inflation (CPILFESL, 400 dlog) averaged over
  the next four quarters on past inflation and long-term expectations (their coefficients summing to one, each between
  0 and 1), the unemployment gap (UNRATE less NROU), relative import price inflation (B021RG3Q086SBEA) and the
  Gilchrist-Zakrajsek credit spread. Their long-term expectations (Consensus Economics, and an earlier paper's series
  before 1990) are not public; the Cleveland Fed's 10-year expected inflation (EXPINF10YR, from 1982) stands in, so the
  sample is 1982Q1 to 2019Q1, and past inflation is the average of the four quarters to t - 1. The check holds the
  findings the paper prints that survive the substitution: expectations pass one for one to the lower tail (0.96) and
  much less to the upper (0.42), and the credit spread lowers both tails (-0.19, -0.19) more than the median (-0.02).
"""

from __future__ import annotations

import io
import urllib.request
from typing import Any

from livecheck import expect

GZ_URL = "https://www.federalreserve.gov/econres/notes/feds-notes/ebp_csv.csv"


def _quarterly(series: str, start: str, end: str) -> Any:
    """A FRED series by quarter: as it is, or its weekly or monthly values averaged within each quarter (a week counted
    in the quarter of its Friday, FRED's date for the NFCI)."""
    import pandas as pd

    from pymetrix import Dataset

    s = Dataset.read(f"fred://{series}?start={start}&end={end}").frame.iloc[:, 0].astype(float)
    if s.index.freqstr.startswith("Q"):
        return s.rename(series)
    dates = s.index.start_time + (pd.Timedelta(days=4) if s.index.freqstr.startswith("W") else pd.Timedelta(0))
    return s.groupby(pd.PeriodIndex(dates, freq="Q")).mean().rename(series)


def _gz_spread() -> Any:
    import pandas as pd

    request = urllib.request.Request(GZ_URL, headers={"User-Agent": "pymetrix-live-checks"})
    with urllib.request.urlopen(request, timeout=60) as response:
        frame = pd.read_csv(io.StringIO(response.read().decode()))
    return frame.set_index(pd.PeriodIndex(frame["date"], freq="Q"))["gz_spread"].groupby(level=0).mean()


def _dataset(columns: dict[str, Any], start: str, end: str) -> Any:
    import pandas as pd

    from pymetrix import Dataset

    frame = pd.DataFrame(columns).loc[start:end]
    frame.index = pd.PeriodIndex(frame.index, freq="Q", name="time")
    return Dataset.from_frame(frame)


def abg_growth_at_risk() -> str:
    import numpy as np

    from pymetrix import at_risk

    g = 400 * np.log(_quarterly("GDPC1", "1972-01-01", "2016-12-31")).diff()
    data = _dataset({"g": g, "nfci": _quarterly("NFCI", "1972-01-01", "2016-12-31")}, "1973Q1", "2015Q4")
    expect(len(data.frame) == 172, f"1973Q1 to 2015Q4 should be 172 quarters; got {len(data.frame)}")
    model = at_risk(data, "g", ["nfci", "g"], horizons=(1, 4))
    out = []
    for h in (1, 4):
        low, high = (float(model.fits[(h, q)].params.values[1]) for q in (0.05, 0.95))
        expect(low < -1.5, f"h={h}: the NFCI's slope at the 5% quantile is {low:.2f}; the paper's is strongly negative")
        expect(low < high - 1.5, f"h={h}: the NFCI's slopes at 5% ({low:.2f}) and 95% ({high:.2f}) should differ strongly")
        spread = model.predicted[h].std()
        ratio = float(spread[0.05] / spread[0.95])
        expect(ratio > 2, f"h={h}: the 5% quantile varies only {ratio:.1f} times as much as the 95%; the paper's upper quantiles are stable")
        out.append(f"h={h}: NFCI slope {low:.2f} at 5%, {high:.2f} at 95%; the 5% quantile varies {ratio:.1f}x the 95%'s")
    for h in (1, 4):
        p = model.predicted[h][0.05]
        rank = float((p < p.loc["2008Q4"]).mean())
        expect(rank < 0.05, f"h={h}: 2008Q4's 5% quantile is lower than only {1 - rank:.0%} of the quarters; the paper's is among the lowest")
        below = ", ".join(str(t) for t in p[p < p.loc["2008Q4"]].index)
        out.append(f"h={h}: 2008Q4's 5% quantile among the lowest 5% of quarters (lower: {below or 'none'})")
    return "; ".join(out)


def lsl_inflation_at_risk() -> str:
    import numpy as np

    from pymetrix import at_risk

    start, end = "1970-01-01", "2019-12-31"
    pi = 400 * np.log(_quarterly("CPILFESL", start, end)).diff()
    imports = 400 * np.log(_quarterly("B021RG3Q086SBEA", start, end)).diff()
    columns = {"pi": pi, "pilag": pi.rolling(4).mean().shift(1), "lte": _quarterly("EXPINF10YR", start, end),
               "gap": _quarterly("UNRATE", start, end) - _quarterly("NROU", start, end), "rel": imports - pi, "cs": _gz_spread()}
    data = _dataset(columns, "1982Q1", "2019Q1")
    model = at_risk(data, "pi", ["pilag", "lte", "gap", "rel", "cs"], horizons=(4,), quantiles=(0.1, 0.5, 0.9), fit="normal",
                    matched=(0.1, 0.9), tail="both", restrictions="pilag + lte = 1", bounds={"pilag": (0, 1), "lte": (0, 1)})
    coef = {q: dict(zip(model.fits[(4, q)].params.names, model.fits[(4, q)].params.values)) for q in (0.1, 0.5, 0.9)}
    lam = [float(coef[q]["lte"]) for q in (0.1, 0.5, 0.9)]
    delta = [float(coef[q]["cs"]) for q in (0.1, 0.5, 0.9)]
    expect(lam[0] > 0.85, f"expectations' weight at the 10% quantile is {lam[0]:.2f}; the paper's is 0.96 (one for one)")
    expect(lam[0] > lam[2] + 0.2, f"expectations' weight falls from {lam[0]:.2f} (10%) to {lam[2]:.2f} (90%); the paper's from 0.96 to 0.42")
    expect(delta[0] < 0 and delta[2] < 0, f"the credit spread's slopes at 10% and 90% are {delta[0]:.2f}, {delta[2]:.2f}; the paper's are both -0.19")
    expect(delta[1] > max(delta[0], delta[2]), f"the credit spread's median slope ({delta[1]:.2f}) should be above both tails'")
    return ("expectations " + ", ".join(f"{v:.2f}" for v in lam) + " (paper 0.96, 0.47, 0.42); credit spread "
            + ", ".join(f"{v:.2f}" for v in delta) + " (paper -0.19, -0.02, -0.19)")
