"""Replication: Zellner (1962), seemingly unrelated regressions on Grunfeld's investment data, as Theil (1971, pp. 295,
300) prints it (examples/replications/zellner_1962.ipynb).

General Electric and Westinghouse, 1935-1954, investment on value and capital: each equation by OLS, the pair by SUR
(two-step, the residual covariance divided by T). Every coefficient and standard error against Theil's four decimals:
half a unit in the last printed decimal (rounding in print).
"""

import numpy as np
import pandas as pd
import pytest

from _replications import compare
from pymetrix import OLS, SUR, Dataset, Equation, System


def _named(prefix, tag, names, values, cov):
    out = {}
    for name, value, error in zip(names, values, np.sqrt(np.diag(cov))):
        short = name.split(".")[-1].removesuffix(f"_{tag}")
        out[f"{prefix}_{tag}_{short}"], out[f"{prefix}_{tag}_{short}_se"] = value, error
    return out


@pytest.mark.reference("SUR", "OLS", ref="Published: Theil (1971), pp. 295 and 300 (Zellner's 1962 example)",
                       what="OLS and SUR coefficients and standard errors, General Electric and Westinghouse",
                       tol="half a unit in the fourth, last printed decimal")
def test_theils_tables():
    grunfeld = Dataset.example("grunfeld").frame
    wide = {f"{c}_{tag}": grunfeld.loc[firm, c].to_numpy()
            for firm, tag in [("General Electric", "ge"), ("Westinghouse", "wh")] for c in ("invest", "value", "capital")}
    data = Dataset.from_frame(pd.DataFrame(wide, index=pd.period_range("1935", periods=20, freq="Y")))
    equations = {tag: Equation(f"invest_{tag} ~ value_{tag} + capital_{tag}") for tag in ("ge", "wh")}
    ours = {}
    for tag, equation in equations.items():
        p = equation.fit(data, method=OLS()).params
        ours |= _named("ols", tag, p.names, p.values, p.cov)
    sur = System(equations).fit(data, method=SUR()).params
    for tag in ("ge", "wh"):
        keep = [i for i, n in enumerate(sur.names) if n.startswith(f"{tag}.")]
        ours |= _named("sur", tag, [sur.names[i] for i in keep], sur.values[keep], sur.cov[np.ix_(keep, keep)])
    table = compare("zellner1962", ours)
    assert len(table) == 24 and table["difference"].abs().max() <= 0.00005 + 1e-12, table
