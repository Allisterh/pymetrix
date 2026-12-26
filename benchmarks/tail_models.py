"""Panel pooling for tail forecasts against simpler baselines (issue #33): python benchmarks/tail_models.py

Three simulated panels, each with a seed, so the numbers reproduce: eight countries, 120 quarters, growth whose 5%
quantile moves with a financial-conditions index x through the scale of the shocks:

    y[i, t+1] = a_i - 0.5 x[i, t] + s_i (1 + 0.5 x[i, t]) e[i, t+1],   e ~ N(0, 1), x[i, t] ~ AR(1) with rho 0.7

- "common": every country has the same slope and scale; their intercepts differ (a_i from 1.5 to 3);
- "heterogeneous": the scales differ (s_i from 0.6 to 1.6) as well as the intercepts;
- "short": as "common", but four of the countries' data start 80 quarters late, and two publish a quarter late.

Each is evaluated by ``evaluate_tail_models`` at the 5% level, horizons 1 and 4 (the average over the next h
quarters), from past-only rolling origins over the last 60 quarters, for the historical quantile (the reference),
the pooled historical quantile, a quantile regression per country, and the pooled regression with fixed effects at
penalties 0, 1 and 10 (the pooling strength). It prints, for each panel and horizon, each model's mean quantile loss,
its difference from the historical quantile with the 90% moving-block bootstrap band, the hit rate and the verdict
of ``decision()``. The results and the decision taken on them are in docs/design/tail-model-benchmark.md.
"""

from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from pymetrix import Dataset, evaluate_tail_models

N, T = 8, 120
START = pd.Period("1990Q1", freq="Q")


def panel(kind: str, seed: int) -> tuple[Dataset, dict[str, int]]:
    rng = np.random.default_rng(seed)
    a = np.linspace(1.5, 3.0, N)
    s = np.linspace(0.6, 1.6, N) if kind == "heterogeneous" else np.ones(N)
    rows = []
    for i in range(N):
        x = np.zeros(T)
        y = np.zeros(T)
        for t in range(1, T):
            x[t] = 0.7 * x[t - 1] + 0.5 * rng.normal()
            y[t] = a[i] - 0.5 * x[t - 1] + s[i] * (1 + 0.5 * max(x[t - 1], -1.5)) * rng.normal()
        first = 80 if kind == "short" and i >= N // 2 else 1
        rows += [(f"c{i}", START + t, y[t] if t >= first else np.nan, x[t] if t >= first else np.nan) for t in range(T)]
    lags = {"c6": 1, "c7": 1} if kind == "short" else {}
    frame = pd.DataFrame(rows, columns=["country", "time", "g", "fci"])
    return Dataset.from_frame(frame, time="time", entity="country"), lags


def main() -> None:
    pd.set_option("display.width", 160)
    origins = (str(START + T - 64), str(START + T - 5))
    for kind, seed in (("common", 1), ("heterogeneous", 2), ("short", 3)):
        data, lags = panel(kind, seed)
        ev = evaluate_tail_models(data, "g", ["fci"], origins=origins, horizons=(1, 4), level=0.05, penalties=(1, 10),
                                  release_lags=lags, min_obs=20, draws=999, seed=0)
        loss = ev.losses().set_index(["horizon", "model"])
        cov = ev.coverage().set_index(["horizon", "model"])
        verdict = ev.decision().set_index(["horizon", "model"])["verdict"]
        out = pd.DataFrame({"cells": loss["cells"], "mean loss": loss["mean loss"].round(4),
                            "difference": loss["difference"].round(4),
                            "band": [f"[{lo:.4f}, {hi:.4f}]" for lo, hi in zip(loss["difference 5%"], loss["difference 95%"])],
                            "hit rate": cov["hit rate"].round(3),
                            "verdict": verdict.reindex(loss.index).fillna("reference")})
        print(f"\n## {kind} (seed {seed}): origins {origins[0]} to {origins[1]}, matched cells "
              f"{dict(ev.matched)}, excluded {dict(ev.exclusions.sum()[ev.exclusions.sum() > 0])}\n")
        print(out.to_string())
    sys.stdout.flush()


if __name__ == "__main__":
    main()
