"""How long reconciliation and constrained draws take, and how much memory they peak at:
python benchmarks/reconciliation_speed.py

Two of the development brief's performance cases (docs/design/temporal-disaggregation-and-mixed-frequency.md,
section 25), and a larger one for the sparse path:

- 10 GDP components over 100 quarters, adding up to GDP each quarter and (nine of them) to their annual values: every
  ``reconcile`` method, and the covariance form (each component an AR(1) error, rho 0.8);
- 1,000 conditional simulated paths of that problem, each meeting every constraint exactly (``_conditional.draw``);
- 20 components over 360 months with annual values (7,200 unknowns), by proportional Denton: the sparse KKT path.

For each: the best of five runs in milliseconds, and the peak memory Python allocated during one run (tracemalloc:
NumPy's arrays are counted, the BLAS's own workspace is not). Timings depend on the machine, Python and BLAS
(printed first).
"""

from __future__ import annotations

import time
import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from pymetrix import Dataset, reconcile

METHODS = ("denton", "denton-additive", "least-squares", "relative", "weighted")


def machine() -> list[str]:
    import importlib.util

    spec = importlib.util.spec_from_file_location("disaggregation_speed", Path(__file__).with_name("disaggregation_speed.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    return module.machine()


def accounts(k: int, n: int, freq: str, per: int, seed: int = 0) -> tuple[Dataset, Dataset, list[str]]:
    """``k`` components (random walks with drift), a total 1% off their sum, and annual values for all but the last
    (consistent with the total's)."""
    rng = np.random.default_rng(seed)
    start = "2000-01" if freq == "M" else "2000Q1"
    high = pd.period_range(start, periods=n, freq=freq, name="time")
    names = [f"c{i}" for i in range(k)]
    frame = pd.DataFrame({c: 50 + np.cumsum(rng.normal(0.2, 1.0, n)) + 20 * i for i, c in enumerate(names)}, index=high)
    frame["total"] = frame.sum(axis=1) * 1.01
    years = n // per
    annual = {c: frame[c].to_numpy().reshape(years, per).sum(axis=1) * (1 + 0.01 * rng.standard_normal(years)) for c in names[:-1]}
    low = pd.DataFrame(annual, index=pd.period_range("2000", periods=years, freq="Y", name="time"))
    return Dataset.from_frame(frame), Dataset.from_frame(low), names


def ar1(n: int, rho: float = 0.8) -> np.ndarray:
    t = np.arange(n)
    return rho ** np.abs(t[:, None] - t[None, :]) / (1 - rho**2)


def measure(run: Callable[[], Any], repeats: int = 5) -> tuple[float, float]:
    run()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        run()
        best = min(best, time.perf_counter() - start)
    tracemalloc.start()
    run()
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return 1000 * best, peak / 1e6


def main() -> None:
    from pymetrix._conditional import draw

    print("\n".join(machine()))
    rows = []
    q, a, names = accounts(10, 100, "Q", 4)
    for method in METHODS:
        rows.append(("10 components, 100 quarters", method, *measure(lambda m=method: reconcile(q, names, "total", a, method=m))))
    level = q.frame[names].to_numpy()
    cov = {c: ar1(100) * (0.01 * level[:, i].mean()) ** 2 for i, c in enumerate(names)}
    rec = reconcile(q, names, "total", a, covariance=cov)
    rows.append(("10 components, 100 quarters", "covariance", *measure(lambda: reconcile(q, names, "total", a, covariance=cov))))
    c = rec.constraints
    from scipy import linalg

    S = linalg.block_diag(*[cov[name] for name in names])
    p = c.vector(q)
    rng = np.random.default_rng(1)
    rows.append(("10 components, 100 quarters", "1,000 draws", *measure(lambda: draw(p, S, c.A, c.b, draws=1000, rng=rng))))
    paths = draw(p, S, c.A, c.b, draws=1000, rng=rng)
    worst = float(np.max(np.abs(paths @ c.A.T - c.b)))
    q2, a2, names2 = accounts(20, 360, "M", 12)
    rows.append(("20 components, 360 months", "denton (sparse)", *measure(lambda: reconcile(q2, names2, "total", a2), repeats=3)))
    print(f"\n{'case':<30}{'method':<18}{'best of 5 (ms)':>16}{'peak memory (MB)':>18}")
    for label, method, ms, mb in rows:
        print(f"{label:<30}{method:<18}{ms:>16.1f}{mb:>18.2f}")
    print(f"\nThe 1,000 draws miss the constraints by at most {worst:.1e}.")


if __name__ == "__main__":
    main()
