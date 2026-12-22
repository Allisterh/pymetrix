"""How long temporal disaggregation takes, and how much memory it peaks at: python benchmarks/disaggregation_speed.py

The first two cases of the development brief's performance section (docs/design/temporal-disaggregation-and-mixed-
frequency.md, section 25): 20 annual values over 80 quarters, and 30 annual values over 360 months, each with one
indicator, for every method. For each: the best of five runs of ``TemporalDisaggregation(...).fit``, in milliseconds,
and the peak memory Python allocated during one fit (tracemalloc: NumPy's arrays are counted, the BLAS's own
workspace is not). Rho is estimated (a 41-point grid, then a bounded search) unless the method fixes it.

The machine, Python and linear-algebra library are printed first: timings depend on all three, so compare numbers
from different machines with that in mind.
"""

from __future__ import annotations

import os
import platform
import time
import tracemalloc

import numpy as np
import pandas as pd

from pymetrix import Dataset, TemporalDisaggregation

METHODS = ("chow-lin", "chow-lin-minrss", "fernandez", "litterman", "litterman-minrss", "denton", "denton-additive",
           "cholette-dagum")
CASES = (("20 years, 80 quarters", 20, "Q", 4), ("30 years, 360 months", 30, "M", 12))


def machine() -> list[str]:
    """What the timings depend on: processor, operating system, Python, NumPy and SciPy, and the BLAS they use."""
    import scipy

    try:
        blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
        blas = f"{blas.get('name', '?')} {blas.get('version', '')}".strip()
    except Exception:
        blas = "unknown"
    return [f"Machine: {platform.processor() or platform.machine()}, {os.cpu_count()} logical processors; {platform.platform()}",
            f"Python {platform.python_version()}; NumPy {np.__version__}, SciPy {scipy.__version__}, BLAS {blas}"]


def data(years: int, freq: str, per: int, seed: int = 0) -> tuple[Dataset, Dataset]:
    """An indicator (a random walk with drift) and annual sums of a target that follows it with an AR(1) residual."""
    rng = np.random.default_rng(seed)
    n = years * per
    high = pd.period_range("2000-01" if freq == "M" else "2000Q1", periods=n, freq=freq, name="time")
    x = 100 + np.cumsum(rng.normal(0.3, 1.0, n))
    u = np.zeros(n)
    for t in range(1, n):
        u[t] = 0.8 * u[t - 1] + rng.normal(0, 0.5)
    y = 5 + 1.5 * x + u
    low = pd.period_range("2000", periods=years, freq="Y", name="time")
    return (Dataset.from_frame(pd.DataFrame({"y": y.reshape(years, per).sum(axis=1)}, index=low)),
            Dataset.from_frame(pd.DataFrame({"x": x}, index=high)))


def measure(method: str, low: Dataset, high: Dataset, repeats: int = 5) -> tuple[float, float]:
    """The best of ``repeats`` fits in milliseconds, and the peak memory of one fit in MB."""
    formula = "y ~ 0 + x" if method.startswith("denton") else "y ~ x"
    spec = TemporalDisaggregation(formula, method=method)
    spec.fit(low, high)  # warm: imports and caches outside the timing
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        spec.fit(low, high)
        best = min(best, time.perf_counter() - start)
    tracemalloc.start()
    spec.fit(low, high)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    return 1000 * best, peak / 1e6


def main() -> None:
    print("\n".join(machine()))
    rows = []
    for label, years, freq, per in CASES:
        low, high = data(years, freq, per)
        for method in METHODS:
            ms, mb = measure(method, low, high)
            rows.append((label, method, ms, mb))
    print(f"\n{'case':<24}{'method':<20}{'best of 5 (ms)':>16}{'peak memory (MB)':>18}")
    for label, method, ms, mb in rows:
        print(f"{label:<24}{method:<20}{ms:>16.1f}{mb:>18.2f}")


if __name__ == "__main__":
    main()
