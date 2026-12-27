"""A stationarity table for a panel of series: ADF and KPSS at the level and at each difference, the order of
integration a stated rule chooses, and the transformation code that makes each series stationary.

    st = stationarity_table(panel)                      # every series: ADF and KPSS, levels and differences
    st.summary()                                        # one row per series: the tests' p-values, d and the code
    st.codes()                                          # {"indpro": 2, "unrate": 1, ...}: transformation codes
    ready = st.apply(panel)                             # apply_tcodes with those codes (each series records its code)
    stationarity_table(panel, log=["indpro", "cpi"], rule="both", trend="ct")

**The tests.** Each series (over ``span``, missing values dropped) is tested as it is, then differenced once, then
twice (up to ``max_diff``), until the rule says it is stationary: the augmented Dickey-Fuller test (null: a unit root;
lags by AIC) and KPSS (null: stationarity; trunc(3 sqrt(n) / 13) Bartlett lags on the n periods tested, the lags of R's
``forecast::ndiffs``), both pymetrix's own (``data.test("adf", ...)``,
``data.test("kpss", ...)``), so their settings and p-values are those of a single test. ``trend`` sets the
deterministic terms for the level ("c" a constant, "ct" with a linear trend, for trending series); a difference is
tested with a constant alone, since differencing turns a linear trend into a constant. A series named in ``log`` (or
every series with positive values, ``log=True``) is logged first.

**The rule** (``rule``) decides when a series counts as stationary at level ``alpha``:

- ``"kpss"`` (the default): KPSS does not reject. This is the rule of R's ``forecast::ndiffs`` and of IMFNow, the
  IMF's nowcasting framework in R (Abdel-Latif, Centorrino and Dovi 2026). KPSS's p-value is interpolated in a table
  between 0.01 and 0.10, so ``alpha`` should lie inside that range.
- ``"adf"``: ADF rejects the unit root.
- ``"both"``: ADF rejects and KPSS does not, the stricter screen, which differences more often.

The order d is the first number of differences at which the rule holds; a series still not stationary after
``max_diff`` differences gets d = ``max_diff`` and is marked as not settled. The code follows FRED-MD's (McCracken
and Ng 2016): 1, 2, 3 for d = 0, 1, 2, or 4, 5, 6 for a logged series.

**Read it as a screen.** Unit-root tests have low power near a unit root, and a break in level or trend makes ADF fail
to reject; with many series, some decisions at 5% are wrong by chance. The table is a starting point for choosing
transformations, not a substitute for looking at the series. The choice is recorded, not hidden: ``codes()`` is a
plain dict to keep in a script, so that a later run with more data applies the same transformations instead of
choosing again (a choice that can flip as the sample grows).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from ._api import api
from .errors import SpecificationError
from .output import Table
from ._maturity import maturity
from ._positional import positional

if TYPE_CHECKING:
    from .data import Dataset

__all__ = ["StationarityTable", "stationarity_table"]

RULES = ("kpss", "adf", "both")
_CODES = {False: {0: 1, 1: 2, 2: 3}, True: {0: 4, 1: 5, 2: 6}}
_KPSS_TOP = 0.1  # the largest p-value KPSS's table gives
_KPSS_FLOOR = 0.01  # the smallest: any statistic beyond the 1% critical value is reported as 0.01


@dataclass(frozen=True, eq=False)
class StationarityTable:
    """ADF and KPSS for each series at its level and differences, with the order of integration a rule chose and the
    transformation code that follows. ``frame`` has one row per series; ``tests`` every test run, by (series, d)."""

    frame: pd.DataFrame  # by series: observations, log, d, code, settled, error, and each test's statistic and p-value by d
    tests: dict[tuple[str, int], Any] = field(repr=False)  # (series, differences): {"adf": TestResult, "kpss": TestResult}
    rule: str = "kpss"
    alpha: float = 0.05
    trend: str = "c"
    max_diff: int = 2
    provenance: Any = field(default=None, repr=False)  # the data's, with the tests, the rule and the choices (pymetrix.metadata.Provenance)

    def codes(self) -> dict[str, int]:
        """The transformation code chosen for each series (FRED-MD's numbering), for ``apply_tcodes``; series whose
        tests failed (too short, constant) are left out."""
        ok = self.frame[self.frame["code"].notna()]
        return {str(name): int(code) for name, code in ok["code"].items()}

    def apply(self, data: Dataset, scale: Any = None, drop: bool = False) -> Dataset:
        """``apply_tcodes(data, self.codes(), scale, drop)``: each series transformed by its code."""
        from .tcodes import apply_tcodes

        return apply_tcodes(data, self.codes(), scale=scale, drop=drop)

    @property
    def unsettled(self) -> list[str]:
        """Series the rule never found stationary within ``max_diff`` differences."""
        return [str(n) for n in self.frame.index[self.frame["settled"] == False]]  # noqa: E712 - a column with missing values

    def summary(self) -> Table:
        f = self.frame
        columns = ["obs", "log"]
        for d in range(self.max_diff + 1):
            columns += [f"ADF p (d={d})", f"KPSS p (d={d})"]
        columns += ["d", "code"]
        view = f[columns].copy()
        view["log"] = view["log"].map({True: "yes", False: ""})
        view["d"] = [("" if pd.isna(d) else f"{int(d)}" + ("" if s else " (not settled)")) for d, s in zip(f["d"], f["settled"])]
        view["code"] = [("" if pd.isna(c) else int(c)) for c in f["code"]]
        rule = {"kpss": "KPSS does not reject stationarity", "adf": "ADF rejects a unit root",
                "both": "ADF rejects a unit root and KPSS does not reject stationarity"}[self.rule]
        notes = [f"d: the fewest differences at which {rule} at {self.alpha:g}; code: FRED-MD's transformation code (1-3, or 4-6 when logged).",
                 f"Levels tested with {'a constant and a linear trend' if self.trend == 'ct' else 'a constant'}, differences with a constant; "
                 "ADF lags by AIC, KPSS with trunc(3 sqrt(n) / 13) Bartlett lags (as R's ndiffs). KPSS's p-value is interpolated between 0.01 and 0.10.",
                 "A screen, not a verdict: the tests have low power near a unit root, a break makes ADF fail to reject, and with many series "
                 "some decisions are wrong by chance. Keep the codes (codes()) so later runs transform the same way."]
        if self.unsettled:
            notes.append(f"Not stationary by the rule within {self.max_diff} differences: {', '.join(self.unsettled)}.")
        errors = f["error"][f["error"] != ""]
        if len(errors):
            notes.append("Not tested: " + "; ".join(f"{n} ({e})" for n, e in errors.items()))
        from ._capture import with_status

        return Table.from_frame(view, title="Stationarity of each series", notes=tuple(with_status(notes, self.provenance)))

    def tests_table(self) -> Table:
        """Every test run: series, differences, test, statistic, p-value and lags."""
        rows = []
        for (name, d), pair in self.tests.items():
            for test, result in pair.items():
                rows.append([name, d, test.upper(), result.statistic, result.p_value,
                             result.details.get("lags used", "") if isinstance(result.details, dict) else ""])
        return Table(["series", "d", "test", "statistic", "p-value", "lags used"], rows, title="Unit-root and stationarity tests",
                     notes=("ADF's null: a unit root (reject when p is small). KPSS's null: stationarity (reject when p is small).",))

    def to_frame(self, view: str | None = None) -> pd.DataFrame:
        if view is not None:
            from .views import _views_to_frame

            return _views_to_frame(self, view)
        return self.frame

    def __repr__(self) -> str:
        counts = self.frame["d"].value_counts().sort_index()
        text = ", ".join(f"{int(n)} with d={int(d)}" for d, n in counts.items())
        return f"<StationarityTable {len(self.frame)} series ({self.rule} at {self.alpha:g}): {text}>"

    def _repr_html_(self) -> str:
        return self.summary()._repr_html_()


def ndiffs_kpss_lags(n: int) -> int:
    """The Bartlett lags of KPSS in R's ``forecast::ndiffs`` (its ``kpss_wrap``: ``use.lag = trunc(3 * sqrt(length(x)) /
    13)``, on the series as tested at each difference), so the table's rule is ndiffs's rather than statsmodels' automatic
    (Hobijn, Franses and Ooms) lag choice."""
    return int(3 * np.sqrt(int(n)) / 13)


def _stationary(rule: str, adf_p: float, kpss_p: float, alpha: float) -> bool:
    # KPSS's p-value is tabulated from 0.01 to 0.10 and reported as 0.10 for any statistic below the 10% critical
    # value, so 0.10 means "at least 0.10": not a rejection, even at alpha = 0.10 (p > alpha alone would pass nothing there);
    # likewise 0.01 means "at most 0.01": a rejection even at alpha below 0.01 (p > alpha would pass a random walk there)
    kpss_ok = kpss_p >= _KPSS_TOP or kpss_p > max(alpha, _KPSS_FLOOR)
    if rule == "kpss":
        return kpss_ok
    if rule == "adf":
        return adf_p < alpha
    return adf_p < alpha and kpss_ok


def _logged(data: Dataset, names: Sequence[str], log: Any) -> set[str]:
    if log is False or log is None:
        return set()
    if log is True:
        return {n for n in names if (data.frame[n].dropna() > 0).all() and data.frame[n].notna().any()}
    chosen = [log] if isinstance(log, str) else list(log)
    unknown = [n for n in chosen if n not in names]
    if unknown:
        raise SpecificationError(f"log names series that are not tested: {', '.join(unknown)}")
    bad = [n for n in chosen if not (data.frame[n].dropna() > 0).all()]
    if bad:
        raise SpecificationError(f"cannot take the log of series with values at or below zero: {', '.join(bad)}")
    return set(chosen)


@maturity("beta")
@positional(2)
@api("pymetrix:stationarity_table")
def stationarity_table(data: Dataset, names: Sequence[str] | str | None = None, trend: Literal["c", "ct"] = "c", alpha: float = 0.05,
                       rule: Literal["kpss", "adf", "both"] = "kpss", max_diff: int = 2, log: bool | Sequence[str] | str = False,
                       span: tuple[Any, Any] | None = None) -> StationarityTable:
    """ADF and KPSS for each series (``names``, default every numeric series) at its level and at up to ``max_diff``
    differences; the order of integration d is the fewest differences at which ``rule`` ("kpss": KPSS does not reject;
    "adf": ADF rejects; "both") holds at ``alpha``, and the FRED-MD code follows (logged first for the series in
    ``log``, or every positive series with ``log=True``). ``trend`` ("c" or "ct") is for the levels; differences are
    tested with a constant. ``span`` limits the periods tested. KPSS uses trunc(3 sqrt(n) / 13) Bartlett lags on the n
    periods tested, as R's ``forecast::ndiffs`` does, and a KPSS p-value at its table's floor (0.01) rejects at any
    ``alpha``."""
    from ._capture import fit_provenance
    from .data import Dataset
    from .stats.data_tests import ADF, KPSS

    if rule not in RULES:
        raise SpecificationError(f"rule is 'kpss', 'adf' or 'both', not {rule!r}")
    if trend not in ("c", "ct"):
        raise SpecificationError(f"trend is 'c' (a constant) or 'ct' (a constant and a linear trend), not {trend!r}")
    if not 0 < float(alpha) < 1:
        raise SpecificationError("alpha is between 0 and 1")
    if isinstance(max_diff, bool) or int(max_diff) != max_diff or not 0 <= int(max_diff) <= 2:
        raise SpecificationError(f"max_diff is 0, 1 or 2, not {max_diff!r}")
    max_diff = int(max_diff)
    if names is None:
        names = [n for n in data.names if pd.api.types.is_numeric_dtype(data.frame[n])]
    elif isinstance(names, str):
        names = [s.strip() for s in names.split(",") if s.strip()]
    names = list(names)
    unknown = [n for n in names if n not in data.names]
    if unknown:
        raise SpecificationError(f"no series named {', '.join(unknown)} in the data")
    if not names:
        raise SpecificationError("give the series to test")
    frame = data.frame if span is None else data.frame[np.asarray(data.sample_mask(span))]
    logged = _logged(data, names, log)
    rows, tests = {}, {}
    for name in names:
        x = frame[name].astype(float)
        base = np.log(x) if name in logged else x
        row: dict[str, Any] = {"obs": int(x.notna().sum()), "log": name in logged, "d": np.nan, "code": np.nan, "settled": np.nan, "error": ""}
        for d in range(max_diff + 1):
            z = base
            for _ in range(d):  # differenced d times (pandas' diff(d) would be a lag-d difference)
                z = z.diff()
            z = z.dropna()
            ds = Dataset.from_frame(pd.DataFrame({"z": z.to_numpy()}, index=z.index))
            try:
                adf = ADF("z", trend=trend if d == 0 else "c").run(ds)
                kpss = KPSS("z", trend=trend if d == 0 else "c", lags=ndiffs_kpss_lags(len(z))).run(ds)
            except Exception as exc:  # noqa: BLE001 - a series too short or constant is reported, not fatal
                row["error"] = f"d={d}: {exc}"
                break
            tests[(name, d)] = {"adf": adf, "kpss": kpss}
            row[f"ADF stat (d={d})"], row[f"ADF p (d={d})"] = float(adf.statistic), float(adf.p_value)
            row[f"KPSS stat (d={d})"], row[f"KPSS p (d={d})"] = float(kpss.statistic), float(kpss.p_value)
            if _stationary(rule, float(adf.p_value), float(kpss.p_value), float(alpha)):
                row["d"], row["settled"] = d, True
                break
        else:
            row["d"], row["settled"] = max_diff, False
        if not np.isnan(row["d"]):
            row["code"] = _CODES[name in logged][int(row["d"])]
        rows[name] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    for d in range(max_diff + 1):  # every column, in order, even where no series needed that many differences
        for col in (f"ADF stat (d={d})", f"ADF p (d={d})", f"KPSS stat (d={d})", f"KPSS p (d={d})"):
            if col not in out.columns:
                out[col] = np.nan
    lead = ["obs", "log", "d", "code", "settled", "error"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out.index.name = "series"
    settings = {"names": names, "trend": trend, "alpha": float(alpha), "rule": rule, "max_diff": max_diff, "log": sorted(logged)}
    method = {"type": "stationarity table", "tests": "ADF (lags by AIC) and KPSS (trunc(3 sqrt(n) / 13) Bartlett lags, as R's forecast::ndiffs), pymetrix's own",
              "rule": rule, "codes": {str(n): int(c) for n, c in out["code"].dropna().items()}}
    used = frame.index[frame[names].notna().any(axis=1).to_numpy()]
    prov = fit_provenance(settings, data, names, used, method, span=span, wraps="pymetrix.stationarity_table")
    return StationarityTable(out, tests, rule, float(alpha), trend, max_diff, prov)
