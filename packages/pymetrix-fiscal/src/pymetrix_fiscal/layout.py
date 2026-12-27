"""The documented column layout of a debt profile and its assumptions, and turning those columns into the engine's
drivers.

One file (CSV or Excel) holds both, as the Debt Dynamics Tool's input sheet does: a ``year`` column, then one column
per series below, in the units stated (percentages are written as 5 for 5 per cent). Years with ``debt`` filled in
are history (the profile); the years after the last of them are the projection (the assumptions). Any column but
``year`` and ``debt`` may be left out, with the defaults stated; ``docs/data-layout.md`` in the plugin's folder and
the help topic list them too.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from pymetrix.errors import DataError, SpecificationError

from .engine import Drivers, effective_rates

# name -> (what it is, unit, default when left out). The order is the layout's.
COLUMNS: dict[str, tuple[str, str, str]] = {
    "year": ("the calendar year", "year", "required"),
    "debt": ("gross public debt at the end of the year, to GDP; blank in projection years", "% of GDP", "required for history"),
    "fx_share": ("debt in foreign currency at the end of the year, share of the debt", "% of debt", "0 (all in local currency)"),
    "short_term_share": ("debt of original maturity up to one year at the end of the year, share of the debt", "% of debt",
                         "0"),
    "growth": ("real GDP growth", "%", "required"),
    "inflation": ("GDP deflator inflation", "%", "required"),
    "interest": ("effective nominal interest rate on all debt: interest paid in the year over debt at the end of the "
                 "year before (give this, or the next two)", "%", "or the next two"),
    "interest_domestic": ("effective nominal interest rate on local-currency debt", "%", "or interest"),
    "interest_foreign": ("effective nominal interest rate on foreign-currency debt, in foreign currency", "%", "or interest"),
    "exchange_rate": ("exchange rate at the end of the year, local currency per unit of foreign currency", "level",
                      "constant (no depreciation)"),
    "exchange_rate_avg": ("exchange rate, average of the year, local currency per unit of foreign currency", "level",
                          "the end-of-year rate (no intra-year effect)"),
    "depreciation": ("in projection years only, instead of exchange_rate: the end-of-year rate's change", "%", "from exchange_rate"),
    "primary_balance": ("primary balance (surplus positive), to GDP", "% of GDP", "required"),
    "other_flows": ("other net debt-creating flows (recognised contingent liabilities, privatisation receipts with a "
                    "minus sign, ...), to GDP", "% of GDP", "0"),
    "amortisation": ("principal of medium- and long-term debt falling due in the year, to GDP (for gross financing "
                     "needs)", "% of GDP", "0, with a warning on gross financing needs"),
    "foreign_inflation": ("foreign GDP deflator inflation (for the real exchange rate in the SRDSF-style decomposition)",
                          "%", "0"),
    "revenue": ("government revenue, to GDP (debt to revenue)", "% of GDP", "not shown"),
    "creditor_<group>": ("debt held by a creditor group (multilateral, bilateral, commercial, domestic, ...), share of "
                         "the debt; one column per group", "% of debt", "not shown"),
}

RATES = ("growth", "inflation", "interest", "interest_domestic", "interest_foreign", "depreciation", "foreign_inflation")
RATIOS = ("debt", "fx_share", "short_term_share", "primary_balance", "other_flows", "amortisation", "revenue")
SERIES = tuple(c for c in COLUMNS if c not in ("year", "creditor_<group>"))
CORE = ("growth", "inflation", "primary_balance")


def example_file() -> str:
    """The path of the layout's example file, a CSV of a fictional country (history 2010-2025, assumptions to 2031):
    a template to copy, and what ``Dataset.example("dsa_example")`` holds."""
    from pathlib import Path

    return str(Path(__file__).parent / "datasets" / "dsa_example.csv")


def layout_table() -> Any:
    """The layout as a ``Table``: column, what it is, unit and default."""
    from pymetrix.output import Table

    return Table(["what it is", "unit", "if left out"], [list(v) for v in COLUMNS.values()], index=list(COLUMNS),
                 index_name="column", title="The debt profile and assumptions layout (one row per year)")


def read_table(path: str, sheet: Any = None) -> pd.DataFrame:
    """A CSV or Excel file in the layout, as a frame indexed by annual periods, its column names in lower case."""
    from pathlib import Path

    suffix = Path(str(path)).suffix.lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        frame = pd.read_excel(path, sheet_name=sheet if sheet is not None else 0)
    elif suffix in (".csv", ".txt"):
        frame = pd.read_csv(path)
    else:
        raise DataError(f"{path}: a debt profile is read from a CSV or Excel file (.csv, .xlsx), not {suffix or 'this'}")
    frame.columns = [str(c).strip().lower() for c in frame.columns]
    if "year" not in frame.columns:
        raise DataError(f"{path}: the layout's first column is 'year' (the calendar year); found {list(frame.columns)[:6]}")
    return frame


def to_annual(frame: pd.DataFrame, time: str = "year") -> pd.DataFrame:
    out = frame.copy()
    years = pd.to_numeric(out[time], errors="coerce")
    if years.isna().any() or (years % 1 != 0).any():
        raise DataError(f"'{time}' holds calendar years (2024), one per row; found {out[time][years.isna()].tolist()[:3]}")
    out.index = pd.PeriodIndex([str(int(y)) for y in years], freq="Y", name="year")
    out = out.drop(columns=[time])
    if not out.index.is_unique:
        raise DataError(f"each year appears once; {sorted({str(p) for p in out.index[out.index.duplicated()]})} repeat")
    return out.sort_index()


def unknown_columns(frame: pd.DataFrame) -> list[str]:
    return [c for c in frame.columns if c not in SERIES and not str(c).startswith("creditor_")]


def interest_columns(frame: pd.DataFrame) -> str:
    """Which interest columns the frame gives: ``"effective"`` (interest) or ``"split"`` (domestic and foreign)."""
    split = {"interest_domestic", "interest_foreign"} <= set(frame.columns) and frame[["interest_domestic", "interest_foreign"]].notna().any().all()
    effective = "interest" in frame.columns and frame["interest"].notna().any()
    if effective and split:
        raise SpecificationError("give the effective interest rate on all debt (interest) or the rates on local- and "
                                 "foreign-currency debt (interest_domestic and interest_foreign), not both")
    if split:
        return "split"
    if effective:
        return "effective"
    raise SpecificationError("the interest rate is missing: give interest (the effective rate on all debt) or "
                             "interest_domestic and interest_foreign")


def drivers(rows: pd.DataFrame, previous: pd.Series, exchange: str = "average", notes: list[str] | None = None) -> Drivers:
    """The engine's drivers for the years ``rows`` (canonical columns, in percent), with ``previous`` the year before
    the first (its ``fx_share``, ``short_term_share`` and ``exchange_rate``). Missing optional columns take the
    layout's defaults, each noted in ``notes``."""
    columns: dict[str, np.ndarray] = {}
    partial: dict[str, list[str]] = {}
    for name in rows.columns:
        if rows[name].notna().all():
            columns[name] = rows[name].to_numpy(dtype=float)
        elif rows[name].notna().any():
            partial[name] = [str(p) for p, v in rows[name].items() if pd.isna(v)]
    return drivers_from_arrays(columns, previous, exchange, notes, years=(rows.index[0], rows.index[-1]),
                               interest=interest_columns(rows), partial=partial)


def drivers_from_arrays(columns: dict[str, np.ndarray], previous: pd.Series, exchange: str = "average",
                        notes: list[str] | None = None, *, years: tuple[Any, Any] = ("", ""), interest: str = "",
                        partial: dict[str, list[str]] | None = None) -> Drivers:
    """The engine's drivers from the layout's columns as arrays in percent, years on the last axis (a leading axis of
    draws broadcasts): what ``drivers`` does for one frame, and ``DSA.simulate`` for many draws at once. ``interest``
    is ``"effective"`` or ``"split"`` (``interest_columns``; found from the columns when empty); ``partial`` names
    columns given for some years only, refused when used."""
    notes = notes if notes is not None else []
    partial = partial or {}
    shape = np.broadcast_shapes(*(np.shape(v) for v in columns.values())) if columns else (0,)
    n = shape[-1]

    def col(name: str, default: float | None, scale: float = 100.0) -> np.ndarray:
        if name in columns:
            return np.asarray(columns[name], dtype=float) / scale
        if name in partial:
            raise DataError(f"{name} is missing in {', '.join(partial[name])}: give it for every year, or for none")
        if default is None:
            raise SpecificationError(f"{name} is needed ({COLUMNS[name][0]}, {COLUMNS[name][1]}) for {years[0]} to {years[1]}")
        notes.append(f"{name}: not given, {default * scale:g} used")
        return np.full(n, default)

    def lagged(first: float, values: np.ndarray) -> np.ndarray:
        head = np.broadcast_to(np.asarray(first, dtype=float), values.shape[:-1])[..., None]
        return np.concatenate([head, values[..., :-1]], axis=-1)

    g, pi = col("growth", None), col("inflation", None)
    pb = col("primary_balance", None)
    of = col("other_flows", 0.0)
    alpha = col("fx_share", float(previous.get("fx_share", 0.0)) / 100 if pd.notna(previous.get("fx_share", np.nan)) else 0.0)
    short = col("short_term_share", float(previous.get("short_term_share", 0.0)) / 100
                if pd.notna(previous.get("short_term_share", np.nan)) else 0.0)
    amort = col("amortisation", 0.0)
    pif = col("foreign_inflation", 0.0)
    # the exchange rate: its depreciation, and the average over the end-of-year rate
    if "depreciation" in columns:
        eps = np.asarray(columns["depreciation"], dtype=float) / 100
        eop = None
    elif "exchange_rate" in columns:
        eop = np.asarray(columns["exchange_rate"], dtype=float)
        before = previous.get("exchange_rate", np.nan)
        if pd.isna(before):
            raise DataError(f"the exchange rate of {previous.name} is needed for the depreciation in {years[0]}")
        eps = eop / lagged(float(before), eop) - 1
    else:
        if (alpha > 0).any() or float(previous.get("fx_share", 0) or 0) > 0:
            notes.append("exchange rate: not given, held constant (no depreciation)")
        eps, eop = np.zeros(n), None
    if exchange == "average" and eop is not None and "exchange_rate_avg" in columns:
        a = np.asarray(columns["exchange_rate_avg"], dtype=float) / eop
    elif exchange == "average" and "average_to_end" in columns:
        a = np.asarray(columns["average_to_end"], dtype=float)
    else:
        a = np.ones(n)
    alpha0 = float(previous.get("fx_share", 0.0)) / 100 if pd.notna(previous.get("fx_share", np.nan)) else 0.0
    short0 = float(previous.get("short_term_share", 0.0)) / 100 if pd.notna(previous.get("short_term_share", np.nan)) else 0.0
    alpha_lag = lagged(alpha0, np.broadcast_to(alpha, np.broadcast_shapes(np.shape(alpha), np.shape(eps))))
    mode = interest or ("effective" if "interest" in columns else "split")
    if mode == "effective":
        j, i_nv = effective_rates(alpha_lag, eps, a, interest=col("interest", None))
    else:
        j, i_nv = effective_rates(alpha_lag, eps, a, domestic=col("interest_domestic", None), foreign=col("interest_foreign", None))
    return Drivers(g=g, pi=pi, j=j, i_nv=i_nv, eps=eps, a=a, alpha=alpha, pb=pb, of=of, pif=pif, amort=amort, short=short,
                   alpha0=alpha0, short0=short0)


def check_ranges(frame: pd.DataFrame, where: str) -> None:
    """Refuse values that cannot be right: shares outside 0 to 100, exchange rates not above zero, growth or inflation
    of -100 per cent or less."""
    for name in ("fx_share", "short_term_share"):
        if name in frame.columns:
            bad = frame[name].dropna()
            bad = bad[(bad < 0) | (bad > 100)]
            if len(bad):
                raise DataError(f"{where}: {name} is a share of the debt in per cent (0 to 100); {bad.index[0]} has {bad.iloc[0]}")
    for name in ("exchange_rate", "exchange_rate_avg"):
        if name in frame.columns and (frame[name].dropna() <= 0).any():
            raise DataError(f"{where}: {name} must be above zero")
    for name in ("growth", "inflation"):
        if name in frame.columns and (frame[name].dropna() <= -100).any():
            raise DataError(f"{where}: {name} is a rate in per cent and must be above -100")
    creditors = [c for c in frame.columns if str(c).startswith("creditor_")]
    if creditors:
        total = frame[creditors].sum(axis=1, min_count=1).dropna()
        if (total > 100 + 1e-6).any():
            raise DataError(f"{where}: the creditor groups' shares add up to more than 100 per cent of the debt "
                            f"in {total[total > 100 + 1e-6].index[0]}")
