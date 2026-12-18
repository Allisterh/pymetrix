"""Build the official-statistics plugin's example data in src/pymetrix_official_stats/datasets (run from the
repository's root).

    python packages/pymetrix-official-stats/scripts/make_datasets.py

``cpi_quotes_example``: simulated monthly price quotes for a fictional country's small CPI, December 2024 to December
2026: seven elementary aggregates under two divisions and three groups (``cpi_classification_example.csv``), each with
six to ten products in two strata (urban and rural outlets), and the household budget survey's expenditure weights for
2023 (``cpi_weights_example.csv``). Each product's price follows its aggregate's trend plus its own noise, with some
prices missing at random (stock-outs) and one seasonal aggregate (fresh fruit) out of season from June to August.
Everything is simulated with a fixed seed: no statistics office's data are used. The results are committed.

``qna_quarterly_example`` and ``qna_annual_example``: a fictional country's quarterly national accounts, simulated
the same way: five expenditure aggregates (household and government consumption, investment, exports and imports),
each with a seasonal quarterly indicator (government consumption's is a volume indicator, public employment) and a
price index, 2015Q1 to 2025Q4, and their annual current-price values for 2015 to 2024 (2025 is not yet benchmarked).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from pymetrix import Dataset
from pymetrix.metadata import DatasetMeta, Variable

OUT = Path(__file__).resolve().parents[1] / "src" / "pymetrix_official_stats" / "datasets"
LICENSE = "simulated by pymetrix (BSD-3-Clause); a fictional country, no real data"
DESCRIPTION = ("simulated: monthly price quotes of a fictional country's small CPI, December 2024 to December 2026, "
               "seven elementary aggregates in two strata, with stock-outs and a seasonal item; price index "
               "compilation (pymetrix-official-stats)")  # as the plugin's datasets/__init__.py describes it
CLASSIFICATION_DESCRIPTION = ("simulated: the classification of the CPI quotes example, two divisions, three groups and "
                              "seven elementary aggregates (code, label); price index compilation "
                              "(pymetrix-official-stats)")
WEIGHTS_DESCRIPTION = ("simulated: expenditure weights of the CPI quotes example's seven elementary aggregates, weight "
                       "reference period 2023; price index compilation (pymetrix-official-stats)")

CLASSIFICATION = [  # code, label
    ("01", "Food and non-alcoholic beverages"),
    ("01.1", "Food"),
    ("01.1.1", "Bread and cereals"),
    ("01.1.2", "Meat"),
    ("01.1.3", "Fruit (fresh, seasonal)"),
    ("01.2", "Non-alcoholic beverages"),
    ("01.2.1", "Coffee and tea"),
    ("01.2.2", "Soft drinks"),
    ("07", "Transport"),
    ("07.1", "Fuels and transport services"),
    ("07.1.1", "Fuels and lubricants"),
    ("07.1.2", "Bus fares (regulated)"),
]
WEIGHTS = {"01.1.1": 92.0, "01.1.2": 118.0, "01.1.3": 41.0, "01.2.1": 23.0, "01.2.2": 36.0, "07.1.1": 160.0,
           "07.1.2": 30.0}
TREND = {"01.1.1": 0.004, "01.1.2": 0.006, "01.1.3": 0.003, "01.2.1": 0.002, "01.2.2": 0.003, "07.1.1": 0.001,
         "07.1.2": 0.0}
BASE = {"01.1.1": 2.5, "01.1.2": 9.0, "01.1.3": 3.2, "01.2.1": 6.0, "01.2.2": 1.4, "07.1.1": 1.6, "07.1.2": 0.8}


def quotes() -> pd.DataFrame:
    rng = np.random.default_rng(20261205)
    periods = pd.period_range("2024-12", "2026-12", freq="M")
    rows = []
    serial = 0
    for code, trend in TREND.items():
        n = int(rng.integers(6, 11))
        common = np.cumsum(np.r_[0.0, trend + rng.normal(0, 0.006 if code != "07.1.1" else 0.02, len(periods) - 1)])
        for j in range(n):
            serial += 1
            stratum = "urban" if j % 2 == 0 else "rural"
            level = BASE[code] * np.exp(rng.normal(0, 0.15))
            own = np.cumsum(np.r_[0.0, rng.normal(0, 0.01, len(periods) - 1)])
            for t, p in enumerate(periods):
                if code == "07.1.2":  # a regulated fare: changed once, in July 2025
                    price = level * (1.0 if p < pd.Period("2025-07", "M") else 1.05)
                else:
                    price = level * np.exp(common[t] + own[t])
                if t > 0 and code != "07.1.2" and rng.random() < 0.04:
                    continue  # a stock-out: the price is missing
                if code == "01.1.3" and p.month in (6, 7, 8):
                    continue  # out of season
                rows.append({"period": p, "aggregate": code, "product": f"P{serial:03d}", "stratum": stratum,
                             "price": round(float(price), 2)})
    return pd.DataFrame(rows)


QNA_DESCRIPTION = ("simulated: a fictional country's quarterly indicators and price indices for five expenditure "
                   "aggregates, 2015Q1 to 2025Q4; quarterly national accounts compilation (pymetrix-official-stats)")
QNA_ANNUAL_DESCRIPTION = ("simulated: the same country's annual current-price expenditure aggregates, 2015 to 2024; "
                          "quarterly national accounts compilation (pymetrix-official-stats)")
# aggregate -> (indicator, deflator, level, volume growth a quarter, seasonal pattern, inflation a quarter)
QNA = {"consumption": ("retail_sales", "cpi", 600.0, 0.006, (-0.04, 0.0, 0.01, 0.03), 0.007),
       "government": ("public_employment", "government_prices", 200.0, 0.004, (0.0, 0.0, 0.0, 0.0), 0.006),
       "investment": ("construction", "capital_prices", 220.0, 0.008, (-0.08, 0.03, 0.04, 0.01), 0.005),
       "exports": ("customs_exports", "export_prices", 300.0, 0.009, (-0.02, 0.01, 0.03, -0.02), 0.004),
       "imports": ("customs_imports", "import_prices", 320.0, 0.008, (-0.03, 0.01, 0.02, 0.0), 0.003)}


def qna() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The quarterly indicators and price indices, and the annual current-price values (to 2024)."""
    rng = np.random.default_rng(20261206)
    quarters = pd.period_range("2015Q1", "2025Q4", freq="Q")
    n = len(quarters)
    q = np.asarray(quarters.quarter) - 1
    indicators, annual = {}, {}
    for name, (indicator, deflator, level, growth, season, inflation) in QNA.items():
        volume = level / 4 * np.exp(np.cumsum(growth + rng.normal(0, 0.008, n)) + np.asarray(season)[q])
        price = 100 * np.exp(np.cumsum(inflation + rng.normal(0, 0.004, n)))
        value = volume * price / 100
        noise = np.exp(rng.normal(0, 0.01, n))  # the indicator does not move exactly as the aggregate
        if name == "government":  # a volume indicator: public employment, thousands
            indicators[indicator] = np.round(volume * noise * 2.0, 1)
        else:
            indicators[indicator] = np.round(value * noise * 1.3, 1)
        indicators[deflator] = np.round(price, 2)
        annual[name] = pd.Series(value, index=quarters.year).groupby(level=0).sum().round(1)
    years = pd.period_range("2015", "2024", freq="Y")
    annual_frame = pd.DataFrame({k: v.loc[2015:2024].to_numpy() for k, v in annual.items()}, index=years)
    return pd.DataFrame(indicators, index=quarters), annual_frame


def main() -> None:
    frame = quotes()
    variables = {"price": Variable(name="price", label="Price quote", units="currency units",
                                   source="simulated (pymetrix-official-stats example)"),
                 "stratum": Variable(name="stratum", label="Outlet stratum (urban or rural)")}
    data = Dataset.from_frame(frame, time="period", entity=["aggregate", "product"], freq="M", variables=variables,
                              meta=DatasetMeta(title="Simulated CPI price quotes (fictional country)", license=LICENSE,
                                               description=DESCRIPTION))
    data.write(str(OUT / "cpi_quotes_example.parquet"))
    table = pd.DataFrame(CLASSIFICATION, columns=["code", "label"])
    table.to_csv(OUT / "cpi_classification_example.csv", index=False)
    weights = pd.DataFrame({"code": list(WEIGHTS), "weight": list(WEIGHTS.values())})
    weights.to_csv(OUT / "cpi_weights_example.csv", index=False)
    # the same two tables as example datasets, for File -> Examples -> Load example data... and the Compile dialogs
    Dataset.from_frame(table, entity="code", variables={"label": Variable(name="label", label="Label")},
                       meta=DatasetMeta(title="Example CPI classification (fictional country)", license=LICENSE,
                                        description=CLASSIFICATION_DESCRIPTION)).write(str(OUT / "cpi_classification_example.parquet"))
    Dataset.from_frame(weights, entity="code", variables={"weight": Variable(name="weight", label="Expenditure weight, 2023",
                                                                             source="simulated household budget survey 2023")},
                       meta=DatasetMeta(title="Example CPI weights (fictional country, 2023)", license=LICENSE,
                                        description=WEIGHTS_DESCRIPTION)).write(str(OUT / "cpi_weights_example.parquet"))
    print(f"{len(frame)} quotes, {frame['product'].nunique()} products -> {OUT}")
    write_qna()


def write_qna() -> None:
    quarterly, yearly = qna()
    labels = {indicator: f"Indicator of {name}" for name, (indicator, *_) in QNA.items()}
    labels.update({deflator: f"Price index of {name}" for name, (_, deflator, *_) in QNA.items()})
    Dataset.from_frame(quarterly.rename_axis("time"), variables={k: Variable(name=k, label=v, source="simulated")
                                                                 for k, v in labels.items()},
                       meta=DatasetMeta(title="Simulated QNA indicators and price indices (fictional country)",
                                        license=LICENSE, description=QNA_DESCRIPTION)).write(str(OUT / "qna_quarterly_example.parquet"))
    Dataset.from_frame(yearly.rename_axis("time"), variables={k: Variable(name=k, label=f"{k.capitalize()}, current prices",
                                                                          units="currency units (millions)", source="simulated")
                                                              for k in QNA},
                       meta=DatasetMeta(title="Simulated annual national accounts (fictional country)", license=LICENSE,
                                        description=QNA_ANNUAL_DESCRIPTION)).write(str(OUT / "qna_annual_example.parquet"))
    print(f"QNA: {len(quarterly)} quarters, {len(yearly)} years -> {OUT}")


if __name__ == "__main__":
    main()
