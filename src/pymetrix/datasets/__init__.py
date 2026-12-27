"""Example datasets shipped with pymetrix, for teaching, documentation and tests.

    from pymetrix import Dataset
    data = Dataset.example("sample_macro")

They are installed with the package, so notebooks find them from any folder.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

from ..errors import NotFoundError

if TYPE_CHECKING:
    from ..data import Dataset

__all__ = ["available", "load", "path"]

_DESCRIPTIONS = {
    "sample_macro": "a simulated quarterly economy, 2000Q1-2024Q4: consumption c, investment i, "
                    "government spending g and output y = c + i + g",
    "sample_open_economy": "a small open economy simulated from the QPM template, 2000Q1-2024Q4: real GDP, the CPI and the "
                           "nominal exchange rate in 100*log, the policy rate, and the foreign output gap, CPI and interest rate",
    "sample_monthly": "monthly indicators of the same economy, 2000-01 to 2025-03, for nowcasting: industrial "
                      "production ip, retail sales retail, employment emp and a survey pmi, each with its publication lag",
    # cross sections and panels (scripts/make_examples.py builds them; each dataset's license says where it is from)
    "mroz": "married women's labour supply in 1975 (Mroz 1987), 753 women: hours, participation inlf, wages, education, "
            "children; Tobit, Heckman and probit examples",
    "card": "returns to schooling (Card 1995), 3,010 men: wage, educ and nearc4, growing up near a four-year college, as "
            "an instrument",
    "wage_panel": "young men's wages, 545 men, 1980-1987 (Vella and Verbeek 1998): lwage, union, experience; panel models",
    "jobtraining": "Michigan job-training grants, 157 firms, 1987-1989 (Holzer et al. 1993): scrap rates, grant receipt; "
                   "panel and difference-in-differences",
    "nile": "the annual flow of the Nile at Aswan, 1871-1970: the classic structural break, a fall from 1898",
    "randhie": "the RAND Health Insurance Experiment, 20,190 person-years: mdvis, doctor visits, and insurance terms; "
               "count models",
    "anes96": "the 1996 American National Election Study, 944 respondents: PID, party identification on a 0 to 6 scale; "
              "ordered and multinomial models",
    "grunfeld": "Grunfeld's investment data, 11 US firms, 1935-1954: invest, value and capital; panels and systems",
    "policy_panel": "simulated: 50 states, 2000-2019, half adopting a policy in 2010 with a true effect of 2.0; "
                    "difference-in-differences and event studies",
    "rd_sample": "simulated: 2,000 people with a score; those at or above 0 get a programme raising y by 1.5; "
                 "regression discontinuity",
    "synth_panel": "simulated: 20 regions, 1990-2015; region 1 adopts a policy in 2005 that lowers y by 3.0; "
                   "synthetic control",
    "crisis_panel": "simulated: 12 countries, 1990Q1-2019Q4, banking crises whose chance rises with the credit gap a year "
                    "before, and five candidate indicators (credit gap, debt service, house prices, reserves, a noise spread); "
                    "early-warning signals",
    "fci_panel": "simulated: 8 countries, 1995Q1-2024Q4, GDP growth and nine financial indicators in three groups (the price of "
                 "risk, leverage, external conditions), some starting late; tight conditions lower growth's lower quantiles "
                 "more than its median; financial conditions indices and growth at risk",
    "fci_monthly": "simulated: one economy, 2000-01 to 2024-12, ten financial indicators driven by one factor (three start late) "
                   "with industrial production growth and inflation; an NFCI-style dynamic factor index",
    "em_capital_flows": "gross capital inflows to and outflows from 56 emerging markets (the IMF's emerging market and middle-income "
                        "economies with complete quarterly inflows from 2014Q4), 2000Q1-2026Q2, "
                        "from the IMF's balance of payments (by direct, portfolio and other investment, and the SDR "
                        "allocations; US dollars), exactly as the IMF SDMX connector reads them; with em_gdp, the capital "
                        "inflows demo's data (scripts/make_em_capital_flows.py)",
    "em_gdp": "GDP in US dollars of the 56 emerging markets of em_capital_flows, 2000-2026, from the IMF's World Economic "
              "Outlook, exactly as the IMF SDMX connector reads it (scripts/make_em_capital_flows.py)",
    "weo_fiscal": "general government debt, revenue, expenditure, balances and GDP of Brazil, India, Italy, Japan and South "
                  "Africa, 2000-2031, from the IMF's World Economic Outlook (October 2026; projections from 2026), exactly "
                  "as the IMF SDMX connector reads it; the debt sustainability demo's data (scripts/make_weo_fiscal.py)",
    "us_activity": "five US monthly activity indicators from 1999 as published by 30 July 2025 (ALFRED): payroll employment "
                   "payems, industrial production indpro, retail sales rsafs, housing starts houst and real consumption "
                   "pcec96, exactly as the FRED connector reads them (public domain: BLS, Federal Reserve Board, Census, "
                   "BEA); with us_gdp and us_nowcast_vintages.csv, the GDP nowcast demo's data (scripts/make_us_nowcast.py)",
    "us_gdp": "US real GDP gdpc1, quarterly from 1999, as published by 30 July 2025 (ALFRED: 2025Q2 its advance estimate), "
              "exactly as the FRED connector reads it (public domain: BEA; scripts/make_us_nowcast.py)",
    "ca_quarterly": "Canada's real GDP (Statistics Canada v62305752, chained 2017 dollars) and US real GDP and the CBO's real "
                    "potential GDP (FRED GDPC1, GDPPOT), 1999Q1-2026Q3, exactly as the statcan and FRED connectors read them; "
                    "with ca_monthly and ca_daily, the QPM demo's data (scripts/make_ca_qpm.py)",
    "ca_monthly": "Canada's CPI and unemployment rate, seasonally adjusted (Statistics Canada v41690914, v2062815), the US "
                  "CPI and the effective federal "
                  "funds rate (FRED CPIAUCSL, FEDFUNDS), 1999-01 to 2026-09, exactly as the connectors read them "
                  "(scripts/make_ca_qpm.py)",
    "ca_daily": "the Bank of Canada's target for the overnight rate (Statistics Canada v39079) and Canadian dollars per US "
                "dollar (FRED DEXCAUS), business daily, 1999-01-01 to 2026-09-30, exactly as the connectors read them "
                "(scripts/make_ca_qpm.py)",
    "us_macro": "US quarterly macro data, 1960Q1-2026Q3, as published by 11 December 2026 (ALFRED): real consumption "
                "pcecc96, real disposable income dspic96, household net worth tnwbshno (nominal), the 3-month bill rate "
                "tb3ms, real GDP gdpc1, real investment gpdic1, the PCE price index pcepi, the federal funds rate "
                "fedfunds and CBO's real potential GDP gdppot; the monthly series averaged to quarters; exactly as the "
                "FRED connector reads them otherwise (public domain: BEA, Federal Reserve Board, CBO); the consumption "
                "demo's data (scripts/make_us_macro.py)",
}


def _plugins() -> dict[str, Any]:
    """Example datasets from plugins (``register("datasets", ExampleDataset(...))``), by name."""
    from ..extension import ExampleDataset
    from ..plugins import load, registry

    load("datasets")
    return {e.name: e.obj for e in registry("datasets").entries(available=True) if isinstance(e.obj, ExampleDataset)}


def available() -> dict[str, str]:
    """The example datasets and what they hold: pymetrix's, then plugins'."""
    out = dict(_DESCRIPTIONS)
    for name, ds in _plugins().items():
        out.setdefault(name, ds.description)
    return out


def path(name: str) -> Path:
    """Where an example dataset's Parquet file is installed. A plugin's ``ExampleDataset.path`` may be any path-like
    object: one that downloads the data on first use (the finance plugin's ``french``) fetches it here."""
    if name in _DESCRIPTIONS:
        return Path(__file__).with_name(f"{name}.parquet")
    extra = _plugins()
    if name not in extra:
        raise NotFoundError(f"no example dataset {name!r}; available: {', '.join(available())}")
    return Path(extra[name].path)


def load(name: str) -> Dataset:
    from ..data import Dataset
    from ..models.source_files import confined_to_project

    # an example is installed with pymetrix (or a plugin), not a file of the user's: read even while a project that is
    # not trusted is opened, which reads nothing outside it
    with confined_to_project(False):
        return Dataset.read(str(path(name)))
