# Third-party notices

pymetrix's own code, documentation and simulated data are under the BSD-3-Clause licence in [`LICENSE`](LICENSE).
This page lists the material from elsewhere that the repository and its packages bundle, or download when asked,
with where it comes from and the terms it is under. Each bundled dataset also records its source in its own
metadata (`Dataset.example(name).meta.license`).
The finance, seasonal and heterogeneous-agent plugins ship their own `THIRD-PARTY-NOTICES.md` with the parts of this
page that concern them, in their sdists and wheels.

## Bundled datasets

### From Wooldridge's textbook data, via linearmodels (NCSA licence)

`src/pymetrix/datasets/`: `mroz`, `card`, `jobtraining` and `wage_panel`.

From the data sets of J. M. Wooldridge, *Econometric Analysis of Cross Section and Panel Data*, as redistributed by
the [linearmodels](https://github.com/bashtage/linearmodels) package (version 7.1 when built), under its University
of Illinois/NCSA Open Source Licence. The original studies are cited in each dataset's description: Mroz (1987);
Card (1995); Holzer, Block, Cheatham and Knott (1993); Vella and Verbeek (1998). linearmodels' licence asks that
redistributions reproduce its notice:

> Copyright (c) 2017 Kevin Sheppard. All rights reserved.
>
> Developed by: Kevin Sheppard (kevin.sheppard@economics.ox.ac.uk, kevin.k.sheppard@gmail.com)
> <http://www.kevinsheppard.com>
>
> Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
> documentation files (the "Software"), to deal with the Software without restriction, including without limitation
> the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to
> permit persons to whom the Software is furnished to do so, subject to the following conditions:
>
> - Redistributions of source code must retain the above copyright notice, this list of conditions and the following
>   disclaimers.
> - Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the
>   following disclaimers in the documentation and/or other materials provided with the distribution.
> - Neither the name of Kevin Sheppard, nor the names of other contributors may be used to endorse or promote
>   products derived from this Software without specific prior written permission.
>
> THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO
> THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
> CONTRIBUTORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF
> CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
> WITH THE SOFTWARE.

### From statsmodels (public domain)

`src/pymetrix/datasets/`: `anes96`, `grunfeld`, `nile` and `randhie`.

From the datasets of [statsmodels](https://www.statsmodels.org/) (BSD-3-Clause), each of which statsmodels marks as
public domain: the American National Election Study, 1996 (ANES); Grunfeld's investment data, as recreated by
Kleiber and Zeileis; the annual flow of the Nile at Aswan, 1871-1970 (Cobb 1978); and the RAND Health Insurance
Experiment.

### US Treasury yields (Federal Reserve H.15, via FRED)

`packages/pymetrix-finance/src/pymetrix_finance/datasets/treasury_yields.parquet`.

Constant-maturity Treasury yields, monthly, 1982-2026, from the Board of Governors of the Federal Reserve System's
H.15 release, retrieved through [FRED](https://fred.stlouisfed.org/), Federal Reserve Bank of St. Louis. The H.15
series are the Board's and in the public domain under its [website terms](https://www.federalreserve.gov/disclaimer.htm)
("may be copied and distributed without permission"; the Board is cited as the source); FRED is credited as the
source it was retrieved from.
The Treasury yield curve demo (`pymetrix.demo("treasury_curve")`) is built on this snapshot; with `live=True` it
reads the same ten FRED series (GS3M to GS30) again. Its chart of the spread marks the NBER's recession dates
(National Bureau of Economic Research, Business Cycle Dating Committee), facts stated with the NBER as the source.

### The replication gallery's data extracts

`examples/replications/data/` (not in the installed package), each made by the `make_*.py` script beside it, whose
docstring gives its source:

- `hamilton_gnp.csv`: Hamilton's (1989) growth of US real GNP, from statsmodels' test suite (BSD-3-Clause, whose
  notice is above); the GNP figures are the US Bureau of Economic Analysis's, in the public domain.
- `danish_money.csv`: Johansen and Juselius's (1990) Danish money-demand data, from statsmodels' datasets, which mark
  it public domain.
- `engel.csv`: Engel's (1857) Belgian household budgets (income and food expenditure, 235 households), from
  statsmodels' datasets, which mark it public domain.
- `gsw_yield_curve.csv`: ten days of the Federal Reserve Board's US Treasury yield curve (Gürkaynak, Sack and Wright
  2007; feds200628.csv), public domain under the Board's [website terms](https://www.federalreserve.gov/disclaimer.htm),
  the Board cited as the source; a staff research product, not an official statistical release.
- `fed_rules_2018_inputs.csv`: core PCE prices, real GDP (BEA) and real potential GDP (Congressional Budget Office),
  ALFRED's vintage of 24 January 2018, Federal Reserve Bank of St. Louis; US government works in the public domain.
- `fed_policy_rules_2018.csv`: the Board's published policy-rule prescriptions (Policy Rules and How Policymakers Use
  Them, 2018, Figure 1), public domain under the Board's website terms.

The Smets and Wouters (2007) replication files (Johannes Pfeifer's DSGE_mod, GPL) are not included: the notebook that
uses them downloads them.

### US macroeconomic data (BEA, Federal Reserve Board, CBO, via FRED)

`src/pymetrix/datasets/us_macro.parquet`.

Nine quarterly series, 1960Q1-2026Q3, as published on 11 December 2026 (ALFRED's vintage), retrieved through
[FRED](https://fred.stlouisfed.org/), Federal Reserve Bank of St. Louis, by `scripts/make_us_macro.py`: real
consumption, real disposable income, real GDP, real investment and the PCE price index (US Bureau of Economic
Analysis); household net worth (Board of Governors of the Federal Reserve System, Financial Accounts Z.1); the
3-month Treasury bill and effective federal funds rates (the Board, H.15); real potential GDP (Congressional Budget
Office). Works of the US federal government, in the public domain (FRED: "Public Domain: Citation Requested"); the
agencies and FRED are cited as the sources. Not endorsed by them.

### US activity and GDP, with their release vintages (BEA, BLS, Federal Reserve Board, Census Bureau, via FRED and ALFRED)

`src/pymetrix/datasets/us_activity.parquet`, `us_gdp.parquet` and `us_nowcast_vintages.csv`.

Payroll employment (US Bureau of Labor Statistics), industrial production (Board of Governors of the Federal Reserve
System), retail sales and housing starts (US Census Bureau; housing starts with the US Department of Housing and Urban
Development), real consumption and real GDP (US Bureau of Economic Analysis), monthly or quarterly from 1999 as
published by 30 July 2025, with each series' earlier releases, retrieved through [FRED](https://fred.stlouisfed.org/)
and [ALFRED](https://alfred.stlouisfed.org/), Federal Reserve Bank of St. Louis, by `scripts/make_us_nowcast.py`.
Works of the US federal government, in the public domain (FRED: "Public Domain: Citation Requested"); the agencies
and FRED/ALFRED are cited as the sources. Not endorsed by them.

### Canada and US data for the QPM demo (Statistics Canada; BEA, BLS, CBO, Federal Reserve Board via FRED)

`src/pymetrix/datasets/ca_quarterly.parquet`, `ca_monthly.parquet` and `ca_daily.parquet`.

Canada's real GDP, CPI, unemployment rate and the Bank of Canada's target for the overnight rate, from
[Statistics Canada](https://www.statcan.gc.ca/), under the [Statistics Canada Open
Licence](https://www.statcan.gc.ca/en/terms-conditions/open-licence); and US real GDP, the CBO's real potential GDP, the US CPI,
the effective federal funds rate and the Canadian dollar exchange rate, retrieved through
[FRED](https://fred.stlouisfed.org/), Federal Reserve Bank of St. Louis (works of the US federal government, in the
public domain; FRED: "Public Domain: Citation Requested"). 1999 to 2026, by `scripts/make_ca_qpm.py`. Statistics
Canada, the US agencies and FRED are cited as the sources. Not endorsed by them.

### IMF balance of payments and World Economic Outlook data

`src/pymetrix/datasets/em_capital_flows.parquet`, `em_gdp.parquet` and `weo_fiscal.parquet`.

Gross capital flows of 56 emerging markets from the International Monetary Fund's Balance of Payments and
International Investment Position Statistics, and GDP and general government fiscal data from its World Economic
Outlook database (October 2026), retrieved from [data.imf.org](https://data.imf.org/) by
`scripts/make_em_capital_flows.py` and `scripts/make_weo_fiscal.py`. Redistributed under the IMF's [terms for
data](https://www.imf.org/en/About/copyright-and-terms) (users may download, extract, copy, publish and distribute
data with attribution; the changes are stated in each dataset's description). Not endorsed by the IMF. For commercial
reuse of IMF data, the IMF asks users to request permission.

### Simulated datasets (BSD-3-Clause)

Every other bundled dataset is simulated by pymetrix and is under pymetrix's own licence: `sample_macro`,
`sample_monthly`, `sample_open_economy`, `crisis_panel`, `policy_panel`, `rd_sample` and `synth_panel` in
`src/pymetrix/datasets/` (and the copies of the
first two in `examples/`), and `event_returns`, `intraday_returns`, `option_chain` and `yield_curves` in the finance
plugin.

## Test fixtures

These are in `tests/` only; they are not part of the `pymetrix` sdist or wheel.

- **FRB/US excerpts** (`tests/fixtures/eviews/frbus_excerpt.xml`, `frbus_longbase_excerpt.csv`): six variables
  trimmed from `model.xml` and `LONGBASE.TXT` in the Federal Reserve Board's public
  [FRB/US model packages](https://www.federalreserve.gov/econres/us-models-package.htm). Source: Board of Governors
  of the Federal Reserve System. Terms: the Board's [website terms](https://www.federalreserve.gov/disclaimer.htm)
  state that, unless otherwise indicated, information on its website "is in the public domain and may be copied and
  distributed without permission", and ask users to cite the Board as the source; the packages carry no other
  licence statement (checked 20 November 2026). The Board's disclaimer for the FRB/US model also applies: the model
  is provided "as is", and users may not present it, used or modified, as official government material. The
  excerpts, trimmed by pymetrix, are attributed in their headers and are not official government material. The full
  packages are not shipped: the [FRB/US tutorial](docs/tutorials/frbus.md) asks readers to download them. The
  figures in `docs/tutorials/frbus/` are pymetrix's charts of its own simulations of the Fed's model.
- **Reference values from statsmodels' test suite** (`tests/fixtures/reference/`): certified and published values
  transcribed from statsmodels' test results (BSD-3-Clause): the NIST StRD Longley data and certified values (NIST,
  public domain), gretl's exact ML ARMA estimates and JMulTi's VAR estimates on statsmodels' data.
- **Values recorded from QuantEcon.py** (`tests/fixtures/reference/quantecon_inequality.json`): the output of
  QuantEcon.py 0.13.1 (BSD-3-Clause; Copyright © QuantEcon) for samples and matrices written by pymetrix, made by
  `quantecon_inequality.py` beside it, to check pymetrix's own implementation; no QuantEcon code is copied.
- **Values recorded from QuantEcon.py** (`tests/fixtures/reference/quantecon_markov.json`): the output of
  QuantEcon.py 0.13.1 (BSD-3-Clause; Copyright © QuantEcon) for Markov-chain inputs written by pymetrix, made by
  `quantecon_markov.py` beside it, to check pymetrix's own implementation; no QuantEcon code is copied. The finite
  Markov chains lecture's example matrices are reused as inputs.
- **Recorded data-connector responses** (`tests/fixtures/connectors/`, including `search/`): short responses
  recorded from each provider's public interface so that the connector tests need no network, each attributed here
  to its source. Federal Reserve Bank of St. Louis, FRED (`fred_*`; the series GDPC1, from the US Bureau of Economic
  Analysis, and UNRATE, from the US Bureau of Labor Statistics, are US government works in the public domain); the
  World Bank (`wb_*`; World Bank Open Data, CC BY 4.0); the International Monetary Fund (`imf_*`; "Source:
  International Monetary Fund", reused under its terms for data, which ask for that attribution); the European
  Central Bank (`ecb_*`; "Source: ECB statistics", free reuse with the source acknowledged); Eurostat (`estat_*`;
  "Source: Eurostat", reuse with acknowledgement under Commission Decision 2011/833/EU); the Bank for International
  Settlements (`bis_*`; "Source: BIS", whose terms permit reproducing its statistics with the BIS cited). The
  `sdmx_*` files are pymetrix's own error and structure cases.
- **Dynare reference output** (`tests/fixtures/dynare-*.json`, `tests/fixtures/sw2007-points.json`): numbers only, produced by running Dynare (GPL) on
  pymetrix's own `.mod` files (`tests/fixtures/dynare/`), on Dynare's fs2000 example and on Smets and Wouters (2007)
  from Johannes Pfeifer's DSGE_mod collection. No Dynare code, model file or data is in the repository: the
  `dynare-reference` workflow fetches them when it runs.

Not in the repository: J.-L. Brillet's *Structural Econometric Modelling: Methodology and Tools with Applications
under EViews* is its author's copyright, so the tests that read the book's EViews programs
(`tests/test_eviews_syntax.py`) read the reader's own copies from the folder named by `PYMETRIX_BRILLET`, and skip
without it.

## Code adapted from elsewhere

- **sequence-jacobian's Krusell-Smith notebook** (`pymetrix-ha`, `packages/pymetrix-ha/src/pymetrix_ha/examples/_krusell_smith.py`):
  the example's blocks are adapted from the notebook (`notebooks/krusell_smith.ipynb`, commit eb4ac4c), under the MIT
  licence, "Copyright (c) 2022 Sequence-Jacobian Team"; the plugin's `THIRD-PARTY-NOTICES.md` reproduces the licence.
  sequence-jacobian itself is a dependency installed from PyPI, not shipped.

## Documentation site

- **Mermaid** 11.17.2 (`docs/assets/javascripts/mermaid-11.17.2.min.js`, from the npm package `mermaid`, checked
  against its published SHA-512): draws the class diagrams of the documentation site's "API by object" pages, served
  from the site itself. MIT licence, "Copyright (c) 2014 - 2022 Knut Sveidqvist". It is in the repository for
  building the site only, not in any pymetrix package.
- **MathJax** 3.2.2 (`docs/assets/javascripts/mathjax-3.2.2-tex-svg.js`, the `es5/tex-svg.js` build from the npm
  package `mathjax`, checked against its published SHA-512): typesets the formulas on the documentation site's pages
  (the teaching labs), served from the site itself. Apache License 2.0; the package names the MathJax Consortium as
  its maintainers. It is in the repository for building the site only, not in any pymetrix package.

## Downloaded at run time, not shipped

- **Fama-French factors and portfolios** (`pymetrix-finance`, `Dataset.example("french")`): monthly factor and
  portfolio returns, January 1949 to March 2017, from the
  [Kenneth R. French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html). The
  library's files are marked "Copyright Eugene F. Fama and Kenneth R. French" and the library states no licence to
  redistribute them (checked 20 November 2026), so no package ships them: the first load downloads five of the
  library's CSV files and keeps the dataset in the user's cache (`~/.pymetrix/cache/datasets/french.parquet`). The
  data remain Eugene F. Fama's and Kenneth R. French's; the dataset's `meta.license` says so.
- **JDemetra+** (`pymetrix-seasonal`): `pymetrix_seasonal.jdemetra.install()` downloads JDemetra+'s jars
  (`eu.europa.ec.joinup.sat:jdplus-*`, version 3.9.0) from Maven Central, under the
  [European Union Public Licence (EUPL) 1.2](https://interoperable-europe.ec.europa.eu/collection/eupl/eupl-text-eupl-12),
  together with `protobuf-java` (Google, BSD-3-Clause). Each jar is checked against a recorded SHA-1. None of them is
  in the repository or in any pymetrix package.
- **Data connectors** (FRED, the World Bank, SDMX providers) fetch data only when asked; the data are under their
  providers' terms.
