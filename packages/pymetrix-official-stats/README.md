# pymetrix-official-stats

Official statistics production for [pymetrix](https://github.com/GeoffHeenan/pymetrix): compiling a consumer price
index (CPI) and quarterly national accounts (QNA), with every step recorded. Experimental, 0.1.0a2, on PyPI:

```bash
python -m pip install "pymetrix[official-stats]"
```

It is not yet in `"pymetrix[all]"`. In a clone of pymetrix: `python -m pip install -e packages/pymetrix-official-stats`.

It needs nothing beyond pymetrix's own dependencies. The SDMX output below needs the optional extra
`"pymetrix-official-stats[sdmx]"`, which brings pysdmx.

It covers phases 1 and 2 of the plugin's
[design note](https://github.com/GeoffHeenan/pymetrix/blob/main/docs/design/official-statistics.md): the CPI compilation engine and the QNA compilation round, each as a Python API and in the app's Compile
menu. Supply and use balancing and survey weighting come later.

## What it does

- **`Classification`**: a tree of codes with labels and levels, such as COICOP 2018 or a national variant. Read it
  from a table (`Classification.read("coicop.csv")`). Without a parent column, each code's parent is the longest
  other code it starts with. Its leaves are the elementary aggregates.
- **`WeightSet`**: weights by code, with the weight reference period and the source (a household budget survey).
  `weights.price_updated(prices, to="2024-12")` price-updates them to the price reference period for a Lowe index, as
  the CPI Manual's Table 9.2 does, and records the period it updated to.
- **`ElementaryAggregate`**: how one elementary aggregate's index is computed:
  - the formula: `jevons`, `dutot`, `carli`, `laspeyres` or `geometric_laspeyres` (the last two weight the products);
  - direct, or chained month to month;
  - strata (such as urban and rural outlets) with their weights;
  - missing prices: imputed by the change of the other prices in the class (`class-mean`) or the whole aggregate
    (`overall-mean`), carried forward, or left out (`exclude`), with a limit on how long an imputed price is used;
  - an aggregate with no prices at all in a month: moved by the level above (`higher-level`), carried, or refused;
  - replacements (`quality=`): a `QualityAdjustment` links a replacement product in when the product it replaces
    (named in the quotes' `replaces` column) is gone for good: implicitly by the `overlap` (the default; without an
    overlap price, `bridged-overlap`), `bridged-overlap`, `class-mean`, `comparable` or `link-to-show-no-change`, or
    explicitly by `option-cost`, `quantity` (a `size` column) or `hedonic` (a fitted pymetrix equation of log price on
    characteristics, its coefficients, or one fitted on the quotes), as in the CPI Manual's chapter 6 and Tables
    8.6-8.8. `PriceIndex.replacements()` counts them by aggregate and method.
- **`PriceIndexSpec`**: the classification, the elementary aggregates, the higher-level aggregation (Lowe, Young or
  geometric), the link month, the price and index reference periods, and a **rule set**:
  - `rules="cpi-manual-2020"` refuses the chained Carli, and carrying prices forward except for regulated prices;
  - `rules="hicp-2024"` refuses Carli (direct or chained) and the weighted arithmetic form, estimated prices for more
    than two months (except for seasonal items), carrying prices forward for seasonal items, a link month other than
    December, and geometric aggregation.

  Each refusal cites the Manual's page. The result records which standard was claimed.
- **`price_index(spec, prices, weights)`** compiles the index from price quotes (columns period, aggregate, product,
  price, and optionally stratum and weight), or from elementary indices (`elementary=`). It returns a `PriceIndex`:
  - `levels` and `table(level=1)`: the index of every code by period;
  - `weights_used`: the weights after price-updating;
  - `imputed()`: how many prices were imputed, by aggregate and method;
  - `contributions(period, over=12)`: contributions to the all-items change, which add up to it;
  - `link(new, at="2025-12")`: a series on new weights chained on;
  - `summary()`, `to_frame()` and `provenance`.

```python
from pymetrix_official_stats import ElementaryAggregate, PriceIndexSpec, price_index
from pymetrix_official_stats.datasets import example_classification, example_quotes, example_weights

coicop = example_classification()       # a fictional country's small CPI (simulated)
spec = PriceIndexSpec(coicop, default=ElementaryAggregate(formula="jevons"), aggregation="young",
                      link_month=12, index_reference="2025", rules="cpi-manual-2020")
cpi = price_index(spec, example_quotes(), example_weights())
cpi.table(level=1)                      # the two divisions and all items
cpi.contributions("2026-11", over=12)   # contributions to 12-month inflation
cpi.imputed()                           # counts, never prices
```

## Quarterly national accounts

- **`QNARound`**: what a round does with each aggregate (`QNAAggregate`): its quarterly indicator, annual benchmark
  and deflator columns, the benchmarking method (proportional Denton by default; Chow-Lin, Fernández, Litterman, or
  `none`), whether the indicator moves like the value or the volume, a seasonal-adjustment method (`stl`,
  `classical`; `x13` and `tramoseats` with pymetrix-seasonal), the totals it adds into and its sign (imports
  subtract). Also: chain-linking by the `annual-overlap` (the quarters add up to the year) or the
  `one-quarter-overlap`, the reference year, deflators as continuous price indices or on the previous year's average
  = 100, and totals adjusted `direct`ly, `indirect`ly (from their adjusted components) or `both`.
- **`compile_qna(round, annual, indicators, deflators, release=, flash=)`** benchmarks each indicator with pymetrix's
  `TemporalDisaggregation`, deflates, chain-links with `chain_link`, adds up the totals and seasonally adjusts with
  `Dataset.seasonal_adjust`. It returns a `QNAResult`:
  - `current`, `volume` and `deflator`: every aggregate and total by quarter (`levels()` for the totals side by side);
  - `discrepancy`: the chain-linked components' sum less the chain-linked total (they do not add up);
  - `contributions(total, over=1)`: contributions to the volume change that add up to it (annual overlap);
  - `growth()`, `annual()`, `benchmarks`, `bi_ratios`, `previous_year_prices()`;
  - `adjusted`, `direct_indirect(total)` and `residual_seasonality()` (an F test of quarter dummies on the changes);
  - a flash round (`flash=True`) extrapolates an indicator's missing last quarter at its growth of the year before.
- **`qna_revisions(rounds)`**: the revisions triangle of successive rounds (or of published figures, `{release date:
  series}`), a pymetrix `VintageTable`; `triangle()`, `revisions()`, `indicators()` (mean revision, mean absolute
  revision, standard deviation and range of the second estimate, the estimate a year later and the latest against the
  first), `flash()` and `analysis()` (pymetrix's `revision_analysis`).

```python
from pymetrix import Dataset
from pymetrix_official_stats import compile_qna, qna_revisions
from pymetrix_official_stats.datasets import example_qna_round

annual, quarterly = Dataset.example("qna_annual_example"), Dataset.example("qna_quarterly_example")  # simulated
qna = compile_qna(example_qna_round(), annual, quarterly, release="2026-02-15")
qna.levels()                    # GDP at current prices, its chain-linked volume and deflator
qna.contributions("GDP")        # contributions to the quarterly change, adding up to it
qna.direct_indirect("GDP")      # GDP adjusted directly and indirectly
```

In the app: Compile → QNA round…, QNA compilation… and QNA revisions…, with a QNA release report template.

**The expenditure side, reconciled with GDP.** Components estimated one by one rarely add up to an independent
quarterly GDP (from the production side). Reconcile them at current prices, each with its own fit's uncertainty, and
chain-link afterwards: chain-linked volumes do not add up, and pymetrix refuses an identity that adds them.

```python
from pymetrix import Constraints, TemporalDisaggregation, reconcile, with_chain_linked

fits = {c: TemporalDisaggregation(f"{c} ~ {i}", rho=0.75).fit(annual, quarterly)
        for c, i in {"consumption": "retail_sales", "government": "public_employment", "investment": "construction",
                     "exports": "customs_exports", "imports": "customs_imports"}.items()}
q = quarterly.with_series(**{c: f.series for c, f in fits.items()}, gdp=production_side_gdp)
c = Constraints.from_identities(q, "gdp = consumption + government + investment + exports - imports")
rec = reconcile(q, constraints=c, fixed="gdp", covariance=fits)   # annual values kept; most uncertain quarters move most
rec.draws(500, seed=1)                                              # histories that all add up
```

`tests/test_officialstats_expenditure_gdp.py` runs it on the simulated example (components move by under 3% a
quarter, every annual value holds), then chain-links the result and shows the discrepancy.

## SDMX output

`pymetrix_official_stats.sdmx`, with the `[sdmx]` extra (pysdmx, the BIS's Apache-2.0 SDMX library), takes the
office's own SDMX data structure and code lists from a structure message, turns a compiled index into SDMX's long
form, checks it against the structure, and writes it as SDMX-CSV or SDMX-ML for transmission. Core pymetrix reads
SDMX but writes none.

```python
from pymetrix_official_stats.sdmx import read_structure, sdmx_frame, validate, write_sdmx

dsd = read_structure("DF_CPI.xml")              # SDMX-ML or SDMX-JSON, with the code lists
frame = sdmx_frame(cpi, dsd, code_dimension="COMMODITY",
                   fixed={"FREQ": "M", "GEO_PICT": "FJ", "INDICATOR": "IDX"}, attributes={"UNIT_MEASURE": "INDEX"})
print(validate(frame, dsd))                     # codes not in their lists, empty dimensions, bad periods, duplicates
write_sdmx(frame, dsd, "cpi.xml", format="ml", sender="FJ_BOS")   # or "csv", "csv2", "ml-generic", "ml3"
```

In the app, Compile → Write SDMX… does the same from a dialog: the compiled index, the structure message, the code
dimension and the other dimensions' values (`FREQ=M, GEO_PICT=FJ, INDICATOR=IDX`), codes recoded (`all=_T`), the
format and the file. It lists each problem the check finds and writes nothing until they are fixed, and records the
step as `write_sdmx_file(...)`; a saved project keeps the step but does not write the file on opening until it is
run. Without the `[sdmx]` extra the dialog says how to install it. See `docs/design/pysdmx-trial.md` in the
repository.

## Validation

The tests check the numbers against the worked examples of the ILO/IMF *Consumer Price Index Manual: Concepts and
Methods* (2020), to the digits printed: chapter 8's Tables 8.1 to 8.5B (Jevons, Dutot and Carli, direct and chained,
with complete, missing and imputed prices), 8.9 (a weighted elementary index), 8.10 and 8.11 (aggregation), and
chapter 9's Tables 9.1 (a chain index), 9.2 (price-updating), 9.4 (Lowe and Young), 9.5 (linking factors) and 9.11
(contributions). The transcribed tables are in the package's `tests/fixtures`, each with its page. Property tests
check time reversal, Carli's upward drift, aggregation consistency and that contributions add up.

The QNA round is checked through `compile_qna` and `qna_revisions` against the IMF *Quarterly National Accounts
Manual* (2017), to the decimals printed: Example 6.2 (proportional Denton, p. 95: the sixteen quarters, the BI ratios
and the extrapolated year), Examples 8.6 and 8.7 (annual-overlap and one-quarter-overlap chain-linking, pp. 187-190,
from Example 8.2's current prices and price indices: chain indices, chain volumes and discrepancies, quarterly and
annual) and Examples 12.1 and 12.2 (the real-time database and its revisions indicators, pp. 260-261); and a synthetic
round against the Manual's chain-linking formulas computed by hand.

## Confidentiality

Price quotes identify outlets. A result and its provenance record which aggregates, formulas, weights and periods
were used, and how many prices were matched and imputed by which method. They never record a price, a product or an
outlet. Messages name aggregates and counts only.

## Licence and status

BSD-3-Clause. The methods follow the CPI Manual (2020), Eurostat's HICP Methodological Manual (2024) and the IMF's QNA
Manual (2017), reimplemented here. Results are PyMetrix's implementation, not an ILO, IMF or Eurostat product.
