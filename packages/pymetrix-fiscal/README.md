# pymetrix-fiscal

Fiscal analysis for [pymetrix](https://github.com/GeoffHeenan/pymetrix): the deterministic debt sustainability
analysis (DSA, phase 1) and cyclically adjusted and structural budget balances. Experimental, 0.1.0a4, on PyPI:

```bash
python -m pip install "pymetrix[fiscal]"
```

`"pymetrix[all]"` installs it too. In a clone of pymetrix: `python -m pip install -e packages/pymetrix-fiscal`.

It needs nothing beyond pymetrix's own dependencies.

## What it does

- **`DebtProfile`**: the debt ratio and its composition by year: the currency share, the short-term share and
  shares by creditor group. It also holds the drivers of debt and the data's provenance. Make one from an annual
  `Dataset` (`DebtProfile.from_data(data, "debt", growth="growth", ...)`) or from a file in the documented layout
  (`DebtProfile.read("country.csv")`).
- **`Assumptions`**: the projected drivers, each with its source and a note. They come from the same file's later
  years, a dataset, a forecast round, or the history's averages.
- **`DSA(profile, assumptions)`** has three verbs:
  - `project()`: the baseline, a `DebtPath`;
  - `decompose()`: the identity on history, with its residual (`DSA(profile).decompose()` needs no assumptions);
  - `stress(StressTests.ddt2021())`: the stress tests, a `StressTestResult`.
  - experimental: `simulate(paths, mapping={...}, financing=FinancingLimit(15.0))`: the identity over joint draws of
    the drivers (a pymetrix `Paths`, keyed by its draw IDs and weighted by its weights), a `DebtSimulation` with
    weighted fan quantiles, `breaches(metric, threshold)` (annual and any-year frequencies, first breach, conditional
    excess), a financing outcome by draw and year (met or unmet, with the gap; how the gap is closed is the caller's,
    and a cash `buffer` is an opt-in closure that adds "limit binding") and the failed draws and valid weight.
    With `structure=DebtStructure([...DebtBucket(...)], market_rates=...)` the interest rate, amortisation and
    foreign-currency share come from maturity buckets by currency, with their repricing dates, at drawn market rates.
  - experimental: `DSA(profile, assumptions, structure=DebtStructure(...))` puts the same buckets behind `project`,
    `stress` and `scenario`. An interest-rate stress then moves the market rate, which only new and repriced debt
    pay, and `DebtPath.structure` shows each bucket's debt by year.
- **Each `DebtPath`** has the debt ratio by year and two decompositions of each year's change, which add up exactly:
  - the SRDSF guidance note's Box 3: real interest rate, real growth, real exchange rate, relative inflation;
  - the 2013 MAC DSA guidance note's Figure 2: real interest rate, real growth, exchange rate.

  Both also show the primary deficit, other flows and the intra-year exchange-rate term. The path also gives gross
  financing needs and the debt-stabilising primary balance.
- **Stress tests**: the Debt Dynamics Tool's deterministic scenarios:
  - the historical scenario;
  - the constant primary balance;
  - shocks to the primary balance, growth, the interest rates and depreciation.

  You can add your own (`Shock`, `Custom`).
- **`cyclically_adjusted_balance(data, ...)`**: the cyclically adjusted balance, its cyclical part, the structural
  and structural primary balances and the fiscal stance (a `CyclicalAdjustment`), three ways:
  - `method="imf"`: aggregate elasticities of primary revenue and spending (1 and 0 by default), as the IMF's
    technical note (Fedelino, Ivanova and Horton 2009);
  - `method="oecd"`: an elasticity for each revenue category and unemployment spending, which you give;
  - `method="eu"`: the Commission's semi-elasticity, CAB = b - e x gap (Mourre, Astarita and Princen 2014; their
    2014 values by country as `"ec2014:XX"`).

  The output gap is a series, or comes from real GDP with potential output or a trend filter (HP, Hamilton).
- **In the app**: the Fiscal menu (Debt profile…, Debt history…, Debt sustainability…, Stress tests…, Cyclically
  adjusted balance…), a Fiscal workspace and a `dsa_brief` report template. Each result has its views, among them Debt path,
  Decomposition, Gross financing needs, Stress tests, Heat map, Identity check, Assumptions, Balance, Components,
  Fiscal stance, Elasticities and Provenance.

```python
from pymetrix_fiscal import DSA, Assumptions, DebtProfile, StressTests, layout

path = layout.example_file()                    # a fictional country, in the documented layout
dsa = DSA(DebtProfile.read(path), Assumptions.read(path))
baseline = dsa.project()
baseline.decomposition()                        # each year's change, by component
dsa.stress(StressTests.ddt2021()).summary()

from pymetrix import Dataset
from pymetrix_fiscal import cyclically_adjusted_balance

cab = cyclically_adjusted_balance(Dataset.example("cab_example"), revenue="revenue", expenditure="expenditure",
                                  interest="interest", one_offs="one_offs", gap="output_gap")
cab.summary()                                   # the balance, its cyclical part, the CAB, the structural balance
```

## The demo

`pymetrix.demo("debt_sustainability")` (File → Examples → Open demo project… in the app) runs all of it on public data: the IMF
World Economic Outlook for Brazil, India, Italy, Japan and South Africa, 2000-2031, from a snapshot installed with
pymetrix (`Dataset.example("weo_fiscal")`, the October 2026 WEO, read on 2026-12-12), or live from the IMF with
`live=True` (and `countries=[...]` for others). For each country it decomposes the debt's history, projects the
WEO's baseline with each assumption's source, runs the Debt Dynamics Tool's stress tests and computes the cyclically
adjusted balance, every step one of the dialogs above, so its script and a saved project reproduce it. The WEO gives
no amortisation, short-term debt or foreign-currency share, so the financing needs are shown as partial and the
exchange rate shock as not evaluated; a scenario for South Africa (growth a point lower in 2027, the WEO's other flows
held) shows a stress against the baseline's flows.

## PyMetrix's implementation

The methods follow the published guidance:
- the IMF's Debt Dynamics Tool manual (Acosta-Ormaechea and Martinez 2021);
- the SRDSF staff guidance note (2022);
- the 2013 MAC DSA staff guidance note.

The cyclical adjustment follows:
- the IMF's technical note *Computing Cyclically Adjusted Balances and Automatic Stabilizers* (Fedelino, Ivanova
  and Horton 2009, TNM 09/05);
- the European Commission's *Adjusting the budget balance for the business cycle: the EU methodology* (Mourre,
  Astarita and Princen 2014, Economic Papers 536).

They are reimplemented from those documents. Nothing is taken from the institutions' Excel templates. Every result
is labelled as PyMetrix's implementation and is not an IMF, World Bank, OECD or European Commission product. The
plugin ships no institutional data besides the Commission's published 2014 semi-elasticities (its Table 4.1). No
OECD elasticities are shipped: they could not be checked against the OECD's papers. Its examples are simulated.

## The data layout

`docs/data-layout.md` in this folder describes the layout. `pymetrix_fiscal.layout.layout_table()` lists the same
columns, and `pymetrix_fiscal.layout.example_file()` is an example file.

## Checks

The tests check:
- small examples worked by hand, and the special cases' closed forms;
- that the decompositions add up (1e-12);
- an independent calculation in levels (1e-12);
- the Debt Dynamics Tool manual's own example, to its printed decimals (its p. 15 inputs and p. 22 outputs);
- each stress test, input by input, against the history's moments;
- the IMF technical note's five worked examples (its Tables 1-5), both scalings, to their printed decimals;
- that the balance is its cyclical part plus the cyclically adjusted balance, and the limits (zero elasticities, a
  zero gap);
- the gaps from real GDP against pymetrix's own HP and Hamilton filters.

pymetrix's `docs/validation.md` has the details.

## Next

The LIC DSF (2018 guidance note) module comes next (phase 3a), then the stochastic DSA with fan charts (phase 2);
see pymetrix's `docs/design/debt-sustainability.md`. A structural primary balance path is not yet an input of the
DSA's assumptions (pymetrix's `docs/known-gaps.md`).

BSD-3-Clause, like pymetrix.
