# Four-sector framework example

A synthetic small open economy over 2026–2030, with real, fiscal, external and monetary sectors, a baseline, an
export stress and a closure in which domestic nonbanks make up what a 3 billion cap on bank financing leaves unfunded.
It is the reference for [the macroeconomic framework design](../../docs/design/macro-frameworks.md) and
[the model exchange specification](../../docs/design/model-exchange.md). Original code and synthetic data.

- `reference/`: the script (`forecast.py`), its tests (`reference_tests.py`), the synthetic history and the inputs,
  adjustments, forecasts and checks of each scenario, and `substitution_forecast.csv`.
- `verify.py`: an independent checker, standard library only. `python verify.py` checks the reference files;
  `python verify.py <folder>` checks a candidate's CSVs against them.
- `substitution.py`: makes `substitution_forecast.csv` from the stress case.
- `exchange/roundtrip.py`: the model exchange demonstration (tests X01–X04 and part of X05).

`forecast.py`, `substitution.py` and `exchange/roundtrip.py` need `Constraints` and reconcile's bounds and smoothing,
which reach main with the disaggregation pull requests #16–#18 (after 0.1.0a31); `verify.py` runs anywhere.
`tests/test_four_sector_reference.py` runs the checker on every CI run.
