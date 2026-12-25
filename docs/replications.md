# Replication gallery

Well-known published results reproduced end to end with pymetrix: the paper's data, the method as the paper runs it,
and a table of the published value, pymetrix's value and the difference. Each has a notebook in
[examples/replications](../examples/replications/README.md) and a test, `tests/test_replication_<name>.py`, that
asserts the same numbers within a stated tolerance on every change, offline. The tests are also rows of the
[validation register](reference/validation-register.md).

A result that does not match is recorded as a documented difference, with its cause, rather than tuned away.

| Paper | Method in pymetrix | Data | Match | Notebook |
| --- | --- | --- | --- | --- |
| Hamilton (1989), Markov-switching model of US GNP | `MarkovSwitching(ar=4)`, the mean switching | Hamilton's GNP series (statsmodels' copy; BEA, public domain), in the repository | Table I within 0.0012 (a unit or so in the last printed decimal); Hansen's (1992) re-estimate, log likelihood included, to every printed digit | [hamilton_1989](../examples/replications/hamilton_1989.ipynb) |
| Durbin and Koopman (2012), the Nile local level model | `UnobservedComponents(trend="local level")` | The Nile flow (`Dataset.example("nile")`, public domain) | Both variances within a unit and 0.2 of the printed values (15099, 1469.1): the likelihood is flat there, under 1e-9 apart | [durbin_koopman_nile](../examples/replications/durbin_koopman_nile.ipynb) |
| Gürkaynak, Sack and Wright (2007), the Fed's Treasury yield curve | finance plugin's `yield_curve(model="svensson")` | Ten days of the Board's published curve (public domain), in the repository | Zero-coupon yields, forwards and par yields within 0.00005 (rounding) on all ten days; parameters back from the yields within 0.001 where the two decays differ | [gsw_2007](../examples/replications/gsw_2007.ipynb) |
| Federal Reserve Board (2018), Taylor-type policy rules | `policy_rules`, with a custom first-difference rule | ALFRED's vintage of 24 January 2018 (BEA, CBO; public domain), in the repository | First-difference rule within 0.01 (rounding) in all 70 quarters; balanced approach within 0.01 in 70 of 71, **documented difference** of 0.022 in 2017Q3 (the Board's gap for that quarter is older than the vintage). r* (Blue Chip, proprietary) is backed out of the Taylor column | [fed_policy_rules_2018](../examples/replications/fed_policy_rules_2018.ipynb) |
| Card (1995), college proximity as an instrument | `IV(endog=["educ"], instruments=["nearc4"])`, `OLS()` | Card's NLS men (`Dataset.example("card")`, NCSA licence) | Wooldridge's Example 15.4 to the printed three decimals; R's output to seven | [card_1995](../examples/replications/card_1995.ipynb) |
| Zellner (1962), seemingly unrelated regressions | `System(...).fit(method=SUR())`, `OLS()` | Grunfeld's data, General Electric and Westinghouse (`Dataset.example("grunfeld")`, public domain) | All 24 coefficients and standard errors in Theil's (1971) tables to the printed four decimals | [zellner_1962](../examples/replications/zellner_1962.ipynb) |
| Johansen and Juselius (1990), Danish money demand | `VECM(deterministic="ci", seasons=4)`, `johansen(..., seasons=4, restricted_constant=True)` | The Danish data (statsmodels' copy, public domain), in the repository | Eigenvalues to four decimals, the cointegrating vector within 0.001, the trace statistics within 0.015 of those the published eigenvalues imply (and equal to R urca's). The published numbers' transcription is still to be checked against the article | [johansen_juselius_1990](../examples/replications/johansen_juselius_1990.ipynb) |
| IMF Quarterly National Accounts Manual (2017), Examples 6.2 and 6.3 | `TemporalDisaggregation(method="denton")`, `method="cholette-dagum"` | The examples' printed inputs | Every benchmarked quarter within 0.05 (rounding); found an erratum in the manual (0.8 printed for the AR parameter, 0.84 used) | [imf_qna_benchmarking](../examples/replications/imf_qna_benchmarking.ipynb) |
| Smets and Wouters (2007), a medium-scale DSGE model | `read_mod`, the model's `log_posterior` | Pfeifer's Dynare replication files (GPL), **fetched by the notebook**, not kept here; the test is skipped without them | Against Dynare 6.0 (the reference implementation), not the paper's tables: the log posterior to Dynare's printed decimals and to 1e-9 | [smets_wouters_2007](../examples/replications/smets_wouters_2007.ipynb) |
| Haldane and McMahon (2018), central bank communication and the public | `pymetrix_text.complexity` (Flesch-Kincaid), `Equation(...).fit(method=OLS(cov="white"))` | The Bank of England's November 2017 Monetary Policy Summary and Inflation Report visual summary, and its Inflation Attitudes Survey (individual responses), **fetched by the notebook**, not kept here; the test is skipped without them | **Partial, documented differences.** Each readability grade within a quarter of a grade of the published one, but under different counters (the paper names neither tool nor text). Table 1, columns (1)-(4), under stated assumptions (the paper does not give its knowledge index or samples): every sign as published, the knowledge coefficients for two- and five-year expectations within 0.003, the rest and the samples differ. Table 2's experiment used private data | [haldane_mcmahon_2018](../examples/replications/haldane_mcmahon_2018.ipynb) |

**Published numbers.** Each replication's are in `examples/replications/data/published/`, with the table and page
they come from. Some were transcribed from published reproductions of a table rather than from the printed page
(the files say which); those are marked to be checked against the original.

**Considered and left out.** Adrian, Boyarchenko and Giannone (2019), growth at risk: the paper reports its quantile
regressions and fitted distributions only in figures, so there are no printed numbers to compare (pymetrix's
`at_risk` is checked against R's quantreg, sn and atRisk instead; see [validation](validation.md)). Blanchard and
Quah (1989) and Kilian (2009): their results are figures too, and depend on data vintages that are no longer
published. Mankiw, Romer and Weil (1992): the data are redistributed only in GPL packages.

**Adding one.** Write the notebook's cells in `examples/replications/make_notebooks.py` and run it; put the data
extract beside a `make_*.py` script that says where it came from and under what licence, the published numbers in
`data/published/<name>.json`, and the test in `tests/test_replication_<name>.py` with a `reference` marker.
