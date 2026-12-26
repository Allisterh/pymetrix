---
summary: build financial conditions indices from groups of indicators (the IMF's partitions, with series that start late filled by EM), a global index across countries and an NFCI-style dynamic factor index, see which group moves growth's lower tail, and what a jump in one does to it.
audience: financial stability and macroprudential analysts, forecasters
order: 26
---

# Build a financial conditions index and see what moves growth at risk

Summarise many financial indicators by a few indices, one for each thing they measure (the price of risk, leverage,
external conditions), as the IMF's growth-at-risk methodology does; combine the countries' indices into a global one;
and find which index pulls down the lower tail of growth, country by country. A monthly index in the style of the
Chicago Fed's NFCI, a dynamic factor of many indicators, follows.

## Before you start

- The indicators, grouped by what they measure, in a panel of countries by quarter (or one country's series). This
  page uses the example dataset `fci_panel`: eight simulated countries, 1995Q1 to 2024Q4, with GDP growth and nine
  indicators. Five measure the price of risk (corporate and interbank spreads, equity volatility, sovereign spreads and
  equity returns), two leverage (the credit and house price gaps) and two external conditions (the VIX and
  exchange-rate volatility). Equity volatility starts in 2000 in four countries, sovereign spreads in 2003 in three,
  house prices in 2005 in two. Tight conditions were made to lower growth's lower quantiles more than its median.
- Which way each index should point. A principal component's sign is arbitrary, so name a series each index should rise
  with: here the corporate spread, the credit gap and the VIX, so that higher always means tighter or more leveraged.
- For the monthly index, the example dataset `fci_monthly`: ten simulated financial indicators of one economy from
  2000-01, three of them starting later, with industrial production growth and inflation.

## In the app

1. File → Examples → Load example data…, with Example dataset: fci_panel and Save as: panel.
2. Estimate → Factors → Financial conditions indices…, with Groups of series: `price_of_risk: corp_spread, bank_spread,
   equity_vol, sov_spread, equity_ret; leverage: credit_gap, house_gap; external: vix, fx_vol`, Data: panel, Rises with:
   `price_of_risk: corp_spread; leverage: credit_gap; external: vix` and Save as: fci.
3. The window: Summary is each country's share of each group's variance its index explains (0.76 to 0.95 here);
   Graph the indices by country; Loadings each series' weight (equity returns load negatively: they fall as conditions
   tighten); Observed the series behind each quarter's index, fewer before the late series start.
4. Data → Add results to dataset…, with From: fci, Result to add: index:price_of_risk, Add to: panel and Name of the new
   series: price_of_risk; again with Result to add: index:leverage and Name of the new series: leverage, and with Result
   to add: index:external and Name of the new series: external.
5. Estimate → Factors → Global index…, with Series: price_of_risk, Data: panel and Save as: world: the first
   principal component of the eight countries' price of risk.
6. Estimate → VARs and local projections → At risk…, with Variable at risk: growth, Predictors: price_of_risk, leverage,
   external, Data: panel, Horizons (periods): 1, 4, Distribution: Interpolated (under Advanced settings) and Save as:
   gar.
7. The window: Summary is the common coefficients at each quantile, Contributions graph, h=1 the first country's
   lower-tail quantile split into what each index adds (bars) and its distance from average conditions (the line), and
   Contributions, h=1 the same as numbers.
8. Estimate → VARs and local projections → At-risk scenarios…, with Model: gar, Scenarios: `stress: price_of_risk + 2;
   imf: price_of_risk * 1.5`, Entity: C03 and Save as: what_if. The window: Impact is each scenario's at-risk
   quantile, shortfall and chance of a contraction (P(< 0)) less the baseline's, and Densities, h=1 overlays the three
   distributions.
9. File → Examples → Load example data…, with Example dataset: fci_monthly and Save as: monthly. Then Estimate → Mixed
   frequency → Dynamic factor model (nowcasting)…, with Monthly series: `corp_spread, hy_spread, ted_spread,
   mortgage_spread, equity_vol, vix, cp_spread, bank_cds, repo_spread, broker_leverage`, Monthly data: monthly, Keep
   each series' full history ticked (under Advanced settings) and Save as: nfci. Its Factors tab is the NFCI-style index.

## In code

```python
from pymetrix import Dataset, at_risk, global_index, partitions

panel = Dataset.example("fci_panel")
groups = {"price_of_risk": ["corp_spread", "bank_spread", "equity_vol", "sov_spread", "equity_ret"],
          "leverage": ["credit_gap", "house_gap"], "external": ["vix", "fx_vol"]}
fci = partitions(panel, groups, sign={"price_of_risk": "corp_spread", "leverage": "credit_gap", "external": "vix"})
fci.explained                 # the price of risk: 0.76 (C02) to 0.83 (C01) of the variance; leverage 0.88 to 0.95
fci.loadings["C05"]           # corp_spread 0.469, bank_spread 0.459, equity_vol 0.468, sov_spread 0.452, equity_ret -0.382
fci.observed.xs("C05")        # the price of risk rests on 4 series until 1999Q4, 5 from 2000Q1
data = fci.add_to(panel)      # price_of_risk, leverage and external as series of the panel

world = global_index(data, "price_of_risk")
world.explained               # 0.741: one global financial cycle drives the countries' price of risk
```

The indices go into growth at risk on the panel: common coefficients, a fixed effect for each country at each
quantile, and each country's tail split into what each index adds.

```python
gar = at_risk(data, "growth", ["price_of_risk", "leverage", "external"], horizons=(1, 4), fit="interpolated")
gar.summary()                 # price_of_risk, h=1: -1.09 at the 5% quantile, -1.01 at the median, -0.67 at the 95%
c = gar.contributions(1, entity="C03")
c.loc["2024Q4"]               # effect 0.549, price_of_risk -0.311, leverage 0.022, external -0.145: quantile 0.116
gar.plot_contributions(1, entity="C03")
```

What if the price of risk jumped? A scenario holds the coefficients, moves the index at the latest quarter and fits
the distribution again: two standard deviations more, or the IMF tool's shock to a partition, X(1 + s), here half as
large again.

```python
what_if = gar.scenarios({"stress": {"shift": {"price_of_risk": 2}}, "imf": {"scale": {"price_of_risk": 0.5}}}, entity="C03")
what_if["stress"].risk()      # h=1: at risk -2.062 (0.116 in the baseline), P(< 0) 0.442 (0.041)
what_if.impact(["lower at risk", "P(< 0)"])
what_if.plot_densities(1)
shocked = gar.scenario(shift={"price_of_risk": 2}, covariance="sample", draws=200, entity="C03")
shocked.risk()                # the indices' own uncertainty drawn around the stress: at risk -2.981 a quarter ahead
```

An NFCI-style index is a dynamic factor of many indicators, estimated with the months before a series starts left
missing. The adjusted index (the Chicago Fed's ANFCI) first takes out what current activity and inflation explain of
each indicator, so that it measures financial conditions beyond the state of the economy.

```python
from pymetrix import Equation
from pymetrix.nowcast import DynamicFactor

monthly = Dataset.example("fci_monthly")
names = ["corp_spread", "hy_spread", "ted_spread", "mortgage_spread", "equity_vol", "vix", "cp_spread", "bank_cds",
         "repo_spread", "broker_leverage"]
nfci = DynamicFactor(monthly=names, factors=1, full_sample=True).fit(None, monthly)
index = nfci.factors["factor 1"]          # every loading positive (corp_spread 0.328): higher is tighter
purged = monthly
for n in names:
    purged = purged.add_series(f"{n}_adj", Equation(f"{n} ~ ip_growth + inflation").fit(monthly).resid)
anfci = DynamicFactor(monthly=[f"{n}_adj" for n in names], factors=1, full_sample=True).fit(None, purged)
adjusted = anfci.factors["factor 1"]
if anfci.loadings.loc["hy_spread_adj", "factor 1"] < 0:   # a factor's sign is arbitrary: make higher mean tighter
    adjusted = -adjusted
index.corr(monthly.frame["ip_growth"]), adjusted.corr(monthly.frame["ip_growth"])   # -0.69 and -0.03
```

## Check the result

- Each index is its group's first principal component scaled to mean 0 and standard deviation 1, signed as asked: the
  price of risk rises with the corporate spread, so the four spreads and volatility load positively and equity returns
  negatively, as they were made.
- The filled values are statsmodels' `PCA(missing="fill-em")` on the same series (the validation register lists the
  check). Where a late series is missing, the index rests on the others: C05's price of risk on four series before
  2000Q1, C08's leverage on the credit gap alone before 2005Q1.
- The global index loads about equally on every country (0.34 to 0.36) and explains 74% of their variance; it moves
  with the VIX, which the global cycle also drives (correlation 0.87).
- Growth's 5% and 25% quantiles a quarter ahead fall by 1.1 to 1.2 for each standard deviation of the price of risk,
  the 95% quantile by 0.67: tight conditions lower the tail more than the centre.
- The contributions add up: C03's 5% quantile in 2024Q4 is its effect, 0.549, plus -0.311 from the price of risk,
  0.022 from leverage and -0.145 from external conditions, 0.116 in all.
- Two standard deviations more on C03's price of risk (0.29 to 2.29) move its 5% quantile a quarter ahead from 0.116
  to -2.062 and the chance of a contraction from 4% to 44%; a year ahead, from 0.929 to -0.584. The IMF's X(1 + s)
  moves an index by s times its value, little when the index is near its mean, as C03's is: 0.116 to -0.039.
- The NFCI-style factor and the first principal component of the same ten series, filled by EM, are almost the same
  (correlation 1.00 to two decimals). The unadjusted index moves with current activity (-0.69); the adjusted one does
  not (-0.03).

## Pitfalls

- **Early periods rest on few series.** The EM fill gives every quarter an index, but before a series starts the index
  is the other series' alone. Read the Observed tab, and do not compare the early indices closely with the later ones.
- **A sign set by the largest loading can flip between vintages.** With new data a different series can take the
  largest loading and the index turns upside down. Name the series each index rises with (Sign).
- **The indices are estimated, then used as regressors.** Growth at risk treats them as data, so its bands understate
  the uncertainty. Keep the groups and signs fixed across vintages, and read the coefficients' size, not just their
  sign.
- **The skewed t takes time on a panel.** Fitting it takes about a tenth of a second for each country and quarter, a
  minute and a half for this panel; the page uses the interpolated fit to stay quick. Use workers= in code to spread the
  countries over processes.
- **The IMF's scale shock moves an index away from zero.** X(1 + s) on a standardized index below its mean lowers it
  further, which eases conditions. Use a shift (+2: two standard deviations tighter) to tighten from anywhere.
- **An LDA index flatters itself in sample.** Method LDA (the IMF's supervised reduction) chooses each group's weights
  to separate the quarters before low growth (the bottom 30% of growth a year ahead) from the rest, so its fit to
  that growth is better than its forecasts will be. Compare it with the principal-components index by At risk's
  Backtest, not by the fit.

## See also

- Help topics: [Financial conditions indices](pymetrix:topic/financial-conditions), [At risk](pymetrix:topic/at-risk),
  [Principal components and factor analysis](pymetrix:topic/factor-analysis) and [Nowcasting](pymetrix:topic/nowcasting).
- Task pages: [Nowcast GDP](nowcast-gdp.md) (the dynamic factor model) and
  [Evaluate early-warning signals of crises](evaluate-early-warning-signals.md).
- The user guide's [At risk](../../../docs/guide.md#at-risk-growth-inflation-and-unemployment) section.
