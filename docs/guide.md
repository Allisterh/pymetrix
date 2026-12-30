# User guide

A tour of pymetrix by topic, with short examples. The [README](../README.md) has the quick start;
model builders can start with [building and estimating models](modelling-quickstart.md);
the [course labs](../examples/course) work through complete exercises; the [How do I…](how-do-i/README.md) pages
take one task from start to finish, in the app and in code; the in-app help (F1) has a page for every dialog,
method and test.

## Example data and course material

`Dataset.example("sample_macro")` loads the simulated economy used in the
examples, quarterly 2000Q1-2024Q4, and `Dataset.example("sample_monthly")` monthly
indicators of the same economy for nowcasting (industrial production, retail sales,
employment and a survey, through 2025-03, each with its publication lag); 2025Q1 GDP is
left out, as the quarter to nowcast. Both are installed with the package
(`pymetrix.datasets.available()` lists them; `examples/make_sample_data.py` makes them). `examples/course/` is an example course: lecture notes and notebooks,
including:
- **Lab 2**, a student exercise from data to estimates, a model, a scenario and a saved and
  reopened project, with its instructor solution in `examples/solutions/`;
- **Lab 3**, a quarterly forecast round: a VAR forecast, judgement, revisions, a backtest, a
  structural fiscal scenario, a report and the project;
- **Lab 4**, pymetrix as a Python library: estimators side by side, a cross-check against
  statsmodels, a plugin, and dialog steps as plain Python. Every course notebook runs in the test suite.

`examples/forecasting/` is a forecasting course pack: six labs following the topics of Elliott and Timmermann,
*Economic Forecasting* (2016):
- loss functions and efficiency;
- comparing forecasts;
- combination and model averaging;
- density and probability forecasts;
- many predictors;
- breaks and nonlinearity.

Each lab simulates its own data, so the answers are known, and checks pymetrix by another route. Its
[README](../examples/forecasting/README.md) maps the book's chapters to pymetrix and to the labs.

## Continuous integration

GitHub Actions runs the tests on Windows, macOS and Linux with Python 3.11, 3.12,
3.13 and 3.14, with every optional library installed, and on Linux with the core
dependencies only (tests that need an optional library are skipped). That full
set runs weekly and on demand; pull requests run Linux on Python 3.11, 3.13 and 3.14,
the core-only set, the installed wheel and the oldest supported versions, and
each push to main adds Windows on Python 3.13.

## Defaults

Where pymetrix's defaults differ from EViews' or Stata's (robust and HAC standard
errors, ADF lag selection, VAR covariance, SUR, HP lambda...), the help page
**Defaults, and other packages' defaults** says how, and which option matches; [defaults](defaults.md) is the same
page here.

## Working with results

Every result is an ordinary Python object. The desktop window shows the same
contents as tabs (Summary, Coefficients, Statistics, Residuals, ...), each with
Copy (for Excel, with headers), Copy as (values only, Markdown, or the Python
that gives the table) and Export. Right-click a table to copy the selected
cells (with their row and column names) or the whole table for Excel, as
Markdown or as CSV, to sort the rows shown by the column under the mouse (smallest or largest first, numbers as
numbers, missing values last; **Back to the table's order** undoes it, and the result itself is unchanged), and,
where the table's buttons offer them, **Show as a heatmap** and **Add to report**. **Copy the step's code** copies the Python step that made
the result. **Data → Add results to dataset** turns residuals, fitted values,
volatility or forecast columns into series.

**The code behind a dialog.** Every dialog has **Show the code** under its fields: the Python the step will
record, as in History and the script, following the fields as they are filled in, with **Copy**. It is folded by
default; opened once, it stays open in every dialog until hidden. A figure's **Format…** form has the same: the
change as matplotlib's keyword arguments (`arrowprops={...}, color='navy'`), which an expert can also type over; what
is typed there is what OK runs. **Edit as code (every property)…** in the figure's right-click menu opens every
keyword of the item at once.

A result's last view, **Python access**, lists what it holds: each named field with its
type and size, the Python that reaches it (`fit.params`, `fit.stats["aic"]`,
`fit.provenance.warnings`, ...), and the command that made it; right-click a row
to copy its Python. In code:
`pymetrix.views.fields(fit, "fit")`. Tables render as text too:
`table.to_markdown()`, `table.to_csv(sep="\t")`.

A dataset's window opens with a status line (series, frequency, sample, rows,
series kept up to date, missing values), and its **Variables** tab is the data
dictionary: metadata, observations, first and last period, and gaps inside the
sample for each series.

```python
fit = Equation("c ~ y + c[-1]").fit(data)

fit.params.values, fit.params.se, fit.params.cov   # arrays, in fit.params.names order
fit.params["y"]                                    # one coefficient
fit.params.to_frame()                              # coefficients and standard errors (DataFrame)
fit.params.interval(0.05)                          # 95% intervals, on the summary's distribution (below)
fit.summary().to_frame()                           # the summary table as a DataFrame
fit.stats["r2"], fit.stats["aic"]                  # statistics: see fit.stats.keys()
fit.resid, fit.fitted                              # Series indexed by period (and entity)
fit.extra.keys()                                   # model-specific results (a GARCH fit's "volatility", IV first stages, ...)
fit.provenance.sample, fit.provenance.data_vintages

test = fit.test("breusch_godfrey", lags=4)
test.statistic, test.p_value, test.df, test.critical_values, test.details
test.reject(0.05)

var.coefs, var.sigma, var.irf(20).to_frame(), var.fevd(20).table("y").to_frame()
var.irf(20).paths                                 # the responses by name: columns "y <- shock", a row per horizon
var.residual_correlogram(12).plot()               # residual auto- and cross-correlations, ±1.96/sqrt(T) bands (VECMs too)
VAR(["oil", "y", "pi"], lags=2).fit(data, method=Restricted(block_exogenous=["oil"], zeros={"pi": ["y[-2]"]}))  # feasible GLS
hd = var.historical_decomposition()                # each shock's contribution to each variable, and the baseline
hd.contributions["y"], hd.baseline, hd.shocks; hd.plot(["y"])
data = data.with_series(u=fit.resid)               # keep a result as a series
```

`params.interval(alpha)` is the estimate plus or minus a critical value times the standard error, and the critical
value comes from the distribution the summary's p-values use: Student's t on the fit's residual degrees of freedom
(`fit.stats["df_resid"]`) for least squares (OLS, WLS, IV, NLS, Cochrane-Orcutt, Prais-Winsten, panel least squares),
quantile and robust regression, MIDAS and a statsmodels result that reports t; the normal elsewhere (maximum
likelihood: Logit, Probit, Poisson, ARMA, GARCH, state space). For least squares this is statsmodels' `conf_int()`.
Posterior and bootstrap draws give the quantiles of the draws.

Any `Table` converts with `.to_frame()`; any `Dataset` has `.frame`.

**Where the numbers come from.** Every result estimated from data has `provenance`: the
data vintages, the sample, the method and its settings, the seed, the pymetrix version,
the warnings raised while estimating, whether an iterative estimator converged, and a
fingerprint of the data used (the columns and periods, including those lags reached back
to). The same data give the same fingerprint on any machine, so two results can be
checked to come from the same numbers. Tests carry the provenance of what they tested.
It records what was used, not only what was asked for: `provenance.resolved` holds
choices made automatically (`{"hac_lags": 4}`; a VAR's lags chosen by AIC; the lag
an ADF test chose), and `sample_source` and `sample_definition` say how the rows
were chosen (`explicit`, the `active sample of the dataset` in full, conditions
included, or `all observations`). Each series records its source, its ID there, its
release date where the provider gives one, and when it was fetched; each load is
listed in `data.meta.extra["loads"]`.

Beside the version, `provenance.build` says which code that was: from a checkout of
pymetrix's source, the commit and whether files under the package differed from it
(`{"commit": "628beba5…", "dirty": False}`); from an installed package, `{"commit": None,
"note": "installed package (no git checkout): the version identifies the code"}`. The same
is written at each save in a project's `save_log` and in a saved result's manifest
(`pymetrix.build.build_info()` gives it; it is read once per process).

**Errors.** Everything pymetrix raises about its inputs is a `PyMetrixError`:

- `DataError` (the data)
- `NotFoundError` (a series, object or test that does not exist)
- `SpecificationError` (a formula or option that cannot be used)
- `ModelError`
- `ExpressionError`
- `PlannedError` (deprecated: pymetrix no longer raises it, and 0.2 removes it)

Each is still the
built-in kind (`ValueError`, `KeyError`, `NotImplementedError`), so existing
`except ValueError:` code keeps working.

**Checking data.** `data.validate()` lists errors (rows that appear twice, periods
missing from the time axis, infinite values, text among numbers), warnings (missing
values inside a series' span, constant series, outliers) and notes (series without units
or a vintage, ragged edges); `report.ok`, `report.summary()`, and
`data.validate(strict=True)` raises a `DataError`. In the app: **Data → Check data…**.

## Matrices with names

```python
X, y = Matrix.design("c ~ y + c[-1]", data)        # regressors and dependent variable, rows named by period
b = (X.T @ X).inv() @ X.T @ y                       # rows: const, y, c[-1]
V = Matrix.cov(fit); V["y", "y"] ** 0.5             # a covariance matrix and a standard error, by name
A1 = Matrix.var_lag(var, 1); S = Matrix.var_sigma(var).chol()
U, s, V = X.svd()                                   # X = U @ s.diag() @ V.T, the names meeting
```

A `Matrix` keeps names for its rows and columns. `A @ B` needs A's columns to be B's rows, in the same order,
so a mistake in ordering is an error rather than a wrong number (a matrix without names meets anything of its
size). Element-wise `+ - * /`, `inv`, `pinv`, `solve`, `det`, `trace`, `rank`, `chol`, `eig`, `kron`, `vec`,
`diag` and `T` keep the names; `values` and `to_frame()` give NumPy and pandas. A matrix opens in a window as a
table and a heatmap.

**Powers:** `**` is element by element, as in NumPy, and `A.power(n)` is the matrix power (`A.power(-1)` the
inverse). For now `A ** n` on a square matrix with a whole n still gives the matrix power with a DeprecationWarning;
it will become element by element, so write `A.power(n)`, or `A * A` or `np.square(A)` for squares element by
element. `chol()` gives the lower factor L with `L @ L.T = A`; `chol(upper=True)` the upper R with `R.T @ R = A`, as
MATLAB's `chol`.

**Factors** name the dimension they make, so they multiply back:

| Method | Gives |
|---|---|
| `svd()` | U, s and V with columns s1, s2, ... |
| `qr()` | Q and R (q1, ...) |
| `lu()` | P, L and U with `A = P @ L @ U` (L's rows are A's rows in pivot order) |
| `schur()` | T and Q with `A = Q @ T @ Q.T` |
| `qz(B)` | AA, BB, Q and Z with `A = Q @ AA @ Z.T` |

`eig()` works
on any square matrix: a symmetric one by `eigh` (real values, orthonormal vectors), any other by the general method,
whose eigenvalues may be complex (a matrix may hold complex numbers; it shows them as text, such as 0.4+0.84j).
`eigh()` and `eig(symmetric=True)` insist on the symmetric method, `eig(symmetric=False)` on the general one.

**Functions of a matrix:**

- `expm`, `logm`, `sqrtm` (named as the matrix)
- `norm("fro" | "nuc" | 1 | 2 | "inf")`
- `cond()`
- `null()` (rows named by the columns)
- `orth()`
- `perp()`, the orthogonal complement used for a VECM's alpha-perp and beta-perp: an m x (m - r) matrix with
  orthonormal columns, `perp().T @ A` zero and `[A perp]` of full rank. Johansen defines it only up to an invertible
  factor, which cancels in the formulas it enters, such as `b_perp @ (a_perp.T @ G @ b_perp).inv() @ a_perp.T`.

Element by element, NumPy's functions keep the names
(`np.log(m)`, `np.exp(m)`, `np.sqrt(m)`, `abs(m)`, also `m.log()` and so on); `m.sum(axis=0)` and `m.mean(axis=1)`
sum or average each column or row.

```python
F = Matrix.vcat(Matrix.hcat(A1, A2), Matrix.hcat(I, Z))     # a VAR(2)'s companion form, names checked
Q = Matrix.zeros(F.rows, F.rows).set(["gy", "gc"], ["gy", "gc"], Sigma)
S = Matrix.lyapunov(F, Q)                                  # S = F S F' + Q: the unconditional covariance
K = Matrix.commutation(A.rows, A.cols)                     # K @ A.vec() is A.T.vec(), names and all
```

**Calculus and equations:**

- `vech()` and `Matrix.unvech(v)`
- `Matrix.commutation(m, n)`, `Matrix.duplication(n)` and `Matrix.elimination(n)` (given names instead of sizes, they
  are named to meet `vec` and `vech`)
- `Matrix.lyapunov(A, Q)` solves X = A X A' + Q (`continuous=True`: A X + X A' + Q = 0)
- `Matrix.sylvester(A, B, C)` solves A X + X B = C
- `Matrix.riccati(A, B, Q, R)` the discrete algebraic Riccati equation (the Kalman filter's steady-state covariance
  with A = T', B = Z')

**Assembly:**

- `Matrix.hcat` and `Matrix.vcat` need the shared names to meet and refuse clashing ones
- `m.set(rows, cols, value)` replaces an element or a block by name in a new matrix
- `outer` and `inner`
- `Matrix.from_dataset(data, ["c", "y"])` and `m.to_dataset()` (rows named by period) move between matrices and
  datasets

A decomposition opens in a window with a table for each factor.

**In the app.** **Model → Matrix** makes a named matrix as a step, three ways:

- **Expression…**: a line in the syntax above, using the session's objects by name, such as
  `(X.T @ X).inv() @ X.T @ y`, `Matrix.cov(fit)`, `V.chol(upper=True)`, `A.kron(Matrix.identity(3))` or `A.svd()`
  (a decomposition). `Matrix`, `np` and the session's objects are there; the usual functions are methods
  (`A.inv()`, not `inv(A)`). The expression is checked before it runs: one Python expression of names, attribute
  access, calls, operators, indexing and literals. Only NumPy's numerical functions and the numerical attributes and
  methods of matrices, their factors and NumPy arrays may be used (a fit or a dataset is passed to `Matrix`'s
  functions, as in `Matrix.cov(fit)`, not used by attribute); imports, `lambda`, comprehensions, attributes starting
  with `_`, `exec`, `eval`, `open` and anything that reads or writes files are refused, with a message saying which,
  and an unknown name is reported with the nearest one there is. The dialog checks as you type (a moment after typing
  stops): the problem shows under the field, a parse error with its column, and OK stays disabled until it is
  fixed; when the expression is cheap to compute it is evaluated, and the result's shape and row and column names
  (or a decomposition's factors) are shown. Large inputs, large numbers and arithmetic on numbers alone are checked
  but not evaluated while typing.
- **From data or a result…**: a fit's coefficients (a column) or the covariance matrix of its estimates, a VAR's
  lag matrix or error covariance, a dataset's series over a span (rows named by period), or a formula's regressors
  and dependent variable (two matrices, `X, y = Matrix.design("c ~ y", data)`).
- **Enter values…**: a grid. Set the rows and columns, type the numbers, or paste them (Ctrl+V or Paste) from Excel
  or as text with tabs, semicolons, commas or spaces between the cells (decimal commas are read where commas do not
  separate the cells); a first row or column of names gives the names. Double-click a row or column header to
  rename it. It records the matrix written out: `M = Matrix([[1, 0.5], [0.5, 1]], rows=['a', 'b'], cols=['a', 'b'])`.

A matrix's window has a **Matrix ▸** menu: Transpose, Inverse, Pseudo-inverse, Cholesky factor (lower or upper),
Decompose (SVD, eigenvalues, QR, LU, Schur), Power… and Solve Lyapunov… (X = A X A' + Q, with Q chosen from the
session's matrices of the right size) each make a new named matrix (`S_inv = S.inv()`), asking for its name; Copy as
LaTeX gives a plain `bmatrix` of the numbers, Copy as LaTeX table a `tabular` with the row and column names (for a
matrix whose names matter); Copy as CSV, Copy as tab-separated (for Excel) and Export to Excel… take it elsewhere. A
decomposition's window makes each factor a matrix (`U = S_svd.U`). A fitted equation, system, VAR or VECM offers
its matrices from its right-click menu in the workspace (**As matrix**: coefficients, covariance; a VAR's lag
matrices and error covariance) and its window's **Next ▸ As a matrix…**.

Every one of these is a step whose code is the line it records, so the script gives the same matrix; it is saved
with the project, which opens without asking to trust it (the expression can only compute), and recomputed when the
objects it uses change. The help topic "Matrices with names" has the same in brief.

## NumPy, pandas, SciPy and statsmodels

**The short path.** A pandas DataFrame with a `PeriodIndex` (or dates with a frequency) goes straight into any
estimator, and `to_pandas()` is the way back out. Metadata, vintages and flags are optional:

```python
fit = Equation("y ~ x").fit(df)                    # a plain DataFrame works where a Dataset does
data = pm.dataset(df)                             # the same conversion, explicitly (pm.as_dataset)
df = data.to_pandas()                             # every series and row, plain pandas, no metadata
fit = data.over("1990Q1:2019Q4").fit(Equation("c ~ y"), method=OLS(cov="hac"))   # a sample, in a chain
fits = pm.fit_each(["c", "i"], "d{s} ~ d{s}[-1]", data)   # lists wherever series names go
fit.coefficients(); fit.statistics(); fit.observations()  # tidy tables, on every estimate
```

Spans can be written as text, `"1990Q1:2019Q4"` (`"1990Q1:"` and `":2019Q4"` leave one end open), wherever a
`(start, end)` pair is accepted.

```python
frame = data.to_frame(["c", "y"])                 # the active sample's rows, as commands use them; sample="all" for every row
X = data.to_numpy("c, y", missing="drop")         # an array; missing: keep, drop or raise
y, X = data.design("log(c)", ["log(y)", "c[-1]"]) # labelled y and X (const first) on the rows pymetrix's own OLS would use
res = sm.OLS(y, X).fit()                          # any outside estimator
fit = FittedEquation.from_statsmodels(res, data, command="sm.OLS(y, X).fit()")   # an ordinary pymetrix result
fit.summary(); fit.to_frame("coefficients")
post.to_frame("Summary"); irf.to_frame("Selected horizons")  # any result: any table view, as its window's tabs

data = data.add_series("gap", my_array)           # an array (one value per row) or a pandas Series; source "user:numpy"
data = data.apply_np("lc", np.log, "c", source_expr="np.log(c)")   # computed by your function, recorded as user code
data = data.transform_each(["c", "y"], np.log, prefix="l", source_expr="np.log({s})")
data = Dataset.from_frame(df, source="user:pandas")
```

Everything that leaves a dataset says in `.attrs["pymetrix"]` how its rows were chosen (an explicit
span, the active sample in full, or all observations) and how many were dropped. `design` builds `y` and
`X` with pymetrix's own formula language and rules, lags within entity included, so an outside
estimator sees exactly the rows pymetrix's estimators would. Coming back in, `add_series` refuses a
name the dataset already has unless `overwrite=True`, and a series of another frequency (convert it
with `to_freq` first); every series added records where it came from (`user:pandas`, `user:numpy`) and
when, and `apply_np`, `apply_pd` and `transform_each` record the function used, or `source_expr` when
given. Such series are computed once, like `with_series`; use `derive` for series that follow their
inputs. `from_statsmodels` takes regressions with `params` and `cov_params` (OLS, WLS, GLS, GLM,
Logit and Probit, ...): coefficients and their covariance, so standard errors, t or z and p values as
statsmodels reports them, fitted values and residuals, R-squared and information criteria, the
covariance type and convergence, and provenance (vintages and a fingerprint when `data` is given).
Its standard errors are statsmodels' own: its HAC covariance, for one, has no small-sample correction
unless `use_correction=True`, while pymetrix's has (they agree when it is on). To match statsmodels'
default instead, `OLS(cov="hac", hac_correction=False)` (and `IV(...)`) leaves the n / (n - k) factor out.

### Products and sums in a formula

In a formula, `a*b` is one regressor, the product of `a` and `b`, as Stata's `c.a#c.b`. R and patsy read `a*b` as
`a + b + a:b`, the main effects and the product; for that meaning write `a + b + a*b` (pymetrix has no `:`, the
product is `*`). Every product of two series in a formula gives a note saying so, a `FormulaWarning`: in a script it is
printed as a warning when the equation is made, and each fit keeps it in its provenance
(`fit.provenance.warnings`), so the summary's **Warnings** line, the result's window in the app and reports show it
too. With the main effects already in the formula (`y ~ a + b + a*b`) the note says only that the fit is R's. In the
same way, `(a + b)` in parentheses is one regressor, their sum, with one coefficient, and says so. A number times a
series (`2*a`) is one series and gives no note.

```python
fit = Equation("y ~ a*b").fit(data)        # FormulaWarning: a*b ... is one regressor, the product ... write a + b + a*b
fit = Equation("y ~ a + b + a*b").fit(data)  # R's y ~ a*b, that is y ~ a + b + a:b
fit.provenance.warnings                     # the note, kept with the fit
```

### Regressions without a formula

Code that runs many small regressions (in a loop, a simulation, a model-building routine) can skip the formula and
the dataset: `pymetrix.ols` takes the dependent series and a table of regressors. It is a Python function, for code;
the dialogs estimate equations by formula.

```python
import pymetrix as pm

fit = pm.ols(y, X)                                 # y a Series, X a DataFrame with the same index
fit = pm.ols(y, X, cov="hac", hac_lags=4)          # standard errors as OLS(cov=...): classic, white, hc0, hc2-hc5, hac
fit = pm.ols(y, X, cov=pm.Cluster("firm"), clusters=firms)   # clusters: a Series or DataFrame of groups (or index levels)
fit = pm.ols(y, X, constant=False, weights=w)      # no intercept; weighted least squares
fit = pm.ols(y_array, X_array, names=["k", "l"])   # numpy: y is "y", the columns x1, x2... unless named
fit.params, fit.summary(), fit.test("breusch_godfrey", lags=4), fit.diagnostics()
```

The result is the `FittedEquation` that `Equation("y ~ x1 + x2").fit(data, method=OLS(...))` gives on the same data,
computed by the same least-squares code: the same numbers, views, tests and diagnostics. Its equation is that formula,
written from the names (so the names must be plain series names: letters, digits and `_`), and it forecasts and
predicts on any dataset holding those series. Pandas inputs must share their index. A `PeriodIndex` (or dates with a
frequency) makes the data a time series, as in a dataset (Durbin-Watson, HAC, Breusch-Godfrey, Chow); anything else
is a cross-section. Rows are put in index order, and rows with a missing value are dropped (`missing="raise"`
refuses them).

Provenance is as complete as for a formula fit: a fingerprint of the data used, the rows used and why each other row
was not (`dropped_rows`: missing values), the method and backend. The one difference is
`provenance.vintage_request == {"policy": "direct"}`: the data were passed directly to the call, not taken from a
dataset. In a session (the Immediate or Code window) the call is recorded as the Python you typed; the arrays are
saved with the project only if you keep them there yourself (as objects of the session or series of a dataset).

Speed: 10,000 regressions of 40 quarterly observations on 3 to 6 regressors and a constant
(`benchmarks/ols_arrays.py`, Python 3.13, pandas 3.1, one BLAS thread, on a busy 4-core Linux machine):

| Path | Total | Each | Speed-up |
| --- | --- | --- | --- |
| `Equation(...).fit(as_dataset(frame))` | 60.6 s | 6.06 ms | 1x |
| `pm.ols(y, X)`, Series and DataFrame | 10.1 s | 1.01 ms | 6.0x |
| `pm.ols(y, X)`, numpy arrays | 7.8 s | 0.78 ms | 7.8x |

The formula path spends its time building the dataset, evaluating each term of the formula over it, selecting the
sample with pandas and working out which rows were used; `ols` does the same checks (missing values, collinearity,
HAC only on time series) and the same provenance on the arrays themselves.

### Breusch-Godfrey without a constant

`fit.test("breusch_godfrey", lags=p)` regresses the residuals on the equation's own regressors and their lags 1 to p
over all n observations, with the lags before the first one set to zero, and reports n R-squared (Breusch 1978;
Godfrey 1978; Greene, *Econometric Analysis*, 8th ed., chapter 20). With a constant in the equation, R-squared is
measured about the residuals' mean, and statsmodels gives the same number. Without one, the auxiliary regression has
no constant either and R-squared is uncentred (1 − e'e / u'u): the score form of the LM test, and what Stata's
`estat bgodfrey` gives after `regress, noconstant` (since 0.1.0a30; before, R-squared was measured about the mean
there too: on `sample_macro`, `dc ~ dy - 1` with 4 lags gives 22.92, where it gave 20.97). statsmodels'
`acorr_breusch_godfrey` always adds a constant to the auxiliary regression. `auxiliary_constant=True` does the same,
and matches statsmodels; with a constant in the equation it changes nothing. In the app: Test → Run
test, Breusch-Godfrey, **Add a constant to the auxiliary regression** under Test settings.

The result's details give the F form too (`res.details["F"]`, `"F df"`, `"F p-value"`): the F test that the lags'
coefficients are zero in the auxiliary regression, as statsmodels' `acorr_breusch_godfrey` and EViews report it.
`presample="drop"` (Presample residuals: drop) leaves the first p observations out of the auxiliary regression
instead of setting their lagged residuals to zero, as Stata's `estat bgodfrey, nomiss0`.

```python
fit = Equation("c ~ y - 1").fit(data)
fit.test("breusch_godfrey", lags=4)                            # pymetrix's convention (unchanged)
fit.test("breusch_godfrey", lags=4, auxiliary_constant=True)   # statsmodels' convention
```

Every result gives any of its table views as a DataFrame with `to_frame(view)`: the tabs of its window in
the app, by name and in any case (`pymetrix.views.titles(result)` lists them). With no name you get the
result's own default: the coefficients of a fitted equation, the responses of an impulse response, the
draws of a posterior, and otherwise the first table. A figure's numbers come from `result.plot().data()`.
In a notebook, results show as their first table, figures as pictures, and datasets as their data with a
one-line description.

## Derived series

A derived series keeps the recipe that made it and is recomputed when a series
it uses changes; anything derived from it follows in turn.

```python
data = data.derive(dly="dlog(y)", share="c / y", pct="share * 100")
data = data.filter("y", HP())                  # y_trend and y_cycle follow y
data = data.with_series(y=revised_y)           # dly, share, pct, y_trend, y_cycle recomputed
data.derived                                   # {name: recipe}
data.freeze("pct")                             # keep the values, drop the recipe
```

Expressions have:

- `log`, `exp`, `sqrt`, `abs`, `sign`
- `step` (1 where the argument is at least 0, else 0)
- the differences `d`, `dlog` and `pch`
- `max(a, b, ...)` and `min(a, b, ...)`, which take the larger or smaller value period by period: `max(c - 900, 0)`
  in data, or an effective lower bound `i ~ max(i_rule, floor)` in a model

With one argument, `max(y)` and `min(y)` are the statistic over the series; grouped, `max(y, by=country)`.

**Rounding, missing values and choices:**
- `round(x)` and `round(x, n)` round to n decimals (n negative rounds to tens, hundreds...), with halves away from
  zero, as MATLAB and Excel do (`round(2.5)` is 3; NumPy's `round`, like R's, takes halves to the even neighbour
  and would give 2). `floor(x)` and
  `ceil(x)` round down and up, and `log10(x)` is the base-10 logarithm.
- `na` is the missing value; `isna(x)` is 1 where x is missing and 0 where not (never missing itself);
  `fillna(x, v)` is v where x is missing. `x == na` is `isna(x)` (EViews' `x = na`) and `x != na` its opposite;
  other comparisons with `na` are missing. `na` is reserved: on a dataset with a series named `na`, a formula that
  uses `na` is refused (rename the series, `data.rename(na="na_")`; `data["na"]` still reads it).
- `iif(c, a, b)` is a where the condition c holds (is not 0), b where it is 0, and missing where c is missing:
  `iif(gy > 0, gy, na)` keeps the positive growth rates.

In a model, rounding is flat where it does not jump, as conditions and `step` are, so a model using it linearises;
`iif` takes the derivative of the branch it takes.

**The calendar and random draws** come from the data's rows, so they work on data (Calculate series, derived series,
`data.eval`, regressors written in an equation) and models refuse them:
- `year()`, `quarter()`, `month()` and `day()` are those of each period's first day (`month()` of a quarter is 1, 4, 7
  or 10); `obsnum()` numbers the observations from 1, within each entity of a panel, in time order.
- `normrnd(mu, sigma, seed=s)` and `unifrnd(a, b, seed=s)` draw one number a row (the parameters default to 0 and 1).
  `seed=` is required: a formula gives the same draws each time it is computed and when a project is replayed. The
  draws come from the generator `set_random_generator` chose. Being values rather than a recipe, they are made with
  Calculate series (`with_series`), not `derive`.

```python
data = data.with_series(q4="quarter() == 4", trend="obsnum()", noise="normrnd(0, 0.5, seed=1)")
fit = Equation("y ~ x + (year() >= 2009)").fit(data)
```

**Distribution functions**, named as in MATLAB and Dynare, work in series expressions, equations, measurement
maps and model text; arguments may be expressions and parameters, and parameters with defaults may be left out:

| family | density (mass), cdf, inverse cdf | parameters (MATLAB's parameterisation) |
|---|---|---|
| normal | `normpdf`, `normcdf`, `norminv` | `(x, mu = 0, sigma = 1)` |
| Student's t | `tpdf`, `tcdf`, `tinv` | `(x, df)` |
| chi-squared | `chi2pdf`, `chi2cdf`, `chi2inv` | `(x, df)` |
| F | `fpdf`, `fcdf`, `finv` | `(x, d1, d2)` |
| gamma | `gampdf`, `gamcdf`, `gaminv` | `(x, a, b)`: shape a, **scale** b (mean a*b) |
| beta | `betapdf`, `betacdf`, `betainv` | `(x, a, b)` |
| lognormal | `lognpdf`, `logncdf`, `logninv` | `(x, mu = 0, sigma = 1)` of log x |
| uniform | `unifpdf`, `unifcdf`, `unifinv` | `(x, a = 0, b = 1)` |
| exponential | `exppdf`, `expcdf`, `expinv` | `(x, mu = 1)`: the **mean**, not the rate |
| Poisson | `poisspdf`, `poisscdf`, `poissinv` | `(k, lambda)` |
| binomial | `binopdf`, `binocdf`, `binoinv` | `(k, n, p)` |

`erf` and `erfc` are the error function and its complement. The `inv` functions are quantiles (`norminv(0.975)` is
1.96); `poissinv(p, lambda)` and `binoinv(p, n, p)` are MATLAB's, the smallest integer k with cdf(k) >= p (0 at
p = 0; at p = 1 infinite for the Poisson and n for the binomial). Invalid parameters give missing values, as in MATLAB. Models using these functions are linearised with
their exact derivatives, in x and in the parameters where the derivative is simple (normal, lognormal, uniform,
exponential, a gamma's scale, a Poisson's lambda, a binomial's p); in the degrees of freedom of t, chi-squared and
F, the shapes of gamma and beta, or a binomial's n, linearisation stops with a message, as it does through `poissinv` or `binoinv` (steps, with no
derivative). A probit-style rule:

```python
Model([Equation("y ~ rho*y[-1] + 0.2*p[+1] + e", params=["rho"]),
       Equation("p ~ normcdf(a + b*y)", params=["a", "b"])], params=dict(rho=0.5, a=-0.5, b=2.0))
```

**Moving-window statistics** use the last n periods, within each entity of a panel, and are missing until a full
window is there (or when a value in it is missing, a gap in the dates included):

- `movavg(x, n)`, `movsum`, `movsd`, `movvar` (n - 1 denominator), `movmin`, `movmax`
- between two series, `movcov(x, y, n)`, `movcorr(x, y, n)` and `movbeta(y, x, n)`, the slope of a rolling
  regression of y on x (with a constant):

```python
data = data.derive(vol="movsd(dlog(p), 20)", beta="movbeta(r_stock, r_market, 60)")
```

**Centred windows** put the window around t: `cmovavg(x, 5)` averages x[+2] ... x[-2] (an even n has one more lag
than leads, `cmovavg(x, 4)` is x[+1] ... x[-2], as pandas' `rolling(n, center=True)`), missing at both ends until the
window is full; every moving function has one (`cmovsum`, `cmovsd`, `cmovvar`, `cmovmin`, `cmovmax`, `cmovcov`,
`cmovcorr`, `cmovbeta`). In a model the leads are leads: the model is forward-looking and is solved as such.
**Expanding windows** use every period up to t, within each entity: `cumavg(x)`, `cumsum`, `cumsd`, `cumvar`,
`cummin`, `cummax`, `cumcov(x, y)`, `cumcorr(x, y)` and `cumbeta(y, x)`, as pandas' `expanding()` (missing values
skipped). They have no fixed lags, so they work on data (derived series, `data.eval`, regressors) and are refused in
models.

```python
data = data.derive(trend="cmovavg(y, 9)", record="cummax(y)", running_mean="cumavg(dlog(p))")
```

**Where a value stands in its window**:

- `movzscore(x, n)` is (x - mean) / standard deviation over the last n periods
- `movrzscore(x, n)` the robust form, (x - median) / (1.4826 × the median absolute deviation)
- `movpctrank(x, n)` the percentile rank of x among the n values of its window, itself included (100/n for the
  smallest, 100 for the largest; tied values share the average of their ranks, 100 (below + (equal + 1) / 2) / n)
- `movquantile(x, n, q)` the q quantile of the window (linear interpolation, as pandas and numpy)

They are missing as the other moving functions
are, and a constant window's z-score is missing rather than infinite. `expzscore(x)`, `exprzscore(x)` and
`exppctrank(x)` use every period up to t (data only). Against a fixed reference span,
`pymetrix.heatmap.normalise(data, series, "pctrank", reference=("2010", "2019"))`.

```python
data = data.derive(stress="movpctrank(spread, 60)", surprise="movrzscore(dlog(ip), 36)", p90="movquantile(gr, 120, 0.9)")
```

**Conditions** give 1 where they hold and 0 where they don't:
- comparisons: `<`, `<=`, `>`, `>=`, `==` and `!=`;
- joined with `and`, `or` and `not`;
- for example `recession = gy < 0` or `boom = gy > 5 and gy[-1] > 5`.

**Missing values:** where a value in the condition is missing, the result is missing too, not 0. So a dummy never
silently turns a gap into a "no".

**Uses:**
- **dummies:** made with **Data → Calculate series**;
- **regressors** written in the equation, such as `c ~ y + (gy < 0)`;
- **switches in models**, such as `i ~ (infl > 2) * rule + (infl <= 2) * floor`;
- **shading in charts:** `shade="recession"`.

`data.keep("y", "c")` keeps some series and `data.drop(...)` removes some;
`data.select(where=..., span=...)` keeps some periods or rows.

### Index numbers: rebasing, splicing, deflating and chain-linking

Four formula functions work in any derived series (**Data → Transform → Index numbers…** writes them for you):

- `rebase(cpi, 2020)` is 100 on average over 2020 (its quarters or months averaged); `rebase(cpi, "2020Q1", 1)` is 1
  in one quarter, `rebase(cpi, "2019:2021")` 100 over a span;
- `splice(old, new)` joins a discontinued series and its replacement at the first period both have, the old series'
  growth carried back on the new level by the ratio of the two there; `splice(old, new, "2015", "difference",
  "forward")` links by the difference over 2015 and carries the new series forward on the old level;
- `deflate(nominal, price, 2020)` is the series in 2020 prices, `nominal * 100 / rebase(price, 2020)`;
- `implicit_deflator(nominal, real)` is the price index a series and its volume imply, `100 * nominal / real`.

```python
data = data.derive(cpi20="rebase(cpi, 2020)", cpi_long="splice(cpi_old, cpi20)", real_c="deflate(c, pc, 2020)")
```

They use the whole series (its average over the base), so they cannot be lagged inside a formula or used in a model:
make the series, then use `cpi20[-1]`. The same functions work on pandas series, with `link_factor(old, new)` for
the factor a splice used.

The series they make describe themselves (`data.variables[name]`, saved with the project and kept when the steps
replay):

| Series | `base_period` | `prices` | Also |
| --- | --- | --- | --- |
| `rebase(cpi, 2020)` | `"2020"` | the input's | `measure` index; the value at the base in `extra["index"]` |
| `splice(old, new)` | the kept series' | the kept series' | its units; the overlap and method in `extra["index"]` |
| `deflate(c, pc, 2020)` | `"2020"` (without a base: the price index's own) | constant | `c`'s units |
| `implicit_deflator(c, c_real)` | `c_real`'s | | `measure` index |
| `with_index` | the base (the first period by default) | | `measure` index; the formula and weight period in `extra["index"]` |
| `with_chain_linked` | the reference year (`"2020/21"` for a year from April) | chained | the components' units; the method in `extra["index"]` |
| `with_contributions` | | | units percent and percentage points |

From a series per item or component (prices with quantities, or with current-price values):

```python
from pymetrix import chain_link, contributions_to_growth, price_index, quantity_index

p = price_index(prices, quantities, formula="fisher", chained=True)       # or laspeyres, paasche, tornqvist
cl = chain_link(values, prices, method="annual-overlap", reference=2020)  # components, total, discrepancy
pp = contributions_to_growth(values, prices, method="fisher")             # percentage points, adding up exactly
yy = contributions_to_growth(values, prices, method="annual-overlap", change="year")  # to the change on a year before
```

**Lowe and Young.** A consumer price index is weighted by a household budget survey's year, the weight reference
period b, and compared with a later price reference period 0. `formula="lowe"` keeps b's quantities,
`sum p_t q_b / sum p_0 q_b`; `formula="young"` keeps b's expenditure shares, `sum s_b p_t / p_0` (*Consumer Price
Index Manual* 2020, paragraphs 9.53-9.58). Only the weight period needs quantities or values.
`price_update_weights` price-updates b's weights to 0 as the Manual's Table 9.2 does; the Young index with them is
the Lowe index:

```python
cpi = price_index(prices, values=spending, formula="lowe", weight_period=2015, base="2017-12")
w = price_update_weights(shares_2015, prices, 2015, "2017-12")   # weight, factor, updated, share (adds up to 100)
```

`chain_link` follows the IMF *Quarterly National Accounts Manual* (2017, chapter 8): each component at the previous
year's average prices, linked by the annual overlap (the quarters add up to the annual chain-linked volume), the
one-period overlap (`"one-period-overlap"`: the Manual's one-quarter overlap at the fourth quarter, or a one-month
overlap at December for monthly data; `"one-quarter-overlap"` still works) or the over-the-year technique, and
scaled so the reference year's sum is its current-price value.
Values at previous-year prices can be given instead of prices (`previous_year_prices=`, annual overlap only).
Chain-linked components do not add up to the chain-linked total, except in the reference year and, for the annual
overlap, the year after; the `discrepancy` column shows the gap. `contributions_to_growth` gives the BEA's additive
contributions for a chained Fisher aggregate and the QNA Manual's for the annual-overlap volume. With
`change="year"` they add up to the change on the same period a year before (the four-quarter or 12-month change):
for the annual-overlap volume by the QNA Manual's equation (31) (paragraph 8.88), for the chained Fisher and
Laspeyres indices as the year's period contributions, each weighted by the aggregate's level at its start relative to
a year before. On a dataset,
`with_index`, `with_chain_linked` and `with_contributions` add the results as series, as the dialog does; on a panel,
each entity is indexed or chain-linked on its own, to its own base and reference year (an error with one entity's
data names it).

**Fiscal years.** `year_start=` links quarterly or monthly data on years that start in another month: `4` (or
`"april"`) for April-March, `7` for July-June. The three techniques then use those years (the one-period overlap
links at the January-March quarter, or at March for monthly data), and the reference year is one of them, named as
pandas names a `Y-MAR` year, by the calendar year it ends in:

```python
cl = chain_link(values, prices, year_start=4, reference=2021)   # or reference="2020/21": April 2020 to March 2021
cl.attrs                     # method, reference, year_start, link_period, years
pp = contributions_to_growth(values, prices, method="annual-overlap", year_start=4)
```

In the dialog it is **Year starts in**, under Advanced. January, the default, is the calendar year.

**Compiling official statistics, and SDMX output.** The plugin pymetrix-official-stats (`pip install
"pymetrix[official-stats]"`, not in `[all]`) compiles price indices and quarterly national accounts rounds (benchmarking
by Denton or Cholette-Dagum, and reconciliation with control totals, as in the IMF QNA Manual). With its `[sdmx]`
extra (pysdmx), `pymetrix_official_stats.sdmx` takes an office's own SDMX data structure and code lists
(`read_structure`), turns a compiled index into SDMX's long form (`sdmx_frame`), checks it against the structure
(`validate`) and writes SDMX-CSV 1.0 or 2.0 or SDMX-ML 2.1 or 3.0 for transmission (`write_sdmx`). It is in code only
for now; the [plugin's README](../packages/pymetrix-official-stats/README.md) has a worked example. Core pymetrix reads
SDMX (`sdmx://`) and writes none.

### Samples

```python
precrisis = Sample(end="2007Q4")
core = Sample(("1995Q1", "2019Q4"), country=["DEU", "FRA", "ITA"])
large = Sample(where="pop > 1e6")
by_country = Sample(windows={"DEU": ("1991Q1", None), "*": ("1980Q1", None)})

data = data.with_sample(core & large)     # the active sample, as EViews' smpl
model.fit(data)                           # estimation, tests, tables and graphs use it
model.fit(data, span=precrisis)           # an explicit span or Sample replaces it for one call
data = data.with_sample(None)             # all the data again
core.describe(data)                       # "380 of 1200 rows, 3 country, 1995Q1 to 2019Q4"
```

A sample belongs to the dataset (it is saved with it) and the line that sets it is
recorded, so scripts and projects replay it; there is no hidden global sample. It only
selects rows: lags reach back before it and never cross entities, and generated or
derived series are computed over all the data, unless the sample is given to `with_series`
(below).
Conditions are kept as text and applied each time; results record the sample they
used. A condition (`where=`, here and in estimation) is pandas' row-condition syntax, checked before it runs:

- column and axis names (in backticks if they have spaces)
- numbers, text and dates in quotes (`time >= '2000Q1'`)
- comparisons
- `in` and `not in` with a list (`country in ['DEU', 'FRA']`)
- `and`, `or`, `not` (or `&`, `|`, `~`)
- arithmetic
- the functions `abs`, `sqrt`, `exp`, `log`, `log10`, `log1p`, `expm1`, `floor`, `ceil`, the trigonometric ones and
  `arctan2`

Anything else, such as `@` references to Python variables, `.` attribute access or other functions, is
refused with an error saying what was found, so a project from someone else cannot run code through a condition. `&`, `|` and `~` combine samples. In the app: **Data → Sample → Create named sample…** names one,
**Data → Sample → Set active sample…** makes it a dataset's active sample; the data window, its graphs
and the start and end fields of every dialog then show that sample. Results estimated
on the old sample are then out of date: **Recalculate** estimates them again on the new one.

**Assigning within a sample.** `with_series(..., within=...)` assigns only the rows a sample selects and keeps the
others' values, as EViews' `smpl 2000q1 2010q4` followed by `y = ...` does. `within` is a `Sample` (periods,
entities, `where=` conditions, windows per entity), a `(start, end)` span or `"start:end"`. A new series is missing
outside the sample; a value of `None` makes a series of missing values (EViews' `series y`), or missing values in the
sample's rows:

```python
data = data.with_series(y=None)                                          # a series of missing values
data = data.with_series(y="x / 2", within=("2000Q1", "2010Q4"))          # only 2000Q1 to 2010Q4
data = data.with_series(gdp="gdp[-1] * 1.02", within=Sample(start="2025Q1"))   # extend gdp by 2% a quarter
data = data.with_series(d="1", within=Sample(where="u > 8", country=["FRA"]))  # rows of a panel
```

Lags reach outside the sample. A formula that uses the series it assigns is computed one period at a time, each
period seeing the values assigned before it, as in EViews: the third line compounds from the last value before
2025Q1. A lead, or the series at the same period, sees the values before the call. Without `within` a formula is
computed once over every row from the values before the call, as before. In the app, **Data → Calculate series…**
has **Within** under Advanced, with Keep up to date unticked: a named sample, or a first and last period. **Keep up to date** (a derived series) and
**Within** do not go together: a derived series follows its formula in every period. `with_each(..., within=...)` does
the same for each of several series.

**An empty dataset.** `Dataset.empty("Q", "1990Q1", "2030Q4")` (**File → New dataset…**; EViews' `wfcreate q 1990q1
2030q4`) has every period from the first to the last and no series; its time axis is named `time`. The frequency is
`Y`, `Q`, `M`, `W` or `D` (`Y-JUN`, `Y-MAR` or `Y-SEP` for fiscal years from July, April or October; `A` reads as
`Y`). Fill it with `with_series`, or type values in with the spreadsheet. The step is recorded, so the script and the
project rebuild it.

**Fiscal years.** Read a column of fiscal years at their frequency: `Y-JUN` (July to June: Australia, New Zealand's
government, Pakistan), `Y-MAR` (April to March: India, Japan, the UK's government, Canada) or `Y-SEP` (October to
September: the US federal government). A label that names both calendar years is read as written: `2022-23`,
`2022/23`, `2022/2023` and `FY2022/23` are all the year from 2022 into 2023. A plain year is ambiguous, and sources
differ:

- pymetrix, like pandas, names a fiscal year by the calendar year it **ends** in: `Y-MAR` 2023 is April 2022 to March
  2023. This is the default.
- Other sources name some fiscal years by the year they **start** in, and there is no general rule, even within one
  source. The IMF's WEO names India's April 2023 to March 2024 as 2023, but Pakistan's and Egypt's July 2022 to June
  2023 as 2023, and it converts Australia's and New Zealand's to calendar years. The WEO states each country's mapping in
  its methodology notes (`FY(t/t+1) = CY(t)`: by the start year; `FY(t-1/t) = CY(t)`: by the end year). For data
  named by the start year, give `fiscal_label="start"`:

```python
imf = Dataset.read("weo_india.csv", time="year", freq="Y-MAR", fiscal_label="start")   # 2023 is April 2023 - March 2024
abs_ = Dataset.read("abs.csv", time="year", freq="Y-JUN")                             # 2022-23 is July 2022 - June 2023
```

Read the wrong way, every value lands a year early or late, and nothing else looks wrong: check the source's notes.
Read through `sdmx://IMF`, the WEO's own statement of each country's rule is used (`fiscal=1`; see *Data from FRED, the
World Bank and SDMX services*).
In **File → Load data…**, Fiscal years named by appears for the fiscal frequencies; the choice is kept in the recorded
call and in the load's notes (`meta.extra["loads"]`). Plain years read at a fiscal frequency without it get a note
too, saying they were named by the year they end in. Labels such as `2022-23` at calendar years (`Y`), or with no
frequency, are refused, naming the fiscal frequencies, rather than read as months; a label whose years are not
consecutive (`2022-24`) is refused at its row.

**Data with no dates.** `Dataset.from_frame(df, start="1990Q1", freq="Q")` dates a frame that has no time column (row
numbers, or a plain integer index, which is dropped) one period per row from 1990Q1, as R's `ts(x, start = c(1990,
1), frequency = 4)`; `Dataset.read("file.csv", start="1990Q1", freq="Q")` does the same for a CSV or Excel file
(**File → Load data…**, Dates start at, with the Frequency). A NumPy array goes through a frame:
`Dataset.from_frame(pd.DataFrame(a, columns=["y", "x"]), start="1990-01", freq="M")`. The start must begin a period of
the frequency (`1990`, `1990Q1` or `1990-01` for quarters; not `1990-03`), and is refused, not rounded, otherwise.

`with_series` stays static (like EViews' `genr`); `derive` is dynamic. In code both add or
replace; a replaced series keeps its label and units but not its source or vintage, which
described the old values. The dialogs that add series (**Calculate series**, **Add to dataset**) refuse a name the dataset already
has unless **Replace existing series** is ticked. A series of another frequency is refused rather than
turned into missing values: a dataset has one frequency, so convert it first (`to_freq`;
**Data → Transform → Convert frequency…**) or keep it in a dataset of its own. A panel's entities
add up to totals with `aggregate` (**Data → Panel → Aggregate over entities…**). Recipes
are saved in Parquet files and projects. Taking a subset or converting the
frequency keeps the values but drops the recipes. Two-sided filters revise
their history when the series changes, as with a new release. A derived
series' vintage is that of its most recent input. In the app: **Data → Calculate series…** (Keep up to date, on by default), and **Keep up to date** in **Data → Transform → Filter (trend and cycle)…** (on by default; the
trend and cycle are added to the dataset itself).

**One formula for several series.** `with_each` makes a series for each of several, from a name
template and a formula template:

```python
data = data.with_each("gdp cons inv", "{x}_g", "100*d(log({x}))")   # gdp_g, cons_g, inv_g
data = data.with_each("ip_*", "{1}_growth", "100*dlog({x})")         # ip_us -> us_growth, ip_de -> de_growth
data = data.with_each("*_sa", "{x}_r", "{x} / cpi * 100", derived=True)
from pymetrix.data import preview_each
preview_each(data, "ip_*", "{1}_growth", "100*dlog({x})")   # the rows and their checks; nothing made
```

The series are listed (spaces or commas), matched by wildcards (`*` any run of characters, `?` one) or both;
`{x}` is each series and `{1}`, `{2}`... the parts its wildcard matched (each `*` as much as it can, left
first); `{{` and `}}` are literal braces. Names the dataset has already are refused unless `replace=True`. It
is recorded, and written in scripts, as the one `with_series` (or, with `derived=True`, `derive`) call it
makes, every new series written out:
`data = data.with_series(us_growth='100*dlog(ip_us)', de_growth='100*dlog(ip_de)')`, so the script replays
the same whatever series are added later. In the app: **Data → Calculate series…** with **For each** filled
in (or pick series in a dataset's series list and press **Generate for each…**); Series and Formula are then
the templates, and a preview lists every new series, its formula and any problem (a name that is not valid,
a formula that does not parse or uses a missing series, a name made twice, a series that exists: tick
**Replace existing series**) before OK. On a panel each is computed within each entity, as any formula is.

### Descriptive statistics and correlations

```python
data.describe()                                     # count, mean, std, min, quartiles, max, skewness, kurtosis
data.describe(["dly", "dlc"], percentiles=(0.05, 0.5, 0.95))
data.corr(["dly", "dlc", "dli"], method="spearman")  # or "pearson" (the default), "kendall" (tau-b)
data.cov(["dly", "dlc"])                            # n - 1 denominator, each pair over the periods both have
data.partial_corr(["dlc", "dli"], given=["dly"])   # correlations of residuals on a constant and dly
data.crosscorrelogram("dly", "dlc", lags=12)        # corr(dly(t), dlc(t+k)), k = -12 ... 12; band ±1.96/sqrt(T)
data.autocov("dly", lags=12)                        # autocovariances (sums over T) and the autocorrelations
data.coskewness(["dly", "dlc"])                     # the n x n² matrix M3 of standardized co-skewness
data.cokurtosis(["dly", "dlc"], form="pairs")       # mean(e_i³ e_j) for each pair; also standardized=False
data.systematic_comoments(["dlc", "dli"], market="dly")  # beta, co-skewness, co-kurtosis and their betas
```

Skewness and kurtosis are the bias-corrected sample statistics (G1 and G2: pandas' `skew` and `kurt`, Excel's
SKEW and KURT, scipy's with `bias=False`); kurtosis is *excess* kurtosis, 0 for a normal. All use the active
sample. In the app: **Data → Statistics → Descriptive statistics…** and **Correlations…** (correlations,
covariances, partial correlations, co-skewness, co-kurtosis or systematic co-moments), and **Test →
Cross-correlogram…** (leave y empty for autocovariances); each records the call it stands for.

Co-skewness and co-kurtosis are the higher-moment counterparts of the covariance matrix used in portfolio choice
and asset pricing. With e the deviations from the means divided by the standard deviations, over the periods every
series has, co-skewness is S_ijk = mean(e_i e_j e_k) and co-kurtosis K_ijkl = mean(e_i e_j e_k e_l): the default
`form="matrix"` gives all of them as M3 = E[e (e ⊗ e)'] (n x n², columns labelled `"j,k"`) and M4 (n x n³);
`form="pairs"` the n x n tables mean(e_i² e_j) and mean(e_i³ e_j) usually reported for two assets. Moments divide by
T (the finance convention, as R's PerformanceAnalytics `M3.MM` and `M4.MM`), so the diagonal is each series'
skewness g1 and kurtosis b2 (not in excess: 3 for a normal) with the T denominator, scipy's with `bias=True`;
`describe()` shows the bias-corrected G1 = g1 √(T(T−1))/(T−2) and excess G2 = ((T+1)(b2−3)+6)(T−1)/((T−2)(T−3)).
The standardized versions do not change when a series is shifted or rescaled. `systematic_comoments` relates each
series to a market series: beta, the standardized co-skewness mean(d_i d_m²)/(σ_i σ_m²) and co-kurtosis
mean(d_i d_m³)/(σ_i σ_m³), and the co-skewness and co-kurtosis betas mean(d_i d_m²)/mean(d_m³) and
mean(d_i d_m³)/mean(d_m⁴) (Kraus and Litzenberger 1976; Harvey and Siddique 2000).

Rounding (heaping) in survey answers, such as expected inflation given as 5 or 10 per cent:

```python
rd = rounding_diagnostics(data, "expected", bases=(5, 10), by=["month"], tenure=True)
rd.summary()                         # share rounded at each base; mean and median with and without the rounders
rd.by["tenure"]                      # by each respondent's 1st, 2nd, ... answer (panels)
data = data.with_series(**rd.flags)  # expected_round5, expected_round10: 0/1, for any estimator
```

The bases are in the answer's units (`scale=100` checks percent answers on basis-point bases), decimals are compared
within a tolerance, and `zeros="drop"` leaves zero answers out, since zero is a multiple of every base. In the app:
**Data → Statistics → Rounding in survey answers…**.

### Business-cycle dating

When did recessions begin and end, and how long and deep were they? **Data → Statistics → Date business cycles…**
finds a series' peaks and troughs with the rules the NBER's dating was first automated with, and measures the phases
between them. Help topic: **Business-cycle dating**.

```python
from pymetrix import Dataset, HP, concordance, date_cycles

data = Dataset.example("sample_macro").derive(ly="100*log(y)")
dating = date_cycles(data, "ly")               # quarterly: Harding and Pagan's BBQ; monthly: Bry and Boschan
gap = date_cycles(data, "ly", detrend=HP())    # the growth cycle: turning points of the deviation from trend
dating.turns                                   # each peak and trough, its period and value
dating.phase_frame                             # each complete phase: duration, amplitude, cumulative movement, excess
dating.summary()                               # their averages for expansions and recessions
dating.plot()                                  # the series, its recessions shaded, peaks and troughs marked
data = data.with_series(recession=dating.phases)   # 1 in recession: shading, or the events of early_warning
concordance(dating, gap)                       # share of periods in the same phase, with Harding and Pagan's HAC t-test
date_cycles(data, "ly", min_cycle=6)           # any rule can be changed: k, min_phase, min_cycle, ends
```

BBQ (Harding and Pagan 2002) takes the local peaks and troughs within two quarters and censors them: peaks and
troughs alternate, phases last at least 2 quarters and cycles at least 5, and none is dated within 2 quarters of the
ends. Bry and Boschan's (1971) monthly procedure replaces extreme values, finds the turning points in a 12-month
moving average and traces them back through a Spencer curve and a short moving average to the series, with phases
of at least 5 months and cycles of at least 15. A recession runs from the period after a peak through the trough, as
the NBER's (`recessions("nber")`). On US real GDP, BBQ finds six of the NBER's seven recessions of 1959-2009 within
three quarters, all but 2001, and none the NBER does not date (see the validation page). A panel is dated entity
by entity; `dating.concordance()` then compares every pair.

## Forecast rounds and backtests

Task pages: [Run a forecast round: baseline, judgement, scenarios, report](../src/pymetrix/howto/run-a-forecast-round.md) and [Check a forecast's record (backtest)](../src/pymetrix/howto/check-a-forecasts-record.md).


```python
rnd = ForecastRound.from_forecast("2026Q3 baseline", var.forecast(data, ("2026Q4", "2028Q4")), data=data)
rnd = rnd.adjust("gdp", {"2026Q4": -0.3}, reason="port strike")   # judgement, logged with the path before
rnd.plot(data)                                                     # fan chart: 30, 60 and 90 per cent
store = ForecastStore("forecasts"); store.save(rnd)
store.compare("2026Q2 baseline", "2026Q3 baseline")                # revisions between rounds
store.accuracy("gdp", data)                                        # the rounds' real-time track record
store.scores("gdp", gdp_vintages, rounds=["2026Q2 baseline", "2026Q3 baseline"], outcomes="first")
store.errors("gdp", gdp_vintages, outcomes=3)                      # each forecast, its outcome and why any is not scored

bt = backtest(var, data, ("2015Q1", "2022Q4"), horizon=8)          # re-estimate and forecast at each origin
bt.accuracy(); bt.compare(bvar_bt, "gdp", horizon=4)               # Diebold-Mariano (HLN)
```

The store scores every round it holds against `data` as given unless told otherwise. `rounds=` names the
official rounds, so a stress scenario saved beside the baseline does not enter the record (an unknown or repeated
name is refused). With the series' vintages (`read_vintages`, a `VintageTable`) as the data, `outcomes=` chooses the
release each forecast is scored against: `"first"`, `"latest"` (the default with vintages) or a fixed maturity `k`
(each period's k-th release). A period whose chosen release is not out yet is excluded and said so in `errors`, never
scored against a later release. `path="model"` scores the paths before judgement on the same targets as the issued
ones. Each frame's `attrs["provenance"]` records the rounds, the outcome release and the rows left out.

`backtest(..., vintages={origin: dataset_as_released_then})` makes the evaluation
real-time (in **Forecast → Evaluate → Backtest…**, the **Vintages** field: `2015Q1=v2015q1, ...`, one
dataset for each origin), and `window=40` estimates on the last 40 periods at each origin
(a rolling window) instead of all of them. With the vintages, `outcomes=` chooses the release the forecasts are
scored against, as for stored rounds: `"first"` (each period's first release among the origins' data), `"latest"`
(the data, as by default) or `k` (its k-th release); a target whose release is not in the vintages, such as one after
the last origin, is not scored (the dialog's **Score against** under Advanced settings). The **Forecast** menu has Make round, Adjust round,
Fan chart, Save round, Compare rounds, Backtest, Combine forecasts, Learner race, Compare backtests,
Compare many forecasts, Superior predictive ability and Evaluate probability forecasts.

In the app the data follow the work from one step to the next. **Next → Forecast…** on a
fit (and **Forecast → Forecast…** once a model is chosen) fills **Data** in with the
dataset the model was estimated on, and says so under **Estimated model** ("Estimated on:
release"). Choosing another dataset is allowed and said, under **Data** before the step
runs and in the forecast's window afterwards ("Forecast uses data; model estimated on
release"); where nothing records the estimation data and several datasets have the
model's series, **Data** starts empty and OK waits for a choice. **Backtest…** does the same:
**Data** starts on the model's estimation data, other data chosen are said under it
("Backtest uses data; model estimated on release"), and where the estimation data are not
recorded and several datasets have the model's series, **Data** starts empty and OK waits
for a choice ("Choose the data to backtest on"). **Make forecast round…**
starts **Data used for this forecast** on the dataset the forecast was made from, and its
preview's **Last observed** row (e.g. "Last observed gdp: 2024Q4") is the cutoff the round
records; for a model solution or a forecast placed in the session, whose data are not
recorded, it starts empty, and a round made so records its cutoff as not known. **Compare
rounds…** asks for the **Round store** first and lists its rounds under **Earlier round**
and **Later round**, each with when it was made and its last observed period; on a round
saved to a store, **Next → Compare with a saved round…** opens it with that store, the
round as the later one and the round saved before it as the earlier one.

### Fan charts with a balance of risks

```python
fan = fan_chart(rnd, "cpi", backtest=bt, skew=[0, 0, 0.1, 0.2, 0.3, 0.3, 0.3, 0.3], thresholds=[1, 3])
fan.plot()             # nine bands of 10%, the darkest around the path, 90% in all, after the history
fan.quantiles()        # by period: the 5%, 15%, ..., 95% quantiles
fan.probabilities()    # by period: the probability of being below 1 and above 3
rnd.fan("cpi", uncertainty=0.8, skew=0.2)         # the same from the round, with the uncertainty given
TwoPieceNormal.bank(2.0, 0.8, 0.2).quantile(0.9)  # one period's distribution: mode, uncertainty, skew
```

A fan chart as the Bank of England draws it: in each period a two-piece normal whose mode is the round's path,
with an uncertainty and a skew, the balance of risks, which the Bank reports as the mean less the mode
(positive for upside risks; `skew_measure="gamma"` takes the Bank's gamma instead). The uncertainty is given,
one number or one per period; or, with `backtest=`, the backtest's root mean squared error at each horizon, as
the Bank starts from its past forecast errors; or the forecast's own standard errors. Horizons count from the
round's last period of data. The bands are the narrowest with each probability, around the mode (the Bank's;
`bands="equal-tailed"` for bands between quantiles), and `fan.scores(data)` scores each period's density
against the outturn (PIT, log score, CRPS). **Forecast → Fan chart…** does the same; the help topic "Fan charts
and the balance of risks" has the formulas.

### Evaluating forecasts

A backtest keeps each forecast's predictive standard deviation and scores its density
against what happened: the log score (higher is better), the CRPS (lower is better, in the
variable's units) and the PIT. Forecasts with standard errors are scored as normal
densities; Bayesian VARs from their simulated draws. Dynamic forecasts from equations with
a lag of their own target have standard errors too: analytic where the equation is linear in
the target's lags (`c ~ c[-1] + y`), simulated otherwise (`dlog(c) ~ dlog(c)[-1]`; see
`FittedEquation.forecast`), so they are scored as normals with them.

```python
bt.plot("gdp", horizon=4)                  # the forecasts four periods ahead against the outturns
bt.plot_accuracy()                         # the RMSE by horizon
backtest_figure({"var": var_bt, "ols": ols_bt}, "gdp", horizon=1)   # several models in one chart (Forecast → Evaluate → Plot forecasts and outturns…)
bt.density_accuracy()                      # log score, CRPS, coverage of the 50% and 90% intervals
bt.evaluation()                            # p-values: efficiency, PIT calibration, interval coverage
bt.efficiency("gdp", 4)                    # Mincer-Zarnowitz: outcome = a + b forecast, a = 0, b = 1
bt.pit_test("gdp", 1); bt.plot_pit()       # Berkowitz; PIT histograms
bt.interval_test("gdp", 1, coverage=0.9)   # Christoffersen: coverage and independence of the misses
bt.compare(other, "gdp", 4, loss="crps")   # Diebold-Mariano on any loss: squared, absolute, crps, log score
bt.compare(other, "gdp", 1, test="giacomini-white")
small.compare(large, "gdp", 1, test="clark-west")    # nested models
bt.encompasses(other, "gdp", horizon=4)            # Harvey-Leybourne-Newbold

combo = combine_forecasts({"var": var_bt, "bvar": bvar_bt, "ols": ols_bt}, method="inverse_mse")
combo.weights_table(); combo.density_accuracy()      # a combination is a backtest too
anchored = combine_forecasts({"var": var_bt, "bvar": bvar_bt, "ar": ar_bt}, anchor="ar")   # shrunk towards the AR by the weight that did best so far
guarded = combine_forecasts(many_bts, guard_loss=3, guard_spread=3)    # a member far worse so far, or far off at a date, is left out
race = learner_race("gc ~ gc[-1] + gy[-1]", data, ("2016Q1", "2022Q4"))   # OLS, elastic net, forest, boosted trees, k-NN: backtested, ranked, pooled (Forecast → Evaluate → Learner race…)
learner_race("gc ~ gc[-1] + gy[-1]", data, ("2016Q1", "2022Q4"), tune={"elastic net": {"l1_ratio": [0.2, 0.8]}})   # settings re-chosen at each origin
race.summary(); race.best; race.combination; race.predict(data, ("2025Q1", "2025Q4"))

spa(ols_bt.losses("gdp", 1), {"var": var_bt.losses("gdp", 1)})      # does any model beat the benchmark?
ols_bt.spa({"var": var_bt}, "gdp", horizon=1)      # the same from the backtests (Forecast → Evaluate → Superior predictive ability…)
model_confidence_set({n: b.losses("gdp", 1, "crps") for n, b in backtests.items()})
forecast_confidence_set({"ar": ar_bt, "arx": arx_bt}, "gdp", horizon=4, outturn=first)   # from the backtests (Forecast → Evaluate → Compare many forecasts…)
bt.estimation_samples()                    # each origin's refit: first and last period, rows used
```

**Calibration and the tails.** A calibrated density forecast's PITs are uniform. Forecasts h steps ahead overlap, so
their PITs are correlated up to h − 1 lags even when the model is right, and tests that assume independence
(chi-squared, Berkowitz) then overstate the evidence. **Forecast → Evaluate → Density calibration tests…** gives the
tests that allow for it and the tail-weighted scores (help topic *Evaluating density forecasts*):

```python
bt.plot_pit(["gdp"], horizon=4)            # the PIT histogram with each bin's 90% band if calibrated
bt.pit_histogram("gdp", 4)                 # counts, heights and bands (binomial one step ahead, long-run variance beyond)
bt.density_calibration()                   # p-values: chi-squared, Rossi-Sekhposyan KS and CvM, Knüppel, Berkowitz
bt.density_calibration(interval=(0, 0.25)) # Rossi-Sekhposyan over the lower tail of the PITs (bootstrapped)
bt.knuppel("gdp", 4)                       # Knüppel (2015): the first four raw moments of sqrt(12)(PIT - 1/2)
bt.rossi_sekhposyan("gdp", 4, statistic="cvm")   # block multiplier bootstrap beyond one step
bt.weighted_accuracy(threshold=0.0)        # Gneiting-Ranjan quantile-weighted CRPS (left, right, centre, tails) and below 0
bt.compare(other, "gdp", 4, loss="crps left")    # which model forecasts the lower tail better
```

The same functions take any PITs and densities: `pymetrix.stats.knuppel(pit, horizon=4)`, `rossi_sekhposyan`,
`pit_uniformity`, `pit_histogram`, and the weighted CRPS as `crps_normal(y, mean, sd, weight="left")`,
`crps_sample(y, draws, threshold=0.0)`, `crps_mixture(...)` or `crps_quantiles(y, quantiles)`. An at-risk
backtest's predictive distributions (any `fit=`) are scored the same way, and a quantile bridge's nowcast backtest
carries its skewed-t densities into `as_backtest()`, so the same tests apply to quantile nowcasts, allowing for the
quarters ahead. A logit or probit backtest's PIT histogram is Czado, Gneiting and Held's
non-randomised PIT of the 0/1 outcomes. With a few dozen forecasts the tests have little power, and the bootstrapped
ones reject somewhat too often beyond one step ([validation](validation.md) gives the Monte Carlo).

Backtests compared, pooled or ranked must score each target against the same outturn. If one was scored against
the first release and another against the latest data, `compare`, `encompasses`, `spa`, `combine_forecasts` and
`forecast_confidence_set` refuse them, naming the first period that differs and both values; `outturn=` (in the
dialogs, **Outturn dataset**) gives the outturn to rescore them all against, and the result records it. The
confidence set's notes say which outturn its losses use and how many common targets they cover. A backtest's
**Accuracy** table says in its notes which outturn its errors were measured against, and its count is the forecasts
that backtest scored, its own and not a sample shared with others. **Estimation samples** (`bt.estimation_samples()`,
from `bt.samples`) gives the rows each origin's refit was estimated on, a different count, with the row condition
kept from the fit (inherited from the dataset's active sample, or overridden by the fit's own span) and the window.

Combination weights (equal, inverse MSE, or regression weights summing to one) are
estimated in real time: at each origin only from outcomes known by then. For backtests whose origins are periods, a
target's outcome is known once the origin has reached it. For nowcast backtests (`NowcastBacktest.as_backtest()`),
whose origins are days, an outcome counts as known from the day after the end of the period `publication_lag` periods
after its target: with the default 1, a quarter's outcome once the next quarter has ended
(`combine_forecasts({"dfm": dfm_bt.as_backtest(), "bridge": bridge_bt.as_backtest()}, publication_lag=2)` waits a
quarter more; in Forecast → Evaluate → Combine forecasts…, the advanced **Publication lag**, shown when a backtest
chosen has days as origins). With
non-negative weights the combination's density is the linear pool of the members'
densities. The tests are also functions in `pymetrix.stats` for any forecasts
(`mincer_zarnowitz`, `encompassing`, `giacomini_white`, `clark_west`, `christoffersen`,
`berkowitz`, and the scoring rules). SPA and the model confidence set need the arch
package. These follow Elliott and Timmermann, *Economic Forecasting* (2016),
chapters 14 to 18.

Asymmetric losses (chapter 2) price over- and under-forecasts differently:

```python
from pymetrix.stats import linex_loss, linlin_loss, stepm

bt.compare(other, "gdp", 1, loss="lin-lin", tau=0.8)   # under-forecasts cost four times as much
bt.compare(other, "gdp", 1, loss="linex", a=0.5)       # exponential in under-forecasts
linlin_loss(errors, tau=0.8); linex_loss(errors, a=0.5)   # for any errors
stepm(bt.losses("gdp", 1), {"var": var_bt.losses("gdp", 1), "ets": ets_bt.losses("gdp", 1)})   # Romano-Wolf
```

For probability forecasts of events, such as a recession next quarter from a Logit, and
for the direction of change:

```python
from pymetrix.stats import binary_scores, pesaran_timmermann, roc_curve

binary_scores(probabilities, outcomes)     # Brier (against the base rate's), log score, ROC area, Kuipers
binary_scores("p_rec", "rec", data=data)   # two series of a dataset (Forecast → Evaluate → Evaluate probability forecasts…, From: series)
roc_curve(probabilities, outcomes)         # false and true positive rates by threshold
pesaran_timmermann(actual, forecast)       # are the signs right more often than chance?
```

**Probability backtests.** A backtest of a logit or probit equation forecasts, at each origin, the probability of
the event in each period ahead, from the model re-estimated on the data to then, as for any backtest (an expanding
window, or `window=` for a rolling one). Lag the regressors by at least the horizon, so that each forecast uses only
what was known at its origin. The backtest scores each forecast (`log score`, and the squared error, the Brier score)
and its window adds the probabilities against the events, the scores, the ROC curve and the reliability diagram.
**Forecast → Evaluate → Evaluate probability forecasts…** scores one horizon in a table.

The worked example: the probability of a US recession a year ahead from the 10-year less 3-month Treasury spread, as
in Estrella and Mishkin (1998). The yields are the snapshot `treasury_yields` of the finance plugin (the Federal
Reserve Board's H.15, monthly averages, 1982-01 to 2026-09, public domain); the recessions are the NBER's dates in
`pymetrix.recessions`, 1 in each month from the month after a peak to the trough.

```python
from pymetrix import ML, Dataset, Equation, Probit, backtest, recession_series

yields = Dataset.example("treasury_yields")            # needs pymetrix-finance
data = yields.derive(spread="y10 - m3").with_series(rec=recession_series(yields, "nber"))
fit = Equation("rec ~ spread[-12]", family=Probit()).fit(data, span=("1983-01", "1999-12"), method=ML())
bt = backtest(fit, data, ("1999-12", "2025-09"), horizon=12, label="spread")   # 310 origins, 12 months ahead
bt.probability_evaluation("rec", horizon=12, threshold=0.3)   # one table, as the dialog records it
bt.probability_scores()                    # Brier, base rate, skill, log score, ROC area: every horizon
bt.brier_decomposition(bins=10)            # Murphy: reliability, resolution, uncertainty
bt.event_forecasts(threshold=0.3)          # hits, false alarms, Kuipers score, Pesaran-Timmermann
bt.direction_test("rec", 12, threshold=0.3)  # the test alone
bt.plot("rec", horizon=12)                 # the probabilities, the recessions shaded
bt.plot_roc("rec", 12); bt.plot_calibration("rec", 12)   # ROC curve; reliability diagram
```

Twelve months ahead, the 310 forecasts of 2000-12 to 2026-09 reach 0.96 in the recession months of 2001 and 0.81
in those of 2007-09, each made a year before, but only 0.31 in 2020's, a recession the spread could not have foreseen. Their ROC area is 0.69 and, at a
threshold of 0.3, they call 13 of the 28 recession months with a false-alarm rate of 0.15 (Kuipers score 0.31;
Pesaran-Timmermann p < 0.001). Yet their Brier score, 0.100, is worse than the base rate's, 0.082 (skill -0.22): the
inversion of 2022-24 put the probability near 0.8 for 2024 (0.80 in 2024-05), and no recession followed. Over the
targets to 2021-12 alone the Brier score is 0.087 against 0.098 and the ROC area 0.74. Murphy's decomposition says
where the loss is: reliability of 0.029, the gap between the probabilities and how often recessions followed them,
outweighs resolution of 0.011.

Two cautions. The forecasts are pseudo real time: the spread is not revised, but the NBER dates its peaks and troughs
months after they happen (the 2007-09 recession's peak was announced in December 2008), so each origin's model is
estimated on recession months not yet known then. And the three recessions among the targets are three events,
however many months they span: forecasts more than a month ahead overlap, recession months come in runs, and the
Pesaran-Timmermann test, which takes the forecasts as independent, overstates the evidence. The scores are
functions in `pymetrix.stats` for any probabilities (`brier_score`, `murphy_decomposition`, `binary_log_score`,
`roc_curve`, `roc_auc`, `kuipers_score`, `pesaran_timmermann`).

### Early-warning signals and ROC analysis

Task page: [Evaluate early-warning signals of crises](../src/pymetrix/howto/evaluate-early-warning-signals.md).

How well an indicator, or a model's probability, signals an event before it happens (a banking crisis, a recession,
debt distress): its power to signal the event (hit rate, sensitivity) against its false alarms (1 - specificity).
**Forecast → Evaluate → Evaluate early-warning signals…** ranks many candidates at once.

```python
from pymetrix import (choose_threshold, classification_table, early_warning, event_windows, roc_analysis, roc_test)

w = event_windows("crisis", horizon=8, post=4, data=panel)   # target: a crisis starting in the next 8 periods;
                                                             # crisis periods and the 4 after each left out
ew = early_warning(panel, ["credit_gap", "dsr", "reserves"], "crisis", horizon=8, post=4, mu=0.9)
ew.ranking                       # AUROC with DeLong intervals, threshold, hit and false-alarm rates, usefulness, lead time
ew.compare("credit_gap", "dsr")  # DeLong's paired test of their AUROCs
ew.signal_plot("credit_gap", entity="C05"); ew.roc_plot(); ew.threshold_plot()

classification_table(p, target, threshold=0.3)   # 2 x 2 counts; rates with Wilson intervals; noise-to-signal; odds ratio
choose_threshold(x, target, criterion="usefulness", mu=0.8)   # or "youden", "noise_to_signal" (KLR, min_signals guard)
roc_analysis(x, target, method="bootstrap", resample="cluster", partial=0.2)   # by country; McClish's partial AUC
roc_test(x1, x2, target)                          # paired DeLong; outcomes2= for two samples (Welch's t, as pROC)
roc_compare({"a": x1, "b": x2, "c": x3}, target)  # DeLong's chi-square test that K AUROCs are equal; each against the first
roc_test(x1, x2, target, method="bootstrap", partial=0.2)   # partial AUCs: by the paired bootstrap, as pROC

ew = early_warning(panel, ["credit_gap", "dsr", "reserves"], "crisis", horizon=8, post=4, mu=0.9,
                   threshold_by="entity",           # each country's own percentile (KLR), not one level for all
                   model="logit",                   # a logit of the target on the indicators, ranked as "logit model"
                   origins="2000Q1", window=None)   # out of sample from 2000Q1, recursive (window=40: rolling)
ew.out_of_sample.comparison      # in-sample against out-of-sample AUROC, hit and false-alarm rates, usefulness
ew.threshold_path_plot(); ew.compare_all()
```

Out of sample, each period is scored with the threshold (and model) chosen from the data before it, and an outcome
is used only once its window has passed (a publication lag equal to the horizon), so nothing is learnt from the future
(Alessi and Detken 2011; Holopainen and Sarlin 2017); `min_events` delays the first evaluation until that many
events are known, and `fixed_thresholds` judges a rule held fixed.

The target follows Bussière and Fratzscher (2006): 1 in the `horizon` periods before each event starts (or a range,
`horizon=(5, 12)`), the events' own periods and `post` periods after each left out, and periods whose window runs
past the data left out (`censor`); in a panel, per entity. The threshold minimises the policymaker's loss
mu T1 P1 + (1 - mu) T2 P2 (Sarlin 2013; `loss="alessi_detken"` drops P1 and P2, as Alessi and Detken 2011), maximises
the Youden index, or minimises Kaminsky, Lizondo and Reinhart's (1998) noise-to-signal ratio among thresholds that
signal in at least a tenth of the periods. The AUROC's interval is DeLong, DeLong and Clarke-Pearson's (1988), or a
bootstrap of events and non-events, whole entities or blocks of periods (`draws`, `seed`, recorded in provenance).
A logit of the target on several indicators (`Equation("pre ~ x1 + x2", family=Logit()).fit(...)`) gives a
probability that is evaluated as one more indicator; the numbers match R's pROC (see the validation page).

### Conditional forecasts

```python
var.conditional_forecast(data, ("2025Q1", "2026Q4"), {"r": {"2025Q1": 4.0, "2025Q2": 3.75}})
bvar.conditional_forecast(data, ("2025Q1", "2026Q4"), {"r": 3.5})   # a number holds r every period
var.conditional_forecast(data, span, {"pi": Bounds(3, 4)})          # a range: between 3 and 4 every period
var.conditional_forecast(data, span, {"pi": {"2026Q1": Bounds(upper=2.5)}, "r": 4.0})   # one side, with an exact path
var.conditional_forecast(data, span, {"r": 4.0}, shocks=["r"])      # a structural scenario: only the policy shock moves
var.conditional_forecast(data, span, {"r": 4.0}, shock_conditions={"y": 0.0})           # ... and no demand shocks
bvar.conditional_forecast(data, span, {"r": 4.0}, update_posterior=True)                # the conditions inform the parameters
```

With exact conditions, the other variables follow their expected paths given the
conditions (Waggoner and Zha 1999): the most likely shocks that meet them. The result is
the conditional expectation, so it does not depend on how the shocks are identified. The
conditioned values have no uncertainty; the intervals of the others reflect the shocks
the conditions leave free, and, for Bayesian VARs, which impose the conditions draw by
draw, parameter uncertainty.

A condition can also be a range: `Bounds(3, 4)`, `Bounds(lower=3)`, `Bounds(upper=4)`,
`(3, 4)` or `{"lower": 3, "upper": 4}`. Ranges are met in every simulated path: given the
exact conditions, the bounded values are drawn from their normal distribution truncated
to the bounds, by Gibbs sampling one value at a time (Geweke 1991), and the rest of the
path from its distribution given them. A range wide enough never to bind gives the
unconditional forecast, and one that shrinks to a point gives the exact condition. With a
range the forecast is simulated (`draws`, default 5,000 paths for a VAR; `seed`), and its
columns are the mean, sd, median and quantile interval.

`shocks=` names the identified shocks that may move to meet the conditions (structural
scenario analysis, Antolín-Díaz, Petrella and Rubio-Ramírez 2021); the others keep their
usual distribution, so the answer now depends on the identification. When the named
shocks can meet the conditions in many ways the smallest (minimum-norm) combination is
the mean; when they cannot, the forecast is refused. `shock_conditions=` restricts the
structural shocks themselves, written as conditions (`0.0` switches a shock off,
`Bounds(lower=0)` keeps only positive ones).

A Bayesian VAR conditions each posterior draw in turn and does not update the posterior
itself. `update_posterior=True` runs Waggoner and Zha's Gibbs sampler instead: a path
given the parameters and the conditions, then the parameters given the data and that
path, under the fitted prior; the conditions then also inform the parameters.

The forecast records its conditions (`forecast.meta.extra["conditions"]`), and a forecast
round made from it keeps them in its record (`round.conditions`, `round.conditions_table()`),
saved in the store and replayed with the project. **Forecast → Conditional forecast…**
takes conditions as `r[2025Q1:2025Q4]=3.5, i=4`, ranges as `pi=3..4`, `pi>=3` or
`pi[2026Q1:2026Q4]<=4`, and, under Structural scenario, the shocks that may move and
conditions on the shocks.

### Bayesian model averaging

```python
bma = BMA("dlog(gdp)", ["dlog(gdp)[-1]", "spread[-1]", "pmi[-1]", "dlog(credit)[-1]"]).fit(data)
bma.summary()           # inclusion probabilities, averaged coefficients
bma.models_table()      # the most probable models
bma.forecast(data, ("2025Q1", "2025Q4"))   # averaged forecasts (the regressors must be known)
backtest(bma, data, ("2015Q1", "2022Q4"), horizon=1)
```

Every subset of the candidates is a model, with the intercept and any regressors given
in `always`, and every model is equally likely a priori. Zellner's g-prior gives each
model's posterior probability in closed form; g defaults to the benchmark of Fernandez,
Ley and Steel (2001), max(n, K^2). Up to 15 candidates (32,768 models).
**Estimate → Bayesian model averaging…** in the app.

### Nonlinear models and the number of factors

```python
tar = ThresholdAR("dgdp", lags=2).fit(data)     # two AR(2) regimes, split by dgdp[-d] at a threshold
tar.summary(); tar.linearity_test()             # Hansen's sup-F, bootstrap p-value
terasvirta(data, "dgdp", lags=2, delay=1)       # linearity against smooth transition
tar.forecast(data, ("2025Q1", "2025Q4"))        # simulated: multi-step forecasts follow the regimes
pca.factor_criteria()                           # Bai-Ng criteria for the number of factors
```

The threshold and the delay (which lag switches regimes) are chosen by least squares, with
at least 15% of the observations in each regime. **Estimate → Nonlinear → Threshold autoregression…**
in the app; its Tests tab has both linearity tests.

### Shrinkage and machine learning

With scikit-learn installed (`pip install "pymetrix[ml]"`), equations take these methods:

```python
eq = Equation("dgdp ~ dgdp[-1] + spread[-1] + pmi[-1] + dcredit[-1] + oil[-1]")
eq.fit(data, method=Lasso())              # the penalty by time-series cross-validation
eq.fit(data, method=Ridge(alpha=50))      # or given
eq.fit(data, method=ElasticNet(l1_ratio=0.5)); eq.fit(data, method=Bagging())
gb = eq.fit(data, method=GradientBoosting())     # also RandomForest, NeuralNetwork, NearestNeighbours, PLS, BART
gb.summary(); gb.importance()                    # cross-validated error; permutation importance
gb.forecast(data, ("2025Q1", "2025Q4"), dynamic=True)
backtest(gb, data, ("2015Q1", "2022Q4"), horizon=1)
```

Cross-validation respects time: the sample is split into expanding windows, each
validated on the periods that follow it. Shrinkage methods return ordinary fitted
equations without standard errors; the learners report their cross-validated error,
which is also their forecast standard error one step ahead. Bagging needs no extra
package. The methods are in the Method list of **Estimate → Equation…**.

LightGBM and XGBoost (`pip install "pymetrix[lightgbm]"`, `"pymetrix[xgboost]"`; on macOS they also need the OpenMP runtime,
`brew install libomp`) are learners too:
`eq.fit(data, method=LightGBM())` or `XGBoost(depth=3)`, with the same summary, importance and forecasts, also as
double ML's learners. `gb.shap()` (`pip install "pymetrix[shap]"`) splits each prediction into each regressor's
contribution (SHAP values, exact for trees), and `gb.conformal(data, ("2025Q1", "2025Q4"), alpha=0.1)` gives
conformal intervals, calibrated on the end of the sample; `method="aci"` adapts them to series whose errors change,
and `conformal(fit, ...)` works for any equation. **Estimate → Machine learning → SHAP values…** and
**Conformal intervals…** in the app.

`DecisionTree(max_depth=3)` is one tree whose splits `fit.tree()` lists; `ExtraTrees()` sits beside the random
forest, and `SupportVectorMachine(kernel="rbf", C=1, epsilon=0.1)` standardizes the regressors and the target inside
each fit. A binary or categorical outcome takes a classifier, named like the learner it mirrors:

```python
fit = Equation("recession ~ spread[-1] + pmi[-1]").fit(data, method=RandomForestClassifier())
fit.summary()                     # log loss, Brier score, ROC area, accuracy: cross-validated beside in-sample
fit.predict()                     # P(recession = 1), period by period; fit.probabilities() for every class
fit.confusion(threshold=0.3); fit.roc()   # on the cross-validation's later periods
tuned = tune_learner("dlog(c) ~ dlog(y) + dlog(c)[-1]", data, ExtraTrees(seed=1), {"min_leaf": [2, 5, 10]})
```

Also `DecisionTreeClassifier`, `ExtraTreesClassifier`, `GradientBoostingClassifier`, `NearestNeighboursClassifier`,
`SupportVectorClassifier` (Platt-calibrated), `XGBoostClassifier` and `LightGBMClassifier`. `tune_learner` fits every
combination of a grid of settings on the same expanding windows and refits the best (**Estimate → Machine learning →
Settings search…**).

## Exponential smoothing

```python
ets = ExponentialSmoothing("sales", trend="add", damped=True, seasonal="mul").fit(data)
ets.summary(); ets.plot(); ets.states        # smoothing parameters, fit, level/trend/seasonal states
ets.forecast(data, ("2025Q1", "2026Q4"))     # forecast, se, lower, upper
backtest(ets, data, ("2015Q1", "2022Q4"))    # re-estimated at each origin, densities scored
```

No trend and no season is simple exponential smoothing, `trend="add"` Holt's method,
`damped=True` the damped trend, and `seasonal="add"` or `"mul"` Holt-Winters (four or
twelve seasons, from the data's frequency). Parameters and initial states are estimated
by maximum likelihood (statsmodels' ETS models); forecast standard errors are analytic
for additive models and simulated otherwise. **Estimate → Time series → Exponential smoothing…** in
the app.

## Value at risk and expected shortfall (the finance plugin)

```python
risk = value_at_risk(data, "r", level=0.99, method="garch", window=500)
risk.backtests()    # violations, Kupiec, Christoffersen, dynamic quantile, McNeil-Frey, the Basel zone
risk.plot()         # returns against -VaR and -ES, violations marked
risk.frame          # return, var, es, violation by period
```

Each period's VaR and ES are forecast from the returns before it only: from the last `window` of them
(`historical`, `normal`, `t`, `cornish_fisher`), or from a GARCH(1,1) estimated on everything before (`garch`,
and `fhs`, filtered historical simulation), re-estimated every `refit` periods. VaR and ES are positive losses:
at 99%, the return falls below `-var` one period in a hundred, and averages `-es` when it does. The backtests ask
whether the violations come at the right rate and at unpredictable times, and whether losses beyond VaR average
ES. In the app: **Finance → Risk → Value at risk…**, and the Finance workspace. The finance plugin is a package of its
own, `pymetrix-finance` (`pip install "pymetrix[finance]"`, or `pip install -e packages/pymetrix-finance` in a clone);
once installed it is listed in Help → Plugins and can be disabled there. Every finance section below needs it; its
names import from `pymetrix_finance`, or from `pymetrix` as before.

## Strategy backtests, bonds and dynamic Nelson-Siegel (the finance plugin)

```python
bt = backtest_strategy(ff, ["nodur", "manuf", "hlth", "money"], ["equal_weight", "min_variance", "risk_parity"],
                       window=60, rebalance=12, cost=0.002, rf="rf")
bt.performance(); bt.plot()                               # out of sample, net of costs; annual turnover

bl = black_litterman(ff.cov(["nodur", "manuf", "hlth", "money"]), market_weights, views=[[1, -1, 0, 0]], q=[0.002])
bl.summary(); bl.views_table(); bl.plot()                  # prior and posterior by asset, the views, optimal weights
mu, _ = bl                                                 # still unpacks as (posterior mean, covariance)
optimize_portfolio(ff, ["nodur", "manuf", "hlth", "money"], objective="max_sharpe", mu=mu)

yc = yield_curve(treasury, names, years)
yc.forwards([1, 5, 10]); yc.discount([5]); yc.bond(coupon=4, maturity=10)    # from the latest fitted curve
dns = dynamic_nelson_siegel(treasury, names, years)       # one step, by the Kalman filter; dns.forecast(12)
```

Each rebalance estimates from the window before it only, and the weights drift between rebalances. Curves are read
as continuously compounded zero rates, in percent unless `percent=False`. In the app: **Finance → Portfolios →
Strategy backtest…, Black-Litterman…** and **Finance → Fixed income → Dynamic Nelson-Siegel…, Bond measures…**.

## Realised volatility and HAR (the finance plugin)

```python
daily = realized_measures(Dataset.example("intraday_returns"), "r")   # one row a day: rv, bv, jump test, rvol
fit = har(daily, "rv", log=True)                                      # daily, weekly, monthly averages of RV
fit.summary(); fit.forecast(22); fit.value_at_risk(0.99)
```

The intraday returns are a dataset with intraday periods (five-minute, say); each calendar day's returns make one
row. In the app: **Finance → Risk → Realised volatility…, HAR model…**. The [finance tutorial](../packages/pymetrix-finance/docs/tutorial.md) walks
through the whole plugin on its example datasets (`french`, `treasury_yields` and simulated ones). `french`, the
Fama-French returns, is downloaded from Kenneth French's data library the first time it is loaded and kept in
`~/.pymetrix/cache/datasets/` (the library gives no licence to redistribute its files, so pymetrix does not ship
them); offline, that first load says so.

## Risk contributions and event studies (the finance plugin)

```python
rc = risk_contributions(data, ["a", "b", "c"], [0.5, 0.3, 0.2], level=0.99)   # or method="historical", cov=mgarch_fit
rc.table()                                                                    # marginal and component VaR and ES

ev = abnormal_returns(data, {"ibm": ["2015-03-02"], "ge": ["2016-05-10"]}, market="mkt", car_window=(-1, 1))
ev.tests(); ev.average(); ev.plot()                                           # four tests; AAR and CAAR; the path
```

Windows count rows (trading periods) from the event: estimation from -250 to -11 and the event window from -10 to
10 by default. In the app: **Finance → Risk → Risk contributions…** and **Finance → Portfolios → Event study of returns…**.

## Options and yield curves (the finance plugin)

```python
v = option_price(spot=42, strike=40, expiry=0.5, rate=0.1, vol=0.2)          # 4.76, with delta, gamma, vega, theta, rho
option_price(50, 50, 5 / 12, 0.1, 0.4, kind="put", american=True)             # a binomial tree
smile = implied_volatility(quotes, "price", "strike", "expiry", spot=100, rate=0.03, kind="cp")  # cp: 1 call, -1 put
smile.surface(); smile.plot()                                                 # by strike and expiry

yc = yield_curve(data, ["m3", "y1", "y2", "y5", "y10"], [0.25, 1, 2, 5, 10])  # or model="svensson", lam=0.7308
yc.factors; yc.curve("2020-06"); yc.forecast(12)                              # level, slope, curvature; a curve; ahead
```

Expiries and maturities are in years, rates continuously compounded, volatilities annual. A dataset of quotes has
one row per option (an entity column such as `quote`). The yield-curve factors are an ordinary table, so they can
also go to a VAR. In the app: **Finance → Options → Option price…, Implied volatility…** and **Finance → Fixed income → Yield curve…**.

## Returns, performance, factor models and portfolios (the finance plugin)

```python
data = returns(data, ["spx", "bonds"])                    # spx_ret, bonds_ret: log returns (kind="simple" for p/p[-1] - 1)
perf = performance(data, ["spx_ret", "bonds_ret"], rf="tbill", benchmark="spx_ret")
perf.table(); perf.plot()                                 # Sharpe, Sortino, drawdowns...; the growth of 1 and drawdowns

fm = factor_model(data, ["a", "b", "c"], ["mkt_rf", "smb", "hml"], rf="rf")
fm.summary(); fm.rolling_betas(60)                        # alphas and betas, the GRS test; betas through time

p = optimize_portfolio(data, ["a", "b", "c"], objective="max_sharpe", rf=0.0002)
p.weights; p.frontier(30); p.plot()                       # or "min_variance", or "target_return" with target_return=
optimize_portfolio(data, ["a", "b"], cov=mgarch_fit)      # with a multivariate GARCH's covariance for next period
```

Returns are fractions per period; annualising follows the data's frequency (252 trading days a year for daily
data) unless `periods_per_year` is given. Factors should be excess returns already (as the Fama-French ones are);
`rf` is taken from the assets. Portfolios are long only unless `long_only=False` or `bounds` say otherwise. In the
app: **Finance → Returns…, Performance…** and **Finance → Portfolios → Factor model…, Portfolio…**.

## Volatility surfaces (the finance plugin)

```python
surf = vol_surface(chain, "price", "strike", "expiry", spot=100, rate=0.03, dividend=0.01, kind="cp", model="svi")
surf.summary(); surf.arbitrage(); surf.vol([95, 105], 0.75)   # parameters; arbitrage checks; volatility anywhere
vol_surface(chain, ..., model="sabr", beta=0.5)                # or model="heston" for one set of parameters
heston_price(100, [90, 110], 0.5, 0.03, 0.01, v0=0.04, kappa=2, theta=0.04, sigma=0.5, rho=-0.7)
```

In the app: **Finance → Options → Volatility surface…**, and **Finance → Options → Heston option price…** for one option.

## Credit risk (the finance plugin)

```python
m = merton(data, equity="mcap", debt="default_point", rate="rf", horizon=1)   # assets, DD and PD by period
merton_point(equity=30, equity_vol=0.5, debt=80, rate=0.03)                   # one firm, one date
cds = cds_curve([1, 3, 5, 7, 10], [0.008, 0.011, 0.014, 0.015, 0.016], recovery=0.4, rate=0.03)
cds.table(); cds.survival([2, 4])
```

The default point is often short-term debt plus half the long-term. Spreads are fractions a year (0.01 for 100 basis
points); the dialog takes basis points. In the app: **Finance → Credit → Merton distance to default…, Merton at a point…, CDS curve…**.

## Copulas (the finance plugin)

```python
cop = copula(data, ["a", "b", "c"], family="t", garch=True)   # t copula of GARCH-filtered returns
cop.summary(); cop.tail_dependence()                         # correlations, degrees of freedom, joint-tail chances
cop.portfolio_var([0.5, 0.3, 0.2], level=0.99)               # next period's VaR and ES by simulation
```

The families (those for any number of series are exchangeable for more than two: one parameter for every pair):

| Family | Series | Tail dependence | Notes |
|---|---|---|---|
| `gaussian`, `t` | any number | | |
| `clayton` | any number | joint falls | |
| `gumbel`, `joe` | any number | joint rises | |
| `frank` | any number | no tail dependence | also takes negative dependence for two |
| `bb1`, `bb7` | two | both tails, unequal | |
| `bb6` | two | upper tail | Joe-Gumbel |
| `bb8` | two | no tail dependence | Joe-Frank |
| `tawn1`, `tawn2` | two | one series' extremes drag the other's more than the reverse | Tawn's asymmetric extreme-value copulas |
| survival copulas `clayton180`, `gumbel180`, `joe180` | two | the tails swapped | |
| rotations `clayton90`, `clayton270`, ... | two | negative dependence | |
| rotations of the two-parameter families: `bb1_180`, `bb7_90`, `tawn1_270`, ... | two | | named with an underscore; VineCopula's codes 17-40, 104-134, 204-234 |

`compare_copulas` compares these only when they're listed.

```python
copula(data, ["a", "b"], family="bb1", margins="skewt")           # Hansen skewed-t margins, then the copula (IFM)
copula(data, ["a", "b"], family="gumbel", margins="t", method="joint")   # margins and copula together
copula(data, ["a", "b"], family="clayton", method="itau")         # the parameter from Kendall's tau
copula(data, ["a", "b"], family="t", garch=True, margins="t")     # GARCH(1,1) with t errors as each margin
cop = copula(data, ["a", "b"], family="clayton", gof=True)        # Cramer-von Mises test, bootstrap p-value
cop.aic, cop.bic, cop.se; cop.goodness_of_fit(draws=200, seed=1)
copula(data, ["a", "b"], family="gumbel", gof=True, bootstrap="multiplier", draws=1000)   # no refitting: fast
copula(data, ["a", "b"], family="tawn1")                          # theta and psi; the upper tail, asymmetric
compare_copulas(data, ["a", "b"])                                # every family on the same data: AIC, BIC, tails
compare_copulas(data, ["a", "b"], families=["t", "clayton", "bb1"], gof=True)
```

- `margins` is `"empirical"` (the ranks: canonical maximum likelihood), `"normal"`, `"t"` or `"skewt"` (Hansen's
  skewed t)
- `method` is `"ml"` (inference functions for margins when they are fitted), `"itau"` or `"joint"` (fitted margins,
  no GARCH)

Standard errors are from the observed information: with rank or IFM margins they treat the
uniforms as known, so they are somewhat too small; `joint`'s include the margins' estimation. The goodness-of-fit test
is on the ranks whatever the margins, for any family and number of series (the Gaussian and t CDFs in more than two
dimensions by quasi-Monte Carlo, about 1e-5). Its p-value is by parametric bootstrap (each sample refitted) or, with
`bootstrap="multiplier"`, by Kojadinovic and Yan's multiplier bootstrap, as R's `gofCopula(..., simulation = "mult")`:
no refitting, so a thousand replicates take about as long as a few parametric ones (not for the `t`, whose
correlations come from Kendall's tau). `portfolio_var` maps draws back through the fitted margins
(`margins="empirical"` or `"normal"` to override). In the app: **Finance → Copulas → Copula…** (family, margins, method,
goodness of fit), **Finance → Copulas → Compare copula families…** and **Finance → Copulas → Copula portfolio VaR…** (weights, level,
margins).

**Vine copulas** build the dependence of several series from bivariate copulas, a family for each pair:

```python
vine = vine_copula(data, ["a", "b", "c", "d"])                   # R-vine: trees and families selected
vine.summary()                                                   # tree, edge, family, parameters, tau, tails
vine_copula(data, ["a", "b", "c", "d"], structure="cvine")       # a root in each tree; "dvine": a path
vine_copula(data, ["a", "b", "c"], structure="dvine", order=["b", "a", "c"], method="joint")
vine_copula(data, ["a", "b", "c", "d"], criterion="bic", trunc_level=2, families=["gaussian", "t", "clayton", "indep"])
vine.portfolio_var([0.25] * 4); vine.simulate(10_000); vine.logpdf(u); vine.to_vinecopula()
vine_copula(data, ["a", "b", "c"], families="all")              # BB6, BB8, Tawn and rotated BB pairs as well
vine = vine_copula(data, ["a", "b", "c"], gof=True, draws=100)  # Rosenblatt-transform goodness of fit
vine.gof_result; vine.rosenblatt()
```

The trees are Dissmann et al.'s maximum spanning trees of |Kendall's tau|, each pair copula's family the lowest AIC
(or BIC) among the bivariate families, their rotations and independence (`indeptest=True` makes an edge independence
when Kendall's tau is not significant), estimated tree by tree by maximum likelihood and, with `method="joint"`, all
together. `trunc_level` makes the trees above it independence; `matrix=` takes a VineCopula R-vine matrix (series
numbered from 1). Margins as for `copula`. The goodness-of-fit test transforms the data by the vine's Rosenblatt
transform, which leaves independent uniforms if the vine is right, and measures their distance from independence
(VineCopula's ECP2 Cramer-von Mises statistic); its p-value is a parametric bootstrap that refits the vine's
parameters on each sample (structure and families kept), so it takes a while. In the app: **Finance → Copulas → Vine
copula…**.

**Time-varying copulas** (Patton 2006) let two series' dependence move:

```python
tv = tv_copula(data, ["a", "b"])                     # Gaussian: rho_t = L(omega + beta rho_{t-1} + alpha mean of z_u z_v)
tv.path; tv.forecast(); tv.simulate(horizon=10, n=5000)
tv_copula(data, ["a", "b"], family="t", lags=10)     # the t with constant degrees of freedom
tv_copula(data, ["a", "b"], family="sjc")            # symmetrised Joe-Clayton: both tails moving with mean |u - v|
```

`family` is `"gaussian"`, `"t"`, `"clayton"`, `"gumbel"` or `"sjc"`; the summary shows the constant copula's likelihood
beside the time-varying one's. In the app: **Finance → Copulas → Time-varying copula…**.

For **several series**, the DCC copula lets a Gaussian or t copula's correlation matrix move with Engle's DCC
recursion on the copula's scores (the normal or t quantiles of the uniforms), the margins left free:

```python
dcc = dcc_copula(data, ["a", "b", "c"], family="t")   # Q_t = (1 - a - b) Qbar + a z z' + b Q_{t-1}
dcc.summary(); dcc.path                               # a, b, nu; each pair's correlation by period
dcc.forecast(10); dcc.simulate(horizon=10, n=5000)    # correlation matrices ahead; forward paths
dcc.portfolio_var([0.4, 0.3, 0.3], level=0.99)        # next period's VaR and ES through the margins
```

With a = b = 0 it is the constant copula, whose likelihood the summary shows beside. The DCC multivariate GARCH
(`mgarch(..., model="dcc")`) runs the same recursion on GARCH residuals with normal errors. In the app: **Finance →
Copulas → DCC copula…**.

## Fat tails and asymmetry (the finance plugin)

```python
value_at_risk(data, "r", level=0.99, method="garch", dist="t", asymmetric=True)   # Student-t errors, GJR asymmetry
mgarch(data, ["r1", "r2"], model="adcc", asymmetric=True)                         # correlations that rise after joint falls
```

Both options work with `method="garch"` and filtered historical simulation (`"fhs"`). In the app they are on the
Value at risk and Multivariate GARCH dialogs.

## Multivariate GARCH (the finance plugin)

```python
fit = mgarch(data, ["r1", "r2", "r3"], model="dcc")      # or "ccc", "bekk", "diagonal_bekk"
fit.summary(); fit.plot()                                # parameters; correlations and volatilities over time
fit.correlations; fit.forecast(10)                       # each pair's correlation; covariances 1 to 10 periods ahead
fit.portfolio_var([0.5, 0.3, 0.2], level=0.99)           # next period's VaR and ES of a portfolio
```

CCC and DCC fit a GARCH(1,1) to each series, then a constant (CCC) or moving (DCC) correlation of their
standardised residuals; DCC's two parameters say how fast correlations react (a) and how long they last (b).
Scalar and diagonal BEKK model the whole covariance at once, with its long-run level set to the sample covariance.
In the app: **Finance → Risk → Multivariate GARCH…**.

## Seasonal ARIMA, the theta method and STL forecasting

```python
air = SARIMA("lair", order=(0, 1, 1), seasonal_order=(0, 1, 1)).fit(data)   # the airline model
air.summary(); air.forecast(data, ("1961-01", "1962-12"))
SARIMA("y", (1, 0, 0), exog=("x",)).fit(data)                             # regressors: their future values come from data
Theta("sales").fit(data).forecast(horizon=8)                               # smoothing plus half the trend's slope
STLForecast("sales", model="arima", order=(1, 1, 0)).fit(data)            # STL, then a model of the adjusted series
```

`SARIMA` differences the series d times and seasonally D times, at the season length (4 or 12 from the
frequency, or `period=`), and estimates the AR and MA terms by exact maximum likelihood; standard errors come
from the numerical Hessian, as in R's `arima`. With differencing there is no constant unless `trend=` asks for
one. `Theta` and `STLForecast` are simple, strong benchmarks. All three backtest like any other model and are in
**Estimate → Time series** in the app.

## Data from FRED, the World Bank and SDMX services

Task page: [Load data with Get data (FRED, IMF, ECB, Eurostat, World Bank)](../src/pymetrix/howto/load-data-with-browse-series.md).


```python
Dataset.read("fred://GDPC1,GDP")                                   # ?vintage=2020-01-30 for ALFRED
Dataset.read("fred://GDPC1?start=1990Q1&end=2019Q4")               # the periods between
Dataset.read("worldbank://NY.GDP.MKTP.CD?country=WSM;TON;FJI&date=2000:2023")   # a panel by country
Dataset.read("sdmx://ECB/EXR/M.USD+GBP.EUR.SP00.A?startPeriod=2015-01")
Dataset.read("sdmx://IMF/IMF.STA,CPI/USA+WSM.CPI.CP01.IX.M?entity=COUNTRY")      # a panel by a dimension
Dataset.read("sdmx://IMF/IMF.RES,WEO/IND.NGDP.A?fiscal=1")         # India's GDP on its April-March years (Y-MAR)
register_sdmx_provider("MYCB", "https://data.mycb.org/sdmx/data/{flow}/{key}")  # your own warehouse
Dataset.read("statcan://v62305752,v41690914?start=2000-01")       # Statistics Canada vectors (one frequency a read)
Dataset.read("boc://V39079,FXUSDCAD?start=2024-01-01")             # the Bank of Canada's Valet series
Dataset.read("sdmx://SPC/DF_CPI/A.FJ.INF._T")                      # the Pacific Data Hub (SPC .Stat): Fiji's inflation
Dataset.read("dbnomics://IMF/CPI/M.FJ.PCPI_IX,M.FJ.PCPI_PC_CP_A_PT")  # DBnomics: PROVIDER/DATASET/SERIES
Dataset.read("sdmx://ABS/CPI/1.10001.10.50.Q")                     # the Australian Bureau of Statistics: the CPI
Dataset.read("sdmx://BBK/BBEX3/M.USD.EUR.BB.AC.A01")               # the Deutsche Bundesbank: US dollars per euro
Dataset.read("sdmx://ILO/DF_UNE_2EAP_SEX_AGE_RT/AUS+NZL.A.UNE_2EAP_RT.SEX_T.AGE_YTHADULT_YGE15")  # ILOSTAT
Dataset.read("sdmx://UNSD/IAEG-SDGs,DF_SDG_GLH/A.G.SH_DYN_MORT.242._T.Y0T4.........")  # the UN's SDG database: all 15 dimensions
```

**FRED and an API key.** With a FRED API key (`FRED_API_KEY`, `connectors.set_api_key("fred", ...)`, a key typed in
Data → Get data…, or one remembered in the system keychain) `fred://` reads through FRED's official web service
(`api.stlouisfed.org`: `fred/series/observations`, and `fred/series` for the title, units, frequency, seasonal
adjustment and last update, kept as each series' `description`, `units` and `extra["fred"]`). A key, when there is one,
is always used: the web service is FRED's supported route and gives the metadata. The data, names, sources and vintages
are the same as by the download; a vintage (`?vintage=`) is ALFRED's real-time period of that one day. Without a key
pymetrix tries FRED's public graph download (`fredgraph.csv`; ALFRED's `alfredgraph.csv` for a vintage). Since
December 2026 FRED's site refuses that download to programs (HTTP 403, Access Denied); `fred://` then raises
`FredDownloadRefused` (a `ConnectionError`) saying so: get a free key at fredaccount.stlouisfed.org/apikeys and set
`FRED_API_KEY` or enter it in Data → Get data… (kept for the session only, unless **Remember in the system keychain** is
ticked). The key is never written to a dataset's provenance, a cache, a script, a project, a log or an error message.

Series are named by the dimensions that differ (`usd`, `gbp`), labelled with the
provider's titles, and record their source. When the provider says when the data were
released or updated (the World Bank, Eurostat, the IMF), that date is the series'
vintage. The connectors use only the standard library and the providers' public web
services (`pymetrix.ext.connectors`, a bundled reference plugin; Statistics Canada's Web Data Service and the Bank of
Canada's Valet in `pymetrix.ext.canada`, neither needing a key: a StatCan vector is labelled with its title, unit and
scale and dated by its latest release, a Valet series by the Bank's label and unit).

**Fiscal years in the IMF's WEO.** The World Economic Outlook publishes some countries' annual data in fiscal years
under calendar-year labels, and it states each one: on each country and indicator, the months of the year
(`START_END_MONTHS_OF_REPORTING_YEAR`, "April/March") and, in the methodology notes, the calendar year a fiscal year is
published under. `FY(t/t+1) = CY(t)` means it is named by the year it starts (India: 2023 is April 2023 to March 2024);
`FY(t-1/t) = CY(t)` means by the year it ends (Pakistan and Egypt: 2023 is July 2022 to June 2023). `sdmx://` keeps
these in each series' `extra["fiscal_year"]` (`months`, `freq`, `named_by`) and says what the periods mean in its
`description`. The periods stay as published, so a read gives what it gave before. Add `fiscal=1` (in the address, as
`fiscal=True` to `Dataset.read`, or in Get data's options) to put the annual series on their fiscal-year frequency,
labelled as pandas labels fiscal years, by the year they end: India's published 2023 becomes `Y-MAR` 2024, and
Pakistan's 2023 stays `Y-JUN` 2023. A dataset has one frequency, so series with different fiscal years (India's and
Pakistan's, or India's and a calendar-year country's) are refused with `fiscal=1`, naming each group: read them
separately. A series whose notes give the months but not the mapping is described, and refused with `fiscal=1`.
The Fiscal Monitor (`IMF.FAD,FM`) states no fiscal years.

The **Pacific Data Hub** (the Pacific Community's .Stat service, `sdmx://SPC/...`, also `PDH`) is an SDMX provider
like the others: national accounts, prices, trade and more for the Pacific Island countries, its dataflows searchable
and its structures giving each dimension's codes. Its datasets carry the Pacific Data Hub's terms of use
(`meta.license`). **DBnomics** (`dbnomics://`, `pymetrix.ext.dbnomics`) gathers series from many providers (the IMF,
the ECB, Eurostat, the OECD, national offices and central banks) behind one service with no key. It is not their
source, so a series read through it is described as the original provider's: its source is "International Monetary
Fund (IMF) / CPI via DBnomics: M.FJ.PCPI_IX", its `extra` keeps the provider's code, name and terms of use and the
DBnomics address the values came from (`access`), and the dataset's `meta.license` is the providers' terms of use as
DBnomics passes them on. A read takes series of one frequency; after the first, a series of the same dataset is
given by its code alone.

Four more SDMX providers are named like the others, each with another name it can be given: the **Australian Bureau
of Statistics** (`ABS`, also `AUSSTATS`: its Data API), the **Deutsche Bundesbank** (`BBK`, also `BUNDESBANK`), the
**ILO** (`ILO`, also `ILOSTAT`) and the **UN Statistics Division** (`UNSD`, also `UNDATA`: data.un.org's SDMX service,
which carries the SDG Global Database, whose dataflow belongs to the IAEG-SDGs and is written
`IAEG-SDGs,DF_SDG_GLH`, and UNdata's own datasets). Their dataflows are searchable and their datasets carry the
provider's licence or terms in `meta.license`: CC BY 4.0 for the ABS (attribute the Australian Bureau of Statistics),
the Bundesbank's, ILOSTAT's and UNdata's terms of use for the others. The Bundesbank's series keep its units, scale and
English title, which it gives in attributes of its own (`BBK_UNIT`, `BBK_UNIT_MULT`, `BBK_TITLE_ENG`).

**File → Load from connector…** in the app: choose the provider (the connectors installed,
plugins' included: `pymetrix.io.connectors()`), give the series codes, and optionally the
first and last periods and, for FRED, a vintage date; the dialog writes the address, the
same text **File → Load data…** takes as its path. A plugin's reader describes its addresses for the
dialog with `register_reader("myscheme", reader, Connector(label, codes, start, end, vintage))`.

### Rates and markets

Six more connectors read official, free sources of interest rates, yield curves and money-market data, none needing a
key (`pymetrix.ext.rates`), and Data → Get data… lists them together as **Rates and markets**, with ready-made ECB
(through `sdmx://`) and Bank of Canada (through `boc://`) series beside them:

```python
Dataset.read("treasury://par_2y,par_10y?start=2020-01-01")     # US Treasury par yield curve (also real_, bill_, lt_)
Dataset.read("treasury://avg_rate_notes,avg_rate_bills")        # Fiscal Data: average interest rates, monthly
Dataset.read("treasury://debt_total,auction_10y_note")          # Debt to the Penny; each 10-year note auction's high yield
Dataset.read("nyfed://sofr,effr,sofr_volume,sofr_index")        # the New York Fed's reference rates (Markets Data API)
Dataset.read("nyfed://soma_total,soma_bills")                   # SOMA holdings, weekly; rrp and repo: operations, daily
Dataset.read("gsw://SVENY02,SVENY10,TIPSY10,BKEVEN10")          # the Board's Gürkaynak-Sack-Wright curves, by mnemonic
Dataset.read("ofr://FSI,FSI_CREDIT,REPO-DVP_AR_OO-P")           # the OFR's Financial Stress Index, Short-term Funding Monitor
Dataset.read("mof://jgb_2y,jgb_10y,jgb_40y")                    # Japan's Ministry of Finance: JGB benchmark yields since 1974
Dataset.read("boj://FM01'STRDCLUCON,FM08'FXERD01")              # the Bank of Japan's Time-Series Data Search API
```

A read takes codes of one frequency (`start` and `end` as for `statcan://`), names each series as Get data's short name
does (`REPO-DVP_AR_OO-P` → `repo_dvp_ar_oo_p`, `FM01'STRDCLUCON` → `fm01_strdclucon`) and labels it with the source's
title, units and source line. `treasury://par`, `real` and `bill` read a whole table, `mof://jgb` the whole JGB curve.
A series' vintage is the release time where the source states one (the OFR's last update, the Bank of Japan's
`LAST_UPDATE`, the last New York Fed operation's results); Treasury, the Board and the Ministry of Finance publish
none with their data, so none is set, and `vintage=` is refused: none of these services keeps earlier releases. Each
dataset's `meta.license` is its source's terms: works of the U.S. Government (Treasury, the OFR) and the Board's
public-domain data (cite the Board; the GSW curves are a staff research product, not an official release); Fiscal
Data's "free, without restriction"; the New York Fed's Terms of Use, with the notice it asks for with reference-rate
data; Japan's Public Data License 1.0 (compatible with CC BY 4.0) for the Ministry of Finance; and for the Bank of
Japan its API notice and the credit line it asks a service built on the API to show ("This service uses the API
provided by the "Bank of Japan Time-Series Data Search." The Bank of Japan does not guarantee the content of the
service."). Most of the group's tree is pymetrix's own list, so browsing and searching it asks nothing; the OFR's
Short-term Funding Monitor datasets and eleven of the Bank of Japan's databases are listed from their APIs, and
searched with the Source facet set to them. Auction results have one value on each auction's date, none between.
The Bank of Japan's daily series come with every calendar day: days with no value in any series read are left out.
Its fiscal-year series (the Tankan's `ANNUAL(MAR)`) are April-to-March years labelled by the year they end, as pandas
labels them: the Bank's FY2023 (April 2023 to March 2024) appears as 2024, and the variable's description says so.

### Emerging markets

Three more connectors read central banks' own statistics services, none needing a key (`pymetrix.ext.emerging`), and
Data → Get data… lists them together as **Emerging markets**, after Rates and markets:

```python
Dataset.read("bcb://432,11?start=2020-01-01")             # Banco Central do Brasil (SGS): Selic target, Selic, daily
Dataset.read("bcb://433,4189?start=2000-01")              # SGS: IPCA (monthly change), Selic in the month annualised
Dataset.read("bcrp://PD04637PD,PD04638PD?start=2024-01")  # Banco Central de Reserva del Perú: interbank USD/PEN, daily
Dataset.read("bcrp://PN01273PM,PD04722MM")                # BCRPData: CPI inflation over 12 months, the policy rate
Dataset.read("hkma://hibor_overnight,hibor_3m,efb_91d")   # Hong Kong Monetary Authority: HIBOR fixings, EFB yields
Dataset.read("hkma://mb,fx_usd")                          # the HKMA's Monetary Base (whole table) and HKD per USD
```

As with Rates and markets, a read takes codes of one frequency (`start` and `end` as for `statcan://`) and names each
series as Get data's short name does: an SGS number becomes `s_432`, a BCRPData code `pd04637pd`, the HKMA's codes keep
their names. Each series is labelled with the bank's own title (in Portuguese for the SGS, in Spanish for BCRPData;
units where the bank gives them) and a source line with the bank's terms; none of the three states when a value was
released or keeps earlier releases, so no vintage is set and `vintage=` is refused.

- **bcb://** reads the SGS's JSON API (api.bcb.gov.br) by series number. Since March 2025 the SGS serves a daily series
  at most ten years a request, so a longer span (or none) is read ten years at a time from the end back, to `start`
  or, with none, until a span holds nothing. Titles and frequencies come from the SGS's OData service, units from the
  Bank's open-data portal where it lists the series (about a fifth of them: the IPCA, 433, has none there). The
  portal states the Open Data Commons Open Database License (ODbL) for the SGS datasets; cite the Banco Central do
  Brasil. The Selic target (432) runs to the next Copom meeting, so its last values are dated ahead of today.
- **bcrp://** reads BCRPData's API one series a request (the API returns several in the order of their codes, not as
  asked, and drops those of another frequency). The code's last letter is its frequency (D, M, Q, A). Days with no
  value ("n.d.") are left out. BCRPData's terms allow reproduction in whole or in part without express authorisation,
  provided the source is cited.
- **hkma://** reads the HKMA's open API: from its Monthly Statistical Bulletin's daily tables, the HIBOR fixings
  (`hibor_overnight` … `hibor_12m`; `hibor` all of them) and HONIA, Exchange Fund Bills and Notes yields (`efb_7d` …
  `efn_15y`; `efbn`), the Monetary Base (`mb_total`, `mb_aggregate_balance`…; `mb`), the Base Rate and the Liquidity
  Adjustment Window offer rate (`base_rate`, `law_offer_rate`), HKD exchange rates (`fx_usd`, `fx_cny`, `fx_eur`…)
  and the nominal effective exchange rate index (`neer`), 1000 rows a request. The Bulletin's tables are updated
  monthly, so the latest weeks are not there yet. **The HKMA's Terms and Conditions of Use allow its information to be
  used for non-commercial purposes only**, reproduced accurately, with the HKMA named as the source; the HIBOR fixings
  are the Hong Kong Association of Banks' and HONIA the Treasury Markets Association's. Each series' source line and
  the dataset's `meta.license` say so.

The group's tree is pymetrix's list of each bank's main series (policy rates, inflation, exchange rates, reserves,
activity), so browsing and searching it asks nothing; with the Source facet set to the Banco Central do Brasil a
search asks the SGS's OData service and finds any of its about 19,600 series (in Portuguese, accents as the SGS writes
them: `ipca`, `câmbio`), and set to the BCRP it searches BCRPData's metadata file (7 MB, read once and kept in the
cache; accents need not be typed there: `inflacion` finds *inflación*).

### Finding series

```python
from pymetrix import connectors

connectors.search("worldbank", "gdp per capita")             # the World Development Indicators by default
connectors.search("sdmx", "exchange rates", source="ECB")     # a provider's dataflows
connectors.search("fred", "unemployment rate")               # needs FRED_API_KEY (or connectors.set_api_key)
connectors.browse("worldbank", "topics")                     # sources, topics, countries; FRED categories by ID
connectors.search("sdmx", "consumer price", source="SPC")     # the Pacific Data Hub's dataflows
connectors.search("sdmx", "unemployment rate", source="ILO")  # likewise ABS, BBK (BUNDESBANK) and UNSD
connectors.search("dbnomics", "consumer prices")              # DBnomics' datasets, of every provider
connectors.search("dbnomics", "fiji all items", source="IMF/CPI")  # the series of one dataset
connectors.browse("dbnomics", "IMF/CPI/REF_AREA=FJ")          # providers, datasets, then a dimension's code narrows
exr = connectors.structure("sdmx", "ECB/EXR")                 # the dimensions and their codes
exr.address(FREQ="M", CURRENCY=["USD", "GBP"], CURRENCY_DENOM="EUR", EXR_TYPE="SP00", EXR_SUFFIX="A")
# 'sdmx://ECB/EXR/M.USD+GBP.EUR.SP00.A'
found = connectors.search("worldbank", "unemployment")
connectors.to_frame(found)                                    # code, title, frequency, units, dates, address
Dataset.read(found[0].address)
```

Every result is a `SeriesInfo`: code, title, frequency, units, first and last period, last
update and notes, where the provider gives them. **Data → Get data…** does the same in
the app (see [Get data](#get-data-browsing-every-store)): choose the Source, search or browse, select one or more
series (for SDMX, a dataflow, then codes for each dimension, with the key previewed), put them in the basket and
**Read** them. The step recorded is `Dataset.read(address)`, so the script replays without the dialog. A saved
project keeps the data as it was read and opens with it, whatever the provider has revised since; **File → Refresh
data…** (`session.refresh("fx")`) reads it again, runs again the steps that changed it and recomputes what uses it. An
SDMX provider's dataflows are in the provider's own folders where it publishes them (its SDMX category schemes, such
as the ECB's "Monetary and financial statistics › Balance sheet items"; dataflows in none are under "Other"). Where it
publishes none, or they put nearly everything in one folder, the dataflows are grouped by family, such as the IMF's
"Monetary and Financial Statistics (MFS)", with dated releases newest first, else by the first part of their ID
(Eurostat's `nama_`, `prc_`), else listed by name. A long World Bank topic or source has a folder for each
indicator-code prefix (`NY.`, `SL.`, `SP.`…), and the World Bank's countries are chosen in their own list (none: all
of them). DBnomics browses its providers, their folders and datasets, then a dataset's dimensions (a code of one
narrows the series listed); double-clicking a dataset lists its series. Choosing a dataset in the tree, or any node
inside one (a dimension, a code, a series), or opening a dataset found, points DBnomics' **Source** facet at that
dataset ("Series of Consumer Price Index (CPI) (IMF/CPI)"), so a search then finds its series by DBnomics' own search
of the dataset, as `connectors.search("dbnomics", ..., source="IMF/CPI")` does; choosing a provider, or Source **All
datasets**, searches every provider's datasets again. Once a dataflow is chosen, the box above its
dimensions finds codes by the words of their names and descriptions (`united states`, `current account`), each list
keeping only its codes that hold them and the codes chosen. A dimension whose codes cannot be loaded says why and
takes codes typed with `+` between them. (Browse series…, in File until 0.1.0a30, did this.)

FRED's search uses its web service, which needs a free API key: set `FRED_API_KEY`, or type it
in Get data (kept for the session, or in the system keychain if ticked; never in a project). Reading FRED series by ID
uses the key too, through FRED's web service; without one it tries FRED's public download, which FRED now refuses to
programs (see above). A key is used, never kept: `read_vintages(..., api_key=...)` uses it for that call, but the step, its Python,
the project and a result's provenance leave it out, so replaying the step (or opening the project elsewhere) uses
`FRED_API_KEY` or `connectors.set_api_key` there. Typed code that holds a key as text is recorded with `None` in its
place, and errors and problem reports show `***` for any key, `api_key=`/`token=` value or Authorization header. Searches are kept for a day and lists of categories, indicators, dataflows and
structures for a week, in `~/.pymetrix/cache/connectors` (under `$PYMETRIX_HOME` if set);
`refresh=True` (Get data's "Ask again") asks the provider afresh, `connectors.clear_cache()`
empties it and `connectors.configure_cache(search_ttl=..., metadata_ttl=..., enabled=...)`
changes it. Requests are kept by their address with any key taken out. An institution's SDMX
service becomes searchable with `register_sdmx_provider(name, url, structure_url=..., agency=...)`.

A download is read up to 200 MB: a larger answer is refused with an error naming the address and the limit, which
`pymetrix.ext.connectors.set_download_limit(mb)` (for the session) or `PYMETRIX_MAX_DOWNLOAD_MB` raises. Connectors
fetch only https:// and http:// addresses; provider XML that declares a DOCTYPE or entities is not read, and a
Philadelphia Fed workbook is opened only if it unzips to at most 256 MB.

### Get data: browsing every store

**Data → Get data…** finds series in every store pymetrix can read that has a *catalogue*, registered beside its
reader (`pymetrix.catalogues`), and reads the ones chosen. The stores with one are the SDMX providers (the ECB,
Eurostat, the OECD, the IMF, the BIS, the Pacific Data Hub, the ABS, the Bundesbank, the ILO, the UN Statistics
Division and any registered with `structure_url=`), FRED and ALFRED, the World Bank, DBnomics, the Philadelphia Fed's
Real-Time Data Set (`philly://`), Rates and markets (the U.S. Treasury, the New York Fed, the Board's GSW curves, the
OFR, Japan's Ministry of Finance and the Bank of Japan, with ready-made ECB and Bank of Canada series), Emerging markets
(the Banco Central do Brasil, the Banco Central de Reserva del Perú and the Hong Kong Monetary Authority), and those plugins
add, such as a TimeSeriesDesk database (`pymetrix-timeseriesdesk`); Statistics Canada has none yet and is read by code, as are Bank of
Canada series beyond the group's. The dialog holds a source picker, a tree to browse
(for stores with one), a search box with the source's facets (and their counts, where the store gives them), a
results table a page at a time (**More results**), a metadata pane, and a basket of the series chosen. Selecting a
series shows what `Dataset.read` would bring before anything is read: title, units, frequency, first and last
observation, last update, the source and its licence or terms, and for FRED the dates of ALFRED's vintages. An SDMX
dataflow shows its dimensions instead; choose codes for each and **Add key to basket**.

Each series in the basket has a short name made from its code (`PCPI_LOC.M` → `pcpi_loc_m`), which can be edited
before reading. **Read** records one ordinary `Dataset.read` step for each address, as File → Load from connector…
does, shown first under the basket:

```python
data = Dataset.read('fred://GDPC1,PCECC96', vintage='latest', names={'GDPC1': 'y'})
data_2 = Dataset.read('sdmx://ECB/EXR/M.USD.EUR.SP00.A', vintage='latest', names={'ECB/EXR/M.USD.EUR.SP00.A': 'usd_eur'})
```

Series of one frequency are read together; an SDMX key and a Philadelphia Fed variable are read one at a time.
`names=` (new to `Dataset.read`) renames series as they arrive, keyed by a series' code or the name the reader gives
it; it is written where a short name differs from the reader's own. The script replays without the dialog, the
catalogues or the cache. Browsing is not a step.

Every question to a store runs off the interface thread; **Cancel** stops waiting (the answer, when it comes, is
dropped). Answers are remembered for the session, and providers' answers kept on disk as before (a day for searches,
a week for lists and structures), now up to 64 MiB, the oldest going first (`connectors.configure_cache(max_bytes=...)`).
**Clear cache** in the dialog, or `pymetrix.catalogues.clear_cache()`, forgets both; neither ever holds a key.

FRED's browsing and search need an API key. Typed in the dialog it is kept for the session, or, with **Remember in the
system keychain**, in the operating system's keychain through the `keyring` package (`connectors.remember_api_key("fred",
key)`; `forget_api_key` removes it). `connectors.api_key` looks there after the session's key and `FRED_API_KEY`. A key
is never written to a project, a script, the cache or a log.

In code:

```python
from pymetrix import catalogues
fred = catalogues.catalogue("fred")
page = fred.search("unemployment rate", {"frequency": "Monthly"})   # a Page: items, page, size, total, more
fred.describe("UNRATE")                                               # a Description, with ALFRED's vintages
catalogues.catalogue("sdmx").children("ECB")                          # folders and dataflows (tables)
catalogues.catalogue("sdmx").dimensions("ECB/EXR")                    # a dataflow's dimensions and codes
catalogues.read_calls([(d, d.short_name) for d in page.items[:2]])    # the reads Get data would record
```

A plugin registers a catalogue beside its reader (extension API 1.17):

```python
from pymetrix.extension import Catalogue, CataloguePage, register_catalogue, register_reader

class MyCatalogue(Catalogue):
    label = "My store"
    def search(self, text, facets=None, page=0, size=50): ...    # override only what the store supports
    def describe(self, code): ...

def register() -> None:                                          # the pymetrix.io entry point
    register_reader("mystore", read_mystore)
    register_catalogue("mystore", MyCatalogue())
```

It is registered through the same `pymetrix.io` entry point as the reader, so the same trust rules apply: a plugin
that is not enabled registers neither. A catalogue is the one way a plugin adds search: `register_searcher`
(`pymetrix.connectors`) is the plumbing the bundled catalogues are built on, and nothing in the app shows a searcher
registered alone.
Saved requests (`DataRequest`) and snapshots of the data read are the design's second phase, not built yet
([plugins.md](design/plugins.md#proposal-for-decision-1-browsing-series-and-requests-kept-for-reuse)).

## EViews workfiles (the EViews plugin)

pymetrix does not read EViews's binary workfiles (`.wf1`). The supported way in is to save the workfile from EViews as
CSV or Excel and load that with **File → Load data…**. The `pymetrix-eviews` plugin (`pip install -e
packages/pymetrix-eviews` in a clone) adds a second, **experimental** way: its export program, `pymetrix_export.prg`
(**File → Import EViews workfile…**, *Get the export program*), run in EViews on the open workfile, writes a *bundle*, which the
same dialog's *Workfile bundle* reads, a dataset per page, with the series' labels, units and sources:

```python
quarterly = Dataset.read("C:/work/macro-export/macro.evbundle", page="quarterly")

from pymetrix_eviews import compare_estimates, eviews_objects
eviews_objects(quarterly)      # the page's groups, samples, scalars, strings, matrices and models
compare_estimates(quarterly)   # least-squares equations refitted, beside EViews's estimates
```

The export program has never been run in EViews (the project has no licence); every point to check is marked
`(verify)` in it. Replaying a bundle's read needs the plugin; **Save the data as Parquet** in the dialog reads the
pages from Parquet copies instead, so the script needs only pymetrix. The plugin's README lists what each EViews
object becomes and what is refused.

### EViews programs

Task page: [Translate an EViews program](../src/pymetrix/howto/translate-an-eviews-program.md).


The plugin also translates EViews programs (`.prg`). This first phase covers data work: workfiles and pages,
samples, series and formulas, groups, labels, scalars, `!` and `%` variables, and matrices. A program's `wfopen`
needs the workfile's data: the bundle, or a CSV or Excel file saved from it in EViews.

```python
from pymetrix_eviews import translate_program

t = translate_program("C:/work/macro.prg", bundle="C:/work/macro-export/macro.evbundle")
print(t.script)            # Python, each EViews line as a comment above what it became
t.report.summary()         # one row per line: translated, translated with a note, left out or error, and why
out = t.run(session)       # the same work as steps in a session, each recorded as a dialog's would be
```

For a CSV file, give `Dataset.read`'s options: `translate_program(prg, bundle="macro.csv", read_options={"time":
"obs", "freq": "Q"})`. `smpl` becomes the dataset's active sample, and an assignment under it uses
`with_series(..., within=Sample(...))`, so only the sample's rows change, period by period when the formula uses its
own series, as in EViews. Scalars are Python variables: the script writes them into expressions as f-strings, and
the steps write their values.

Estimation, tests and models translate too (phase 2). An equation becomes a fitted `Equation` on the page's sample,
with the method its options map to, and keeps EViews's coefficient numbering, so later lines that read it work:

```
equation eq.ls(cov=white) cons c inc cons(-1)     eq = Equation("cons ~ inc + cons[-1]", name="eq").fit(q, method=OLS(cov="white"))
eq.wald c(2)=1                                    eq_wald = eq.test("wald", "inc=1")
scalar mpc = eq.@coefs(2)                         mpc = float(eq.params["inc"])
eq.makeresids r                                   q = q.with_series(r=eq.resid)
model m                                           (collected)
m.merge eq                                        (collected)
m.append @identity y = cons + inv                 (collected)
m.solve                                           m = read_eviews('model m ...', data=q); m_model = m.model
                                                  m_0 = m_model.solve(q, ("2020Q1", "2024Q4"))
                                                  q = q.with_series(cons_0=m_0['cons']) ...
```

A model's lines are collected and read by `read_eviews` before the model is first used; what the reader refuses is
reported at its line. Scenarios, overrides (from the alias series, `x_1`), excludes, add factors (`addassign`,
`addinit`) and the solver (`solveopt`) map to `Scenario`, `Model.add_factors` and `Newton` or `GaussSeidel`, and the
solution's series come back into the page as EViews names them (`cons_0`, `cons_1`). Where EViews's defaults differ
from pymetrix's (the HAC bandwidth, the ARMA estimator, information criteria per observation, the default solver),
the line is translated with a note saying what to check; an option that is not mapped leaves the line out, naming
it. Graphs, tables and the few EViews functions pymetrix has no equivalent of (`@date`, `@trend` and `@seas` in data
work) are left out with the reason ([known gaps](known-gaps.md)). Rounding, missing values, `@iif`, the calendar,
`@cumsum` and the by-group statistics translate to pymetrix's functions; random numbers become seeded draws, from
`rndseed`, marked to check, since they are never EViews's numbers; EViews's dates (`@dateval`, `@dateadd`,
`@datestr`) are worked out as the program's values. Nothing is dropped silently: every line with text has a row.

Control flow translates too (phase 3). Loops stay loops, an `if` block an `if`, and a subroutine a function, defined
at the top of the script:

```
for %c us uk                                   for c in ["us", "uk"]:
  equation eq_{%c}.ls y_{%c} c x_{%c}              globals()[f"eq_{c}"] = Equation(f"y_{c} ~ x_{c}", name=f"eq_{c}").fit(q)
  if eq_{%c}.@r2 > 0.5 then                         if globals()[f"eq_{c}"].stats["r2"] > 0.5:
    %good = %good + " " + %c                            good = good + " " + c
  endif
next
call suffixed(%name, "_aerr")                  name = suffixed(name, "_aerr")
subroutine suffixed(string %s, string %tail)   def suffixed(s, tail):
  %s = %s + %tail                                  s = s + tail
endsub                                             return s
```

Steps mode runs the loops, conditions and calls in Python, so the session records only flat steps, each one undoable,
and a condition is decided by the results made before it. EViews passes arguments by reference: a parameter the
subroutine assigns goes back to the caller's variable. A subroutine that is not `local` shares the program's names;
a `local` one shares none. `include lib` translates `lib.prg` in line, its rows in the report under its name. The
program's arguments are the script's parameters: `translate_program(prg, args="us 2020q1")` puts `arg0 = "us"` and
`arg1 = "2020q1"` at its top, and `t.run(session, args=...)` runs it with others. What the program uses but does not
make (a model an add-in reads, the series a database fills) is given with `objects={"stdver": model}`: the script
expects it under that name, and steps mode puts it in the session. A `while` loop in steps mode stops after 10,000
passes (`run(while_cap=...)`).

A loop over numbers steps as EViews's Command and Programming Reference describes it (Control of Execution, the FOR
loop): the body runs with the start value unless that is already past the end, then the control variable grows by the
step, and the loop stops once it is past the end. So after the loop the variable holds one step past the last value
(`!i` is 4 after `for !i = 1 to 3`), the start value when the loop ran zero times (`for !i = 3 to 1` leaves 3), and
its value at `exitloop` when the loop was left. Bounds and steps need not be whole numbers: `for !x = 0.5 to 2` runs
0.5 and 1.5, `step 0.25` works, and a bound known only when the program runs is used as it is. Whole numbers known
when translating give `for i in range(1, 4):` and `i = 4` after it; anything else counts with
`eviews_loops.Steps(start, end, step)`, which computes start + k × step (no rounding error builds up, so
`for !x = 0 to 0.3 step 0.1` runs four times; EViews adds the step each pass, and its reference warns that such a step
can stop a loop a pass early).

In a series made or a statistic taken (`series`, `genr`, `frml`, `@mean(...)`), a division gives NA where its divisor
is 0, as in EViews: `series q = x/(x > 3)` becomes `q="iif((x > 3) == 0, na, x/(x > 3))"`. pymetrix's own
expressions are unchanged (`x/0` is inf there, 0/0 NaN), so only the translation writes the `iif`. A divisor that is a
nonzero number is left as it is; in an estimated equation's terms the report notes the difference instead.

In the app (with `pymetrix-eviews`), **File → Translate EViews program…** asks for the program, the workfile data its `wfopen` opens and its
arguments. The translation opens in the **EViews translation** panel (View → EViews translation):

- a row for each line, its status in words and in colour, and the reason
- the program and the script side by side, both following the row you select
- a filter for each status, with its count
- **Copy** and **Copy script**
- **Run as steps**, which makes the program's work steps of the session, one at a time, each in the History and
  undoable. It stops at the first step that fails and marks that row.

## R scripts (the R plugin)

The `pymetrix-r` plugin (`pip install "pymetrix[r]"`, or `pip install -e packages/pymetrix-r` in a clone; experimental) translates an R script into a
pymetrix script, without R: it parses R itself.

```python
from pymetrix_r import translate_r

t = translate_r("wages.R", data={"wages.csv": "C:/work/wages.csv"})
print(t.script)            # each R line as a comment above what it became
t.report.summary()         # a row per line: translated, translated with a note, left out or error, and why
t.run(session)             # the same work as steps, recorded in the session's History
```

`python -m pymetrix_r wages.R --report` does the same from a terminal. Phase 1 translates:

- reading data (`read.csv`, readr, readxl, haven's `read_dta`)
- dplyr's verbs and base subsetting
- `lm` and `glm` with `summary`
- sandwich's covariances in `coeftest` (the equation fitted again with `cov="hc3"`, `"white"`, `Cluster(...)` or
  `"hac"`)
- `feols` with fixed effects and clusters
- `plm`
- `ts` and `window`
- the ADF and KPSS tests of tseries and urca
- vars' `VAR`, `irf` and `fevd`

A file's axes come from the script (`ts(d, start = c(1990, 1), frequency = 4)` reads
it with a quarterly time axis from 1990Q1; `pdata.frame(d, index = c("firm", "year"))` as a panel), from
`read_options`, or from its first rows as File → Load data guesses them.

R's defaults that change numbers are notes on their lines: vcovHC's HC3, factor levels sorted as numbers
(`relevel(factor(g), ref = "b")` becomes `C(g, base="b")`), `round` to even, `NA` in summaries without `na.rm`,
dplyr's `lag` by row order, a filter as a sample (the rows stay), fixest's default covariance by version
(`fixest_vcov=`) and its small-sample adjustment. Control flow and functions (phase 3) and a dialog are not yet
built; the help topic *R scripts (the pymetrix-r plugin)* has the details.

## Reports

Task page: [Make a report](../src/pymetrix/howto/make-a-report.md).


```python
rep = Report("Quarterly forecast, 2026Q3", author="Forecasting team")
rep.heading("Consumption").text("The consumption function is stable.")
rep.add(fit)                                  # its summary and graph; sections="all" for every tab
rep.add(rnd.plot(data), caption="GDP: fan chart")
rep.save("forecast.docx")                     # or .xlsx, .html, .md
```

An appendix lists where each number came from: data vintages, sample, method and
pymetrix version. What a result says about itself (an optimiser that did not converge, weak instruments) is in its
summary's notes; a result added by its graph or another table alone (`sections=["Graph"]`) puts it at the top of
the report instead, with or without the appendix, and a caution said again about the same result (a session
report's preamble) is said once. Word needs python-docx (`pip install "pymetrix[report]"`). Markdown writes its
figures as PNG files in a folder beside it.
**File → Export → Report…** in the app.

### Templates, themes and chart options

```python
rep = Report.from_template("estimation_summary", {"Consumption": fit, "Investment": inv},
                           title="Equations", theme="publication")
rep = Report.from_template("forecast_round", {"Baseline": rnd}, theme="policy", span=("2020Q1", None))
report_templates()                            # estimation_summary, forecast_round, technical_appendix, policy_brief

set_theme("policy")                           # the default for this session; themes() lists them
fig = rnd.plot(data, coverages=(0.5, 0.7, 0.9)).with_options(
    theme="monochrome", span=("2021Q1", None), subtitle="Percent", footnote="Source: staff projections.")
```

A template is a list of views to include for each result, in order: `estimation_summary`
includes the summary, graph and diagnostics; `forecast_round` the fan charts, paths, judgement
and accuracy; `technical_appendix` everything, with provenance; `policy_brief` a scenario set: which scenario is
the baseline, how far each other scenario departs from it (the Impact table), the paths and the departures.

Themes (`default`, `publication`, `teaching`, `policy`, `monochrome`) change colours, line
styles and widths, font sizes, grids, band shading and the decimals in report tables. They do not
change the numbers. Every theme starts from the same house look (`pymetrix.figure_style`): a light grey grid
of major lines behind the data, no top or right spines, short outward ticks, DejaVu Sans (the app's own font
in the app), and the default theme's Okabe-Ito colours, which stay distinct with colour-vision deficiencies.
It is applied to pymetrix's figures only, never to matplotlib's global settings, so your own plots are as
you set them. In the app, a dark palette gives dark charts; what is copied, saved or put in a report is light. Chart options (`span`, `subtitle`, `footnote`, `theme`) work the same way:
`fig.data()` gives the numbers drawn.

### Use of AI

When the session's record shows AI was used, an exported report ends, before its appendix, with a section **Use of
AI**. It says how many of the project's steps an AI assistant proposed (and a person ran from their dialogs) and how
many an AI agent took itself through the MCP server, lists each of those steps with its code, and adds what plugins
know: the assistant plugin says how many questions it was asked, which model answered, what it was sent (metadata
only, full context, or a model on this computer) and what became of its proposals. It ends by saying what an
assistant and an agent can and cannot do, and that work done outside pymetrix is not recorded. With no AI in the
record there is no section. The statement is written into the recorded step, so the script (`report.ai_use([...])`)
and a reopened project say the same; untick **Use of AI** (Advanced) in Export report, or `ai_use=False`, to leave
it out. In code, `pymetrix.commands.report.ai_use_statement(session)` gives the sentences.

Reports are built from results' views, and views from named fields, so a report never reads
printed text. The Export report dialog has a template, a theme and the dates for figures. Like
every dialog, it records code that writes the same report again.

## Temporal disaggregation

Task page: [Reconcile national accounts components to a total](../src/pymetrix/howto/reconcile-components-to-a-total.md).


```python
fit = TemporalDisaggregation("gdp ~ ip", method="chow-lin").fit(annual, quarterly)
quarterly = quarterly.with_series(gdp=fit.series)   # adds up to the annual data; extends with ip
TemporalDisaggregation("gdp ~ 1", method="denton").fit(annual, quarterly)   # smooth, no indicator
```

The conversion (how the high-frequency periods make the low-frequency value) comes from the low-frequency series'
measure, as in `to_freq`: flows and counts sum, stocks are the last value, rates, indices and ratios the average. A
series with no measure is summed, and `fit.provenance.resolved["conversion"]` says why. `conversion="average"`,
`"first"` or `"last"` sets it outright.
**Data → Transform → Temporal disaggregation…** in the app.

Methods:

- `chow-lin` (rho by maximum likelihood) and `chow-lin-minrss` (rho minimising the GLS-weighted residual sum of
  squares, R tempdisagg's `chow-lin-minrss-ecotrim`; exact constraints only, unless rho is fixed)
- `fernandez`
- `litterman` and `litterman-minrss` (a random walk with AR(1) increments)
- `denton` and `denton-additive` (no estimation, so a single covered low-frequency period is enough; the regression
  methods need three)
- `cholette-dagum`: regression-based benchmarking with an AR(1) error (Dagum and Cholette 2006; the IMF QNA
  Manual's Example 6.3): the indicator corrected for its bias, then the GLS series; past the last year the error dies
  away at the rate `rho` (0.84 for quarterly data unless given), so extrapolations return towards the bias-corrected
  indicator

```python
TemporalDisaggregation("gdp ~ ip", method="cholette-dagum").fit(annual, quarterly)   # proportional, rho 0.84
TemporalDisaggregation("gdp ~ ip", method="cholette-dagum", rho=0.9, lambda_=0, bias="none").fit(annual, quarterly)
```

`lambda_` is the power of the indicator the error's standard deviation is proportional to (1 proportional, 0
additive); `bias` is `"multiplicative"` (the historical benchmark-to-indicator ratio), `"additive"`, `"none"`, or
`"auto"` (multiplicative, additive when `lambda_=0`). Its benchmarks are binding (no `soft=`).

Rho is searched in
[0, 0.999], as in R's tempdisagg; `rho_bounds=(-0.999, 0.999)` allows negative values, and the summary notes an
estimate at an end of the range (also in `provenance.warnings`, with a note when a regression method has fewer than
10 low-frequency values). `rho=0.5` fixes it.

A fit says what it did to each period and value:

```python
fit.status            # each quarter: benchmarked, extrapolated (after the last year), backcast or interpolated
fit.preliminary       # the indicators times their coefficients (Denton: the indicator), before the totals are met
fit.adjustment        # the rest: what meeting the totals added
fit.contributions()   # each indicator term and the adjustment, adding up to the series
fit.diagnostics()     # each year: its value, the preliminary series' sum, their difference and ratio, the gap left
quarterly = fit.to_dataset(quarterly)   # the series written in, flagged estimated (forecast after the last year)
```

`to_dataset` also gives a new series the low-frequency series' label, units and measure; the Temporal
disaggregation dialog writes its series this way.

The regression methods and Cholette-Dagum are statistical models, so the series has an error, given the annual
values:

```python
fit.intervals(0.9)                     # series, lower, upper, sd by quarter: the estimates taken as known
fit.intervals(0.9, parameters=True)    # with the coefficients' (or the bias's) error and the variance's: t bounds
fit.covariance()                       # the error's covariance by quarter
paths = fit.draws(1000, parameters=True, seed=1)   # a Paths: 1,000 histories, each meeting the annual values
paths.quantiles([0.05, 0.5, 0.95]); paths.check(); paths.to_dataset(quarterly, draw=17)
```

The covariance is zero in the directions the annual values pin down: each quarter is uncertain, their annual sum is
not, and the bands widen past the last year. Rho is taken as known (it is not drawn), so with few years the bands are
somewhat too narrow. Monte Carlo checks on data simulated from the models (Chow-Lin, Fernández, Cholette-Dagum) find
90% bands covering the true quarters 86 to 94% of the time. Denton has no model, so no intervals. A reconciliation
made with `covariance=` draws too: `rec.draws(500, seed=1)`, each path meeting every hard constraint.

```python
C = aggregation_matrix(quarterly, [pd.Period("2018", "Y"), pd.Period("2019", "Y-JUN"), pd.Period("2020", "Y-JUN")])
fit = TemporalDisaggregation("gdp ~ ip").fit(low, quarterly, aggregation=C)   # calendar and fiscal years together
TemporalDisaggregation("gdp ~ ip", soft=50).fit(annual, quarterly)            # may miss each total (sd 50)
TemporalDisaggregation("gdp ~ ip", soft={"2023": 50}).fit(annual, quarterly)  # only 2023's, the rest exact
TemporalDisaggregation("gdp ~ ip", method="denton", differences="seasonal").fit(annual, quarterly)
TemporalDisaggregation("gdp ~ ip", method="denton", differences="second").fit(annual, quarterly)  # tempdisagg's h = 2
```

An aggregation matrix has a row per low-frequency value (named as the low-frequency data's rows: here a
cross-section dataset whose rows are named `2018`, `2019 Y-JUN`...) and a column per high-frequency period; C·y = Y
then holds exactly, and rows with no value are dropped. `soft=` is a standard deviation in the data's units: the
regression methods treat it as measurement error on the totals, Denton as a penalty. Seasonal differences keep the
indicator's seasonal pattern; `level_penalty=` (0.001) is the light weight on first differences that pins it.

Components disaggregated one by one need not add up to their total. `reconcile` moves them as little as possible
(Di Fonzo and Marini's multivariate Denton, or least-squares balancing) so that they do, every quarter, while each
keeps its annual totals; fixed components stay as they are:

```python
rec = reconcile(quarterly, ["cons", "inv", "gov"], "gdp", low=annual, fixed=["gov"])
rec.diagnostics()        # each component's adjustments, and the gaps before and after
quarterly = quarterly.with_series(cons=rec.series["cons"], inv=rec.series["inv"])
```

`method="least-squares"` moves each value in proportion to its size. `method="relative"` moves each value by about
the same percentage (its adjustment's standard deviation is proportional to its size, so large components take most
of each gap): it is the IMF QNA Manual's balancing step, the second of its two-step reconciliation, applied to
components first benchmarked one by one with `TemporalDisaggregation(method="denton")` (Examples 6.7 and 6.8).
`method="weighted"` instead gives each
component's adjustments a constant variance, its weight, whatever its level and sign: a component that enters with a
negative sign, such as imports, moves as one with a positive sign would, and `weights=` says what share of each gap
a component takes (equal weights give the smallest adjustments in the ordinary sense, the minimum-norm one):

```python
rec = reconcile(quarterly, ["cons", "inv", "gov", "imp"], "gdp", low=annual, fixed=["gov"],
                method="weighted", weights={"cons": 1, "inv": 4, "imp": 2})
```

Weights are positive; a component that should not move goes in `fixed`.

Any linear identities among series, and their low-frequency values, can be reconciled together with
`Constraints`. Each row is labelled, can be made soft (met to about a standard deviation), and `report()` says how
many rows repeat others, whether the hard ones contradict each other, and which series no row touches:

```python
c = Constraints.from_identities(quarterly, ["gdp = cons + inv + gov + x - m", "inv = gfcf + stocks"], low=annual)
c = c.soft({"stocks": 2.0})     # stocks' annual values are rough: missed by about 2
c.report(quarterly)             # rows, redundant rows, contradictions, the gaps before
rec = reconcile(quarterly, constraints=c, fixed="gdp")
rec.gaps()                      # each row's gap after
```

The low-frequency values aggregate by each series' measure (sums for flows, the last value for stocks), or by
`conversion=`. Identities are linear (numbers times series); an identity adding chain-linked volumes
(`Variable.prices` chained) is refused, since they do not add up: reconcile at current or previous-year prices, then
chain-link.

With `covariance=` (the series' error covariance, stacked; or `{series: matrix}`) in place of a method, the result is
the conditional mean given the constraints, generalised least squares, and `rec.covariance()` is its conditional
covariance. The covariance may be singular (a series with none does not move), so the covariance of an earlier exact
fit can be used. Large systems (from 300 values) are solved sparsely: ten components over 360 months take well
under a second.

**Sequential multivariate disaggregation.** Disaggregate each component on its own, then reconcile them with what
each fit knows, its error covariance given its own annual values:

```python
fits = {c: TemporalDisaggregation(f"{c} ~ {i}", rho=0.75).fit(annual, quarterly) for c, i in indicators.items()}
q = quarterly.with_series(**{c: f.series for c, f in fits.items()})
c = Constraints.from_identities(q, "gdp = consumption + government + investment + exports - imports")
rec = reconcile(q, constraints=c, fixed="gdp", covariance=fits)
```

The components with the most uncertain quarters take most of each gap, and their annual values hold without being
imposed again: the fits' covariances have no variance in those directions (so the annual values must already add up
to GDP's; if they do not, the step is refused, saying so). This equals conditioning all the components on all the
constraints at once (the joint answer) when two things hold: the step-one covariances are carried over, as here,
rather than heuristic weights (Denton's are not covariances, so a Denton reconciliation is a sensible weighting, not
this model); and the coefficients are taken as known, with no covariance between components. With the coefficients'
error included (`{c: f.covariance(parameters=True)}`), or coefficients estimated jointly with the total (Di Fonzo
1990), the answers differ. Tests check the equality, and the differences, on simulated data.

**Data → Transform → Reconcile components…** in the app.

### Bounds, smoothness, forecasts and joint estimation

**Bounds.** `bounds={"imports": (0, None)}` keeps a series within limits (`(lower, upper)`, each None, a number or a
series by period; or one pair for every series). Nothing is bounded unless asked: inventories, statistical
discrepancies and net flows can be negative. The bounded problem is a quadratic programme, solved exactly by an
active-set method (no optimisation library needed): the identities hold to rounding and the bounds exactly, and
`rec.binding()` lists the values held at a bound with their multipliers. Bounds the identities cannot meet are an
error that says the least relaxation that would let them, series by series; `c.report(bounds=...)` checks before
reconciling. With a covariance, the result is the mode of the distribution truncated to the bounds, and
`rec.draws()` draws from that truncated distribution (by rejection, or Gibbs sampling when the bounds cut deep).
`solve_balancing(..., bounds=(0, None))` keeps a table's cells non-negative.

```python
rec = reconcile(q, constraints=c, covariance=fits, bounds={"imports": (0, None), "gov": (gov_floor, None)})
rec.binding()                                    # values at a bound and their multipliers
```

**Smoothness.** `smoothness=1600` (or `{series: lambda}`) adds Ando's (2024) penalty on each reconciled series' second
differences, so reconciliation does not put kinks in a path; lambda is on the Hodrick-Prescott scale (the penalty is
divided by the smallest variance of one of the series' values). With a covariance, the penalty is a prior on the
second differences, and `covariance()` includes it. Checked against Ando's closed form.

**Forecasts.** Nothing distinguishes a forecast from history here: a dataset of quarterly and annual forecasts
reconciles with `reconcile`, and `shrinkage_covariance(errors)` gives MinT(Shrink)'s covariance of in-sample forecast
errors (Wickramasuriya, Athanasopoulos and Hyndman 2019), with which `reconcile` is minimum-trace reconciliation.
Simulated paths reconcile draw by draw with `reconcile_paths`; `Paths.from_draws` wraps draws made elsewhere. With a
covariance and draws from it, each reconciled draw is a draw from the distribution given the constraints (Matheron's
rule), so the reconciled quantiles are the conditional ones. Matched to R's FoReco (ols, wls, sample and shrinkage
covariances, a fixed total, non-negativity by block pivoting, bounds by OSQP).

```python
W, lam = shrinkage_covariance(errors)                           # observations by series
c = Constraints.from_identities(forecasts, ["total = A + B", "A = AA + AB"])
rec = reconcile(forecasts, constraints=c, covariance=np.kron(W, np.eye(horizons)), bounds=(0, None))
paths = Paths.from_draws({"total": d_total, "A": d_a, "AA": d_aa, "AB": d_ab, "B": d_b}, horizon_index)
coherent = reconcile_paths(paths, c, covariance="shrink", fixed="total")   # the total's draws kept
```

**Fiscal years and other aggregates of paths.** `aggregate_paths(paths, "Y-JUN", rules)` (or `paths.aggregate(...)`)
aggregates each draw to a lower frequency before anything is summarised, so its quantiles are of annual values, not
sums of quarterly quantiles. The rules are yours: `"sum"` for a flow, `"average"` for a rate or index, `"last"` for a
closing stock, `"first"` for an opening one. The coverage table (`agg.coverage`, `agg.to_frame("coverage")`) gives, for
each series and year, the quarters that made it, how many were needed, how many were actual and how many forecast
(`actual=` the last actual quarter) and a status: complete, actual, forecast, mixed, partial, unavailable. A year the
paths cover only in part is refused unless `partial="drop"` (left out) or `partial="keep"` (kept as missing); a value
missing within the paths (a closing debt not yet known) leaves that draw's year missing, never filled from an earlier
quarter; a year boundary inside a quarter (a year ending in February from calendar quarters) is refused. Draw labels
given to `Paths.from_draws` are kept, also in a saved copy: `save_result(paths, "paths.pymxr")` keeps every draw
unrounded with its ID, status and weight, and `Paths.from_saved(load_result("paths.pymxr"))` gives the same paths
back by draw ID, each draw's series still paired; `plot_data(paths)` gives the fan's point (`"central"`) and bands (`"lower"`, `"upper"`, with their coverage). When fixed series cannot meet a hard total, `reconcile` names the rows that
cannot all hold and the fixed series in them, and an infeasible bound by its series, side and periods; both errors
carry a `code` and `details` for a program to read.

```python
agg = aggregate_paths(coherent, "Y-JUN", {"revenue": "sum", "spending": "sum", "debt": "last"}, actual="2025Q4",
                      ratios={"debt to revenue": ("debt", "revenue")})
agg.coverage                         # by series and fiscal year: quarters used, actual, forecast, status
agg.quantiles([0.05, 0.5, 0.95])     # of each draw's fiscal-year value
```

**Joint estimation.** `JointDisaggregation` estimates the components together (Di Fonzo 1990; Proietti 2011): each
is `y_i = X_i b_i + u_i`, the residuals correlated across components (`Sigma`) with a common time process
(`fernandez`, Proietti's seemingly unrelated random walks; `chow-lin`, AR(1) with one rho; `white-noise`, Di Fonzo's
case), and the identity's total observed each quarter. Sigma, rho and the coefficients are estimated by maximum
likelihood on all the observations at once (each component's annual values and the total's quarters, rows that
follow from others dropped after checking they agree), and the series is their conditional mean.

```python
joint = JointDisaggregation(["cons ~ retail", "gov ~ 1", "gfcf ~ capgoods", "x ~ exports_m", "m ~ imports_m"],
                            identity="gdp = cons + gov + gfcf + x - m", method="fernandez")
fit = joint.fit(annual, quarterly)     # quarterly: the indicators and current-price GDP
fit.summary(); fit.correlation()       # coefficients; the residuals' correlations
fit.diagnostics()                      # each component's change from its own fit
fit.draws(500)                         # every draw meets the annual values and the identity
```

When the two approaches agree: with `covariance="diagonal"` and no identity the likelihood separates, and the joint
fit is each component's own fit (tested). With the identity, sequential reconciliation of the fits'
covariances conditions on the same quarterly total, but its coefficients and variances were estimated without it and
its components are uncorrelated, so the two differ; the joint estimate uses the total's quarters to estimate every
component's coefficients and their correlation. On simulated correlated random walks (three components, 14 years,
correlation 0.7, quarterly GDP known), the joint estimate's quarterly RMSE was lower than sequential disaggregation
and reconciliation in 10 of 12 replications, by about 9% on average. Neither imposes the annual values twice.

*A national-accounts example.* The identity is additive at current prices (or previous-year prices): reconcile or
estimate jointly there, with GDP's quarterly current-price value as the total. Chain-linked volumes are not additive,
so an identity among them is refused: estimate at current and previous-year prices, then chain-link the components
and GDP separately (`chain_link`); the chained components then do not add up to chained GDP, and should not be forced
to. Where only some components have quarterly indicators, give the others `~ 1` (a constant and the residual
process): the identity and their annual values carry them.

### The state-space engine

Chow-Lin and Fernandez are also state-space models (Proietti 2006): the residual is a state (AR(1) or a random walk),
the coefficients are states with a diffuse start, and a cumulator state adds up each year's quarters, observed only in
the year's last quarter. `engine="state-space"` estimates them so, by the Kalman filter and smoother with an exact
diffuse start (de Jong's augmented filter, no large initial variance):

```python
fit = TemporalDisaggregation("gdp ~ ip", engine="state-space").fit(annual, quarterly)
fit.summary()                # "Engine: state space ..."
fit.draws(1000)              # Durbin and Koopman's (2002) simulation smoother
```

It is the same model, so the same numbers: the series, coefficients, standard errors, rho and log likelihood equal
GLS's (to about 1e-12 at a given rho; rho to the optimiser's tolerance), and the tests check that for sums, averages,
first and last values, with and without extrapolation. The draws have the same distribution as GLS's, coefficients
drawn too with `parameters=True`. It takes exact constraints, no penalty, and spans that do not overlap (any
aggregation matrix whose rows cover separate periods). For one series GLS is faster, since the filter runs period by
period in Python; the engine is there for what GLS cannot do as easily: models built from the same parts with
time-varying measurement and transition matrices, missing values anywhere and mixed frequencies. It is checked
against statsmodels' exact diffuse smoother (smoothed states, variances, lag-one covariances, diffuse likelihood with
time-varying `Z` and missing values) and against conditioning the dense joint distribution.

### Quarterly equations from annual data (the mixed-frequency plugin)

The usual way to estimate a quarterly equation for a variable published only annually is to interpolate it first
(Chow-Lin) and run the regression on the interpolated quarters. The interpolation's own model then shapes the
dynamics the regression finds. The experimental `pymetrix-mixedfreq` plugin (`pip install -e
packages/pymetrix-mixedfreq`) estimates the quarterly equation from the likelihood of what was observed instead: the
annual sums its quarters imply, and any noisy quarterly indicators of the variable. It is a state-space model on the
engine above, with a cumulator for the annual sums.

```python
from pymetrix_mixedfreq import MixedFrequencyRegression, MixedFrequencyECM, example_data

annual, quarterly = example_data()     # simulated: annual cons; quarterly income, remit and a retail indicator
fit = MixedFrequencyRegression("cons ~ income + remit", lags=1, indicators=["retail"]).fit(annual, quarterly)
fit.summary(); fit.series             # rho1, the coefficients, the indicator's loading and noise; the quarters
fit.identification()                   # profile-likelihood intervals and a verdict for each dynamic parameter
fit.bootstrap(199).summary()           # parametric bootstrap: bias, sd and percentile intervals
fit.draws(1000)                        # quarterly paths given the data (the simulation smoother)

ecm = MixedFrequencyECM("cons ~ income", short_run="d(income) + d(remit)").fit(annual, quarterly)
ecm.params["lambda"], ecm.params["beta:income"]     # adjustment speed; long run -theta/lambda (delta-method SE)
```

`lags=` is 0, 1 or 2; `errors="ar1"` adds AR(1) errors; `fixed={"rho1": 0.7}` holds a parameter. With `lags=0`,
AR(1) errors and a fixed phi, it is Chow-Lin, and the tests check it equals `TemporalDisaggregation` to 1e-13 (series,
coefficients and likelihood). An ECM's long-run coefficients can be held: `long_run={"income": 0.8}`.

**Whether annual data identify quarterly dynamics depends on the data.** `identification()` profiles each parameter
on a grid, re-estimating the others: an interval that reaches the end of the grid, or a likelihood that hardly falls,
is marked `weak`. Inference on an ECM's adjustment speed from annual data is not established, so use the bootstrap.

`recovery_experiment()` runs the Monte Carlo of the design brief (section 14). A quarterly y[t] = 1 + 0.6 y[t-1] +
0.5 x[t] + e[t] is observed for 30 years as annual sums, and in the last half also through an indicator with noise
half the size of e. Over 200 replications (seed 20261220), bias, RMSE and 95% coverage:

| Method | rho bias | rho RMSE | rho coverage | beta bias | beta RMSE | beta coverage |
|---|---|---|---|---|---|---|
| Chow-Lin, then OLS | -0.087 | 0.134 | 0.43 | +0.162 | 0.221 | 0.34 |
| OLS on annual data | +0.116 | 0.135 | - | -0.134 | 0.153 | - |
| OLS on Chow-Lin draws (Rubin) | -0.268 | 0.312 | 0.28 | +0.294 | 0.348 | 0.43 |
| Mixed-frequency likelihood | -0.062 | 0.247 | 0.95 | +0.055 | 0.213 | 0.92 |
| Same, with the indicator | -0.026 | 0.078 | 0.95 | +0.020 | 0.090 | 0.96 |

Interpolating first biases both parameters and its intervals cover the truth less than half the time. The direct
likelihood's intervals have their nominal coverage; on annual data alone its estimates are noisy (an RMSE of 0.25 for
rho, with a Monte Carlo standard error of 0.05), and the indicator cuts the error by two thirds. Coverage has a Monte
Carlo standard error of about 0.015 at 200 replications. This is one design; other parameter values can differ.

**GDP that has never been measured quarterly.** Where the national accounts are annual only, `AnnualTargetDFM`
estimates quarterly components from the common factors of high-frequency indicators (stationary ones: growth rates,
surveys), with any ragged edge:

```python
from pymetrix_mixedfreq import AnnualTargetDFM, example_economy

annual, quarterly, truth = example_economy()       # simulated: annual cons, inv, gov (from year 6) and gdp
fit = AnnualTargetDFM(["cons", "inv", "gov"], ["x1", "x2", "x3", "x4", "x5", "x6"], total="gdp").fit(annual, quarterly)
fit.series; fit.sd                                   # quarterly cons, inv, gov and gdp, and their uncertainty
fit.draws(500)                                       # paths that meet every annual value and gdp = cons + inv + gov
```

Each component is mu_j + gamma_j' f[t] + its own AR(1) part, in levels or (`form="differences"`, the default, for
trending levels) in changes. Its quarters add up to its annual values, and the components add up to the total in
every quarter and every draw. Years with GDP but no breakdown still count. A component or GDP measured quarterly for
part of the sample is matched exactly there, after a check that it agrees with the annual values. Estimation has two
steps (Doz, Giannone and Reichlin 2011):

1. the factors by principal components of the standardised indicators, with missing values filled iteratively;
2. the components' loadings, AR(1) parts and variances by maximum likelihood, with the factors as states.

With the loading fixed at zero the model is Chow-Lin (levels) or Fernandez with a trend (differences), and the tests
check both to 1e-9. On the simulated economy (16 years, 4 indicators, three seeds), the errors in quarterly GDP
changes were 0.53 to 0.61 times those of Fernandez without indicators.

`aggregate_arma(ar=[0.8], k=4)` and `aggregate_var(A, Sigma, k=3)` give the low-frequency process that a high-frequency
one implies when it is observed as sums, averages or single periods. A quarterly AR(1) summed to years is an
ARMA(1, 1) with AR 0.8^4 (Amemiya and Wu 1972; Brewer 1973; Lutkepohl 1987; Marcellino 1999). For a VAR(1) the result
is the exact VARMA(1, 1), and `projection(p)` gives the best VAR(p). These show what annual estimates of a quarterly
model can and cannot reveal.

**Many countries with short samples.** `MultiCountryBVAR` fits a VAR for each country and draws the countries' slope
coefficients from a common normal distribution, beta_i ~ N(beta_bar, lambda D), with D the Minnesota scales (an
exchangeable prior, Jarocinski 2010). The tightness lambda is estimated from the data (an inverse-gamma prior,
`lambda_prior=(1, 0.1)`) or held with `shrinkage=`; near zero it is one pooled VAR, large it is each country's own
estimate. Constants are not pooled. A country with a short sample is pulled further towards the common mean:

```python
from pymetrix_mixedfreq import MultiCountryBVAR, example_countries

panel = example_countries()                          # six countries, C1 and C2 with five years, the others twenty
fit = MultiCountryBVAR(["gdp", "inflation"], lags=1).fit(panel)        # or a dict {country: Dataset}
fit.shrinkage(); fit.mean_coefficients(); fit.coefficients("C1"); fit.distances()
fit.prior_sensitivity()                              # refit with lambda at 0.001 to 10: how much the prior decides
```

It is a reduced form: pooling identifies no structural shock, and any identification (a Cholesky order, sign
restrictions) is a separate step on each country's draws. The Gibbs sampler is checked by Geweke's (2004)
joint-distribution test (which fails at z = -16 when the tightness's conditional is made wrong on purpose), and by its
limits: with lambda at 1e-6 the countries' slopes agree to 0.01, and at 1e4 they equal each country's least squares.
It needs no dependency beyond NumPy and SciPy.

### Many indicators, few years: penalties, sparse Chow-Lin and averages

With 15 to 25 annual values and dozens of indicators, an unpenalised regression is unstable. A penalty on the
coefficients of the GLS-whitened annual regression keeps it in hand, and the series still meets every annual value:

```python
TemporalDisaggregation("gdp ~ ip + emp + credit + imports + retail + ...", penalty="lasso").fit(annual, quarterly)
TemporalDisaggregation(formula, penalty="ridge")                              # shrink all, drop none
TemporalDisaggregation(formula, penalty="elastic-net", l1_ratio=0.5)
TemporalDisaggregation(formula, penalty="lasso", tuning="rolling")            # alpha by rolling one-step validation
TemporalDisaggregation(formula, penalty="lasso", penalty_weights={"ip": 0})   # always keep ip
TemporalDisaggregation(formula, method="sparse-chow-lin")                     # the published estimator
```

The penalty is glmnet's, alpha sum w_j (l1_ratio |b_j| + (1 - l1_ratio)/2 b_j^2), on the whitened indicators
standardised (`standardize=False` to use them as they are). The constant and deterministic terms (`obsnum()`,
`step("2010Q1")`, `ramp(...)`) are not penalised. `alpha=None` chooses the penalty by BIC (the default), AIC, or
`tuning="rolling"`: each annual value predicted from the ones before it and that year's indicators, over the last half
of the sample, so nothing later leaks into an earlier estimate. Rho, when estimated, is chosen on a grid of 41 values
by the same criterion (BIC when tuning is rolling). The summary gives alpha, the terms kept and the effective degrees
of freedom. Penalised coefficients have no standard errors; intervals and draws take them as known.

`method="sparse-chow-lin"` is the estimator of Mosley, Eckley and Gibberd (2022), computed as R DisaggregateTS's
`spTD` and matched to its output: the lasso path on the whitened Chow-Lin regression, every term penalised (the
constant too) and nothing standardised, cut once more than half as many coefficients as annual values are non-zero.
Each step is refitted by least squares, and the refit with the smallest BIC is the estimate. Rho is chosen by Brent's
method. `"sparse-chow-lin-adaptive"` runs a second path on the indicators scaled by the first estimate. Its tuning is
fixed. `penalty="lasso"` is the extension with choices (standardisation, unpenalised terms, the tuning rule).

Several specifications can be averaged. The average of series that each meet the annual values meets them too:

```python
specs = [TemporalDisaggregation(f"gdp ~ {' + '.join(s)}") for s in itertools.combinations(["ip", "emp", "credit"], 2)]
specs += [TemporalDisaggregation("gdp ~ ip", method="fernandez"), TemporalDisaggregation("gdp ~ ip", method="sparse-chow-lin")]
avg = average_disaggregations(specs, annual, quarterly, weights="validation")   # or "equal", "bic", [w1, w2, ...]
avg.summary(); avg.weights; avg.validation; avg.to_dataset(quarterly)
```

Validation weights are inversely proportional to each specification's mean squared error in predicting the last
third of the annual values one step ahead, refitted at each origin. They and BIC judge the annual fit, and a good annual
fit does not establish good quarters. Compare the candidates with `pseudo_disaggregation` on series you observe
quarterly (below) before trusting either.

### How good is a disaggregation, and what does it do to a regression?

A method that meets the annual values exactly can still get the quarters wrong. `pseudo_disaggregation` takes a
series you observe every quarter, aggregates it to years, withholds the quarters from every method, reconstructs them
and compares:

```python
study = pseudo_disaggregation(quarterly, [TemporalDisaggregation("gdp ~ ip + emp"),
                                          TemporalDisaggregation("gdp ~ ip", method="fernandez"),
                                          TemporalDisaggregation("gdp ~ ip", method="denton")],
                              scenarios=[Scarcity(), Scarcity(years=10), Scarcity(withhold=2),
                                         Scarcity(noise=0.02, name="noisy ip")], replications=50, seed=1)
study.summary()                  # level and growth RMSE, bias, growth correlation, volatility, coverage, interval score
study.compare("growth_rmse")     # each method against the first, scenario by scenario
study.table(); study.mcse()      # every statistic, and its Monte Carlo standard error over replications
study.plot()                     # the withheld quarters against each reconstruction
disaggregation_metrics(estimate, actual)   # the same statistics for any two series
```

The statistics: level and growth-rate RMSE, MAE and bias; the correlation and volatility ratio of growth rates; the
distortion of their autocorrelations and of their cross-correlations with the first indicator; the share of growth
directions and turning points matched; spectral distortion and the ratio of within-year power; the benchmarks'
largest gap; interval coverage and the interval score (Gneiting and Raftery 2007) for methods with intervals; and,
when years are withheld, the extrapolated quarters' errors (forecast accuracy) and their revision once the years are
known. Autocorrelations need 20 growth rates, spectra 40, turning points 4; a shorter sample leaves them blank and the
summary says why. `Scarcity(years=)` keeps only the last years, `noise=` adds measurement error to the indicators
(relative to their level, drawn afresh in each replication) and `withhold=` keeps the last years back. Scenarios
without noise are run once, since every replication would be the same. Judge methods on the withheld quarters, not on
their annual fit.

A disaggregated series carries its indicators. Quarterly GDP built from credit, regressed on credit, partly recovers
the interpolation rather than behaviour; a regressor left out of the interpolation has its coefficient pulled towards
zero. `to_dataset` records what each series was built from (`Variable.extra["disaggregation"]`: the indicators,
their lags and transformations), as does `Reconciliation.to_dataset` (the series reconciled together). Estimated on
such data, `Equation.fit` puts any overlap in its warnings, and so in its summary. `indicator_overlap` lists them:

```python
data = fit.to_dataset(quarterly)
indicator_overlap("gdp ~ credit + rate", data)   # direct, lagged, transformed, shared, accounting, common input
study.recovery("gdp ~ rate")                     # the regression on each reconstruction against the withheld truth
paths.propagate("gdp ~ ip + emp", quarterly)     # the regression on each simulated history
```

An overlap is possible circularity to look at, not proof that the regression is wrong. `recovery` gives each
coefficient's difference from the estimate on the withheld quarters. `Paths.propagate` gives the spread of the
estimates between simulated histories next to their standard errors within them. It applies Rubin's rules
(`combined()`: the total standard error, its degrees of freedom, the fraction of missing information) only when the
draws include the parameters (`draws(parameters=True)`) and every regressor was an indicator of the disaggregation.
Otherwise the result is labelled a sensitivity analysis and says why: a regressor the imputation did not condition on
has its relationship with the drawn series attenuated, so the between-draw spread is not an imputation variance. In
simulations (y = 10 + x + 0.5z + e, observed annually), interpolating with x alone pulled z's coefficient to about
0.46, interpolating with x and z did not. Over 120 replications, Rubin's 90% intervals from 30 draws covered the true
0.5 86% of the time, against 56% for the point path's own standard errors.

## MIDAS and nowcasts

```python
m = MIDAS("gdp ~ ip", lags=12, weights="exp_almon").fit(quarterly, monthly)
m.weights["ip"]; m.nowcast(quarterly, monthly)        # includes quarters past the GDP data
m.nowcast_density(quarterly, monthly).to_frame()       # with standard errors and 90% intervals
MIDAS("gdp ~ ip", lags=12, high_lag=2)                 # as if only each quarter's first month were known
```

**Estimate → Mixed frequency → MIDAS…** in the app.

### Nowcasting tools

```python
from pymetrix.nowcast import combine, cross_edge_fills, fill_edge, realign

monthly.ragged_edge()                    # each series' last observation, release lag and publication day
known = monthly.as_of("2025-02-15")      # what was known that day (from each series' release_lag)
fill_edge(known, lags=2)                 # missing months forecast by AR(2), as bridge equations do
known.fill_edge_cross()                  # or each from the series published that month, clipped to its range (IMFNow)
cross_edge_fills(known)                  # how each cell was filled: regression, clipped, or the last published value
realign(known)                           # each series moved so its last value is in the latest month

bridge = Bridge("gy ~ gr + pmi").fit(quarterly, monthly)          # indicators averaged within quarters
bridge.nowcast(quarterly, known)                                  # 2025Q1, months completed by AR forecasts
bridge.nowcast_density(quarterly, known)                          # with its standard error and 90% interval

dfm = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"]).fit(quarterly, known)
dfm.nowcast("gy"); dfm.factors; dfm.loadings
band = dfm.nowcast_density("gy", coverage=0.9)                       # forecast, se, lower, upper
band.crps(outturn); band.log_score(outturn)                       # once GDP is out (a Series by quarter, or a number)
blocks = {"gr": ["Global", "Real"], "gip": ["Global", "Real"], "gemp": ["Global", "Real"],
          "pmi": ["Global", "Soft"], "gy": ["Global", "Real"]}
DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"], factors=blocks)  # global and block factors
DynamicFactor(monthly=["gr", "pmi"], quarterly=["gy"], full_sample=True)  # each series from its first month
later = dfm.update(quarterly, monthly.as_of("2025-04-15"))        # same model, newer data
later.news(dfm, "gy").by_series                                   # how each series' new figures moved it
later.news(dfm, "gy").revisions_by_series                         # and each series' revised figures
bridge.news(quarterly, monthly.as_of("2025-04-15"), quarterly, known)   # a bridge equation's news, figure by figure
bridge.news(quarterly, monthly.as_of("2025-04-15"), quarterly, known, shapley=True).shapley_table()  # and order-free

combine({"bridge": b, "dfm": d}, weights={"bridge": 1, "dfm": 2})  # weighted average of nowcasts
PCA(["gr", "gip", "gemp", "pmi"], n=2).fit(monthly).scores         # principal components
FactorModel(["gr", "gip", "gemp", "pmi"], 1).fit(monthly).loadings  # maximum-likelihood factor analysis
```

`FactorModel(..., rotation="varimax" | "promax")` rotates the loadings; `fit.scores("bartlett")` gives Bartlett's
scores, `fit.test` whether that many factors are enough, and `fit.factor_correlation` the rotated factors'
correlations (promax). **Estimate → Factors → Principal components…** and **Factor analysis…** in the app; their
result windows' Next ▸ adds the components or scores to a dataset (**Data → Add results to dataset…**).

Each series carries its publication lag in days (`Variable.release_lag`), so
`as_of` rebuilds the ragged edge of any day; it removes unpublished values but does
not restore earlier vintages. The three usual treatments of the edge are all
available: leave the gaps for the factor model (its Kalman filter handles them),
fill them by autoregressions (bridge equations), or realign the series (MIDAS works
on realigned data). The dynamic factor model is statsmodels' `DynamicFactorMQ`
(Bańbura and Modugno; quarterly series as in Mariano and Murasawa); series must be
stationary, so transform them first. EM gives the starting values and the likelihood
is then maximised from them by L-BFGS (EM alone cannot move the loadings when the
series carry no measurement error; `refine=False` keeps EM's estimates). With an
active sample on the indicators, the months before its start are lag history: the
Kalman filter runs through them and the likelihood counts from the start (the
mixed-frequency BVAR likewise takes its first lags from before the start). Its news adds up exactly to the change in the
nowcast between two data sets, and its revisions are split by series and figure (`revisions_by_series`,
`revision_details`, statsmodels' detailed revision impacts). A bridge equation's or MIDAS model's `news(low, high,
previous_low, previous_high)` is figure by figure too, with the parameters held fixed: the revisions (each series'
together), then each new figure in the order it was published (a `calendar=`'s days, else the publication lags) are
added to the earlier data one at a time, each impact the change in the nowcast it makes, its expected value the
indicator's autoregressive forecast; the parts add up to the change exactly, and as the missing months are forecast
from those known, an impact depends on the figures added before it (the order is in `order` and the provenance).
`shapley=True` adds an order-free split beside it (`News.shapley`, `shapley_table()`, the window's Order-free tab):
each release's and each series' revisions' Shapley value, its impact averaged over every order they could have come
in, each series' figures kept in period order (a month never before the month ahead of it). It is exact while the
sets of releases those orders reach are at most `nowcast_news.SHAPLEY_EXACT` (256, one nowcast each), otherwise
averaged over `draws` orders drawn uniformly with `seed`, with a standard error; `shapley="figure"` takes each figure
on its own. With a linear model the series do not interact, so the two splits differ only where a series' revisions
and its new figures do (the autoregression that fills its missing months is re-estimated on them).
`factors` is a number of common factors or a dict of
each series' blocks (statsmodels' convention); every series needs at least one. The
sample starts when every monthly series has data; `full_sample=True` keeps each
series' whole history, the months before a series starts treated as missing.

Each model's `nowcast_density` gives the nowcast with its standard error, an interval
(`level`, 90% by default) and, against the outturn, `log_score`, `crps`, `pit` and
`scores`. The factor model's variance is the Kalman smoother's (statsmodels'
`get_prediction(...).var_pred_mean`), with the parameters taken as known. The
bridge's is the equation's forecast variance plus the uncertainty of the months
filled by AR forecasts, by the delta method (exact for a linear equation); the AR
coefficients are taken as known. MIDAS's is least squares' prediction variance for
U-MIDAS, the delta method for parametric weights, and with AR terms the errors of
earlier nowcasts carry through. Task page: [Nowcast GDP](../src/pymetrix/howto/nowcast-gdp.md).

Two tools evaluate and follow a nowcast through the quarter:

```python
bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", quarters=("2019Q1", "2024Q4"),
                      days=(-180, 30), step=14, reestimate="quarter")      # nowcasts on days around each quarter's end
bt.scores()             # RMSE, MAE by days from the quarter's end, against an AR(1); Diebold-Mariano per horizon
bt.plot(); bt.path("2024Q3"); bt.as_backtest()                         # RMSE against the horizon; one quarter's path

track = nowcast_tracking(DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"]), quarterly, monthly,
                         "gy", "2024Q4", step=7, groups={"surveys": ["pmi"], "real": ["gr", "gip", "gemp"]})
track.path; track.contributions(); track.news                          # each day's change: news by group, revisions, re-estimation
track.plot()                                                           # the nowcast as steps over stacked news bars
track.plot_news_flow(by="indicator")                                   # the news flow: the eight largest series apart
track.plot_waterfall(); track.contributions_table()                    # first nowcast to last; the numbers by day
```

`nowcast_backtest` rebuilds the data as known on each day of a grid around each target
quarter's end (`as_of`; a growth rate made with `with_series` is published with its
level, a lead such as `x[+1]` with the next period's figure), re-estimates the model (each day, or once a quarter, a year or on the first day
only, keeping the parameters in between), and records the forecast, nowcast or backcast
it gives; `workers=` runs the re-estimations in other processes. Any function
`(low, high) -> nowcasts by quarter` can stand in for the model. The data are not
revised, so the evaluation is pseudo-real-time. `nowcast_tracking` chains the model's
news from day to day (a factor model's, a bridge equation's or a MIDAS model's), so
every change in the nowcast is accounted for by the figures published in between,
revisions and, on days the model is re-estimated, the new parameters; the parts add up
to the change exactly. Diebold-Mariano in `bt.scores()` and `bt.compare()` (and `bt.as_backtest().compare(...)`)
counts how many quarters ahead each nowcast is (1 for a nowcast inside its quarter or a backcast after it, 2 for a
forecast made in the quarter before, ...): errors h quarters ahead overlap from one quarter to the next, so the variance
allows for h − 1 lags and the Harvey-Leybourne-Newbold correction uses that h; `as_backtest()` keeps it in a `steps`
column, since its horizon counts days. `plot_news_flow` draws that
news flow by group, indicator, component or kind (`by=`), the parts beyond the largest
`top=` as "other", so each day's bars add up to its step; `plot_waterfall` goes from
the first nowcast to the last, and `contributions_table` gives the numbers.

#### Real-time data: masks, release calendars, vintages and a daily refresh

```python
dfm = DynamicFactor(monthly=["gr", "gip", "gemp", "pmi"], quarterly=["gy"],
                    mask={"2020-03": "2021-06"}, outliers=10).fit(quarterly, monthly)
dfm.masked                                    # what was set to missing: series, period, value, reason

cal = ReleaseCalendar.from_table("releases.csv", releases={"Employment situation": ["emp", "unrate", "hours"]})
monthly.as_of("2025-02-15", calendar=cal)     # what was known that day, by the actual release dates
fred = ReleaseCalendar.from_fred({"emp": "PAYEMS", "gdpc1": "GDPC1"})   # FRED's release days, scheduled ones too
rules = ReleaseCalendar.from_rules({"pmi": "first business day"}, "2024-01", "2026-12")   # releases FRED does not list
uk = ReleaseCalendar.from_rules({"pmi": "first business day"}, "2024-01", "2026-12", holidays="UK")  # or "TARGET"
cal = fred.merge(rules)
track = nowcast_tracking(dfm.spec, quarterly, monthly, "gy", "2025Q1", step=0, calendar=cal)   # on release days, news by release

gdp = read_vintages("GDPC1")                  # every ALFRED vintage (needs FRED_API_KEY); kept on disk a day
tables = read_vintages(["GDPC1", "PAYEMS"], refresh=True)   # several series; ask ALFRED again (cache=False: no copy)
rgdp = read_vintages("philly://ROUTPUT")      # the Philadelphia Fed's Real-Time Data Set for Macroeconomists (no key)
emp = read_vintages("philly://EMPLOY?vintages=monthly")     # its monthly vintages
Dataset.read("philly://ROUTPUT?vintage=1998Q4")             # one vintage (dated 15 November 1998); none: the latest
ea = read_vintages("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E")       # the ECB's Real-Time Database: euro area real GDP (no key)
Dataset.read("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E?vintage=2020-01-31")  # the vintage in force that day; none: the latest
us = read_vintages("oecd-rev://USA.Q.B1GQ_Q")               # the OECD's revisions database: monthly editions since 1999
Dataset.read("oecd-rev://DEU.M.CP?vintage=2009-03-31")      # the edition in force that day (March 2009's)
de = read_vintages("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I")      # the Bundesbank's real-time data: German real GDP (no key)
Dataset.read("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I?vintage=2020-01-31")  # the vintage in force that day; none: the latest
uk = read_vintages("ons-rt://ABMI")                         # the ONS's revisions triangle: UK quarterly GDP growth
Dataset.read("ons-rt://MGDP?vintage=2020-06-30")            # monthly GDP growth as published in June 2020
ca = read_vintages("boc-rt://GDP")                          # the Bank of Canada's real-time data: Canada's real GDP
Dataset.read("boc-rt://PCPI?vintage=2009-03-31")            # the CPI as the Bank's staff had it in 2009Q1
sc = read_vintages("statcan-rt://GDP")                      # Statistics Canada's GDP vintages: every release since 2012
Dataset.read("statcan-rt://GDP_MONTHLY?vintage=2020-06-30") # monthly GDP as released on 30 June 2020
vintage_cache_info()                          # the copies kept (pymetrix.vintages): series, window, fetched, size
clear_vintage_cache(older_than=30)            # forget copies over 30 days old (series="GDPC1": one series')
configure_vintage_cache(max_mb=200)           # a size limit for the session, the oldest copies going first
revision_analysis(gdp.transform("400*dlog"))  # revisions by release; Mankiw-Shapiro news and noise tests
bt = nowcast_backtest(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", quarters=("2015Q1", "2019Q4"),
                      vintages={"gdpc1": gdp})  # real time: each day's vintage, recorded in bt.nowcasts["vintage"]
first = nowcast_backtest(Bridge("gy ~ gr + pmi"), quarterly, monthly, "gy", quarters=("2015Q1", "2019Q4"),
                         vintages={"gdpc1": gdp}, outturn="first")  # scored against each quarter's first release

panel = apply_tcodes(panel, read_tcodes("fred-md.csv"))   # FRED-MD transformation codes 1-7
st = stationarity_table(levels, log=True)                  # or choose them from the untransformed panel: ADF and KPSS by series and differences (Test → Stationarity table…)
st.codes(); panel = st.apply(levels)                       # keep the codes in the script, so later runs transform the same way
```

`stationarity_table` tests each series at its level and at up to `max_diff` differences and takes the fewest at which
`rule=` holds: `"kpss"` (the default: KPSS does not reject, the rule of R's `forecast::ndiffs` and of IMFNow), `"adf"`
(ADF rejects) or `"both"`. ADF's lags are chosen by AIC; KPSS's are ndiffs's, trunc(3 sqrt(n) / 13) Bartlett lags on
the n periods tested, so its decisions match ndiffs's (`data.test("kpss", ...)` keeps statsmodels' automatic lags).

A factor model's `mask` sets chosen periods to missing before EM (a range for every series, a list of periods, or a
dict per series; a quarter is masked when any of its months is), and `outliers=k` sets values more than k
interquartile ranges from each series' median to missing (`outlier_method="mad"`: scaled median absolute
deviations); a bridge equation's or MIDAS model's `mask` leaves those quarters out of the estimation sample. A
`ReleaseCalendar` holds each figure's release day, by series or by release; `as_of`, `nowcast_backtest` and
`nowcast_tracking` take it as `calendar=` (series and periods it does not list keep their publication lag;
`ReleaseCalendar.from_lags` reproduces the lags exactly). `ReleaseCalendar.from_fred` reads FRED's release calendar
(`fred/series/release` for each series' release, `fred/release/dates` for its days, scheduled ones included; the FRED
API key as `read_vintages` takes it): FRED gives the days, not the period each publishes, so each day is taken to
publish the latest period ended before it, less the series' own delay (from its latest figure), and a period keeps its
first day (later ones are revised estimates). `ReleaseCalendar.from_rules` gives days by rule ("first Friday", "third
Wednesday", "last Thursday", "first business day", "10th business day", "about the 28th", ", 2 months after"), weekends
and US federal holidays skipped (`holidays="UK"`: bank holidays in England and Wales, substitute days, the moved May
holidays and one-off royal occasions included; `"TARGET"`: the euro area's TARGET2 closing days; or a list of days). `read_vintages` reads ALFRED through FRED's web service
(`realtime_start`, `realtime_end`, `output_type=1`), a list of series in turn with a pause between requests, and keeps
ALFRED's answer on disk (`~/.pymetrix/cache/alfred`, never the key): a copy of every vintage for a day, one of vintages
all in the past for good; `refresh=True` asks again, `cache=False` (or `connectors.configure_cache(enabled=False)`)
uses none, and what is made from a cached copy says so in its provenance, with when the copy was fetched.
`read_vintages("philly://ROUTPUT")` reads the Philadelphia Fed's Real-Time Data Set for Macroeconomists (RTDSM;
Croushore and Stark 2001) instead: the Bank's workbook of a variable (ROUTPUT, NOUTPUT, P, RCON, EMPLOY, RUC, CPI...),
with no key, into the same `VintageTable`. The workbook names each vintage by its quarter or month (ROUTPUT65Q4,
EMPLOY98M11); the table dates it as the RTDSM's documentation does, at the 15th of the quarter's middle month for a
quarterly vintage (1965Q4: 15 November 1965) and the 15th of the month for a monthly one (1998M11: 15 November 1998),
so `as_of`, a backtest's `vintages=` and the release calendars use those days. `?vintages=monthly` reads the monthly
vintages (quarterly by default); a `#N/A` (a period not yet published, or before a vintage's history begins) is
missing. The table keeps the RTDSM's units (`units`: real and price-index series are in each vintage's base year, so
compare growth rates, `transform("400*dlog")`, across vintages rather than levels) and the Bank's terms (`license`,
attributing the Federal Reserve Bank of Philadelphia); the workbook is cached by ALFRED's rules and listed and cleared
with them (`clear_vintage_cache(series="philly://ROUTPUT")`). `Dataset.read("philly://ROUTPUT?vintage=1998Q4")` reads
one vintage (a label, a monthly one such as 2020M4, or a date: the vintage in force that day), without one the latest.
`read_vintages("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E")` reads the ECB's Real-Time Database for the euro area (RTD;
Giannone, Henry, Lalik and Modugno 2012), with no key, into the same `VintageTable`: the euro area's national accounts,
prices, labour market, money and survey series as published since January 2001 (and a few for the United States and
Japan). A series is named by its key in the ECB's `RTD` dataflow, five codes (frequency, area, adjustment, the RTD's
concept, denomination): `Q.S0.S.G_GDPM_TO_C.E` is euro area GDP in chain-linked volumes, seasonally and working-day
adjusted; **Data → Get data…** lists them under SDMX, ECB, the dataflow RTD. The ECB's data service gives every version
of each observation (`includeHistory=true`), with the time it was published and, for a value withdrawn, the time it
was deleted; each period's value in a vintage is the last version published by that day (none if deleted since), so a
publication that restated only some periods leaves the others as they were. The table's columns are the days of those
publications (the ECB gives the time in UTC); euro area GDP has about 210 vintages, its 1991-1994 quarters dropped in
2005, published again in 2006 and dropped for good in 2007. The ECB sends a series' whole history in one answer, which
can take up to a minute (a request is given up after 60 seconds: try again if it times out); it is cached for a day by ALFRED's rules, with the series' units (`units`) and the ECB's terms
(`license`). `Dataset.read("ecb-rtd://Q.S0.S.G_GDPM_TO_C.E?vintage=2020-01-31")` reads the vintage in force on a day
(`vintage=` does the same), without one the latest. The data are the European Central Bank's, used under the ECB's
copyright terms, which allow free use provided the data are reproduced accurately, the ECB is cited as the source and
any change (a growth rate, a seasonal adjustment) is stated; each series' source line and the dataset's
`meta.license` say so.
`read_vintages("oecd-rev://USA.Q.B1GQ_Q")` reads the OECD's revisions database (short-term economic statistics
revisions, formerly the MEI original release data and revisions database), with no key: every monthly edition since
February 1999 of GDP and its expenditure components, the GDP deflator, industrial production, retail trade, the
composite leading indicator, consumer prices, unemployment, employment, earnings, unit labour costs, M3, the current
account and merchandise trade, for the OECD's members and some other economies (`pymetrix.ext.oecd_rev.MEASURES`). A
series is named by its key in the OECD's dataflow `DSD_STES_REVISIONS@DF_STES_REVISIONS` without the edition: area,
frequency and measure, then the unit and activity where the measure has several (`USA.Q.B1GQ_Q` is US GDP in volume;
a key naming several series is refused with their full keys). Each edition is a whole snapshot, so a vintage is the
series in that edition. The OECD names an edition by its month only, so its vintage is dated the last day of that
month, the first day it is sure to have been out: a real-time backtest then never uses an edition early, at the cost
of using it up to a few weeks late (this month's edition, read before the month ends, is dated the day it was read).
Indexes are on each edition's own base year. All the editions come in one answer of a few seconds, cached for a day
with the units and the OECD's terms; `Dataset.read("oecd-rev://USA.Q.B1GQ_Q?vintage=2009-03-31")` reads the edition
in force on a day. It is also the way to vintages for countries without a real-time database of their own that
pymetrix reads: Japan's GDP is `oecd-rev://JPN.Q.B1GQ_Q` (the Bank of Japan publishes none; its statistics are
current figures only). The data are the OECD's, used under the OECD's terms and conditions with the OECD named as the
source; each series' source line and the dataset's `meta.license` say so.
`read_vintages("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I")` reads the Deutsche Bundesbank's real-time data for Germany (its
dataflow `BBKRT`), with no key, into the same `VintageTable`: Germany's national accounts, industrial production,
orders and turnover, labour market and price series as published, many from 1995. A series is named by its key in
BBKRT without the release, eight codes (frequency, area, adjustment, account system, the indicator's category and
identifier, price basis, calculation basis): `Q.DE.Y.A.AG1.CA010.A.I` is GDP, price-adjusted, an index, calendar and
seasonally adjusted (`Q.DE.N...` unadjusted); `M.DE.Y.I.IP1.AA020.C.I` is production in industry. The address is named
as `ecb-rtd://` is, the agency and its real-time dataflow (BBKRT: BBK and RT). In BBKRT each vintage is a series of its
own, three more key codes naming the day it was published (`...A.I.2026.09.30`); the table's columns are those days,
each the series exactly as the Bundesbank gives it for that day, nothing carried from one vintage to the next. Two
things to know: the vintages to about 2005 cover a moving window of recent years only (that of September 1995 has GDP
from 1992), so a period outside one is missing from it rather than withdrawn; and the index base or currency changes
with the vintages (GDP: 1991=100 to 2020=100, DEM to EUR), so compare growth rates across vintages, not levels. The
table's `units` are the latest vintage's and its source lists when they changed. Before about 2000 the Bundesbank did
not record a release's day (it codes the day 40, "exact date unknown", or 41, the month's first such release): such a
vintage is dated the first day of the next month, where the Bundesbank's own `endVintage` puts it, so it is never
used before it was published. German real GDP has 115 vintages since May 2005, production in industry 382 since June
1995; the answer is a second or a few, cached for a day by ALFRED's rules, with the Bundesbank's terms (`license`).
`Dataset.read("bbk-rt://Q.DE.Y.A.AG1.CA010.A.I?vintage=2020-01-31")` reads the vintage in force on a day (one vintage
asked for, `endVintage` and `lastNVintages=1`), without one the latest; the release as the Bundesbank codes it is
kept in the variable's `extra` (`bbk_release`). The data are the Deutsche Bundesbank's, used under the Bundesbank's
terms of use with the Bundesbank named as the source; each series' source line and the dataset's `meta.license` say so.
`read_vintages("ons-rt://ABMI")` reads the ONS's revisions triangle for UK GDP, with no key: quarter-on-quarter growth
of GDP in chained volume measures (ABMI) as published every month since 1992. `ons-rt://ABMI_ANNUAL` is the annual
growth, `ons-rt://MGDP` monthly GDP's growth on the previous month and `ons-rt://MGDP_3M` its growth of three months
on the three before, both since the first monthly estimate in July 2018. The ONS's other triangles are read the same
way, by the names in `pymetrix.ext.ons_rt.TRIANGLES` (57 in all): GDP per head (IHXW), nominal GDP (YBGB), the
expenditure components (household spending ABJR, government NMRY, investment NPQT, exports IKBK, imports IKBL and
others; CAFU, inventories, in £ million), the income components (compensation of employees DTWM and others), business
investment (KG7P), the balance of payments (CA_BALANCE, TIG_CREDITS and so on, in £ million), production (IOP and
IOP_3M), manufacturing and services (IOS), the unemployment and employment rates and the claimant count, average
weekly earnings' growth (AWE_TOTAL, AWE_REGULAR and their real counterparts) and migration (MIGRATION_IN, _OUT,
_NET, year-ending estimates by quarter). Triangles of one dataset share a workbook, fetched once for ten minutes. The ONS
publishes each triangle in editions, one per release, and the latest holds every vintage, so pymetrix finds it from
the dataset's page and reads its workbook (a zip of workbooks; openpyxl, `pymetrix[excel]`). A vintage is a row of
the triangle, named by the month it was published; the ONS gives no day, so it is dated the last day of that month, as
the OECD's editions are. The values are as the ONS rounds them (GDP's growth to one decimal), each triangle's units given; the
triangles' summary rows, revisions and significance tests are left out, since `revision_analysis` gives them. Cached
for a day with the edition read; `Dataset.read("ons-rt://ABMI?vintage=2009-01-31")` reads the vintage in force on a day.
The data are the Office for National Statistics', Crown copyright published under the Open Government Licence v3.0,
which allows reuse, commercial or not, with the source acknowledged; each series' source line and the dataset's
`meta.license` say so.
`read_vintages("boc-rt://GDP")` reads the Bank of Canada's real-time data, with no key: after each quarterly release
of the national accounts the Bank's staff project the economy, and each projection keeps the historical data they had
then (its Staff Economic Projections database, published through Valet a year at a time with a five-year lag). The 22
variables (`pymetrix.ext.boc_rt.VARIABLES`) are real and nominal GDP and its components, their deflators, the output
gap, the CPI and core CPI, the unemployment rate, the US dollar exchange rate and the policy and five-year bond rates,
each from its first projection (GDP 1986Q4, the CPI 1973Q3) to 2019Q4. A projection's periods before its quarter are
its vintage and its forecasts are left out; the Bank names it by its quarter, prepared around the quarter's end, so it
is dated the quarter's last day (2009Q2's, with history to 2009Q1, on 2009-06-30). The values are the staff's, which
may differ slightly from Statistics Canada's releases: levels in millions of dollars at annual rates, deflators and
indexes on each vintage's base, rates as fractions (0.056 is 5.6 percent). Cached for a day;
`Dataset.read("boc-rt://GDP?vintage=2009-06-30")` reads the vintage in force on a day.
The data are the Bank of Canada's staff projections, released once a year with a five-year lag (so the vintages end in
2019Q4), used under the Bank's terms of use, which allow free use with the Bank named as the source, changes indicated
and no endorsement implied; each series' source line and the dataset's `meta.license` say so.
`read_vintages("statcan-rt://GDP")` reads Statistics Canada's GDP vintages, with no key: its tables of every release,
36-10-0431-01 (expenditure-based GDP and its components, quarterly, since 30 November 2012), 36-10-0430-01
(income-based, the same releases) and 36-10-0491-01 (monthly GDP at basic prices by industry, since 3 March 2015).
Each release is a vintage, dated the day it came out (StatCan names it so). `pymetrix.ext.statcan_rt.SERIES` names
the usual series (GDP, GDP_NOMINAL, HOUSEHOLD_CONSUMPTION, INVESTMENT, EXPORTS, GDP_INCOME, COMPENSATION, GDP_MONTHLY,
INDUSTRIAL_PRODUCTION and others); any series of the three tables is read by its table and its coordinate without the
release, the members' numbers in the order of the table's dimensions (`statcan-rt://36100431/1.1.1.10`, gross fixed
capital formation in chained dollars, SAAR; read under the name `statcan_36100431_1_1_1_10`). Values in chained
dollars are on each release's base year (2007, 2012, then 2017), as published. Two requests (the table's description,
then every release at once), cached for a day; `Dataset.read("statcan-rt://GDP?vintage=2020-06-30")` reads the
release in force on a day. The data are Statistics Canada's, used under the Statistics Canada Open Licence, which
allows use, reproduction and sale provided the data are reproduced accurately, no endorsement is implied and the
source is acknowledged; each series' source line and the dataset's `meta.license` say so.
`vintage_cache_info()` lists the copies kept, `clear_vintage_cache(older_than=, series=)` forgets them and
`configure_vintage_cache(max_mb=)` keeps the cache under a size limit for the session (none by default). A `VintageTable` gives each period's first, k-th and latest
release; with `vintages=` a backtest uses on each day the vintage in force then, recomputing series derived from
it, so the evaluation is in real time. The errors are measured against the latest data unless `outturn="first"` (or
a release number k) scores them against each quarter's first (or k-th) release: from the target's own vintage table,
or, for a target derived from quarterly series with vintages (`gy = 400*dlog(gdpc1)`), the target recomputed in each
of their vintages; a quarter without that release is not scored.

In the app: **Masked periods** under Advanced in the bridge, MIDAS and factor model dialogs; **Data → Real-time
data → Vintages from ALFRED…** (`read_vintages`; the FRED API key from `FRED_API_KEY` or Data → Get data…,
never in the step's code; a `philly://`, `ecb-rtd://`, `oecd-rev://`, `bbk-rt://`, `ons-rt://`, `boc-rt://` or `statcan-rt://` address instead of a FRED ID needs no key), **Revision analysis…** (`revision_analysis`, also Next ▸ from a vintage table) and
**Release calendar…**, from a table, FRED, rules or vintages as **Source** says (`ReleaseCalendar.from_table`,
`from_fred`, `from_rules`, `from_vintages`); **Data → Transform → Apply transformation codes…**
(`apply_tcodes`, from series=code pairs or a FRED-MD file).

`nowcast_refresh` runs the models headless from a TOML or JSON specification and appends the day's nowcasts, bands
and news to a store; `pymetrix-nowcast refresh nowcast.toml --store nowcasts.csv --report nowcast.md` does the same
from a shell. A specification:

```toml
variable = "gy"
calendar = "releases.csv"                     # optional

[quarterly]
source = "fred://GDPC1"
derive = { gy = "400*dlog(gdpc1)" }
release_lags = { gdpc1 = 30 }

[monthly]
source = "fred://INDPRO,PAYEMS"
derive = { gip = "1200*dlog(indpro)", gemp = "1200*dlog(payems)" }
release_lags = { indpro = 16, payems = 5 }

[model]
type = "DynamicFactor"
monthly = ["gip", "gemp"]
quarterly = ["gy"]
mask = { "2020-03" = "2021-06" }
```

Run it from cron (`15 7 * * 1-5 pymetrix-nowcast refresh /srv/nowcast/nowcast.toml --store /srv/nowcast/nowcasts.csv`)
or a scheduled GitHub Actions workflow in your own repository, committing the store back:

```yaml
name: nowcast
on:
  schedule: [{cron: "15 12 * * 1-5"}]       # weekdays, after the morning releases (UTC)
  workflow_dispatch:
jobs:
  refresh:
    runs-on: ubuntu-latest
    permissions: {contents: write}
    steps:
      - uses: actions/checkout@v4
      - uses: actions/setup-python@v5
        with: {python-version: "3.12"}
      - run: pip install pymetrix
      - run: pymetrix-nowcast refresh nowcast.toml --store nowcasts.csv --report nowcast.md
        env: {FRED_API_KEY: "${{ secrets.FRED_API_KEY }}"}
      - run: |
          git config user.name "nowcast bot" && git config user.email "nowcast@users.noreply.github.com"
          git add nowcasts.csv nowcasts_news.csv nowcast.md && git commit -m "Nowcast $(date -u +%F)" || true
          git push
```

Each run replaces that day's rows if it runs again, so a failed job can simply be re-run. Give the job
`FRED_API_KEY` (as above): `read_vintages` and FRED's search need it, and reading FRED series by ID uses it, since FRED's
site refuses its public download to programs such as a CI runner.

In production the models are often estimated once and then held: `nowcast_refresh(spec, store, fitted={"dfm": dfm,
"bridge": bridge}, update_policy="frozen", weights={"dfm": 0.6, "bridge": 0.4})` runs each fit on
the day's data with its parameters held (a bridge equation's fill models included), adds a
`combined` row with the approved weights, and records on each row its parameter and transformation fingerprints and
which months were filled in, and how. A fit made on series transformed otherwise than the specification's is refused.
[Monthly drivers and production refreshes](tutorials/monthly-drivers-and-refreshes.md) says how to keep a quarter's
endpoint rules when monthly drivers are interpolated, and what each institution decides for itself.

#### More nowcasting models: quantiles, targeted predictors, weekly data, a mixed-frequency BVAR

```python
from pymetrix import (Dataset, MixedFrequencyBVAR, Minnesota, QuantileBridge, TargetedPredictors, nowcast_backtest,
                      weekly_to_monthly)

q = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
feb, q_feb = m.as_of("2025-02-15"), q.as_of("2025-02-15")

qb = QuantileBridge("gy ~ gr + gip + pmi").fit(q_feb, feb)     # five quantile regressions (form="umidas": by month)
now = qb.nowcast_quantiles(q_feb, feb)       # 2025Q1's quantiles and the skewed t matched to them
now.at_risk()                                # growth at risk (5%), expected shortfall, median
bt = nowcast_backtest(QuantileBridge("gy ~ gr + pmi"), q, m, "gy", ("2022Q1", "2024Q4"), days=(-60, 0), step=30,
                      reestimate="year")
bt.quantile_scores(); bt.density_scores()    # pinball loss and coverage by quantile; CRPS, log score and PITs

tp = TargetedPredictors("gy", ("gr", "gip", "gemp", "pmi"), rule="hard", threshold=1.65, model="factor").fit(q_feb, feb)
tp.kept, tp.selection                        # which indicators passed, and each one's t-statistic

mf = MixedFrequencyBVAR(monthly=("gr", "pmi"), quarterly=("gy",), lags=3, prior=Minnesota(own_mean=0.0),
                        aggregation="growth", draws=500, burn=200).fit(q_feb, feb)
mf.nowcast_density()                         # posterior predictive mean and standard deviation of 2025Q1
```

**The mixed-frequency BVAR on other frequencies, and its priors.** The frequencies come from the two datasets:
monthly with quarterly figures, monthly with annual, or quarterly with annual (`monthly=` then names the quarterly
indicators, `quarterly=` the annual series). `aggregation="sum"` makes a figure the sum of its periods (flows: annual
GDP from quarterly), `"mean"` their average, `"growth"` Mariano and Murasawa's triangle weights 1, 2, ..., k, ..., 1
over k^2. Every draw meets every figure exactly. `steady_state()` gives each variable's long-run mean from the
draws. The Minnesota prior now takes `sum_of_coefficients` and `initial_observation` (for levels, with `own_mean=1`;
their presample means come from the first completed panel and stay fixed). `SteadyStatePrior` is Villani's (2009)
prior on the long-run means themselves, for when the level is known better than the dynamics (an inflation target,
trend growth):

```python
annual_gdp = MixedFrequencyBVAR(monthly=("exports", "credit"), quarterly=("gdp",), lags=2, aggregation="sum",
                                prior=SteadyStatePrior(mean={"exports": 4, "credit": 8, "gdp": 1.2}, sd=0.5)
                                ).fit(annual, quarterly)
annual_gdp.steady_state(); annual_gdp.monthly("gdp")   # the long-run means; the quarters the model infers
```

Its Gibbs sampler is checked by Geweke's (2004) "getting it right" test, and that test fails when the sampler is
deliberately broken.

**Quantile nowcasts and growth at risk.** `QuantileBridge` is a bridge equation estimated by quantile regression at
each of `quantiles` (which must include 0.05, 0.25, 0.75 and 0.95); the indicators enter as quarterly averages, or
with `form="umidas"` as each month of the quarter (`gr_m1`, `gr_m2`, `gr_m3`), the missing months forecast first by
AR models as a bridge does. Put financial conditions in as any indicator (a weekly index such as the NFCI through
`weekly_to_monthly`). Each quarter's quantiles are sorted where they cross and matched by a skewed t, as
`at_risk` does (Adrian, Boyarchenko and Giannone 2019): `at_risk()` gives growth at risk and the expected
shortfall, `density()` the density, `knot_gap` how closely the skewed t meets the quantiles. In `nowcast_backtest`
each nowcast keeps its quantiles and skewed t (`densities`); `quantile_scores`, `density_scores` and `pit` score them.

**Targeted predictors** (Bai and Ng 2008) choose indicators before the model:

- `rule="hard"` keeps those with a t-statistic above `threshold` in a regression of the target on its `lags` and the
  indicator's quarterly average
- `rule="lars"` the first `keep` to enter least angle regression
- `rule="elastic_net"` the first on the elastic net's path (scikit-learn, `pip install "pymetrix[ml]"`)

`model="factor"` or `"bridge"` is then estimated on those
kept. Inside `nowcast_backtest` the choice is made again at each estimation; `bt.selected()` lists it.

**Weekly and daily data.** The factor model is monthly and quarterly, so weekly series come in as months:
`weekly_to_monthly(weekly, when=day)` gives each complete month's mean up to the ragged edge and a month-to-date
series (`claims_mtd`: each month's weeks up to the day of the month of the latest week known, so it means the same in
every month), using only what was published by `when` (publication lags or a release calendar).
`nowcast_backtest(..., weekly=weekly)` and `nowcast_tracking(..., weekly=weekly)` do this on each day and put the
series beside the monthly data.

**The mixed-frequency BVAR** (Schorfheide and Song 2015) is a monthly VAR in which each quarterly variable has
unobserved months that average to its figures (`aggregation="mean"`, or `"growth"` with Mariano and Murasawa's
weights). It uses the Minnesota prior of `VAR(...).fit(method=Bayes(...))`, fixed or with `optimize=True`, and a Gibbs
sampler: the coefficients from their conjugate posterior given the months, then all the unknown months at once from
their distribution given the data and the coefficients, with the quarterly averages imposed exactly. `nowcast()`,
`nowcast_density()` and `predictive_draws()` give the quarter to come; `monthly("gy")` the monthly path it infers.
The same `seed` gives the same draws; `nowcast(low, high)` on newer data keeps the parameter draws and draws the
months again.

In the app, Estimate → Mixed frequency has **Quantile bridge equation (growth at risk)…** (Next ▸ **Quantile nowcast
and growth at risk…** and **Nowcast backtest by release day…**), **Targeted predictors…**, **Mixed-frequency BVAR…**
and **Weekly to monthly…**; each records the call above, so its code replays the step.

#### Component bridges: GDP from its components (GDPNow style)

```python
from pymetrix import Bridge, ComponentBridge, Dataset, nowcast_backtest, nowcast_tracking

q = Dataset.example("sample_macro").derive(gy="400*dlog(y)", gc="400*dlog(c)", gi="400*dlog(i)", gg="400*dlog(g)")
m = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
parts = {"gc": Bridge("gc ~ gr + gemp"), "gi": Bridge("gi ~ gip + pmi"), "gg": Bridge("gg ~ gemp")}
cb = ComponentBridge(parts, levels={"gc": "c", "gi": "i", "gg": "g"}, name="gy").fit(q, m)
now = cb.nowcast_components(q, m)            # each component's nowcast, share, contribution; GDP and its band
now.contributions, now.interval()            # the contributions add up to the aggregate
now.plot()                                   # stacked bars by component, the aggregate as a line
chained = ComponentBridge(parts, levels={"gc": "c", "gi": "i", "gg": "g"}, aggregation="chained")   # Fisher, as the BEA
bt = nowcast_backtest(cb, q, m, "gy", ("2023Q1", "2024Q4"), days=(-30, 0), step=30, reestimate="once")
bt.component_scores()                        # RMSE of each component and of the aggregate, by days
track = nowcast_tracking(cb, q, m, "gy", "2024Q4", step=30)
track.contributions(), track.within("gc")    # each day's change by component; consumption's by release and part
```

The Atlanta Fed's GDPNow nowcasts GDP bottom up, each expenditure component from its own source data, aggregated as
the national accounts do. `ComponentBridge` takes each component's quarterly growth series and its model (`Bridge`,
`MIDAS`, `DynamicFactor`, `QuantileBridge` or `TargetedPredictors`; a fitted model's specification is used), and each
component's nominal level series (`levels`). Every component is fitted and nowcast exactly as alone (a component
already published enters with its figure). The sample economy's GDP is c + i + g, so the example is illustrative.

**Nominal shares** (the default): with s_i component i's share of the previous quarter's nominal total, the aggregate
is the sum of s_i x_i and the contribution of i is s_i x_i: the growth of a chained Laspeyres index, exact for simple
growth rates (`growth="percent"`, `scale * (x / x[-1] - 1)`); for log growth rates (`growth="log"`, 400*dlog) it falls
short of the Laspeyres log growth by about the shares' variance of the components' growth over 2 x 400 (0.005 points
when two equal components grow 4 points apart).

**Chained contributions** (`aggregation="chained"`, with `deflators=` each component's price index): with previous
levels V_i, quantity relatives r_i and price relatives p_i, the Fisher quantity index Q = sqrt(L x Paasche) and price
index P give contributions C_i = (p_i / P + 1) V_i (r_i - 1) / sum_j (p_j / P + 1) V_j, which add up to Q - 1 exactly
(the BEA's formula, Reinsdorf, Diewert and Ehemann 2002); they are scaled to the aggregate's units (400 log Q for log
growth) so they still add up. With no deflators, or all prices moving together, Q is the Laspeyres index and the two
aggregations agree exactly for simple growth. The approximation is the aggregation of a few components rather than
the BEA's hundreds of series (second order). A quarter whose previous levels are not out has them rolled forward by
the components' nowcasts (and the deflators' last quarterly change).

**Bands**: each component's `nowcast_density` gives its standard error; the aggregate's is sqrt(g' D R D g), g the
aggregate's derivatives with respect to the components (the shares), D their standard errors and R the correlation of
their errors: `correlation="residuals"` (the default: the models' in-sample errors), a number for every pair, a matrix,
a frame of historical errors, or a `NowcastBacktest` of a component bridge (its `component_errors()`).

**Backtests and tracking**: `nowcast_backtest` records each component's growth used beside its outturn
(`components`, `component_errors`, `component_scores`). `nowcast_tracking` splits each day's change in the aggregate
into the change of each component's contribution, and within a component (`within(component)`) by release:

- a dynamic factor model's news figure by figure (by `groups` of series, or a calendar's releases) and revisions
- another model's new data
- re-estimation
- the component's own figure once out
- its share's change

The parts add up to the change.

In the app: fit each component's model, then **Estimate → Mixed frequency → Component bridge (GDPNow style)…** (the
components as `gc: c_bridge; gi: i_bridge`), Next ▸ **Component nowcast…**, **Nowcast backtest by release day…** or
**Track a nowcast…**.

Known gaps: [Nowcasting](known-gaps.md#nowcasting).
**Estimate → Mixed frequency → Bridge equation…** and **Estimate → Mixed frequency → Dynamic factor model (nowcasting)…** in the app,
and in **Data → Real-time data** the data tools: **Ragged edge…**, **Data as known on a day…**, **Fill the ragged edge…**
(`known.fill_edge(lags=2)`, or with Method cross `known.fill_edge_cross()`) and **Realign the ragged edge…** (`known.realign()`); back in Estimate → Mixed frequency, **Combine nowcasts…**
(`nowcast.combine(...)` of bridge and dynamic factor models' nowcasts), **Nowcast backtest by release day…** and **Track a nowcast…**.
**Forecast → Nowcasting** has the three places a nowcast starts from, each opening the same dialog as its own place
in Data → Real-time data or Estimate → Mixed frequency: **Prepare as-of data…** (Data as known on a day…), **Estimate a nowcast…** (the dynamic
factor model) and **Update and evaluate** (Track a nowcast, with the news by indicator; Backtest nowcasts by release
day; Combine nowcasts). Find anything finds them by "nowcast", "as of" or "snapshot".

## Surveillance heatmaps and clusters

`surveillance_heatmap` draws many indicators at once, the way central banks' and the IMF's surveillance charts do:
the indicators down the side, the dates across, each cell coloured by how unusual the reading is
(Data → Statistics → Surveillance heatmap…).

```python
from pymetrix import Dataset, SurveillanceSpec, kmeans, kmeans_k, surveillance_heatmap

data = Dataset.example("sample_macro").derive(gy="400*dlog(y)")
monthly = Dataset.example("sample_monthly").derive(gr="1200*dlog(retail)", gip="1200*dlog(ip)", gemp="1200*dlog(emp)")
regimes = kmeans(monthly, ["gip", "gr", "gemp", "pmi"], k=3)
hm = surveillance_heatmap([monthly, data], ["gip", "gr", "gy", "gemp", "pmi"], normalise="pctrank", window=60,
                          higher_is_worse=False, groups={"activity": ["gip", "gr", "gy"], "labour": ["gemp"], "surveys": ["pmi"]},
                          order="cluster", last=36, regimes=regimes)
hm.plot(); hm.latest_table(); hm.dendrogram()
```

- **How unusual** (`normalise`): `"zscore"`, `"robust_zscore"` (median and scaled MAD), `"pctrank"` (0 to 100),
  `"level"`, or `"gap"` from a trend (`gap_filter`: the HP filter, Hamilton's, or a trailing mean over `window`).
  Over a trailing `window` of periods (the formula functions' numbers: `movzscore`, `movrzscore`, `movpctrank`),
  every period up to each date (`window=None`: `expzscore`...), or a fixed `reference=(first, last)` span, where a
  percentile rank is the mean of the strict and weak ranks (scipy's `percentileofscore(kind="mean")`). Each series is
  normalised over its whole history before `span` and `last` cut the dates shown.
- **Colour means worse**: `higher_is_worse` (True, a list of the series where it is, or `{"gy": False}`) flips the
  others: a z-score or gap changes sign, a rank p becomes 100 - p. `thresholds=(10, 25, 75, 90)` colours by bands;
  otherwise a diverging scale centred on 50 (ranks) or 0 (z-scores, clipped at ±3, and gaps). Missing cells are
  hatched.
- **Groups**: an ordered mapping adds each group's average row and a composite: the average of the groups
  (`composite="equal"`) or weighted by the first principal component's loadings on the normalised series (`"pca"`,
  `PCA(...)`'s pc1 scaled to add up to one; a period's weights rescaled over the series observed then).
- **Order**: as given, by group, or by clustering (`order="cluster"`: average linkage on 1 - correlation over the
  dates shown, scipy's leaves order; within each group when there are groups), with `dendrogram()`.
- **Mixed frequencies**: several datasets on one calendar (`frequency`, default the highest): a lower-frequency series
  is repeated through its period (`fill="repeat"`), shown in its last only (`"once"`), or from its release, by its
  `release_lag`, until the next (`"latest"`); `window` counts calendar periods, converted to each series' own; a
  higher-frequency series is converted down with `Dataset.to_freq`.
- **Latest**: `latest` and `latest_table()` give each row's latest reading, its date, normalised value and the change
  over `changes` periods (3, 6 and 12), and `latest_plot()` the one-column heatmap.
- **Regimes** above the dates: a `kmeans` result, any series (a recession dummy, an MS-VAR's most likely regime), the
  name of a series in the data, or a mapping of band names to them.
- **The spec is kept**: `SurveillanceSpec(series, ...)` holds every setting, `spec.draw(data)` draws it, and
  `hm.redraw(newer)` draws the same heatmap on refreshed data; the dialog records the spec, so File → Refresh data…
  and replaying the project draw it again.
- **Reports**: tables carry each cell's colour (`Table.fills`), which Excel (filled cells), Word (shaded cells) and
  HTML reports keep; the heatmap itself goes in as a picture.

`kmeans(data, series, k=3, standardize=True, starts=10, seed=0, max_iter=300, by="observations")` clusters the
dates into regimes (`by="series"`: the series by their standardised paths) with Lloyd's algorithm from greedy
k-means++ starts, the best of `starts` kept; dates with a missing value are dropped (`missing="drop"`, listed in
`dropped`) or refused. The result has:

- `labels` (1 to k, in order of first appearance)
- `centroids` (standardised; `centroid_plot()`)
- `centres` (in the series' units)
- `within`, `inertia`, `sizes`, `silhouette` and `mean_silhouette`

`kmeans_k(data, series, k=range(2, 9))` gives the elbow and silhouette table and chart, and
`best`, the k with the highest silhouette (Estimate → Clusters → K-means clusters… and Number of clusters
(k-means)…).

## Seasonal adjustment

Task page: [Seasonally adjust a series](../src/pymetrix/howto/seasonally-adjust-a-series.md).


```python
data = data.seasonal_adjust("sales")                  # STL; adds sales_sa and sales_seasonal
data = data.seasonal_adjust(["c", "i"], X13(trading=True))
data.seasonal_adjust("c", X13(mode="add", seasonal_filter="s3x9", trend_filter=13, easter=8))
data.seasonal_adjust("c", X13(adjustment="seats", arima="(0 1 1)(0 1 1)", outlier_types="ao ls tc"))
data.seasonal_adjust("c", TramoSeats())                # TRAMO-SEATS, JDemetra+'s RSAfull
data.seasonal_adjust("c", TramoSeats(spec="rsa3", trading="working", easter=True, critical=3.5))
data.seasonal_adjust("c", TramoSeats(interventions="ls 2020Q2, ao 2008Q4",      # outliers known in advance
                                     regressors="holidays, strike=irregular"))   # series of the dataset as regressors
data = data.calendar(trading_days="one", easter=8)    # td_weekdays, easter_8, leap_year
fit = Equation("dlog(c) ~ dlog(y) + seasonal()").fit(data)            # seasonal[Q2], seasonal[Q3], seasonal[Q4]
fit.test("wald", "seasonal[Q2] = 0, seasonal[Q3] = 0, seasonal[Q4] = 0")  # deterministic seasonality
Equation("dlog(c) ~ dlog(y) + C(quarter) - 1").fit(data)              # every quarter, no constant
```

In a formula, `seasonal()` adds seasonal dummies: one per quarter of quarterly data or month of monthly data, the
first left out when the equation has a constant, named `seasonal[Q2]` ... or `seasonal[M2]` ...; with `- 1` every
season has one. `C(quarter)` and `C(month)` give the same dummies named `C(quarter)[2]` ..., the quarter or month
taken from the time axis when the data have no series of that name (a fiscal axis such as `Q-JUN` gives fiscal
quarters). Each row's dummy is its own period's, whatever the sample's start or gaps. Annual data have none, and
saying so is an error.

`C(g)` makes a dummy for each level of the series or axis `g`, leaving out the first in sorted order when the
equation has a constant. `C(g, base="north")` (or `C(size, base=2)` for numbers) leaves out that level instead, as
R's `relevel(factor(g), ref = "north")` and patsy's `C(g, Treatment(reference="north"))`: the fitted values do not
change, and each coefficient `C(g)[south]` is that level's difference from the reference. A reference level that is
not in the sample is an error.

Positive series are adjusted multiplicatively (the seasonal factor is around 1)
unless `log=False`. Adjusted series are derived series, so they are recomputed when
the data are revised. X-13ARIMA-SEATS and TRAMO-SEATS come with the seasonal plugin,
`pymetrix-seasonal` (`pip install "pymetrix-seasonal[jdemetra]"`, or `-e packages/pymetrix-seasonal` from the
repository), because they need programs outside Python; installed, they appear in the same dialog and
`from pymetrix import X13` works as before. X-13ARIMA-SEATS needs the Census Bureau's `x13as` program on
the PATH or in `X13PATH`. Series it adjusts record its version, the ARIMA model it
chose and the outliers it found (`data.variables["sales_sa"].extra`, and the dataset's
Variables tab). TRAMO-SEATS runs Eurostat's JDemetra+ 3 in Java: install JPype
(the plugin's `[jdemetra]` extra) and Java 21, then fetch JDemetra+'s
libraries once with `pymetrix_seasonal.jdemetra.install()` (or point `JDPLUS_PATH` at a folder that
has them). `spec` picks one of JDemetra+'s specifications, RSA0 to RSAfull, and the other
settings change it; series record the model, outliers and calendar effects TRAMO found.
`interventions` are outliers known in advance (`ao`, `ls`, `tc` or `so` with a period), kept without
testing; `regressors` are series of the same dataset (holiday counts, strike dummies, policy changes),
each with the component its effect goes to: `calendar` (the default; removed from the adjusted
series, as trading days are), `irregular`, `trend` or `seasonal`. A regressor needs values over the
whole sample of the series adjusted; the effects are recorded as `tramo_regression`. **Data → Transform → Seasonal adjustment…** and **Data → Transform →
Calendar regressors…** in the app.

## State space

Models are written as equations with declared parameters:

```python
model = StateSpace(
    states=["potential", "growth", "gap"],
    transition=["potential = potential[-1] + growth[-1] + e_pot",
                "growth = growth[-1] + e_growth",
                "gap = rho1*gap[-1] + rho2*gap[-2] + e_gap"],
    measurement=["ly = potential + gap"],
    shocks={"e_pot": "sd_pot", "e_growth": "sd_growth", "e_gap": "sd_gap"},
    params=["rho1", "rho2", "sd_pot", "sd_growth", "sd_gap"],
    stationary=["gap"],
)
fit = model.fit(data)                  # maximum likelihood; posterior mode if parameters have priors
fit.smoothed["gap"], fit.filtered["gap"]   # two-sided and real-time estimates (with _se columns)
fit.forecast(data, ("2025Q1", "2026Q4")), fit.irf(20), fit.simulate(100, seed=1)
UnobservedComponents("ly", trend="local linear trend", cycle=2).fit(data)
```

Lags beyond one are handled automatically; trends start diffuse (exactly, as in
Durbin and Koopman), stationary states from their distribution. `fixed={...}`
calibrates parameters; `Param(..., bounds=, prior=Beta(0.7, 0.1))` sets bounds
and priors. The statsmodels engine is used when installed (fast, exact); a
native filter is the fallback, and the two are cross-checked in the tests. The
HP filter is the smoothed trend of a smooth-trend model, and the tests check
that too. In the app: **Estimate → Time series → Unobserved components…** and **Estimate → Time series →
State space model…**.

**The diffuse log likelihood, and which constants it counts.** With diffuse states, the log likelihood is the exact
diffuse likelihood of Durbin and Koopman (2012, section 7.2.2). With `d` diffuse periods (until every diffuse state
is pinned down; `d` is `fit.stats["diffuse periods"]`), `p_t` series observed in period `t`, innovations `v_t` with
variances `F_t` afterwards, and the diffuse part `F_inf` of a diffuse period's innovation variance (observations
taken one at a time):

```text
log L = -1/2 sum_{t<=d} [ p_t log 2pi + sum_i log F_inf,t,i ]                  the diffuse periods
        -1/2 sum_{t>d}  [ p_t log 2pi + log|F_t| + v_t' F_t^-1 v_t ]           the rest
```

(an observation of a diffuse period whose `F_inf` is zero counts `log F_* + v^2/F_*` instead). Every observation
counts `log 2pi`, the diffuse ones included; nothing is concentrated out. statsmodels' exact diffuse filter gives the
same number. statsmodels' `UnobservedComponents` and `SARIMAX` by default report another convention (Harvey 1989,
section 3.4.3): the likelihood of the observations after the first `d`, given them (their approximately diffuse start
leaves the first `d` periods out, `loglikelihood_burn`). Theirs is higher by the diffuse periods' terms, for one
series `d/2 log 2pi + 1/2 sum_t log F_inf,t = d/2 log 2pi + 1/2 log det(X X')`, with `X` the rows `Z T^(t-1)` on
the diffuse states: 0.919 for a local level, 1.838 for a local linear trend, 7.367 for a local linear trend with a
quarterly seasonal. `diffuse_terms="exclude"` reports theirs:

```python
fit = uc.fit(data, diffuse_terms="exclude")      # also StateSpace.fit/.loglike/.filter, Model.estimate
fit.criteria()                                   # loglike, aic, bic, hq as fitted; fit.criteria("include") the other
```

Where the diffuse part of the system (`Z` and `T` on the diffuse states) has no parameters, as in every
unobserved-components model, the difference is the same at every parameter value: the estimates and standard errors
do not change, only the level of the log likelihood and of AIC, BIC and HQ (by twice the constant). Differences of
criteria between models with the same diffuse states are the same in both conventions; between models with
different diffuse states (a local level against a local linear trend), or between numbers from packages with
different conventions, they are not comparable. In the dialogs: **Diffuse periods in the likelihood** under
Advanced.

## Figures

```python
data.plot(["c", "y"])                          # lines; kind="step", "bar", "barh", "area", "scatter" (x first), "histogram", "box"
data.plot(["c", "i", "g"], layout="each", span=("2010Q1", None))
data.plot(["gc", "gi", "gg"], kind="bar", stacked=True)        # contributions: negatives stacked below zero
data.plot(["y", "u"], right="u")                               # u against a second scale on the right
data.plot(["c", "i"], transform="yoy")         # or "index" (first period = 100), "change", "growth", "log"
data.plot("gdp_growth", shade="recession")     # shade the runs of a 0/1 series, or periods: "2008Q3:2009Q2=GFC, 2020Q1:2020Q2"
fit.plot().with_options(shade="2008Q3:2009Q2") # any figure: every dated panel is shaded
data.plot("gdp_growth", shade="nber")          # NBER recessions (cepr: the euro area's), at the chart's frequency
data.plot(["c", "i", "g"], line_labels=True)   # each line named at its end, instead of a legend
recessions("nber", "Q")                        # the spans; recession_series(data, "nber") a 0/1 series
```

**Styling in matplotlib's terms.** A figure takes matplotlib's own calls and keyword arguments, recorded on the
figure so that they replay ([docs/notes/figure-styling.md](notes/figure-styling.md)):

```python
fig = (data.plot(["c", "i"])
       .line("c", color="C3", linestyle="--", linewidth=2)      # as Line2D.set; aliases (lw, ls, c) work
       .bars("x", hatch="//")                                   # as Rectangle.set, for a bar series
       .set(yscale="log", ylim=(10, 1000), xlim=("2010Q1", "2020Q4"), ylabel="levels")   # as Axes.set
       .ticks(axis="y", format="{x:,.0f}", labelsize=7)         # tick_params, and a StrMethodFormatter format
       .grid(axis="y", linestyle=":")                           # Axes.grid
       .spines(which="top", visible=False)                      # the frame's sides
       .legend(loc="upper left", ncols=2, frameon=False)        # Axes.legend
       .layout(figsize=(8, 4), suptitle="Spending"))            # the whole figure
```

- **Which panel:** `ax=` picks a panel: its position, its title, or `"all"`. `side="right"` addresses a panel's
  right-hand axis.
- **Which series:** found by name, wherever it is drawn.
- **Checking:** each value is checked by matplotlib when it is set, so `linestyle="dottted"` fails at once, with
  matplotlib's own suggestion.
- **The data:** styling never changes what is plotted (`fig.data()` is the same).

**The numbers behind a chart.** The principal charts (the surveillance heat map, fan charts, at risk, temporal
disaggregation, a debt path) give their numbers, unrounded and labelled, without drawing anything:

```python
gar = at_risk(data, "gy", ["gc", "gy"], horizons=(1, 4))
plot_kinds(gar)                            # {'distribution': 'plot', 'term_structure': 'plot_term_structure'}
gar.plot_data("distribution").data         # every series drawn, side by side, by period
plot_data(gar, "term_structure").to_frame()   # long form, one row per value with its panel, label, role and units
```

A result saved with `save_result` keeps each chart's data, so `load_result(path).plot_data(kind)` gives the same
values. The page [The numbers behind the charts](chart-data.md) maps each chart to its accessors (help topic *The
numbers behind a chart*).

**In the app:** a figure's **Edit… → Style** opens **Figure style**, with tabs for a series, the axes, the legend
and the size. Each change is recorded as the chain of calls above.

**Every property matplotlib has.** **Edit… → All properties…** opens **Figure properties**: pick a series or a
panel, and the form lists every style property matplotlib can set on it.
- **Where the list comes from:** matplotlib's own description of its artists (`ArtistInspector`): 22 for a line, 16
  for bars, 13 for a band and 23 for an axes.
- **Help:** each property is listed with matplotlib's note on its valid values.
- **Left out:** properties holding the plotted data or positions.
- **Recording:** the step is recorded as one call, such as
  `figure_of(fit).line('actual', drawstyle='steps-post', markevery=4)`.

In code, `pymetrix.figure_properties.properties("line")` lists the same properties, and `property_table("axes")`
shows them as a table.

**Notes, lines and bands.** Things added to a figure take `Axes.annotate`'s, `text`'s, `axhline`'s, `axvline`'s,
`axhspan`'s and `axvspan`'s arguments, with dates as the data's periods:

```python
fig = (data.plot("gdp_growth")
       .annotate("Lehman", xy=("2008Q3", -2.1), xytext=(15, 20), textcoords="offset points",
                 arrowprops=dict(arrowstyle="->"))
       .text("2010Q1", 6, "recovery", style="italic")
       .axhline(0, linestyle=":").axvline("2020Q1", color="C3")
       .axvspan("2012Q1", "2013Q4", alpha=0.15))            # through the end of 2013Q4
```

**In the app:** click **Add a note** under a figure, then click on the figure where the note goes. The **Add a note**
dialog opens with the panel, the date (as a period) and the value filled in.
- **What it adds:** a note with an arrow, words, a line at a date or a value, or a band between dates or values.
- **Without clicking:** **Edit… → Add a note…** opens the same dialog.
- **Recording:** the step is recorded as the matplotlib call, in the data's terms, so it replays at any size.

**Any other Axes method.** `fig.call` records any `Axes` method that styles or annotates a panel, with matplotlib's
own arguments:

```python
fig = (data.plot(["gdp", "investment"], right="investment")
       .call("minorticks_on")
       .call("ticklabel_format", axis="y", style="sci", scilimits=(0, 0))
       .call("set_ylabel", "investment", side="right"))   # on the right-hand axis
```

`pymetrix.figure_properties.axes_methods()` lists the methods. Those that plot more data (`plot`, `bar`), clear
things or need Python objects are not among them. The arguments are checked against the method's signature when
the call is added. In the app: **Edit… → matplotlib method…**, with the arguments typed as in Python.

**Style sheets.** A matplotlib style sheet becomes a theme:

```python
from pymetrix import Theme

Theme.from_mplstyle("house.mplstyle")       # registered as "house"
data.plot(["c", "i"], theme="house")
```

The sheet's colour cycle becomes the palette; its font, sizes, line width and grid set the theme's; every other
setting in it (background, spines, ticks...) applies while drawing, as matplotlib would apply the sheet.

**The chart in matplotlib alone.** `fig.matplotlib_code()` writes a standalone script, using only NumPy, pandas and
matplotlib, that draws the same chart from the same numbers:
- the data as arrays, the dates as pandas periods;
- each layer as `plot`, `bar`, `fill_between`, `scatter`, `hist` or `boxplot`;
- each option (shading, events, reference lines, scales, values on bars, line names) and each style call as the
  matplotlib call it is.

Use it to check a chart, or to reuse it without pymetrix. In the app, **Copy plotting code** under a figure copies
the script. `fig.to_matplotlib()` returns the drawn `matplotlib.figure.Figure`, to finish by hand; changes made to it
are not recorded.

**The recorded styles.** `fig.style_steps()` lists a figure's style calls in the order they apply, each written as
the call that records it:

```python
fig.style_steps()
# ["line('gc', color='C3', linestyle='--')", "set(ax=0, ylabel='% a year')", "annotate(text='dip', xy=('2020Q2', -10), ax=0)"]
fig.without_style(2)                 # remove the note
fig.reorder_style([1, 0])            # the label first, then the line; the note removed
fig.restyle(0, color="C2")           # change a keyword argument; None removes one; replace_all=True replaces them all
```

Calls apply in order, so where two set the same thing the later one shows. A change is checked by matplotlib as when
the call was first made.

**In the app:** **Edit… → Recorded styles…** lists the calls.
- **Up and Down** move a call; **Remove** drops it. OK records the new order as one step.
- **Change…** opens **Change a style** on the selected call, with its keyword arguments filled in.

**Copying a style.** `fig.with_style_of(house_chart)` adds another figure's recorded style calls after this figure's
own, where they apply:
- a series' call (`line`, `bars`, `band`), if this figure draws that series that way;
- a panel's call, if this figure has that panel (by position or title) and, for a right-hand axis, if the panel has
  one; `layout` always;
- notes, text, lines and bands only with `notes=True`, since they mark the other chart's data.

`fig.style_skipped(house_chart)` lists the calls left out. In the app: **Edit… → Apply style from…**.

```python
data.plot("infl", events="2016Q2=Brexit vote", reference="2=target")  # labelled lines at dates and at values
data.plot(["c", "i"], kind="bar", span=("2024Q1", None), bar_labels=True)  # each bar's value written on it
data.plot(["c", "i", "g"], layout="each", sharey=True, log=True, ylim=(10, None))  # one log scale, from 10
data.plot("growth", ybreak="6:12")            # a split value axis: 6 to 12 left out, so a spike squashes nothing
data.plot("u", xbreak="1986Q1:2004Q4")        # a split time axis: those periods left out, two spans side by side
fit.plot()                                     # actual, fitted and residuals (±2 s.e.)
fc.plot()                                      # forecasts with intervals
var.irf(20).plot(), lp.plot(), ssm.plot()      # responses with bands; estimated states
fig = data.plot("i", kind="bar"); fig.save("investment.png")   # or .svg, .pdf
```

**Split axes.** `ybreak=(low, high)` leaves out the values between: each panel whose values span them is drawn
in two parts, one above the other, each as tall as its range of values, with break marks where the axis is cut, so
one spike (2020's growth) no longer squashes the rest. `xbreak=(first, last)` leaves out those periods, both
included: each dated panel that spans them is drawn in two parts side by side, on one value scale ("1986:2004" is
whole years, on a quarterly axis too). A panel the break does not reach is drawn whole. One split per figure; a split
value axis is for panels without a right-hand axis (split the dates of one that has). The title and legend go on the
first part; recorded styles, notes and lines reach both parts; the data are unchanged. In the app: **Split values**
and **Split dates** under Plot series' Advanced settings, and in **Edit… → Titles, shading and marks**.
`matplotlib_code()` writes the same split.

**Mixed frequencies.** A panel can mix frequencies: a monthly indicator beside quarterly GDP. Its date axis
takes the finest one, and each value is drawn at the middle of its own period, so a quarter's bar sits over its
three months. A span given in quarters covers whole quarters of a monthly series (`span=("2023Q1", "2023Q4")` is
January to December).

**The chart gallery.** `examples/gallery/chart_gallery.ipynb` shows every kind of chart pymetrix draws, each with
its code and the matplotlib it comes down to; run it from top to bottom.

**Macro charts.** Three kinds draw what macroeconomists chart most:

```python
from pymetrix.figures import Fan, contributions_figure, vintages_figure   # for charts built from tables or series

data.plot(["dc", "di", "dg"], kind="contributions", total="dy")   # stacked parts, the total as a line
data.plot("gdp", kind="fan", coverages=(0.3, 0.6, 0.9))           # bands from gdp_lo90/gdp_hi90 or gdp_se columns
data.plot(["gdp_jan", "gdp_apr", "gdp_jul"], kind="vintages")    # releases of the same data, oldest first
```

- **Contributions:** each part is a stacked bar, positive above zero and negative below, and the total is a dark
  line. Without `total`, the parts' sum is drawn. With it, whatever the parts leave unexplained is drawn as
  **other**, so the bars always add up to the line. `contributions_figure(parts, total)` does the same from a
  table, and shock and data decompositions draw their charts this way.
- **Fans:** a `Fan` layer is a central path with a band at each coverage. The inner bands are darker, since each
  one overlaps the wider ones. A dashed line marks where the bands, the forecast, begin. The bands come from
  `{name}_lo{pct}` and `{name}_hi{pct}` columns (any coverages present), or are normal bands from `{name}_se`.
  `Fan.normal(center, se)` and `Fan.from_frame(frame, name)` make one for any figure's panel, and a forecast
  round's fan chart is one: it starts at the last actual value, its bands opening from there, with one legend in a
  row above the first panel (`Panel(..., legend_loc="above")`; `""`, the default, puts a legend in the best place
  inside the panel). Each band and the line can be styled (`fig.band("90%", alpha=0.1)`).
- **Vintages:** one line per release, from light to dark, the latest thickest, to show how the data were revised.
  `vintages_figure({"January": jan, "April": apr})` does the same from a mapping.

In the app, **Data → Plot series…** has the three kinds. Contributions take a **total**, and fans their
**coverages** in per cent.

**Coefficient plots and heatmaps.**

```python
coefficient_figure({"short": short, "long": long}, alpha=0.1)        # estimates with 90% intervals, side by side
coefficient_figure(fit, terms=["dlog(y)", "dlog(c)[-1]"])           # some coefficients, in this order
data.plot(["gy", "gc", "gi"], kind="correlation")                   # the correlations, as a heatmap
heatmap_figure(table, label="response")                             # any table of values
heatmap_figure(posterior, view="Summary", scale="auto")             # each column its own scale where units differ
```

- **Coefficient plots** use matplotlib's `errorbar`: a marker at each estimate and a line across its interval, one
  row per coefficient, the first at the top, with a dashed line at zero. Several results stand side by side for
  each coefficient. The intervals come from each result's `params.interval`, so Bayesian estimates show their
  posterior intervals. An `Estimates` layer with dated estimates runs along the dates instead, for a coefficient
  over time. The markers style as a line: `fig.line("long", marker="s")`.
- **Heatmaps** use `imshow`, with a colour bar. Values of both signs get a red–blue scale symmetric about zero (or
  `center`); others a single-hue one. Each value is written in its cell, in white where the colour is dark.
  `cmap`, `center`, `vmin`, `vmax`, `annotate` and `fmt` change that. Correlations always run from −1 to 1.

In the app: **Estimate → After estimation → Coefficient plot…** (tick the equations; the coefficients and the level are optional),
and **correlation** among Plot series' kinds.

**Distributions.**

```python
data.plot("gdp_growth", kind="histogram", bins=20)      # a histogram per series, with the normal curve
data.plot(["gy", "gc", "gi"], kind="ecdf")              # empirical distributions, in one panel
data.plot(["gy", "gc"], kind="hist2d", bins=15)         # a two-dimensional histogram of gc against gy
```

- **Empirical distributions** use matplotlib's `ecdf`: at each value, the share of observations at or below it.
  They compare distributions without choosing bins; an `Ecdf` layer with `complementary=True` shows the share
  above. Each styles as a line.
- **Two-dimensional histograms** use `hist2d`: the plane cut into bins by bins cells, coloured by how many
  observations fall in each, with a colour bar. Use one in place of a scatter plot when points would hide each
  other. Tick the x series first.
- **Violin plots** use `violinplot`: each series' kernel density (Scott's bandwidth), mirrored, from its lowest
  to its highest value, with the median marked: a box plot that shows the shape.
- **Hexagonal bins** use `hexbin`: as a 2-D histogram, with hexagons, which tile the plane more evenly; for many
  observations. Tick the x series first.
- **Bins:** `bins` sets a histogram's or 2-D histogram's number of bins (30 by default), or how many hexagons
  across. In the app, **Plot series** shows **bins** for the three kinds.

**Surfaces and contours.**

```python
surface_figure(yields, label="yield")                    # a table over a grid as a 3-D surface (dates x maturities)
surface_figure(yields, kind="contourf", clabel=True)     # or filled contours, the levels written on lines
data.plot(["m3", "y1", "y2", "y10"], kind="surface")     # series side by side by date: a yield curve over time
fig.view_init(elev=20, azim=-130)                        # turn a 3-D panel; recorded like any style call
```

- **Surfaces** use `plot_surface` on a 3-D panel, coloured by height with a colour bar; `kind="wireframe"` draws
  `plot_wireframe`. The table's columns run along x, its rows along y, and either may be dates (labelled as
  periods), numbers or names. Every cell is drawn. `Line3d` and `Scatter3d` put lines and points in a 3-D panel;
  a series of periods on any axis is drawn as dates.
- **A 3-D panel** holds only 3-D layers. It takes `view_init`, `set` (`zlim`, `zlabel`...), `ticks(axis="z")`,
  `grid`, `legend` and `call`; a figure's `ylim` limits the heights. Shading, events, reference lines and notes are
  for flat panels.
- **Contours** use `contourf` (filled) or `contour` (lines): `levels` (how many, or which), `clabel=True` to write
  each level, `color` for lines in one colour over a filled contour, and a colour bar.
- **In results:** a volatility surface's **Surface** tab (`surf.plot_surface()`, by strike or `x="moneyness"`), and
  a TVP-VAR's **Responses over time** (`tvp.irf_surface()`: each response by horizon and date).

**The new charts in results.**
- **Equations** have a **Q-Q plot** tab: the residuals, standardised and sorted, against the normal distribution's
  quantiles, with the 45-degree line they lie along if normal (`fit.qq_plot()`). Fitted to a time series, they
  have a **Correlogram** tab and its chart (`fit.correlogram(20)`), and with a GARCH variance one for the squared
  residuals. Their statistics include AIC, BIC and Hannan-Quinn (`fit.stats["hq"]`), as totals.
- **Impulse responses** have a **Heatmap** tab: a row per response and shock, a column per horizon
  (`irf.heatmap()`). **Variance decompositions** have one too: each variable's shares by shock, in %, at the last
  horizon (`fevd.heatmap(horizon)`).
- **Any table of numbers** opens as a heatmap: the **Heatmap** button under a table in the app, or
  `heatmap_figure(granger, view="Results")` in code (recorded as that step).
- **Columns in different units** (a posterior summary's means beside its effective draws; estimates beside t
  statistics) each get their own scale with `scale="column"`: each column's smallest value at one end of the colour
  map and its largest at the other, the cells still showing their values, and a note in place of the colour bar.
  `scale="auto"` (what the Heatmap button uses) picks that when one column's typical size (the median of its
  absolute values) is more than ten times the largest value in another, and keeps one scale for correlation and
  covariance matrices, responses by horizon or by shock, and shares such as variance decompositions; `"table"`, one
  scale, is the default in code. The button also leaves out a posterior's R-hat and effective draws
  (`diagnostics=False`), which describe the sampler. The numbers in the cells are dark on light cells and white on
  dark ones, at a contrast of at least 4.5:1.

**A house style.** One figure's recorded style can start every figure:

```python
set_house_style(figure_of(chart))      # every figure drawn from now on starts from chart's style calls
set_house_style(None)                  # and stops
fig.with_options(house=False)          # one figure without it
```

- **Where it applies:** call by call, as `with_style_of` copies a style: a series' call where that series is
  drawn, a panel's where the panel is. A figure's own calls come after, so they win. Notes, text, lines and bands
  stay with their chart unless `notes=True`.
- **Recorded and kept:** in the app, **Edit… → Use as house style…** records `set_house_style(figure_of(chart))`;
  opening the project sets it again, and a project without one clears it. A saved result keeps the calls it was
  drawn with, so it looks the same anywhere. The standalone matplotlib script writes them out too.

**Arrows, text boxes and changes.** **Edit… → Add an arrow…** draws an arrow from one point to another, with
optional words at its tail: its style (->, -|>, <->, fancy, wedge), straight or curved (the curvature is
matplotlib's `rad`), its colour, width and head size. **Add a text box…** puts words in a box: round, square,
sawtooth or no box, its fill and edge colours, padding, font size and alignment. Both are recorded as `annotate` or
`text` calls with matplotlib's `arrowprops` and `bbox`, so they replay, appear in reports and in the figure's
matplotlib code. To draw one as in a spreadsheet's chart, press **Arrow** on the figure's toolbar (or **Edit… →
Draw an arrow on the figure**), then press where it starts and drag to where it points: the arrow is drawn as you
drag, added when you let go (two clicks work too), and left selected to adjust. Draw as many as you like; on a
result's graph each one joins those already added.

**Mark a change** (Edit… → Mark a change…, or Mark a change on the figure and click two points of a series, each
snapping to its nearest data point) draws a double-headed arrow, or a bracket, from one point to the other,
labelled with the change, the percent change, or both, and optionally the rate a year (compound for the percent
change). The change is in percentage points (pp) where the panel's axis is a rate or a percentage. In Python,
`fig.change("u", "2019Q4", "2020Q2", show="both", units="auto", annualise=False)`; the values are read from the data
each time the figure is drawn, so the label stays right when the data change, and `matplotlib_code()` writes it as
the arrow and label it draws.

**Editing on the figure.** Click a note, an arrow, a text box, a line at a date or value, a band or a change marker
to select it: small squares mark its handles. Drag it to move it (Shift: only across, or only up and down), or drag
a handle to move an arrow's head or tail, a band's edge or a change marker's end; dates snap to periods, and a change
marker's ends to the series' data points, its label recomputed. Delete removes it, a double-click on words edits
them, a double-click elsewhere (on an arrow's line, a line or a band) opens its **Format…** form, and Esc
puts a drag back or clears the selection. An arrow is picked by its line, within a few pixels, words or not. Each edit is recorded as the step's new arguments (a Change
a style or Recorded styles step, in the data's terms), so it survives a resize, exports, reports and replay, and
Undo and Redo apply. The handles are never recorded or exported.

**Format… and the right-click menu.** The Format… form sets an added item's look in words and lists:

- an arrow's colour, line width, head (open, filled, at both ends, none, fancy, wedge), head size and curve
- a text box's words, colour, size, box shape, fill and edge
- a line's colour, width and style
- a band's colour and opacity
- a change marker's colour, shape (arrow or bracket) and label

Colours are typed (navy, #1f77b4) or chosen with **Choose…**.
A right-click on the figure opens a menu for what is under the mouse:

- on an added item, **Format…**, **Edit the words…**, **Bring to front**, **Send to back**, **Edit as code (every
  property)…** (every keyword, as Change a style) and **Delete**
- on a series, **Format series…** (Figure style, filled in with the series)
- anywhere in a panel, **Format axes…** (limits, scale, labels, ticks, grid and legend), **Draw an arrow** and **Add
  a note here…**
- the figure's **Titles, shading and marks…**, **Copy image** and **Save…**

On a Mac, right-click is a two-finger click on the
trackpad or Ctrl+click; the keyboard's Menu key opens it too. Every choice is a recorded step, as above.

**What is on the chart.** In the app, click on a series (a line, step, area, band, bar or scatter points) and a
small box gives its name; click on or near one of its data points (within a few pixels) and the box gives the
period as the axis shows it (2020Q1) and the value, with the point circled. A bar gives its period or category and
value, and a heatmap's cell its row, column and value; 3-D panels turn when dragged instead. A click on empty space,
or Esc, takes the box away. It is only on the screen: nothing is recorded, and saved and copied images and reports
are drawn without it. **Show values** on the figure's toolbar shows the value under the mouse as it moves, in the line
under the figure (off unless switched on).

**Reports.** Figures in reports are drawn at the size they appear (`Report(figure_size=(6, None))` by default, 6
inches wide; any size `save` takes, such as `"column"`), so their text prints at its size in points. Each figure
gets alt text saying what it shows (its title, panels, series and footnote; `fig.describe(technical=False)`): in
Word documents, HTML and Markdown.

**Saving for publication.** `save` sizes a figure for print or slides:

```python
fig.save("gdp.pdf", size="column")                  # 89 mm wide (a journal column); "page" 183 mm, "slide", "half-a4"
fig.save("gdp.png", size=("120mm", "80mm"), dpi=300)
fig.save("gdp.svg", size=(6, None), editable_text=True)   # inches; None keeps the figure's shape
fig.save("logo.png", transparent=True)
```

- **Text keeps its size in points,** so a narrower figure has relatively larger type, as print needs.
- **Fonts:** PDF and EPS embed theirs as TrueType, which journals ask for. SVG draws text as outlines unless
  `editable_text=True` keeps it as text.
- **The file says what made it:** the versions of pymetrix and matplotlib, the title, the series and the recorded
  style calls (`fig.describe()`), in the PNG's text, the PDF's Subject or the SVG's Description. Dates are left
  out, so the same figure writes the same file.

In the app, **Save…** under a figure opens **Save figure**: the file, a size, the resolution and the background,
recorded as a step (`figure_of(fit).save('fit.pdf', size='column')`).

Results show their figures in a **Graph** tab of their windows, with **Edit…**,
**Copy image** (paste into Word or PowerPoint), **Save…** and **Copy data**; notebooks
show figures inline; **Data → Plot series…** makes one in the app.

**Edit…** changes a figure:
- **A Plot series figure:** it reopens that dialog as you left it.
- **Any other figure:** it opens **Figure options**, filled in with how the figure is drawn now. It covers the
  title, subtitle, footnote, shading, events, reference lines, log scale and limits.
- **Where the result goes:** a result's figure is kept as a new object (`fit_graph`), so the result itself is
  unchanged.
- **The script:** the edit is a step like any other, so it replays.

In code:

```python
fig = figure_of(fit).with_options(title="Consumption", shade=data["recession"], events="2020Q1=COVID")
```

**Data → Plot series…** takes the same choices as `data.plot`:
- the kind of chart;
- **Stacked**, for bars and areas;
- a **Transform**;
- **Shaded periods**, for periods such as recessions;
- **Events**, for labelled lines at dates;
- **Reference lines**, for labelled lines at values;
- **Label bars with values**, for bar charts;
- **Same scale for every panel**, for one panel each;
- under Advanced settings: **Right-hand scale**, **Log scale**, the lowest and highest values shown, and
  **Split values** or **Split dates** to split an axis.

Bars for several series stand side by side. Stacked bars and areas put negative values below zero, as contributions
to growth do. Horizontal bars list the periods, or a cross-section's entities, down the side. A zero line is added
where bars, areas or changes cross zero.

A figure is data (panels of lines, bands, bars, scatter points, histograms and box plots) drawn with
matplotlib (installed with pymetrix); dates are
labelled in the data's own periods (2023Q1) and colours stay distinguishable
with colour-vision deficiencies.

## Local projections

```python
lp = LocalProjection("100*log(gdp)", "mp_shock", horizons=12, lags=4, controls=["infl"]).fit(data)
lp.irf                     # response, se, 68% and 90% bands, observations, by horizon
lp.fits.coefficients()     # the regressions side by side
```

Options: `contemporaneous=` (controls ordered before the shock, recursive
identification), `long_difference=True` (log levels), `cov="hac"` (Newey-West
with h+1 lags) or `"white"` (lag-augmented), `state=` (state-dependent
responses with a test of the difference), `scale=`, `instruments=` (LP-IV: the shock instrumented by external
instruments, such as a high-frequency surprise, by two-stage least squares at each horizon; the table gives each
horizon's first-stage F, effective F and Kleibergen-Paap F, and a weak-instruments caution names the horizons whose
effective F is below 23.1).
Panels get entity fixed effects and clustered standard errors. **Estimate → VARs and local projections → Local
projections…** in the app.

## Smooth-transition autoregressions

```python
star = SmoothTransitionAR("dgdp", lags=2, delay=1).fit(data)               # logistic (LSTAR)
SmoothTransitionAR("dgdp", lags=2, transition="exponential").fit(data)     # exponential (ESTAR)
star.summary(); star.transition_path(); star.forecast(data, ("2025Q1", "2025Q4"))
terasvirta(data, "dgdp", lags=2, delay=1)                                  # is a transition needed at all?
```

The two regimes blend by a logistic or exponential function of the lagged series; the transition's speed is scaled by
the lag's standard deviation, so it does not depend on units. **Estimate → Nonlinear → Smooth-transition autoregression…** in the
app, and **Forecast → Forecast…** forecasts it.

## Smooth local projections

```python
lp = LocalProjection("100*log(gdp)", "mp_shock", horizons=20, lags=4, controls=["infl"])
smooth = lp.fit_smooth(data)            # penalised spline in the horizon; the penalty by cross-validation
smooth.irf; smooth.plot()               # the smooth response, its bands, and the ordinary LP beside it
lp.fit_smooth(data, penalty=0)          # no penalty: the ordinary local projection on the same periods
```

All horizons are estimated together on the periods where every horizon is observed. `order=2` (the default) shrinks
towards a straight line in the horizon, `order=1` towards a constant.

## At risk: growth, inflation and unemployment

```python
gar = at_risk(data, "dlog(gdp)*400", ["nfci", "dlog(gdp)*400"], horizons=(1, 4))
gar.summary()                      # the quantile regressions: how conditions move each quantile of the future outcome
gar.at_risk(4)                     # by period: growth at risk (5%), expected shortfall and the median, a year ahead
gar.risk(4)                        # both tails, expected longrise, downside and upside entropy
gar.probability(4, below=0)        # the chance of negative average growth over the year
gar.moments(4); gar.term_structure("at risk"); gar.quantiles(4); gar.density("2008Q4", 4); gar.plot()
gar.predictive("2008Q4", 4)        # the fitted distribution itself (a Predictive): quantile, cdf, pdf, crps, sample
```

The future outcome (by default averaged over the next h periods; `future="point"` for its value h periods ahead,
`"change"` for the change to it) is regressed on today's conditions at the 5%, 25%, 50%, 75% and 95% quantiles, sorted
where they cross; each period's quantiles are matched by a distribution (Adrian, Boyarchenko and Giannone 2019), which
gives the whole predictive distribution. `fit=` is the skewed t of Azzalini and Capitanio (the default), `"skewnormal"`,
`"normal"` or `"interpolated"` (the quantiles joined by a monotone spline with normal tails). The distribution is matched
to the 5, 25, 75 and 95% quantiles by default, or to any four or more of those estimated (`quantiles=(0.1, 0.25, 0.5,
0.75, 0.9)` gives the IMF's 10/25/75/90). `tail=` picks what `at_risk()` reports: `"lower"` (growth), `"upper"`
(unemployment) or `"both"` (inflation).

Inflation at risk usually constrains the regressions: `restrictions="lag + expectations = 1"` and
`bounds={"lag": (0, 1), "expectations": (0, 1)}` solve each quantile regression exactly as a linear programme with
those constraints (the standard errors are not adjusted for them; bootstrap for bands). `mode={"latest": 2.0}` holds
the latest period's mode at a value (a scenario's central path).

`bootstrap=Bootstrap("block", draws=999)` resamples the regression rows in moving blocks (at least the horizon) and
refits every quantile: `bands(h)`, `coefficient_bands()` and `risk_bands(h)` give percentile bands. `gar.backtest(data,
("2005Q1", "2019Q4"))` refits at each origin on what was known then (or a rolling `window=`) and scores each predictive
distribution like any density forecast (CRPS, log score, PIT); `bt.quantile_hits()` tests each quantile's hits
(Kupiec's test of their share and Engle and Manganelli's dynamic quantile test, `kupiec` and `dynamic_quantile` in
pymetrix.stats), by horizon. In the app: **Estimate → VARs and local projections → At risk…** (it suggests the upper
tail for unemployment and both tails for inflation), **Estimate → VARs and local projections → At-risk backtest…**,
whose window has the **Hit tests**, and **Forecast → Evaluate → Quantile hit tests…** to choose the quantiles and lags.

On a panel (`Dataset` of kind "panel", countries by quarter), the coefficients are common and each entity has its own
intercept at each quantile. `fixed_effects="dummies"` (the default) puts a dummy per entity in one linear programme;
`penalty=` shrinks the dummies' effects towards a common intercept (Koenker); `fixed_effects="canay"` removes each
entity's mean effect first and assumes the effects shift location alone (Canay). Every measure is an entity's:
`gar.at_risk(4, entity="US")`, `gar.entity("US")` (one entity's whole result), `gar.by_entity(4)` (a column per
entity) and `gar.fixed_effects(4)`. The bootstrap draws the same blocks of periods for every entity. Fitting the
distributions costs about a tenth of a second per entity and period; `workers=4` spreads the entities over four
processes with the same numbers. The dialog's Fixed effects and Penalty are under Advanced.

`gar.contributions(4)` splits each period's tail quantile (the 5% one by default; `quantile=` for another) into each
regressor's coefficient times its value beside the intercept (on a panel, `entity=` and its fixed effect), summing to
the regression's prediction; `centred=True` measures each regressor from its mean, and `gar.plot_contributions(4)`
draws the bars (the window's Contributions tabs).

### Scenarios

```python
tight = gar.scenario(shift={"nfci": 1.0})                     # the latest period, conditions a standard deviation tighter
tight.risk(); tight.change(); tight.plot(4)                   # measures by horizon, less the baseline, the two densities
gar.scenario(scale={"price_of_risk": 0.5})                    # the IMF tool's X(1 + s)
gar.scenario(set={"nfci": round_path}, period="2025Q1")       # another model's path, read at the period
gar.scenario(shift={"nfci": 1.0}, covariance="sample", draws=200)   # correlated shocks: a mixture of the draws' fits
s = gar.scenarios({"tight": {"shift": {"nfci": 1}}, "easy": {"shift": {"nfci": -1}}})
s.impact(["lower at risk", "P(< 0)"]); s.plot_densities(4)
```

A scenario holds the quantile regressions' coefficients and moves the conditions at one period: each regressor becomes
(`set` or its value) * (1 + `scale`) + `shift`, a number, `{horizon: value}` or a series read at the period. Each
horizon's quantiles move by the coefficients times the change and the distribution is fitted to them again (`mode=`
holds its mode); with nothing moved it is the model's own prediction. `covariance=` (a matrix, standard deviations by
name, or "sample") and `draws=` add correlated shocks around the scenario: each draw is fitted, and the scenario's
distribution is their equal-weight mixture (`pymetrix.stats.predictive.Mixture`, whose quantiles, tail means and
moments are computed from a tabulated distribution function). `risk()` gives the median, both at-risk quantiles, the
shortfall and longrise, the mean and P(< `below`) by horizon. `scenarios` puts several into a `ScenarioSet` with a
"baseline" (nothing moved) unless one is named, so `impact`, `deviations` and the policy brief work as for a model's
scenarios, and its Densities tabs overlay the distributions. In the app: **Estimate → VARs and local projections →
At-risk scenarios…** (Next ▸ from an at-risk result), scenarios typed as `tight: nfci + 1; imf: nfci * 1.5; held:
nfci = 0`.

### Benchmarks and Bayesian quantile regression

```python
model = gar.backtest(data, ("2005Q1", "2019Q4"))
garch = gar.benchmark(data, ("2005Q1", "2019Q4"))                    # location-scale regression, skewed-t GARCH errors
bvar = gar.benchmark(data, ("2005Q1", "2019Q4"), kind="bvar-sv", lags=2)   # a BVAR with stochastic volatility
model.compare(garch, "g", 1, loss="quantile", tau=0.05)               # the 5% quantile's tick loss: the lower tail
model.compare(bvar, "g", 4, loss="crps"); garch.density_accuracy()
gb = at_risk(data, "g", ["nfci"], bayes=True)                          # Bayesian quantile regressions: posterior bands
gb.bands(4); gb.risk_bands(4)
```

`benchmark` forecasts the model's target, at its horizons, from the same predictors by another model, backtested as
`backtest` is (expanding or rolling, re-estimated at each origin). `kind="garch"` regresses the target on the
predictors with GARCH(`arch`, `garch`) errors (`asym` GJR terms; `dist` Hansen's skewed t by default), so only the
mean and scale move; the origin's target is h rows past the last known error, so the variance recursion is run on and
the errors drawn (`draws`, 2,000). `kind="bvar-sv"` is `BVARSV([outcome, *predictors], lags)` re-estimated by its
Gibbs sampler at each origin (`draws`, `burn`; seconds per origin), its predictive distribution from paths simulated
with the volatilities carried on along their random walks (`FittedBVARSV.predictive_draws`, `predictive`). Each row
keeps its distribution (`pymetrix.stats.predictive.Empirical`: quantiles, shortfall, CRPS and PIT of the draws, a
kernel density for the log score). `Backtest.losses` and `compare` take `loss="quantile"` with `tau`: the tick loss of
each forecast's `tau` quantile.

`bayes=True` (or `bayes=BayesQuantile(draws=, burn=, chains=, prior_sd=, seed=)`) estimates each quantile regression by
`BayesQuantile`, Kozumi and Kobayashi's Gibbs sampler for the asymmetric Laplace likelihood with bayesQR's prior
(coefficients N(0, 100), sigma IG(0.01, 0.01)); the coefficients are the posterior means and `bands`,
`coefficient_bands` and `risk_bands` use up to 1,000 posterior draws instead of a bootstrap. The asymmetric Laplace is a
working likelihood: the bands are Bayesian under it, not frequentist intervals. `BayesQuantile` is also a method of
any linear equation: `Equation("y ~ x").fit(data, method=BayesQuantile(q=0.05))`. In the app: **Estimate → VARs and
local projections → At-risk benchmark…**, and **Bayesian quantile regressions** under Advanced in **At risk…**.

### Financial conditions indices

```python
fci = partitions(panel, {"price_of_risk": ["corp_spread", "bank_spread", "equity_vol"], "leverage": ["credit_gap", "house_gap"]},
                 sign={"price_of_risk": "corp_spread", "leverage": "credit_gap"})
fci.indices; fci.loadings; fci.explained; fci.observed     # each group's index, its weights, its share, the series behind it
data = fci.add_to(panel)                                    # the indices as series, for at_risk
world = global_index(data, "price_of_risk")                 # the first component across the entities: a Global FCI
```

Each group of indicators becomes one index, its first principal component of the standardized series, scaled to mean 0
and standard deviation 1: the IMF's partitions. Series that start late or end early are filled by the EM algorithm for
principal components (Stock and Watson 2002; statsmodels' `PCA(missing="fill-em")` is the same), so an index covers
every period with any of its series, and `observed` counts the series behind each one (`fill="balanced"` keeps only
complete periods). `sign` names the series each index rises with ("-name": falls with it); without it the largest
loading is positive. On a panel each entity's groups are reduced on its own data, and a series an entity lacks is left
out of its groups (`dropped`). `global_index(data, variable)` takes the first component of one series across a panel's
entities, signed so the loadings sum to a positive number. In the app: **Estimate → Factors → Financial conditions
indices…** and **Global index…**, then **Data → Add results to dataset…** (items `index:<group>`). An NFCI-style
dynamic factor index is `DynamicFactor(monthly=[...], factors=1, full_sample=True).fit(None, monthly)`; the task page
*Build a financial conditions index* has it, with the adjusted form purged of current activity and inflation.

```python
fci = partitions(data, groups, method="lda", outcome="gdp")    # weights that separate low growth a year ahead
fci.classes                                                     # each group's threshold, and the periods low and fitted
```

`method="lda"` is the IMF's supervised reduction, as its growth-at-risk tool fits it (the technical appendix to WP
19/36): a period is low when the outcome's annualized compound growth over the next `horizon` periods (4) is below its
`cutoff` quantile (0.3), each entity's own on a panel, and each index is the group's first linear discriminant of the
standardized series between the two classes, rising towards the low periods unless `sign` says otherwise.
`growth="given"` takes the outcome as it is, `horizon` periods ahead. The weights are fitted where the outcome is
known; the index covers every period, the last `horizon` included. `explained` then holds each index's separation,
the share of its variance between the classes. The outcome chose the weights, so judge an LDA index by
`AtRisk.backtest` rather than by its fit.

## Bayesian single equations

```python
from pymetrix.estimation.priors import InvGamma1, Normal
fit = Equation("c ~ y").fit(data, method=Bayes(prior={"y": Normal(0.8, 0.1), "sigma": InvGamma1(0.5, 1)}))
fit.summary()                                   # posterior mean, s.d., median, 90% HPD, R-hat, effective sample size, MCSE
fit.draws                                       # one row per draw, with its chain
Equation("d ~ x", family=Logit()).fit(data, method=Bayes(prior={"x": Normal(0, 2)}, chains=4))
```

Coefficients without a prior are flat; with no prior on the error, 1/sigma^2. Gaussian equations with normal priors
(and an inverse gamma, or none, on the error) are sampled by Gibbs; others by random-walk Metropolis-Hastings.
`Bayes(..., sampler="nuts")` uses the No-U-Turn sampler for any of them, with analytic gradients: fewer, less
correlated draws (compare the ESS column), its burn-in the warmup that tunes its step size and mass matrix; the notes
report divergent transitions, which mean the draws near them may be biased. `metric="dense"` adapts a dense mass
matrix, which undoes correlations between coefficients (a regressor far from zero makes the intercept and slope
correlate near -1: a diagonal one then needs many more gradients a draw); `metric="mode"` keeps the inverse Hessian
at the mode and tunes the step size alone.
The MCSE column is the Monte Carlo standard error of each posterior mean, s.d. / sqrt(ESS): how far the mean of
the draws may be from the posterior mean itself. Draw more until it is small beside the s.d. (and beside the precision
you report). `fit.stats["mcse_y"]` and `fit.stats["ess_y"]` give it and the ESS by parameter.
In the app: **Estimate → Equation…** with method Bayes, the family (Gaussian, logit, probit, Poisson) and, under
Method settings, the priors typed as `y=Normal(0.8, 0.1); sigma=InvGamma1(0.5, 1)` (`Bayes(prior="...")` reads the
same text in code), the draws and chains.

### ARMA errors and ARMA models

```python
arma = Equation("dy ~ 1", errors=ARMA(2, 1)).fit(data, method=Bayes(draws=2000, chains=4))   # an ARMA(2, 1) with a mean
reg = Equation("c ~ y", errors="arma(1,1)").fit(data, method=Bayes(prior={"y": Normal(0.6, 0.1), "ar[1]": Uniform(0, 1)}))
ar2 = Equation("dy ~ 1", errors="ar(2)").fit(data, method=Bayes(likelihood="conditional"))   # every step exact
reg.forecast(data, ("2025Q1", "2026Q4"), dynamic=True)   # posterior predictive: mean, sd, median, 95% interval
reg.fan_chart(data, ("2025Q1", "2026Q4")); reg.predictive_checks()
periods, paths = reg.posterior_predictive(data, ("2025Q1", "2026Q4"), draws=2000)   # the draws themselves
```

The likelihood is exact (Kalman filter, the errors started at their stationary distribution). The AR and MA
coefficients are sampled through their partial autocorrelations, each in (-1, 1), so every draw is stationary and
invertible; their priors (`ar[1]`, `ma[1]`...) are on those, flat by default (`Uniform`, a truncated `Normal`, or
`Beta` on (1 + r) / 2), and for one lag the partial autocorrelation is the coefficient itself. The coefficients take
`Normal` priors (or none) and the error an inverse gamma: given the ARMA parameters both are drawn exactly, and the
ARMA parameters by adaptive random-walk Metropolis (its acceptance rate in the notes). With
`likelihood="conditional"` (AR errors only) the first p observations are conditioned on and the AR coefficients'
priors are on the coefficients. Forecasts with `dynamic=True` draw each future path from a posterior draw, so the
intervals include parameter uncertainty; the regressors over the span come from the data (not lags of the left-hand
side: put the dynamics in the AR terms). In the app: **Estimate → Equation…** with method Bayes and the AR and MA
orders under Error model.

## Bayesian VARs

```python
bvar = VAR(["ly", "lc", "li"], lags=4).fit(data, method=Bayes(prior=Minnesota(tightness=0.2)))
best = VAR(["ly", "lc", "li"], lags=4).fit(data, method=Bayes(prior=Minnesota(
    sum_of_coefficients=1, initial_observation=1, optimize=True)))   # hyperparameters by marginal likelihood
best.hyperparameters, best.log_ml
best.irf(20).plot()                         # posterior median with credible bands
best.forecast(data, ("2025Q1", "2026Q4"))   # predictive mean, median and interval
```

The conjugate form gives exact posterior draws and marginal likelihood. Giannone, Lenza and Primiceri's
hierarchical prior gives the hyperparameters (tightness, sum-of-coefficients, single-unit-root and the scales psi)
priors of their own and estimates them, at their posterior mode or integrated over by MCMC:

```python
glp = VAR(["ly", "lc", "li"], lags=4).fit(data, method=Bayes(prior=GLP()))              # at the mode
glp.hyperparameters                                   # tightness, sum_of_coefficients, initial_observation, psi ...
full = VAR(["ly", "lc", "li"], lags=4).fit(data, method=Bayes(prior=GLP(mcmc=True), draws=5000))
full.hyperparameter_draws.describe()                  # their posterior; bands and forecasts integrate over them
decay = VAR(["ly", "lc", "li"], lags=4).fit(data, method=Bayes(prior=GLP(decay_hyperprior=True)))
decay.hyperparameters["decay"]                        # the lag decay estimated too (gamma hyperprior, mode 1)
full.mcse()                                           # Monte Carlo standard errors of posterior means and quantiles, ESS
```

The independent form shrinks other variables' lags harder than a variable's own, by Gibbs sampling; its log
marginal likelihood is Chib's estimate from the draws, and `optimize=True` chooses its hyperparameters by it:

```python
VAR(["ly", "lc", "li"], lags=4).fit(data, method=Bayes(prior=NormalWishart(tightness=0.2, cross_tightness=0.5), draws=5000))
VAR(["ly", "lc", "li"], lags=4).fit(data, method=Bayes(prior=NormalWishart(optimize=True), draws=5000))   # slower: a Gibbs run per trial
```

Use
`own_mean=0` (or a mapping per variable) for growth rates. A fitted Bayesian VAR
works wherever a VAR does: identification, variance decompositions, tests. Tick
**Bayesian (Minnesota prior)** in **Estimate → VARs and local projections → VAR…** in the app.

## DSGE-VARs

A DSGE-VAR(lambda) (Del Negro and Schorfheide 2004) is a VAR in a linearised model's observed series whose prior is
the model itself: its population moments, weighted as lambda T observations. Large lambda holds the VAR to the
model's restrictions, small lambda leaves it close to least squares; lambda is at least (k + n) / T.

```python
from pymetrix import priors, templates

nk = templates.new_keynesian()
dv = nk.dsge_var(data, lags=4, lambda_="grid", estimate=["kappa", "rho"],   # lambda-hat over a grid
                 priors={"kappa": priors.Gamma(0.15, 0.05), "rho": priors.Beta(0.7, 0.1)})
dv.lambdas(); dv.lambda_plot()          # the marginal data density by lambda: the hump, its top lambda-hat
dv = dv.mcmc(draws=10000, seed=1)       # the model's parameters by Metropolis-Hastings
dv.irf(20).plot()                       # responses identified by the model's rotation, with posterior bands
dv.dsge_irf(20).plot()                  # the model's own, to compare
dv.forecast(("2025Q1", "2026Q4"))       # predictive mean, median and interval
dv.var_draws(500)                       # the VAR's coefficients and covariance, given theta's draws
```

`lambda_=1.0` fixes lambda; `lambda_=priors.Gamma(1, 0.5)` estimates it with the parameters (as `lambda`). Any
`Model` takes the same (`model.dsge_var(data, measurement, ...)`); a Dynare file's `estimation(dsge_var=...,
dsge_varlag=...)` runs with `read_mod(path).dsge_var()`. The observables must be stationary (growth rates, rates,
gaps), and the responses need as many shocks as observables. In the app: **Model → Estimation → Estimate DSGE-VAR…**, then
**Model → Estimation → Metropolis-Hastings…** on its result.

## GMM flavours and weak-instrument tests

```python
m = GMM(instruments=["w", "z1", "z2"], steps="cue")       # continuously updated: S re-evaluated at every theta
fit = Equation("y ~ x + w").fit(data, method=m)
c_test(Equation("y ~ x + w"), data, GMM(instruments=["w", "z1", "z2", "z3"]), ["z3"])   # is z3 a valid instrument?
anderson_rubin(Equation("y ~ x + w"), data, "x", ["z1", "z2"], 2.0)   # is the coefficient on x 2? valid if z is weak
anderson_rubin_set(Equation("y ~ x + w"), data, "x", ["z1", "z2"], np.linspace(0, 4, 401))   # the robust confidence set
stock_wright(Equation("y ~ x + w"), data, m, {"const": 1, "x": 2, "w": -0.5})   # all parameters, any GMM model
md = minimum_distance(pi, V, lambda th: [th[0], th[0] * th[1]], [0.5, 0.5])   # structural parameters from reduced form
```

With `cov="classic"`, CUE in a linear model is LIML. The C test's statistic is the fall in Hansen's J when the
suspect instruments are dropped. The Anderson-Rubin set may be unbounded or empty: with weak instruments, that is
the honest answer. **Estimate → Equation…** with GMM offers continuously updated weighting; **Test → Weak-instrument
tests…** runs Anderson-Rubin (a test or the set), Stock-Wright and the C test on an IV or GMM fit.

Every linear IV, LIML, IV-GMM and GMM fit reports its weak-instrument diagnostics in the summary, its Statistics
table (`fit.stats`, so `Results.stats("cragg_donald_f", "kleibergen_paap_f")` sets fits side by side) and
`fit.test("first_stage").details`:

- each endogenous regressor's first-stage F of the excluded instruments;
- the Cragg-Donald Wald F (`cragg_donald_f`): joint identification under homoskedastic errors, the first-stage F
  itself with one endogenous regressor;
- the Kleibergen-Paap rk Wald F (`kleibergen_paap_f`) with a robust, HAC or one-way clustered covariance (ivreg2's
  and linearmodels' definition);
- with one endogenous regressor and a robust, HAC or clustered covariance, Montiel Olea and Pflueger's effective F;
- Stock and Yogo's critical values for the design: maximal size (2SLS, or LIML for LIML; one or two endogenous
  regressors) and maximal relative bias (2SLS; up to three), for 1 to 30 instruments.

A fit whose first stage says the instruments are weak carries a caution (its summary, the window above every view,
Problems, History and reports) that names the statistic, the threshold and the standard errors, and points to these
tests. None is universal:

- classic covariance: the Cragg-Donald F below Stock and Yogo's critical value for 10% maximal size (a nominal 5% test
  that may reject up to 10% of the time: 16.38 with one endogenous regressor and one instrument, 19.93 with two;
  LIML's own, lower, values for LIML), else for 10% relative bias, else 10 (Staiger and Stock's rule of thumb);
- robust, HAC or clustered covariance, one endogenous regressor: the effective F below 23.1, Montiel Olea and
  Pflueger's conservative critical value for a 5% test that the worst-case bias exceeds 10%;
- robust, HAC or clustered covariance, several endogenous regressors: the Kleibergen-Paap F below the same Stock-Yogo
  value, which the caution says is indicative (Stock and Yogo assume i.i.d. errors), as ivreg2 users do.

For example: "Weak instruments: the Kleibergen-Paap rk Wald F is 4.20, below 7.03, the Stock-Yogo critical value
for 10% maximal 2SLS size ..., with 2 endogenous regressors and 2 excluded instruments. This fit uses clustered
standard errors: Stock-Yogo values assume homoskedastic, serially uncorrelated errors, so the comparison is
indicative." LP-IV, shift-share IV and proxy SVARs report and caution the same way (see their sections).

### Weak-instrument-robust inference

With one endogenous regressor, a fit keeps what the Anderson-Rubin and conditional likelihood ratio (CLR) tests need,
and gives both confidence sets, found exactly rather than over a grid:

```python
card = Dataset.example("card")
eq = Equation("lwage ~ educ + exper + black + south")
fit = eq.fit(card, method=IV(endog=["educ"], instruments=["nearc4", "nearc2"]))
robust = fit.weak_iv_robust()          # 95%: Anderson-Rubin [0.1735, 0.3685], CLR [0.1773, 0.3589]
robust.ar.kind, robust.clr.intervals   # "interval", ((0.1773..., 0.3589...),)
0.1 in robust.ar                       # False: a return of 10% is rejected however weak the instruments
eq.fit(card, method=IV(endog=["educ"], instruments=["nearc4", "nearc2"], cov="white")).weak_iv_robust()
                                       # Anderson-Rubin with White's covariance: [0.1729, 0.3651]; no CLR
anderson_rubin_set(eq, card, "educ", ["nearc4", "nearc2"], cov=Cluster("age"))   # without a fit, any covariance
conditional_lr_set(eq, card, "educ", ["nearc4", "nearc2"], alpha=0.1)
one = eq.fit(card, method=IV(endog=["educ"], instruments=["nearc4"]))
one.tf_interval()                      # tF: F 35.18, factor 1.161, [0.1293, 0.3176] (the usual [0.1424, 0.3045])
tf_interval(eq, card, "educ", ["nearc4"], cov="white")   # without a fit: F 36.90, factor 1.151
```

- **Anderson-Rubin** (1949) regresses y - b x on the exogenous regressors and the excluded instruments and tests the
  instruments' coefficients: an F test with the classic covariance (exact with normal errors), a Wald test with the
  fit's robust, HAC or clustered one. Its set is {b : AR(b) <= q}, a quadratic matrix inequality in b, whose ends are
  the real roots of a quadratic eigenvalue problem.
- **CLR** (Moreira 2003) refers the likelihood ratio to its distribution given T'T, the statistic of the instruments'
  strength; its p-value is one integral. As LR = lambda_max - T'T, its set is {b : T'T(b) >= q*}, one quadratic
  inequality (Mikusheva 2010). With several instruments it is more powerful than Anderson-Rubin; with one the two are
  the same test (CLR in its chi-squared form). It is given for the classic covariance only: robust CLR tests
  (Kleibergen 2005, Andrews 2016) have no exact inversion and can lose power without homoskedasticity, so a robust,
  HAC or clustered fit reports Anderson-Rubin with its own covariance.
- **tF** (Lee, McCrary, Moreira and Porter 2022), with one instrument: keep the 2SLS estimate and its t-ratio, but
  compare |t| with c(F) instead of 1.96, c(F) set by the first-stage F computed with the same covariance as the
  standard error; the interval is the 2SLS one with the standard error times c(F) / 1.96, the adjustment factor
  (9.52 at F = 4, 1.75 at F = 10, 1 from F = 104.67 on; the whole line for F <= 3.84). c(F) is built by the paper's
  construction, which makes the test reject exactly 5% at the worst-case correlation whatever the instrument's
  strength, and matches its table. It is at the 5% level only and refused with several instruments or endogenous
  regressors.
- **A set is what the data allow**: a bounded interval; two rays, (-∞, a] ∪ [b, ∞), when the instruments cannot rule
  out large values of either sign; the whole line when they say nothing at that level; and, for Anderson-Rubin with
  more instruments than one, empty when no value fits every instrument (the over-identifying restrictions fail). CLR's
  set is never empty: it holds the LIML estimate. Each is written out as such, with its shape.
- **Where they show**: the summary, under "Weak-instrument-robust inference", when the fit is cautioned for weak
  instruments; the window's Weak-IV robust tab always; **Test → Weak-instrument tests…** (Anderson-Rubin or
  conditional LR, a test or the set, or the tF interval, "as fitted" covariance by default); LP-IV's
  `weak_iv_robust()` table and tab, a set (and, with one instrument, a tF interval) at each horizon.

## Reverse stress tests and feedback

A reverse stress test finds the least severe shocks that bring an outcome to an adverse level. `evaluate` is any
model, written as a function from shocks by name to one number; the rules particular to an institution stay in it.

```python
def loss(shocks):                                    # your model: shocks in, an outcome out
    return bank_loss(shocks["gdp"], shocks["rates"])

rs = reverse_stress(loss, threshold=-5.0, instruments=["gdp", "rates"], bounds={"rates": (0, 3)}, starts=8, seed=1)
rs.status                    # "found", "unreachable" (not within the bounds) or "failed" (a numerical problem)
rs.shocks, rs.outcome        # the least severe shocks found, and the outcome they give
rs.binding                   # the bounds the solution sits on: (("rates", "upper"),)
rs.starts_table              # every start: where it ended, its severity and outcome, whether it reached the threshold
```

`side` is `"below"` (the outcome at most the threshold, the default), `"above"` or `"equal"`. Severity is the weighted
sum of squared moves from `baseline` (`metric="norm"`, `weights=`), the moves' Mahalanobis distance under
`covariance` (`metric="mahalanobis"`: the plausibility ranking of Breuer and others, 2009), or a function of the
shocks. **A severity is not a probability**: it ranks scenarios, and says nothing of how likely the outcome is. The
search is local: each start is solved by SLSQP and the least severe solution that reaches the threshold is reported,
with how many starts found it; it is never called the global optimum. When no start reaches the threshold, the outcome
is pushed as far towards it as the bounds allow: if it still falls short the status is `"unreachable"`, with the
closest outcome; if that push fails the status is `"failed"`, with the optimiser's messages.

**Feedback.** `iterate_feedback(step, initial, damping=0.5, tol=1e-8, max_iter=200)` iterates
`x = (1 - damping) * step(x) + damping * x` (a number, an array, a `{name: value}` mapping or a Series) to its fixed
point, keeping the largest change at each round in `trace`. A run that reaches `max_iter`, or whose state stops being
finite, is marked not converged (`converged`, `status`, `message`) and keeps the state it reached; `feedback=False` is
the first round only, `step(initial)`. Put the iteration inside `evaluate` and the baseline and the stressed outcome
follow the same rule:

```python
def loss(shocks, feedback=True):
    first = -2.0 * shocks["gdp"]                                           # the first-round loss
    return iterate_feedback(lambda x: first + 0.5 * x, 0.0, feedback=feedback).state

reverse_stress(loss, threshold=-4.0, instruments=["gdp"]).shocks              # gdp 1.0: the loss doubles with feedback
reverse_stress(lambda s: loss(s, False), threshold=-4.0, instruments=["gdp"]).shocks   # gdp 2.0: first round only
```

## Tail forecasts on a panel against simpler baselines

Before a pooled or conditional tail model replaces a simpler one, score both the way a forecaster would meet them:
from rolling origins, on data known at each origin. `evaluate_tail_models` does this for a panel at one quantile:

```python
from pymetrix import evaluate_tail_models

ev = evaluate_tail_models(panel, "g", ["fci"], origins=("2004Q1", "2018Q4"), horizons=(1, 4), level=0.05,
                          penalties=(1, 10), release_lags={"c7": 1}, min_obs=20)
ev.decision()      # each model against the historical quantile: "improves" only if the band is below zero
ev.coverage()      # hit rates and Kupiec's test
ev.exclusions      # the cells left out, by country and reason (no outcome, too little history, ...)
ev.joint("pooled") # how often several countries breached together, against independence
```

The models are the historical quantile (the reference), the pooled historical quantile, a quantile regression per
country, and the pooled regression with country fixed effects at each pooling strength (`penalties`, an L1 penalty on
the fixed effects). Every model is re-estimated at each origin on the targets observed by then; a country that
publishes late (`release_lags`) conditions on older data, and a country that starts late enters once it has
`min_obs` past targets. Only cells every model forecast are scored, and the bands come from a moving-block bootstrap
of the origins. `benchmarks/tail_models.py` runs it on three simulated panels; the results, and why no new estimator
was adopted, are in [docs/design/tail-model-benchmark.md](design/tail-model-benchmark.md).

Several series' marginal tail quantiles do not make a joint scenario with the same probability. Given joint draws,
`joint_tail_frequencies(draws, {"gdp": -2, "credit": -5})` reports each series' breach frequency, the frequency of
all breaching together and what independence would give.

## Estimation by simulation

```python
def simulate(theta, shocks):                       # shocks: T + 1 standard normals, drawn once and held fixed
    return shocks[1:] + theta[0] * shocks[:-1]      # an MA(1)

ar3 = lambda z: ar_coefficients(z, 3)[1:4]          # the auxiliary model: an AR(3)'s lag coefficients
fit = indirect_inference(y, simulate, ar3, [0.2], paths=20)
fit = simulated_moments(y, simulate, lambda z: np.column_stack([z[1:], z[1:]**2, z[1:] * z[:-1]]), [0.2])  # per-period moments
fit = efficient_method_of_moments(y, simulate, lambda z: ar_coefficients(z, 3), ar_score(3), [0.2], length=20)
fit.summary()                                       # estimates, standard errors inflated by (1 + 1/S), the J test
```

For a model that can be simulated but has no likelihood in closed form: indirect inference matches an auxiliary
model's estimates, simulated moments match chosen moments, and the efficient method of moments sets the auxiliary
score to zero over a long simulation (`length` times the sample). A continuous-time model enters through its
discretisation, simulated finely enough. `ar_coefficients` and `ar_score` come from
`pymetrix.simulation_estimators`.

## Structural VARs by A-B restrictions

```python
S = "*"                                                       # a free entry; numbers are fixed
svar = var.identify(AB(A=[[1, 0, 0], [S, 1, 0], [0, S, 1]], B=[[S, 0, 0], [0, S, 0], [0, 0, S]]))
svar.structural()          # A and B with standard errors; the LR test of the over-identifying zero in A
svar.irf(20).plot()        # responses, decompositions and bootstrap bands as for any identification
mixed = var.identify(AB(B=[[S, S, S], [S, S, 0], [S, S, S]], long_run=[[S, 0, 0], [S, S, S], [S, S, S]]))
```

A u = B e with independent unit-variance shocks e. A defaults to the identity and B to all free; `long_run` sets
zeros of the long-run effects (with A the identity), so impact and long-run zeros combine (Galí). **Estimate → VARs and
local projections → Structural VAR (A-B)…** in the app takes the matrices as text: `1 0 0; * 1 0; * * 1`.

## Max share, news shocks, narrative restrictions and heteroskedasticity

```python
var.identify(MaxShare("tfp", horizon=40)).irf(40).plot()                 # the shock behind most of tfp's variance
var.identify(MaxShare("tfp", horizon=40, zero_impact=True))              # a news shock (Barsky and Sims)
var.identify(SignRestrictions({"monetary": {"ff": "+", "cpi": "-"}},
                              narrative_signs={"monetary": {"1979Q4": "+"}},   # Volcker: a tightening
                              narrative_major={"monetary": {"1979Q4": "ff"}}))  # and the main reason ff rose
hsvar = var.heteroskedasticity_svar(["1984Q1"]); hsvar.summary(); hsvar.irf(20).plot()
```

Narrative restrictions need the VAR's residuals, so their bands span the identified set at the estimates. With two
variance regimes the impact matrix is exactly identified if the shocks' variance ratios differ (the summary shows them).
In the app, **Estimate → VARs and local projections → Impulse responses…**, **Variance decomposition…** and
**Historical decomposition…** offer MaxShare and News (Variable, Horizon and, under Advanced, the first horizon) and,
for responses and variance decompositions, Heteroskedasticity (Breaks: `1984Q1`, or several dates for more regimes);
Impulse responses also offers Generalised, `var.girf(...)`, Pesaran and Shin's ordering-free responses.

## FIML and VECM restrictions

```python
klein = System([Equation("c ~ p + p[-1] + w"), Equation("i ~ p + p[-1] + k[-1]"), Equation("w ~ x + x[-1] + t"),
                Equation("x = c + i + g")], endogenous=["p"])
klein.fit(data, method=FIML())                       # full-information maximum likelihood, identities included
vecm.test_beta([[1, 0], [-1, 0], [0, 1], [0, -0.8]])  # do the cointegrating vectors lie in these columns?
vecm.test_weak_exogeneity(["b"])                     # does b fail to adjust to the relations?
vecm.irf(20, draws=500).plot()                       # responses of the levels with residual-bootstrap bands
vecm.historical_decomposition().plot()               # each shock's contribution to the levels, and the baseline
vecm.relations_plot(); vecm.relations()              # beta' y(t-1) (with restricted terms): stationary if they cointegrate
vecm.roots_plot(); var.roots_plot()                  # companion roots and the unit circle (K - rank on it for a VECM)
vecm.recursive_eigenvalues_plot()                    # Hansen-Johansen: the eigenvalues as the sample grows; steady if stable
vecm.fluctuation_test(draws=199); vecm.fluctuation_plot()   # their fluctuation statistic, bootstrap p-values
```

FIML needs as many equations, identities included, as endogenous variables, and no instruments. `test_beta`'s
H has a row for each variable, then one for a restricted constant or trend (cases "ci" and "coli"). In the app,
**Test → VECM restrictions and stability…** runs the three tests on a fitted VECM (H as text: `1 0; -1 0; 0 1; 0 -0.8`);
a VECM's result window offers it under Next ▸.

## Bootstrap bands and intervals

```python
var.irf(20)                                                          # as before: parametric bootstrap, 500 draws, seed 0
var.irf(20, bootstrap="wild")                                        # wild bootstrap: heteroskedastic (e.g. GARCH) errors
var.irf(20, bootstrap=Bootstrap("block", block_length=8))            # moving blocks of residuals: dependent errors
var.irf(20, bootstrap=Bootstrap("residual", bias_correct=True))      # Kilian's bootstrap-after-bootstrap
var.irf(20, bootstrap=Bootstrap("wild", design="fixed", interval="hall", workers=4))
var.fevd(20, bootstrap="residual", coverage=0.68).bands_table("dy")     # 68% bands for the variance shares
var.historical_decomposition(draws=200, bootstrap="wild")
vecm.irf(20, bootstrap=Bootstrap("wild", draws=499))                 # rebuilt and re-estimated with its rank held
irf.bootstrap                                                        # the procedure, draws used, failures, explosive draws
```

`Bootstrap(kind, draws=, block_length=, wild_dist=, seed=, bias_correct=, workers=, design=, block_type=, interval=,
explosive=)`: a `draws` or `seed` left at None is the method's own, so `var.irf(20, draws=200, bootstrap="wild")` draws
200 times.

- The residual bootstrap assumes independent errors.
- The wild bootstrap (each period's residuals times a random sign, Mammen's weight or a normal draw) keeps
  heteroskedasticity.
- Blocks (Jentsch and Lunsford's length, round(5.03 T^(1/4)), unless given) keep dependence over time.
- Pairs resample whole observations.

The recursive design
builds each series from its first values; the fixed design keeps the lagged data. Kilian's correction estimates the
lag coefficients' bias by a first bootstrap, removes it (scaled down until the VAR is stable) and draws from the
corrected VAR. Hall's bands reflect the draws' quantiles about the estimate. A failed re-estimation is replaced by
another draw and counted; explosive draws are counted and kept (or redrawn: `explosive="redraw"`). The report is also in
the result's provenance (`irf.provenance.method["bootstrap"]`), its table's notes and its Bootstrap tab. In the app
the Impulse responses…, Variance decomposition… and Historical decomposition… dialogs have a Bootstrap group under
Advanced. See [docs/design/bootstrap.md](design/bootstrap.md) for which kinds suit which model.

Local projections and single equations take the same settings:

```python
lp = LocalProjection("100*log(y)", "shock", horizons=12, lags=4, cov="white")
lp.fit(data)                                                         # as before: the analytic (robust) bands
lp.fit(data, bootstrap=Bootstrap("wild", draws=999))                 # every horizon drawn together, regressors held
lp.fit(data, bootstrap=Bootstrap("block", interval="studentized"))   # blocks of periods; bootstrap-t bands
fit = Equation("c ~ y").fit(data, method=OLS(cov="white"))
fit.bootstrap("pairs")                                               # bootstrap se; percentile, Hall and bootstrap-t intervals
fit.bootstrap(Bootstrap("wild", wild_dist="mammen"), draws=1999).bootstrap   # the report
```

A local projection's bootstrap holds each horizon's regressors at the data and redraws the regressand, all horizons
from one draw of the periods:

- `wild` (each period's residuals times one multiplier: with the lag-augmented `cov="white"`, which Montiel Olea and
  Plagborg-Møller show is valid at every horizon)
- `block` (blocks of periods' residuals: the overlapping errors of `cov="hac"`)
- `pairs` (blocks of the data's periods)
- `residual` (iid)

The 68% and wide bands come from the draws; `se` stays the analytic standard error and `bootstrap se` is the draws'. Not
for panels or LP-IV. An equation's `bootstrap(kind, draws=999, seed=0, alpha=0.05)` is for linear OLS: pairs (rows,
or blocks of rows with `block_length`), residual, wild or block; each draw is re-estimated with the fit's own standard
errors, which the bootstrap-t uses. In the app: the local-projection dialog's Bootstrap group, and **Estimate → After estimation →
Bootstrap intervals…** (or Next ▸ Bootstrap intervals… after an equation). `forecast(..., errors="bootstrap")` still
resamples the residuals in a dynamic forecast's simulation, as before (the residual kind, for the shocks only; it has
no `bootstrap=`, for the reasons in the bootstrap design note's section 10). A panel VAR's `irf(..., bootstrap="pairs")`
and `historical_decomposition(..., bootstrap="pairs")` resample whole entities and re-estimate; a VAR's
`conditional_forecast(..., bootstrap=Bootstrap(...))` draws one conditioned path under each re-estimated VAR, so its
intervals include parameter uncertainty. The old `pymetrix.simulation.Bootstrap`
(with `reps`) is deprecated: it warns and gives `pymetrix.Bootstrap` with `reps` as `draws`.

## More unit-root tests

```python
data.test("ng_perron", "y", trend="ct")           # MZa (the statistic), MZt, MSB, MPT with their critical values
data.test("ers_point_optimal", "y")                # ERS's PT
data.test("perron_break", "y", date="1973Q1", model="C")   # a break in level and slope at a known date
```

## Choosing an equation's lags

```python
search = Equation("dlog(c) ~ dlog(y)").select_lags(data, max_lags=8)          # lags of dlog(c), 0 to 8
search = Equation("dlog(c) ~ dlog(y)").select_lags(data, max_lags=4, of=["dlog(c)", "dlog(y)"])  # distributed lags
search.table; search.best["bic"]; search.equation("bic").fit(data)
```

Every candidate is fitted on the sample the largest allows, by the equation's own method (least squares,
or maximum likelihood with ARMA errors or GARCH), and compared by AIC, BIC and Hannan-Quinn as totals.
Lags already in the equation are not added again. `where=` (a row condition, two combined with `&`:
`"recession == 0 & year >= 1990"`) and `weights=` are as for `fit`, kept for every lag length. In the app: **Estimate →
Time series → Equation lag search…**, the condition and the weights under Advanced, Sample. VARs choose their lags with `VAR(..., lags="bic")` or `select_order`; ARDL models with `select="bic"`.

## Model selection and interventions

```python
sel = gets("y ~ y[-1] + y[-2] + x + x[-1] + z + z[-1]", data, t_pval=0.05)   # general to specific
sel.summary(); sel.paths(); sel.terminals(); sel.fit                         # what was kept and why; the record
sat = isat("y ~ x", data, iis=True, sis=True, t_pval=0.01)                   # outliers and breaks
sat.indicators(); sat.plot()
Equation('y ~ x + pulse("2020Q2") + step("2008Q3")').fit(data)              # interventions in any formula
SARIMA("y", (1, 0, 0), interventions=['step("2008Q3")']).fit(data)          # with ARIMA errors
tf = TransferFunction("y", inputs=['step("2011Q1")', Transfer('pulse("2011Q1")', den=1)]).fit(data)
tf.effects(horizon=8); tf.forecast(data, ("2025Q1", "2026Q4")); tf.counterfactual()
```

`gets` reduces a general unrestricted model (GUM) by a multi-path search, as Autometrics and R's `gets`: each
insignificant term starts a path, terms are deleted one at a time while the reduced model passes the encompassing
test against the GUM and the diagnostics (Breusch-Godfrey's F form and ARCH by default; Jarque-Bera, White,
Breusch-Pagan and RESET on request), deletions that fail are undone, and the terminal models are compared by BIC (or
AIC, Hannan-Quinn). The result keeps the record: each path's deletions with the test that allowed or blocked each,
the terminal models and the diagnostics of the GUM and the final model. `isat` adds an impulse indicator for every
observation and/or a step indicator for every date, searches them in blocks (split-half by default) and writes the
retained ones into the final equation as `pulse("date")` and `step("date")` terms. The intervention functions
(`pulse`, `step`, `ramp`, `temporary(date, decay=d)`, `seasonal_pulse`) work in any formula; a transfer function
estimates omega(L) / delta(L) of an intervention or a series jointly with an ARIMA disturbance by exact maximum
likelihood, and reports the effect path (permanent and temporary parts, cumulative), the counterfactual and forecasts
that carry the effect as it unwinds. In the app: **Estimate → Model selection** and **Estimate → Time series →
Transfer function (intervention model)…**; the task page [Estimate the effect of a policy change like a VAT
increase](../src/pymetrix/howto/estimate-the-effect-of-a-policy-change.md) goes through it.

## Specification sensitivity

```python
from pymetrix import Windows, specification_grid
from pymetrix.sensitivity import forecast_at, irf, long_run

grid = specification_grid(var, data, vary={"lags": [1, 2, 4, "bic"], "sample": [(None, None), ("2005Q1", None)],
                                           "identification": [["y", "pi", "r"], ["r", "y", "pi"]]},
                          quantity=irf("r", "y", horizon=2, draws=200))   # the response of y to a shock to r, 2 periods on
grid.table(); grid.summary(); grid.by_dimension()                 # every VAR; shares and range; the choice that moves it
grid.curve()                                                      # the specification curve
specification_grid(fit, data, vary={"sample": Windows("rolling", 40, step=4), "controls": [(), ("oil",)],
                                    "method": ["ols", "hac"], "deterministic": ["c", "ct"]}, quantity="x")
specification_grid(vecm, data, vary={"rank": [1, 2], "lags": [1, 2]}, quantity=long_run("y", shock="r"))
specification_grid(lp, data, vary={"lags": [2, 4], "controls": [(), ("infl",)]}, quantity=irf())   # the whole path: fan()
```

`specification_grid` fits a base specification (an `Equation`, `VAR`, `VECM` or `LocalProjection`, or one fitted, whose
sample, estimator and identification are the base's) again for every combination of the choices in `vary` (or for
the list in `specifications=`):

- lag lengths or a criterion
- samples as spans or rolling and recursive `Windows`
- deterministic terms
- a VECM's rank
- identifications (Cholesky orderings as lists of names, or identification objects)
- sets of controls
- estimators
- any other field of the specification by name

Each fit is reduced to the quantity:

- a coefficient by name
- `irf(shock, response, h=...)` or its path
- `long_run(...)`
- `forecast_at(variable, date)`
- a function of the fit

with its standard error and interval where the fit gives one. The result,
`SpecificationResults`, has a row per specification with its choices, estimate, interval, significance, information
criteria, diagnostics (Breusch-Godfrey; the portmanteau test and stability for a VAR) and any error: a run that fails
is kept with its error.

- `summary` gives the share with the base's sign and significant, the median and range
- `by_dimension` the estimate by each choice and each dimension's share of the variance
- `curve` the specification curve (Simonsohn, Simmons and Nelson 2020)
- `fan` the paths of a path quantity

The lowest-criterion specification is
marked, not chosen. `workers=n` fits in n processes. In the app: **Estimate → Model selection → Specification
sensitivity…**, or Next ▸ Specification sensitivity… from a fitted equation, VAR, VECM or local projection; the task
page [Check whether a result survives other specifications](../src/pymetrix/howto/check-whether-a-result-survives.md)
goes through it.

## Shapley R-squared and the stability of a lasso's selection

```python
shapley_r2(fit).summary()                                   # each regressor's share of R-squared (LMG), adding up
shapley_r2(fit, groups={"prices": ["p", "p[-1]"]}, controls=["C(region)"])   # groups; controls held in every subset
st = selection_stability(Equation("y ~ x1 + ... + x40 + c1"), data, ElasticNet(l1_ratio=0.99), controls=["c1"])
st.summary(); st.adj_r2_table()                             # selection frequencies; post-lasso adjusted R-squared
selection_stability(lasso_fit, bootstrap=Bootstrap("pairs", block_length=8), cv="time_series")   # time series
```

`shapley_r2` averages each group's gain in R-squared over every order of adding the groups, exactly up to 15 groups
(`draws=` samples orderings beyond). `selection_stability` refits a lasso or elastic net on 500 bootstrap draws,
choosing the penalty by 10-fold cross-validation in each, as Byrne, Goodhead, McMahon and Parle (2023);
`scale_outcome=True` penalises as R's glmnet does. In the app: **Estimate → After estimation → Shapley R-squared…** and **Estimate →
Model selection → Selection stability…**, also in a fitted equation's Next menu.

## Inequality and mobility

```python
ineq = inequality(survey, "income", weights="weight")       # Gini, Theil T and L, Atkinson, top shares, P90/P10...
ineq.summary(); ineq.lorenz(11)                              # with bootstrap standard errors; the Lorenz curve
inequality(survey, "income", weights="weight", cluster="psu", strata="region", epsilon=[0.5, 1, 2, 3])
mob = mobility(families, "parent_income", "child_income", weights="weight")
mob.summary(); mob.matrix                                    # rank-rank slope, quintile matrix and its indices
mobility_indices(transition_matrix(workers, "status"))       # Shorrocks' trace index and others, of any matrix
gini_index(x, w); top_share(x, w, top=0.01)                  # the measures on arrays (pymetrix.inequality)
```

Every measure is weighted, a weight counting as that many units. Standard errors resample the units, or the survey's
clusters (within strata, Rao and Wu's rescaled bootstrap), `draws` times from `seed`. `mobility` ranks each unit in
both outcomes, regresses the destination's rank on the origin's and summarises the matrix of moves between quantile
groups. In the app: **Data → Statistics → Inequality…** and **Mobility…**.

## Markov chains: discretised processes and transition matrices

```python
income = rouwenhorst(7, rho=0.966, sigma=0.13)     # log income on 7 states: exact mean, variance and autocorrelation
income.stationary(); income.moments()              # long-run shares of the states; the chain's moments
tauchen(15, 0.9, 0.1); tauchen_hussey(9, 0.95, 0.1, floden=True)
tauchen_var(5, A, cov, variables=["y", "pi"])      # a VAR(1) on a 5 x 5 grid
mc = MarkovChain(P, states=["E", "U", "N"])        # any chain: classes, period, ergodicity, spectral gap, mixing time
mc.is_ergodic, mc.communication_classes(), mc.spectral_gap, mc.mixing_time()
mc.simulate(200, seed=1)                           # a seeded path of states
tm = transition_matrix(ratings, "rating", homogeneity="period")   # credit-rating migrations from a panel
tm.summary(); tm.chain.recurrent_classes()         # probabilities with standard errors; default absorbs
```

`rouwenhorst`, `tauchen` and `tauchen_hussey` discretise y' = (1 - rho) mean + rho y + e, with sigma the innovation's
standard deviation; `tauchen_var` a VAR(1), its innovations first made independent by the Cholesky factor. Each gives a
`MarkovChain` whose `values` are the states' levels. `transition_matrix` counts moves between consecutive periods (a
gap or a missing state breaks an entity's sequence) and estimates each probability by maximum likelihood with its
standard error; `homogeneity=` tests that the matrix is the same by period, in blocks of periods or across the groups a
series defines. In the app: **Estimate → Time series → Transition matrix…** and **Discretise AR(1)…**.

## Robust regression and restricted least squares

```python
fit = Equation("y ~ x1 + x2").fit(data, method=RobustLS())                  # Huber's norm, scale by the MAD
fit = Equation("y ~ x1 + x2").fit(data, method=RobustLS(norm="bisquare"))   # Tukey's bisquare: outliers get no weight
fit.extra["robust_weights"].sort_values().head()                            # the observations weighted least
Equation("y ~ k + l").fit(data, method=OLS(restrictions=["k + l = 1"]))     # constant returns imposed
Equation("y ~ x1 + x2").fit(data, method=IV(endog=["x1"], instruments=["z"], restrictions="x1 = 2 * x2"))
```

Robust regression (M-estimation) down-weights observations with large residuals, by iteratively reweighted least
squares from the least-squares start, the scale re-estimated each round by the MAD (or held at `scale=`); the
standard errors are Huber's H1, as statsmodels' RLM. The tuning constant (`tuning=`, default 1.345 for Huber and
4.685 for the bisquare) sets how far out a residual is down-weighted.

`restrictions=` imposes linear restrictions on OLS's and IV's coefficients, named as the summary names them, the
same as substituting them into the equation (the Wald test reads its hypotheses with the same parser: `dlog(y)`,
`x[-1]`, `log(P)` or a name in backticks, `` `dlog(y)` ``, are each one coefficient); the standard errors are of the chosen kind, with one residual degree of
freedom more per restriction, and a coefficient a restriction fixes has none. The fit reports the test of the
restrictions, the Wald test of R b = r on the unrestricted fit with the same kind of standard errors, in its summary
and statistics (`fit.stats["restrictions_f"]`, `"restrictions_f_pvalue"`, the chi-squared form
`"restrictions_wald"` and `"restrictions_wald_pvalue"`). In the app: **Estimate → Equation…**,
method **Robust regression (M)** (the norm in Method settings, the rest under Advanced), and **Restrictions** in the
Method settings of OLS and IV.

**HC0, HC2 and HC3 standard errors.**

- `OLS(cov="hc3")` gives R's `sandwich::vcovHC` default
- `cov="white"` stays HC1 (Stata's `vce(robust)`, EViews' White)
- `cov="hc0"` is White's own
- `cov="hc2"` divides each squared residual by 1 - h_ii, HC3 by its square (h_ii the leverage)
- Cribari-Neto's `cov="hc4"` and `"hc5"` by a power of 1 - h_ii that grows with the leverage (R's
  `vcovHC(type="HC4")`, `"HC5"`)

HC2 to HC5 are for linear OLS, weighted,
restricted or with `fe(...)` terms (whose leverage is the dummy regression's: the demeaned regressors' plus 1/n_g
for one term), not explicit-form equations or IV; HC0 is also offered for IV. In the app: **Estimate → Equation…**,
Standard errors HC0, HC2 to HC5. The help page **Least squares** gives the formulas.

**Weights.** `fit(data, weights="w")` means different things by estimator, and the summary says which
("Weights: w (relative inverse variance)").

```python
Equation("y ~ x").fit(data, weights="w")                                           # WLS: Var(u_t) = s^2 / w_t
Equation("d ~ x", family=Logit()).fit(data, method=ML(cov="white"), weights="w")   # sampling weights (pweight)
Equation("d ~ x", family=Logit()).fit(data, method=ML(weight_kind="frequency"), weights="n")  # n copies of each row
```

- Least squares, NLS, IV, LIML, IV-GMM and the linearmodels panel estimators: relative inverse variances, so only
  the weights' ratios matter. Forecasts need the weight in the forecast periods (the shock variance there is
  s^2 / w_t), and margins of these fits are plain averages.
- `ML` families (logit, probit, Poisson, complementary log-log, negative binomial, zero-inflated Poisson, ordered,
  multinomial, Tobit): each row's log likelihood times its weight, with `weight_kind` saying what the weights are.
  `"sampling"` (the default, Stata's pweight): inverse probabilities of selection; the log likelihood is a
  pseudo-likelihood, so AIC, BIC, Hannan-Quinn and the LR test are NaN and `compare(..., test="lr")` refuses; use
  white or clustered standard errors. `"frequency"` (Stata's fweight, statsmodels' `freq_weights`): every number is
  that of the data with each row repeated w times; `stats["nobs_effective"]` is the sum of the weights, and BIC
  counts it. Clustered standard errors are the same under both kinds. Marginal effects and predictive margins
  average with the weights under both.
- A weight of zero leaves its row out ("zero weight" in the provenance's dropped rows), a missing one drops it as a
  missing value does, and a negative or infinite weight is refused.

In the app: **Estimate → Equation…**, Advanced, **Weights** and, for ML methods, **Weight kind**.

## AR(1) errors, multiplicative heteroskedasticity, frontiers and non-nested tests

```python
Equation("c ~ y").fit(data, method=CochraneOrcutt())          # or PraisWinsten(); exact ML: errors=ARMA(1, 0)
Equation("y ~ x").fit(data, method=MultiplicativeHeteroskedasticity(variance=["z"]))
frontier = Equation("lq ~ lk + ll").fit(data, method=StochasticFrontier())
frontier.extra["efficiency"]                                  # each firm's E[exp(-u) | e]
j_test(Equation("c ~ y"), Equation("c ~ c[-1]"), data)        # is the first right, given the second? run both ways
cox_test(Equation("c ~ y"), Equation("c ~ c[-1]"), data)      # in the app: Test → Non-nested tests (J, Cox, Vuong)…
vuong(nb2, nb1)                                               # two fits by ML(): positive favours the first
omitted_variables(Equation("c ~ y"), data, "c[-1], y[-1]", span=("1990Q1", "2024Q4"))  # EViews' testadd
```

`vuong(fit1, fit2, correction="none")` is Vuong's (1989) test for two models fitted by `ML()` that need not nest
(a negative binomial against a Poisson, NB1 against NB2, logit against probit): each observation's log likelihood
under the first less that under the second, m, gives V = sqrt(n) mean(m) / sd(m), standard normal when the two are
equally close to the truth. Large positive values favour the first model, large negative the second; in between the
data cannot choose. `correction="aic"` or `"bic"` takes the difference in the numbers of parameters (or half of it
times log n) from the sum first, so that the larger model is not favoured for its size. The two fits must use the
same observations and be unweighted; nested models need a likelihood ratio test instead. Greene's (2008) NB2-NB1
statistic, -1.63, is reproduced in the replication gallery.

`omitted_variables(eq, data, add, method=None, span=None, where=None, weights=None)` fits the equation, then fits it
again with the regressors `add` on the same observations (a row they are missing on is an error: shorten the
sample), and tests their coefficients jointly: the Wald test's F form is the statistic (with the method's own
standard errors: robust, HAC or clustered if it uses them), and the details give the Wald chi-squared, the
likelihood-ratio test and, for unweighted least squares, the LM test (n R-squared of the residuals on all the
regressors). With conventional standard errors these are statsmodels' `compare_f_test`, `compare_lr_test` and
`compare_lm_test`. In the app: **Test → Omitted variables (add regressors)…**, or **Next → Omitted variables…** in a
fitted equation's window.

ARMA errors and GARCH variance together, as fGarch and rugarch estimate them (conditional
likelihood, the first p periods conditioned on; normal, t, skewed-t or GED errors):

```python
fit = Equation("r ~ 1", errors=ARMA(1, 1), variance=GARCH(1, 1, dist="t")).fit(data)
fit.extra["volatility"]                                       # the conditional standard deviation
fit.forecast(data, span=("2025-01", "2025-12"), dynamic=True)  # mean from the ARMA, variance from GARCH and the ARMA weights
```

The variance before the sample is backcast by default, as the arch package does. With `GARCH(1, 1, start="sample")`
it is the mean of the squared errors at the parameters being tried, as fGarch and rugarch start it, and as the
published GARCH benchmark of Bollerslev and Ghysels's DEM/GBP returns does; the estimates then agree with those
programs' and the benchmark's to several more digits. The two differ little in long samples.

With lags of the dependent variable among the regressors, a dynamic forecast feeds each period's
forecast into the next period's lags, and its standard errors include those lags' dynamics
(`Equation("dlog(y) ~ dlog(y)[-1] + x", errors=ARMA(1, 0))`). Other functions of the dependent
variable, such as `d(y)[-1]` in an equation for `y`, are solved as a one-equation model, without
standard errors: `Model([fit]).solve(data, span, draws=1000)` gives their distribution.

## Nonparametric estimation

```python
kde(data, "r", bandwidth="cv").plot()                         # a kernel density beside the normal
kreg = kernel_regression(data, "y", ["x1", "x2"])             # local linear, bandwidths by cross-validation
kreg.predict([[0.5, 1.0]]); kreg.plot("x1")
partially_linear(data, "y", linear=["x"], nonparametric=["z"])
nonparametric_autoregression(data, "y", lags=2)
semiparametric_garch(data, "r", draws=200)                    # GARCH with the shocks' density by kernel
```

**Estimate → Nonparametric** in the app has the density and the regression.

## Counts, durations and GARCH-in-mean

```python
inar(data, "claims"); poisson_autoregression(data, "claims"); acd(data, "duration", distribution="weibull")
ach(data, "rate_change")                                      # a 0/1 event: the hazard as the inverse of an ACD
garch_in_mean(data, "r")                                      # the variance in the mean: a risk premium
Equation("d ~ d[-1] + x", family=Probit()).fit(data, method=ML())   # a dynamic probit
var.girf(20)                                                  # generalised impulse responses: no ordering
fit.test("neural_network")                                    # neglected nonlinearity
```

## Threshold VARs, bilinear models and VARMA

```python
tvar = threshold_var(data, ["gy", "pi", "r"], lags=2, threshold="gy", delay=1)
tvar.summary(); tvar.regime_table(); tvar.test(draws=500)   # the threshold, each regime's VAR, Tsay's test
bilinear(data, "y")                                         # y_t = mu + phi y_{t-1} + b y_{t-1} e_{t-1} + e_t
fit = varma(data, ["gy", "pi"], p=1, q=1); fit.irf(20).plot()
Equation("d ~ x", family=Logit()).fit(data, method=ML(optimizer="bhhh", cov="opg"))
Equation("d ~ a + b*x^c", params=["a", "b", "c"], family=Logit()).fit(data, method=ML(start_params={"c": 1}))  # a nonlinear index
```

In the finance plugin, `mgarch(data, [...], model="deco")` gives every pair the same dynamic correlation (Engle and
Kelly), and `model="diagonal_vech"` a free GARCH for each variance and covariance. In the app: **Estimate → Nonlinear
→ Threshold VAR…** (then Next ▸ or **Test → Threshold VAR linearity (Tsay)…** for the test), **Estimate → Nonlinear →
Bilinear model…** and **Estimate → VARs and local projections → VARMA…**.

### Generalised impulse responses

```python
tar = ThresholdAR("dgdp", lags=2).fit(data)
r = tar.girf(size=(1, -1, 2), periods=12, draws=500)   # each regime's histories; +1, -1 and +2 sd shocks
r.summary(); r.differences(); r.scaled(); r.plot()      # by group, high minus low, per unit of size
tar.girf(history="2008Q4", regime="fixed")              # one date's history, the regime held over the horizon
tvar.girf(shock="r", bands=200)                         # a threshold VAR: Cholesky shocks; bands from parameter draws
msvar.girf(history=["regimes", "2020Q2"], regime="evolve")   # Markov switching: future regimes drawn from the chain
msvar.girf(history=1, regime="fixed")                   # equals msvar.irf(regime=1)
```

Koop, Pesaran and Potter's responses: the mean of simulated paths with the shock minus the mean without it, from each
history, both with the same future shocks (and regimes), in mirrored pairs, so a linear model's are its impulse
responses exactly. `history` groups the histories by the regime the shock arrives in (the default), or takes `"all"`,
a regime (number or label), a period, or a list. `regime="evolve"` lets the regime change after the shock;
`"fixed"` holds it, giving that regime's linear responses. `SmoothTransitionAR` and `MSVAR` fits (an MS-AR with one
variable) have the same method. In the app: **Estimate → VARs and local projections → Nonlinear impulse
responses…** (Generalised impulse responses… until 0.1.0a30), or Next ▸ from the fit.

## Monte Carlo experiments

```python
def dgp(rng):                                     # one simulated dataset from a numpy Generator
    x = rng.normal(size=100)
    return Dataset.from_frame(pd.DataFrame({"y": 1 + 0.5 * x + rng.normal(size=100), "x": x}, index=periods))

mc = MonteCarlo(dgp, lambda d: Equation("y ~ x").fit(d), reps=1000, truth={"x": 0.5}).run()
mc.summary(); mc.draws                            # mean, s.d., bias and RMSE; one row per replication
MonteCarlo(dgp, lambda d: Equation("y ~ x").fit(d).test("wald", "x = 0.5"), reps=1000).run().rejection()
```

Each replication has its own random stream, so `workers=4` gives the same draws faster (for functions defined at
the top level of a module; lambdas run here). A replication that fails is counted, not fatal.

### The random number generator

Every random draw pymetrix makes (simulations, bootstraps, Metropolis-Hastings and SMC, Monte Carlo replications,
copula draws) comes from a NumPy `Generator` built from the seed you give. The bit generator under it is a
setting:

```python
set_random_generator("mt19937")        # the Mersenne Twister; also "philox", "sfc64"; "pcg64" is the default
get_random_generator()                 # 'mt19937'
with random_generator("philox"):       # only inside the block
    post = fit.mcmc(draws=5000, seed=1)
post.provenance.random_generator       # 'philox': results record the generator with the seed
```

The default, PCG64, is NumPy's own (`np.random.default_rng(seed)`), so results are those of earlier versions bit for
bit. The setting reaches parallel chains, SMC blocks and Monte Carlo replications in other processes, so they still
give the same draws in any number of processes. A project saves the generator with each step that ran with another
one and replays the step with it whatever is chosen when it is opened (its script calls `set_random_generator`
before those steps); a generator the opening pymetrix does not have is warned about and PCG64 used. In the app:
**Calculate → Random generator**, remembered between sessions.

Choosing the Mersenne Twister does **not** reproduce MATLAB's, Dynare's or Stata's draws: NumPy seeds MT19937
through `SeedSequence` rather than MATLAB's `rng(seed)`, and makes normal draws with its own ziggurat (MATLAB's
`randn` uses a different ziggurat, Stata's `rnormal` the inverse CDF), so the numbers differ even with the same
seed; simulations agree in distribution, not draw for draw. Paths that go through a library's legacy
`np.random.RandomState` are Mersenne Twister already and do not change with the setting: the `arch` package's
bootstraps, statsmodels' Markov-switching random starts and scikit-learn's `random_state`.

## Cointegrating regressions and heterogeneous panels

```python
cointegrating_regression(data, "lc", ["ly"], method="fmols")    # or "ccr", "dols" (leads and lags by BIC)
cointegrating_regression(data, "lc", ["ly"], span=("1960Q1", "2007Q4"), where="strike == 0")   # rows kept: consecutive
gregory_hansen(data, "lc", ["ly"], model="regime")              # cointegration with one break in level and slope
mean_group(panel, "y", ["x"]); cce(panel, "y", ["x"], pooled=True)
pmg = pooled_mean_group(panel, "y", ["x"], lags=1); pmg.summary(); pmg.hausman()
panel.test("pedroni", "y, x")                   # seven statistics; also "kao" and "westerlund" (Gt, Ga, Pt, Pa)
panel.test("breitung", "y", robust=True)        # a panel unit-root test robust to a common factor
panel.test("cips", "y", lags=1)                 # unbalanced panels too
```

In the app: **Estimate → VARs and local projections → Cointegrating regression…, Panel mean group and CCE…** (the
pooled mean group's window has its Hausman test) and **Test → Gregory-Hansen cointegration test…**. The cointegrating
regression's dialog has Start and End, and under Advanced **Rows where**, a condition on the rows; the rows kept are
taken as consecutive periods, as rows with missing values are.

The long-run covariance behind FMOLS, CCR and DOLS uses the Bartlett kernel with Newey and West's (1994) automatic
bandwidth, as arch 9 and R's sandwich choose it (pymetrix 0.1.0a18's rule, `bandwidth_rule="legacy"`, was
removed after 0.1.0a20; use 0.1.0a20 to repeat older numbers). The automatic bandwidth is a noisy choice, so check a few given bandwidths (`bandwidth=4`) before relying on a borderline z statistic.

### Critical values for short samples

```python
data.test("engle_granger", "lc, ly", critical_values="simulated")                   # 2,000 draws, seed 0
data.test("engle_granger", "lc, ly", max_lags=2, critical_values="simulated", exog="d2008", draws=5000, seed=1)
data.test("adf", "ly", trend="ct", critical_values="simulated")
```

ADF and Engle-Granger report MacKinnon's response-surface critical values and p-values, which are asymptotic: with
13 to 30 observations they are far off, and the lag search moves them further. `critical_values="simulated"`
simulates the null for this sample instead: Gaussian random walks of the sample's length (one for ADF, one per
variable for Engle-Granger), each tested exactly as the data are (the same trend terms, the same ADF regression on
the residuals, the same lag rule, searched and refitted). The table gives the 1, 5 and 10% critical values, the
p-value (the share of draws at or below the statistic) with its Monte Carlo standard error, the draws and the seed;
the seed, draws and random generator go into the provenance. `exog=` names regressors that are not I(1), such as
impulse or break dummies: they enter the levels regression of the data and of every draw as given. Left empty,
the largest lag searched is Schwert's `ceil(12 (n/100)^(1/4))` (statsmodels' default), capped in short samples so the
largest search regression keeps 4 residual degrees of freedom after the levels regression's columns: 4 lags at 16
annual observations with one regressor and a constant, where statsmodels' own default (7) leaves none and reports a
statistic of 0.0. A largest lag that would leave none is refused, with the largest allowed in the message. In the app, **Run test…** with
the test chosen: Critical values under Test settings, Draws, Seed and Exog under Advanced settings.

## Synthetic difference-in-differences and diffusions

```python
sdid = synthetic_did(data, "packs", "treated")     # a balanced panel; the treated all switch on together
sdid.summary(); sdid.plot(); sdid.unit_weights.sort_values()
diffusion(data, "r", model="cir", dt=1/12)          # exact maximum likelihood: vasicek, cir or gbm
```

The summary shows DiD and the synthetic control beside synthetic DiD. **Estimate → Treatment effects → Synthetic
DiD…** in the app.

## BVARs with stochastic volatility, FAVARs and Markov-switching VARs

```python
sv = BVARSV(["gy", "pi", "r"], lags=4).fit(data, draws=2000, burn=1000); sv.plot(); sv.irf(20, period="2008Q4")
fv = favar(data, panel=many_series, observed=["ff"], factors=3, lags=7, slow=slow_series)
fv = favar(data, many_series, ["ff"], factors="icp2", lags="bic")   # Bai-Ng's criterion; the lags by BIC
fv.irf(["ip", "cpi"], 48, draws=500).plot()                  # any panel series' response, in its own units, with bands
fv.fevd(["ip", "cpi"], 60)                                   # their common components' variance, shock by shock
ms = MSVAR(["gy", "pi"], lags=1, switching="intercept_variance").fit(data)
ms.summary(); ms.plot(); ms.durations                        # regimes, their probabilities, expected durations
sv.fevd(20, period="2008Q4"); sv.historical_decomposition()  # posterior means, with bands over the draws
ms.fevd(regime=1, periods=20); ms.historical_decomposition() # within a regime; along the most likely regime path
ms.irf(regime=1, periods=20, draws=500, coverage=0.9)        # bands from draws of the parameters
ms.historical_decomposition(draws=500)                       # bands with the regime path held fixed
```

A BVAR-SV's variance decomposition uses one date's volatilities over the whole horizon, as its responses do; its
historical decomposition takes each period's shocks through that period's impact matrix, draw by draw, and its
point is the mean over the draws (each draw's parts, and the mean's, add up to the data). An MS-VAR's historical
decomposition follows the most likely regime each period (`ms.regime_path()`, from the smoothed probabilities): that
regime's intercepts, dynamics and impact matrix, so a shift in the mean between regimes shows up in the baseline,
not in the shocks.

An MS-VAR's bands come from draws of its parameters from the maximum-likelihood estimates' asymptotic normal
distribution (`ms.parameter_covariance()` is the inverse of minus the Hessian of the likelihood; `ms.parameter_draws()`
the draws, each with valid covariance and transition matrices). They reflect the parameters' uncertainty only: the
historical decomposition's bands keep the most likely regime path, and a transition probability estimated at 0 or 1
is held there. Regimes that barely differ leave the likelihood flat, and the bands are refused.

The likelihood of a Markov-switching model has local maxima. `fit` starts EM from regime paths read off the data (each
variable split at its quantiles and by its rolling mean, the linear VAR's residuals split by their rolling variance,
k-means, a one-variable fit of each variable) and from `starts - 1` random splits; each start gets a short EM run,
starts whose regimes collapse into one are restarted, and the best few are run to convergence and polished on the
exact likelihood. Clearly separated regimes are found from the default starts in a few seconds. If the estimates
change with `starts` or `seed`, keep the fit with the highest `loglike`.

A FAVAR's bands bootstrap the whole two-step procedure, as Bernanke, Boivin and Eliasz do: the factors and
observed variables simulated from the VAR, the panel rebuilt from its loadings, everything estimated again
(`bootstrap="var"` holds the factors and loadings fixed). Shocks to the factors depend on how they are
rotated, so read the bands for shocks to the observed variables, which are ordered last. In the app:
**Estimate → VARs and local projections → Factor-augmented VAR…**, **BVAR with stochastic volatility…** and
**Markov-switching VAR…** (what switches: intercept, intercept_variance or all; the number of regimes); the BVAR-SV's
and MS-VAR's responses, at a period's volatilities or within a regime, come from Next ▸ → Impulse responses…, and
their decompositions from Next ▸ → Variance decomposition… and Historical decomposition….

## Spectra and long memory

```python
spectrum(data, "gy", bandwidth=5).plot()          # log spectral density by frequency
cross_spectrum(data, "gy", "gc").summary()         # coherence and gain by band: long run, business cycle, short run
gph(data, "vol"); local_whittle(data, "vol")       # d, with its standard error in details
arfima(data, "vol", p=1, q=0).summary()
```

In the app: **Test → Spectrum…** (periodogram, smoothed spectrum or cross-spectrum) and **Estimate → Time series →
Long memory…** (GPH, local Whittle or ARFIMA).

## Quantile VARs and spatial models

```python
qv = QuantileVAR(["gdp", "fci"], lags=2, quantile=0.1).fit(data); qv.irf(12).plot()   # the 10% quantile system
qv.fevd(12)                                       # quantile connectedness: variance shares of the quantile system
W = knn_weights(regions, ["lon", "lat"], k=5)
spatial_diagnostics(regions, "crime", ["income", "housing"], W)                       # Moran's I, LM lag and error
spatial_regression(regions, "crime", ["income", "housing"], W, model="lag").summary()
```

In the app, **Estimate → VARs and local projections → Quantile VAR…**, its responses by Next ▸ → Impulse responses…
and its variance decomposition by Next ▸ → Variance decomposition…. A quantile VAR has no historical decomposition:
away from the median its residuals are not centred, so there is no clean split into a baseline and shocks.
In the finance plugin, `mgarch(data, ["r1", "r2"], model="vech")` is the full VECH.

## TVP-VARs with stochastic volatility

```python
tvp = TVPVAR(["infl", "unemp", "rate"], lags=2).fit(data, draws=5000, burn=2000)   # Gibbs sampling: minutes
tvp.volatilities(); tvp.plot()                          # each shock's standard deviation over time, with bands
tvp.irf("1975Q1", 20).plot(); tvp.irf("2000Q1", 20)     # responses at two dates: did they change?
```

Priors come from least squares on the first `training` periods (40 by default), which the estimation sample then
starts after. `kq`, `ks` and `kw` set how much the coefficients, the contemporaneous relations and the volatilities
may drift (Primiceri's 0.01, 0.1 and 0.01). **Estimate → VARs and local projections → TVP-VAR with stochastic volatility…** in the app.

## Proxy SVARs

```python
var = VAR(["ff", "ip", "cpi"], lags=12).fit(data)
psvar = var.proxy_svar(data, "ff4", normalise_on="ff", periods=36)   # the surprise instruments the ff shock
psvar.impact; psvar.irf.plot(); psvar.first_stage                     # impact, responses with bands, first-stage F
var.proxy_svar(data, "ff4", normalise_on="ff", scale="unit")          # ff moves by one on impact
```

`normalise_on` names the variable whose shock the instrument identifies (default: the VAR's first); with
`scale="unit"` that shock moves it by one on impact. (It was called `target`, which still works with a
DeprecationWarning.) The instrument must be correlated with that variable's shock and no other. At horizon 0 the
relative responses equal LP-IV's with the same lags (`LocalProjection(..., instruments=["ff4"])`); beyond it the
VAR's dynamics extrapolate. The summary gives the first stage of the target's residual on the proxy: the classic F
(against Stock and Yogo's 16.38) and the HAC-robust F (`psvar.first_stage_robust`, Newey-West), which with one proxy is
the effective F. Below 23.1 the result carries a weak-instruments caution: Montiel Olea, Stock and Watson (2021) show
that with a weak proxy the responses are badly estimated and the usual bands unreliable, and propose
weak-instrument-robust confidence sets, which pymetrix does not compute yet.
**Estimate → VARs and local projections → Proxy SVAR…** in the app.

## Staggered difference-in-differences

```python
cs = staggered_did(panel, "y", "d")                                   # Callaway and Sant'Anna, never-treated controls
cs.event_study(); cs.overall(); cs.plot()                             # by time since adoption; the overall ATT
staggered_did(panel, "y", "d", control="notyet")                      # not-yet-treated controls
staggered_did(panel, "y", "d", method="sun_abraham")                  # interaction-weighted event study
bacon_decomposition(panel, "y", "d").summary()                        # what two-way fixed effects averages
```

`d` is 0 before a unit adopts and 1 from then on; the panel must be balanced. The estimators use the active sample
(`panel.with_sample(end="2007")`) as if the panel had been trimmed to it; units already treated in its first period
have no pre-treatment period and are left out (the summary counts them). With `controls=["x"]` (each unit's
value in the first period), parallel trends need hold only among units alike in them: `estimator="dr"` (doubly
robust, the default), `"or"` (outcome regression) or `"ipw"`. **Estimate → Treatment effects →
Staggered DiD…, Bacon decomposition…** in the app. Callaway and Sant'Anna's estimator compares with the never treated
or the not yet treated (`control`); Sun and Abraham's with the never treated, or, with none, the last cohort to adopt,
and refuses `control="notyet"`. The task page [Estimate a policy effect with treated and comparison
groups](../src/pymetrix/howto/estimate-a-policy-effect-with-treated-and-comparison-groups.md) goes through a panel
from start to finish: entity and time columns, cohorts, the comparison group, parallel trends, errors clustered by
unit, and the sample in the report.

## Panel VARs

```python
pvar = VAR(["inv", "sales", "cash"], lags=2, by="firm").fit(panel)           # GMM on forward orthogonal deviations
pvar.summary(); pvar.granger()                                                # clustered errors; Wald tests
pvar.irf(10).plot(); pvar.fevd(10)                                            # Cholesky by default; identify() as for a VAR
VAR([...], lags=2, by="firm").fit(panel, instrument_lags=4)                   # over-identified: two-step GMM, Hansen's J
VAR([...], lags=2, by="firm").fit(panel, transform="within")                  # least squares on demeaned data
VAR([...], lags="bic", max_lags=4, by="firm").select_order(panel)             # Andrews and Lu's MBIC, MAIC, MQIC, Hansen's J, CD
VAR([...], lags="bic", max_lags=4, by="firm").fit(panel)                      # the lags MBIC picks
```

Lag lengths are compared as Abrigo and Love's pvarsoc does: each estimated by GMM with the same instruments (the
levels' lags 1 to max_lags + 1) on the same rows, by Andrews and Lu's criteria built from Hansen's J (`"bic"` is
MBIC, `"aic"` MAIC, `"hq"` MQIC). With `transform="within"` the criteria are the usual ones of the residual
covariance, which inherit that estimator's bias when entities have few periods.

`by` names the panel's entity axis. Each variable and its lags are transformed by forward orthogonal deviations,
which remove the fixed effects without the bias demeaning brings when entities have few periods, and the lags are
instrumented by their levels. Response bands come from draws of the coefficients. In the app: **Estimate → VARs and
local projections → Panel VAR…**, then Next ▸ Impulse responses… or Historical decomposition…, whose Bootstrap
group (Advanced) takes Bootstrap kind pairs for the entities' bootstrap.

## Example cross sections and panels

`Dataset.example(name)` loads, besides the simulated macro economy:

| Dataset | What it is | For |
| --- | --- | --- |
| `mroz` | married women's labour supply, 1975 (Mroz 1987) | Tobit, Heckman, probit |
| `card` | returns to schooling and college proximity (Card 1995) | instrumental variables |
| `wage_panel` | young men's wages, 1980-1987 (Vella and Verbeek 1998) | panel models |
| `jobtraining` | Michigan job-training grants to firms, 1987-1989 | panels, difference-in-differences |
| `nile` | the Nile's annual flow, 1871-1970 | structural breaks |
| `randhie` | RAND Health Insurance Experiment doctor visits | count models |
| `anes96` | 1996 American National Election Study | ordered and multinomial models |
| `grunfeld` | Grunfeld's investment data, 11 firms | panels and systems |
| `policy_panel` | simulated: a policy in half of 50 states from 2010, effect 2.0 | difference-in-differences, event studies |
| `rd_sample` | simulated: a programme for scores of 0 or more, effect 1.5 | regression discontinuity |
| `synth_panel` | simulated: one region's policy from 2005, effect -3.0 | synthetic control |

Each dataset's `meta.license` says where it comes from: linearmodels' copies of Wooldridge's datasets, statsmodels'
public-domain datasets, or pymetrix's own simulations.

## GMM with your own moments

```python
euler = Equation("1 ~ beta * (c / c[-1])^(-gamma) * R", params=["beta", "gamma"])
fit = euler.fit(data, method=GMM(instruments=["c[-1]/c[-2]", "R[-1]"], cov="hac", start_params={"beta": 0.95, "gamma": 1}))
fit.stats["J"], fit.stats["J_pvalue"]                       # Hansen's test of the over-identifying restrictions
Equation("y ~ x + w").fit(data, method=GMM(instruments=["w", "z1", "z2"]))   # linear: two-step efficient IV-GMM
```

The moments are each instrument times the equation's residual (lhs minus rhs; write an Euler equation with `~`, since
`=` makes an identity). List every instrument, including regressors that are their own; a constant is added. The
first step is two-stage least squares; `steps="two"` (the default) re-weights once by the inverse of the moments'
covariance, `"iterated"` until the estimates settle. `cov` is that covariance: `"white"` (robust, the default),
`"classic"` or `"hac"`. In the app: GMM among the methods in **Estimate → Equation…**, with the instruments field.

Moments that are not an equation's residual times instruments (several equations at once, moments of a distribution,
a model's simulated moments written by hand) can be a Python function:

```python
def moments(p, d):                                          # each row's contributions, an n x L array or DataFrame
    u = p["beta"] * (d.c / d.c.shift(1)) ** -p["gamma"] * d.R - 1
    return pd.DataFrame({"u": u, "u_c1": u * d.c.shift(1) / d.c.shift(2), "u_r1": u * d.R.shift(1)})

fit = MomentGMM(moments, start_params={"beta": 0.95, "gamma": 1.0}, cov="hac").fit(data)   # steps, weights as GMM's
fit.summary(); fit.J, fit.stats["J_pvalue"]; fit.contributions               # the moments at the estimates
```

The function gets the whole frame (so `shift` reaches before the span); the rows used are those whose moments are
all finite. The first step weights the moments equally (W = I), as statsmodels' GMM does; derivatives are numerical.
`cov` is `"white"` or `"hac"`; `center=True` demeans the contributions in S. Code only: a function cannot be a dialog
step.

## Treatment effects

```python
did(panel, "y", "d", controls=["x"])                       # two-way fixed effects, errors clustered by unit
event_study(panel, "y", "d", window=(-4, 4)).plot()         # effects by period around adoption
rdd(data, "y", "score", cutoff=0)                           # the jump at the cutoff; the bandwidth by cross-validation
treatment_effect(data, "y", "treated", ["age", "educ"], method="aipw")   # selection on observables
synthetic_control(panel, "y", treated=1, start=2005)        # a weighted mix of untreated units
```

Difference-in-differences assumes parallel trends; the event study's effects before adoption check it. With
adoption at different dates and effects that grow, two-way fixed effects can mix comparisons, which the summary
notes. The RD estimate is local linear with a triangular kernel and a conventional robust standard error, shown
at other bandwidths too. Propensity weighting assumes nothing unobserved drives both treatment and outcome; the
window shows the overlap of the propensity scores. Synthetic control's p-value ranks the treated unit's post- to
pre-treatment fit among placebos in which each donor is treated in turn. In the app: **Estimate → Treatment
effects**. [Estimate a policy effect with treated and comparison
groups](../src/pymetrix/howto/estimate-a-policy-effect-with-treated-and-comparison-groups.md) is the task page.

## Double machine learning, shift-share IV, interactive fixed effects and conditional logit

```python
double_ml(data, "y", "d", controls)                                   # partially linear, OLS learners, 5-fold cross-fitting
double_ml(data, "y", "d", controls, learner="forest", repeats=5)      # random forests; five splits, the median
double_ml(data, "y", "d", controls, model="pliv", instrument="z")     # partially linear IV
double_ml(data, "y", "d", controls, model="irm", score="ATTE")        # 0/1 treatment: doubly robust ATT
cf = causal_forest(data, "y", "d", modifiers, confounders=others)    # heterogeneous effects: an honest causal forest
cf.cate; cf.blp(["age"]); cf.calibration(); cf.importance; cf.predict(new)   # each one's effect, BLP, calibration test
fit = double_ml(data, "y", "d", controls, score="IV-type", cluster=["firm", "year"])  # IV-type score, two-way clusters
dml_sensitivity(fit, cf_y=0.03, cf_d=0.03, benchmark=["x1"], data=data)  # or fit.sensitivity(): omitted-confounder bounds
ss = shift_share(regions, "dy", "dx", shares, shocks, controls=["total_share"])
ss.summary(); ss.rotemberg_table(); ss.shock_level()                  # AKM, AKM0 and BHJ errors; Rotemberg weights
shift_share(regions, "dy", "dx", shares, shocks, region_clusters="state", se="cluster")  # clustered across regions too
interactive_fe(panel, "y", ["x1", "x2"], factors="auto", effects="twoway")   # Bai (2009), r by Bai and Ng
conditional_logit(panel, "union", ["married", "exper"])               # Chamberlain's fixed-effects logit
choice_logit(trips, "chosen", ["cost", "time"], case="trip", alternative="mode", alternative_constants=True)
me = clogit_effects(choice)            # or choice.marginal_effects(at="mean")
me.table("cost"); me.table("cost", "elasticity")                      # dP(row)/dcost(column), alternatives by alternatives
clogit_effects(clogit, fixed_effect=0)                                # panel logit: odds ratios, effects for a unit with fixed effect 0
me = clogit_effects(choice, dummy=True, changes={"cost": 1})          # discrete changes: 0/1 variables from 0 to 1, cost by 1
me.table("wifi", "discrete change")                                   # P(row) with the column's wifi 1, less with it 0
```

Double machine learning learns the controls' part of the outcome and the treatment by cross-fitting and solves a
Neyman-orthogonal score; with least-squares learners and no cross-fitting (`folds=1`) the partially linear estimate
is ordinary least squares. The learners `"lasso"`, `"forest"` and `"boosting"` need scikit-learn (`pip install
pymetrix[ml]`), `"lightgbm"` and `"xgboost"` LightGBM or XGBoost; `cluster=` keeps clusters whole in folds and clusters the errors; two clusters (firms and years) cluster both ways, with
folds split in each dimension. `dml_sensitivity` bounds the estimate under a confounder the controls miss, with the
robustness values (how strong it must be to reach zero) and benchmarks against observed controls. A causal forest
(`causal_forest`, scikit-learn) estimates how the effect varies with the modifiers X:

- each observation's effect with an interval, out of bag, from honest trees on the cross-fitted residuals
- the ATE (and ATT for a 0/1 treatment) from doubly robust scores
- the best linear projection of the effect on chosen covariates
- the calibration test of whether the heterogeneity is real
- variable importance

A shift-share IV builds the
instrument from shares and shocks; its AKM and BHJ errors allow regions with similar shares to share shocks, and the
Rotemberg weights say which industries drive the estimate. Its summary gives the first stage's classic
(Cragg-Donald), robust, exposure-robust (AKM, or BHJ's) and Kleibergen-Paap F's with Stock and Yogo's values, and a
weak-instruments caution when the F that goes with the chosen standard error is below 23.1. Interactive fixed effects need a balanced panel with many
units and periods; with no factors they are pooled least squares or two-way fixed effects. After a choice logit,
`clogit_effects` gives each alternative's probability's derivatives and elasticities in each attribute (own on the
diagonal, cross off it; each column sums to zero) and in each characteristic of the case, averaged over the cases or
at the means. The panel logit's probabilities depend on the fixed effects it conditions away, so it has no marginal
effects: `clogit_effects` gives odds ratios, and effects for a unit with a fixed effect you choose, labelled as such.
For a 0/1 variable a derivative is a poor guide: `dummy=True` gives the change in the probabilities when each one
goes from 0 to 1 (for an attribute, one alternative's at a time), and `changes={"cost": 1}` the change when a
variable rises by a chosen amount, with delta-method standard errors.
In the app: **Estimate → Microeconometrics**, and **Next ▸ Marginal effects…** on a conditional logit.

## Nested and mixed logit, and survival analysis

```python
nl = nested_logit(trips, "chosen", ["cost", "time"], nests="group", alternative_constants=True)
nl.nest_table(); nl.iia_test                                          # each nest's lambda; LR test of every lambda = 1 (IIA)
nested_logit(trips, "chosen", ["cost"], nests={"public": ["bus", "train"], "private": ["car"]}, dissimilarity="equal")
ml = mixed_logit(shop, "chosen", ["mprice", "quality"], random={"mprice": "lognormal", "quality": "normal"},
                 panel="person", correlated=True, draws=500)          # simulated ML, Halton draws
ml.random_coefficients(); ml.individual; ml.marginal_effects()        # moments, each person's conditional means, effects
km = kaplan_meier(data, "weeks", "relapse", group="drug")             # curves by group, log-rank test
cox = cox_ph(data, "weeks", "relapse", ["drug", "age"], ties="efron", strata="site")
cox.hazard_ratios(); cox.ph_test(); cox.baseline                      # Grambsch-Therneau test; baseline survival
cox.survival_curves(at={"age": [40, 60], "drug": [0, 1]}).plot()      # S(t | x) at four profiles, delta-method bands
cox_ph(spells, "stop", "relapse", ["drug", "dose"], entry="start", id="patient")   # time-varying covariates
km.cumulative_hazard(); km.plot_hazard()                              # Nelson-Aalen, by group
wb = duration_model(data, "weeks", "relapse", ["drug", "age"], dist="weibull")    # AFT; form="ph" for hazard ratios
wb.ancillary(); wb.predict(what="median"); wb.curves(at={"drug": [0, 1]}).plot()
cif = cumulative_incidence(data, "weeks", "outcome", group="drug")    # competing risks: 0 censored, 1, 2... causes
```

Both choice models take the conditional logit's long data. The nested logit is in the form consistent with utility
maximisation (RU2): with every lambda 1 it is the conditional logit, and its likelihood-ratio test of that is a test
of IIA; a nest of one alternative has its lambda fixed at 1. The mixed logit's random coefficients are normal or
lognormal (positive: enter the negative of a price), uncorrelated or correlated, one draw per decision maker with
`panel=`; check the estimates with more draws. Survival data are one row per subject, a duration and a 0/1 event
(0: censored), with an entry time for left truncation; Kaplan-Meier and Cox's model are statsmodels' (`SurvfuncRight`,
`survdiff`, `PHReg`). Time-varying covariates take a row per spell, from its start (the entry time) to its stop,
with the subject as `id=`: each spell is at risk in (start, stop], as R's coxph and Stata's stcox. Survival curves
after Cox use Breslow's baseline with Tsiatis' variance; the parametric models and cumulative incidence are pymetrix's
own. In the app: **Estimate → Microeconometrics → Nested logit…**, **Mixed logit…**, **Kaplan-Meier survival…**,
**Cox proportional hazards…**, **Cox survival curves…**, **Parametric survival (duration model)…** and **Competing
risks (cumulative incidence)…**.

After any of the three choice models (`choice_logit`, `nested_logit`, `mixed_logit`):

```python
choice_margins(choice, at={"cost": [2, 4]})                           # effects at profiles: every alternative's cost 2, then 4
choice_margins(nl, at={"cost": [2, 4]}, alternative="car", predict=True)   # probabilities with only the car's cost set
choice_margins(choice, change={"cost": (2, 4)})                       # a discrete change: cost from 2 to 4
choice_margins(choice, at={"cost": [2, 4]}, contrast=True)            # the effects at the two profiles, and their difference
nl.marginal_effects(dummy=True, changes={"cost": 1})                  # discrete changes after the nested (and mixed) logit
hausman_mcfadden(choice, drop="air")                                  # Hausman-McFadden test of IIA: refit without air
nl.predict(new_trips); ml.predict(new_trips, seed=1)                  # probabilities for new choice data
mixed_logit(shop, "chosen", ["mprice"], random={"mprice": "lognormal"}, draw_type="sobol", seed=3)  # or "scrambled_halton"
```

Without `at=` the margins are `clogit_effects`' numbers; the mixed logit's are over its simulated probabilities with
the fit's draws (not at the means). The IIA test is for `choice_logit` only; when the covariance difference is not
positive definite it uses a generalised inverse and says so, as Stata's `hausman` does. In the app:
**Estimate → Microeconometrics → Choice model margins…** and **Choice model IIA test (Hausman-McFadden)…**, also
next steps after the fits; help topics *Conditional logit* and *Nested and mixed logit*.

## Limited dependent variables and marginal effects

```python
Equation("visits ~ age + income", family=NegativeBinomial()).fit(data, method=ML())        # overdispersed counts
Equation("visits ~ age", family=NegativeBinomial(form="nbp")).fit(data, method=ML())       # variance mu + alpha mu^P
Equation("visits ~ age", family=ZeroInflatedPoisson(inflate="age")).fit(data, method=ML())  # extra zeros
Equation("visits ~ age + income", family=PanelPoisson(effects="fixed")).fit(panel, method=ML())  # a person effect
Equation("visits ~ age + income", family=PanelNegativeBinomial()).fit(panel, method=ML())  # on the dispersion
Equation("rating ~ x1 + x2", family=OrderedProbit()).fit(data, method=ML())                 # cut points, no constant
Equation("rating ~ x1 + x2", family=OrderedCLogLog()).fit(data, method=ML())                # extreme-value errors
Equation("inlf ~ educ + kidslt6", family=CLogLog()).fit(mroz, method=ML())                  # complementary log-log
Equation("mode ~ cost + time", family=Multinomial()).fit(data, method=ML())                  # against the first outcome
tob = Equation("hours ~ educ + kidslt6", family=Tobit(left=0)).fit(mroz, method=ML())       # censored at zero
heck = Equation("lwage ~ educ + exper").fit(mroz, method=Heckman("inlf ~ educ + kidslt6"))  # sample selection
tob.marginal_effects(); tob.marginal_effects(at="mean")
```

The likelihoods are pymetrix's own (checked against statsmodels, and against Wooldridge's Mroz examples for Tobit
and Heckman). Parameters with a range are reported on their own scale: the negative binomial's alpha, Tobit's sigma,
the ordered cut points, Heckman's rho and sigma. The negative binomial's `form` sets how its variance grows with the
mean: `"nb2"` (the default) mu + alpha mu^2, `"nb1"` mu (1 + alpha), and `"nbp"` mu + alpha mu^P with P estimated
too (Greene 2008's NEGBIN P, which nests the other two). `PanelPoisson` takes counts on a panel with an effect for
each entity that multiplies the mean: `effects="fixed"` conditions the effects out (Hausman, Hall and Griliches
1984: an entity's counts given their total are multinomial), so the slopes stay consistent when the effects are
correlated with the regressors, but there is no constant, a regressor that does not vary within an entity cannot be
estimated, and entities with one observation or only zeros add nothing; `effects="random"` draws them from a gamma
with mean 1 and variance alpha, independent of the regressors (alpha = 0 is the pooled Poisson). `exposure="months"`
makes the mean proportional to a variable (its log enters with coefficient 1, as Stata's `exposure()`). With
`cov="white"` the scores are summed by entity, so the standard errors are clustered by it. A fixed-effects fit has
no predictions or marginal effects (they need the effects; exp(b) - 1 is the proportional change in E[y]). Both
reproduce Stata's xtpoisson manual in the replication gallery. `PanelNegativeBinomial` is Hausman, Hall and
Griliches's negative binomial on a panel (Stata's xtnbreg): the entity's effect is on the dispersion, not the mean
(given it, Var(y) / E[y] = 1 + delta_i), left free and conditioned out with `effects="fixed"`, or with
`effects="random"` (the default) drawn so that 1 / (1 + delta_i) is Beta(r, s). Its fixed-effects model is not a
fixed-effects model in the usual sense: the constant and regressors that do not vary within an entity can still be
estimated, and an effect on the mean that is correlated with the regressors is not removed (Allison and Waterman
2002); use `PanelPoisson(effects="fixed")` for that. It takes `exposure=` too, and reproduces Stata's xtnbreg manual
in the gallery. `predict` gives E[y], or each outcome's probability for ordered and multinomial models. Marginal
effects are the change in E[y] or in the probabilities for a unit change in each regressor (0 to 1 for a dummy),
averaged over the sample or at the means, with delta-method standard errors; logit, probit and Poisson fits have
them too, and the result window shows them. In the app: the family choice under ML in **Estimate → Equation…** (the
negative binomial as NB2, NB1 or NBP; the Poisson with fixed or random effects on a panel, and the panel negative
binomial, without an exposure), and Heckman among the methods.

Margins, as Stata's `margins` (**Estimate → After estimation → Margins…**, also for linear equations):

```python
fit = Equation("inlf ~ educ + exper + exper^2 + age*educ + log(faminc)", family=Logit()).fit(mroz, method=ML())
marginal_effects(fit, data=mroz)                                       # exper through exper and exper^2; age, educ through age*educ
marginal_effects(fit, at={"age": [30, 40, 50]}, dydx=["educ"], data=mroz, contrast=True)  # at three ages, and the differences
marginal_effects(fit, at={"kidslt6": 0}, atmeans=True, data=mroz)      # one profile, the other variables at their means
marginal_effects(fit, change={"educ": (12, 16), "exper": "sd"}, data=mroz)  # from 12 to 16; plus one standard deviation
predictive_margins(fit, at={"kidslt6": [0, 1, 2]}, data=mroz)          # the probability itself at each profile
```

Effects are with respect to the variables the terms are built from: the variable's values are changed and every
term rebuilt from them with the equation's own expressions, so the effect of exper goes through exper and exper^2.
A variable that is a term on its own needs nothing more; one that is not (age above, in age*educ only; faminc in
log(faminc)) needs `data=`, the estimation data, and without it the term is taken as a variable of its own, as the
table's note says. `terms=True` varies each term on its own instead (the old behaviour). A lagged variable
(`x[-1]`) is a variable of its own. Models whose terms are all plain variables give the numbers they always did.

### A regressor estimated by another model (Murphy-Topel)

```python
kids = Equation("kids ~ wa + we + income", family=Poisson()).fit(data, method=ML())
data = data.with_series(lam=kids.fitted)                                   # the first model's prediction
lfp = Equation("lfp ~ wa + we + income + lam", family=Logit()).fit(data, method=ML())
murphy_topel(kids, lfp, generated="lam")                                   # same estimates, corrected errors
```

When one model's prediction is a regressor in another, the second fit's standard errors treat it as known and are
too small. `murphy_topel(first, second, generated, of="mean")` returns the second fit with Murphy and Topel's (1985)
covariance, which adds the first model's estimation error (with the C and R matrices from outer products of the
scores, as Greene computes them); its summary says so. `of` says which prediction the column `generated` holds: the
fitted values (`"mean"`), the index x'b (`"index"`) or the residual (`"resid"`, a control function); it is checked.
Each fit is least squares or a fit by `ML()` of the Poisson, logit, probit or complementary log-log family, with
classic or opg standard errors, unweighted and on the same rows. Greene's two-step logit on Mroz's data, with the
fitted number of children as a regressor, is reproduced to every printed digit in the replication gallery.

## Structural breaks at unknown dates

```python
fit.test("quandt_andrews")        # the largest Chow F over the middle 70% of the sample, and its date
b = fit.breaks(max_breaks=5)      # Bai-Perron: the best dates for 0 to 5 breaks; the number chosen by BIC
b.dates; b.segments(); b.plot()
```

A Chow test needs the date; Quandt-Andrews searches for it, and its p-value allows for the search (Andrews'
limiting distribution). Bai-Perron finds the dates of several breaks at once, each regime at least `trim` of the
sample, and BIC chooses how many. In the app: **Test → Run test…** with quandt_andrews, and **Test → Structural
breaks (Bai-Perron)…**.

## Sign restrictions

```python
sr = var.identify(SignRestrictions({"supply": {"gy": "+", "pi": "-"}, "demand": {"gy": "+", "pi": "+"}}, horizon=2))
sr.irf(20).plot()       # median of the accepted rotations; bands with a rotation for each bootstrap draw
sr.irf(20, draws=0)     # bands across the identified set at the estimates
sr.fevd(20)             # at the median-target rotation
```

Each named shock's responses must have the given signs on impact and for `horizon` periods after; shocks not
named stay unidentified. Rotations of the Cholesky factor are drawn at random (uniformly) and kept when they
satisfy the signs, until `rotations` (1,000) are accepted. Sign restrictions identify a set of models, not one:
the median response at each horizon may come from different models, so variance decompositions use the
accepted model closest to the medians (Fry and Pagan's median target). A Bayesian VAR takes one accepted
rotation for each posterior draw. In the app: SignRestrictions in **Impulse responses…**, **Variance
decomposition…** and **Historical decomposition…**, with the signs written as `supply: gy+, pi-; demand: gy+, pi+`.

### Zero and sign restrictions

```python
zs = var.identify(SignRestrictions({"monetary": {"r": "+", "pi": "-"}}, zeros={"monetary": ["gy"]}))
zs.irf(20).plot()                       # the monetary shock does not move gy on impact, on every draw
var.identify(SignRestrictions({"supply": {"gy": "+"}, "demand": {"gy": "+", "pi": "+"}},
                              long_run_zeros={"demand": ["gy"]}))    # demand has no long-run effect on gy (in levels)
```

Zero restrictions say a shock does not move a variable on impact (`zeros`) or in the long run (`long_run_zeros`, the
cumulated response, for variables in differences); a shock may have zeros and no signs. Rotations are then drawn
as Arias, Rubio-Ramírez and Waggoner (2018) do: column by column, each in the space the zeros (and the columns
before it) leave, signed by the shock's first sign and kept when all its signs hold. That draw is not uniform given
the zeros, so each kept draw carries ARW's importance weight and the draws are resampled by it; with a Bayesian VAR
each posterior draw gets its rotations in turn, so the result is ARW's posterior. Shocks keep their columns (there is
no search over columns as with signs alone), and the zeros can at most just identify the VAR: ordered by their
number, n - 1 for the first shock, n - 2 for the next, and so on. Zeros alone that just identify it (recursive zeros)
give the Cholesky model. In the app: **Zero restrictions** (and, under Advanced settings, **Long-run zero restrictions**) beside **Sign restrictions**, written
`monetary: gy, pi`.

A historical decomposition (`var.historical_decomposition()`) splits each variable over the estimation
sample into the identified shocks' contributions and the baseline, the path from the first observations and
the deterministic terms with no shocks; the parts add up to the data. Under sign restrictions it uses the
median-target model. With `draws=500` it adds bands to each contribution: quantiles over a Bayesian VAR's posterior
draws (each draw decomposes the data with its own coefficients and impact matrix, and its parts add up to the data),
or over the accepted rotations of a sign-identified set; `hd.plot_bands()` and `hd.bands_table("gy")` show them, and
the point decomposition is unchanged.

A panel VAR is decomposed entity by entity: `pvar.historical_decomposition()` gives one decomposition per entity,
each adding up to that entity's data, with the baseline starting from the entity's first lags and carrying its fixed
effect (the entity's mean of the data less the lags' effect). `hd["firm 3"]` is one entity's; `hd.select("firm 3")`
turns the window's views to it (or give **Entity** in the dialog); `hd.summary()` lists the entities with their
samples and fixed effects. `draws=500` adds bands over draws of the coefficients, as the panel VAR's impulse
responses have. A proxy SVAR identifies one shock, so `psvar.historical_decomposition()` splits each variable into
that shock's contribution, the other shocks' together and the baseline; the shock is the residuals' part along its
impact column, whatever its scale. Its bands (`draws=500`) come from the same moving-block bootstrap as its
responses' bands.

## Dynare models

```python
dyn = read_mod("nk.mod")                      # a pymetrix Model with the file's calibration
dyn.steady_state(); sol = dyn.solve()         # first-order solution, Blanchard-Kahn checked
sol.n_stable, sol.n_predetermined; sol.roots() # the counts the conditions compare
sol.irf(20, shock_sd=dyn.shock_sd).plot()
```

Commands in the file (`steady`, `stoch_simul`...) are listed, not run.
**Model → Import → Dynare file…** in the app.

Dynare's macro processor runs first, as Dynare's preprocessor does:

- `@#define`
- `@{...}` substitutions
- `@#if`, `@#ifdef`
- `@#for` loops over arrays (`@#for c in ["us", "ea"]`, `@#for (a, b) in ...`)
- `@#include` (next to the model file, so read the file by its path; the file, and any `@#includepath` folder,
  must be in the model file's folder or under it: an absolute path, or one going up with `..`, is refused)
- `@#echo` and `@#error`

A directive the reader does not know, an unclosed
`@#if` or `@#for` and an include not found are errors with their line; the model editor shows them there, and the
problems of the expanded model at the lines they come from. Dynare 6's operations on arrays work too:

- union `a | b`, intersection `a & b`, difference `a - b`, Cartesian product `a * b` and power `a ^ 2`
- the type tests `isreal`, `isstring`, `isboolean`, `istuple` and `isarray`
- the casts `(real)`, `(string)`, `(bool)`, `(tuple)`, `(array)`

A `corr y, c = 0.3;` (or `var y, c = cov;`) on two `varobs` variables is the correlation of their measurement errors,
in `dyn.measurement_corr` and the filter's measurement-error covariance; `corr y, c, ...` in `estimated_params`
estimates it as `corr_y_c`. For any model, `MeasurementMap(..., error_corr={("y", "c"): 0.3})`. The third and fourth
prior parameters of `estimated_params` give Dynare's generalised priors (a beta on (low, high), a gamma or inverse
gamma shifted to start at low; `GeneralisedBeta`, `ShiftedGamma`...), and `estimation(prior_trunc=0.01)` bounds each
parameter by its prior's quantiles, as Dynare.

**Model → Analysis → Stability mapping…** draws a model's parameters from their priors and counts the draws with a
unique stable solution, as Dynare's `dynare_sensitivity` (Ratto 2008); the Smirnov test says which parameters move
the model out of that region:

```python
from pymetrix.models import stability_mapping
st = stability_mapping(dyn, draws=2000, seed=1)   # dyn's estimated_params priors; or priors={"phi_pi": Uniform(0, 3)}
st.shares; st.smirnov; st.plot()                  # classes, Smirnov tests, cumulative distributions
```

Correlated shocks are read from the shocks block (`corr e1, e2 = 0.3;`, or a covariance `var e1, e2 = 0.01;`) into
`dyn.shock_corr`, and pass wherever the shock sizes do:

```python
sol.irf(20, shock_sd=dyn.shock_sd, shock_corr=dyn.shock_corr)   # orthogonalised by Cholesky, as stoch_simul
sol.moments(dyn.shock_sd, shock_corr=dyn.shock_corr)            # variance with the full covariance
sol.system(["y", "pi"], dyn.shock_sd, shock_corr=dyn.shock_corr) # the filter's Q, off its diagonal
model.estimate(data, measurement, shock_corr={("ey", "ei"): 0.3})  # corr_ey_ei estimated, within (-1, 1)
```

With correlated shocks, impulse responses and variance decompositions are of the shocks orthogonalised by the
Cholesky factor of their covariance, in the order of `varexo`, as Dynare's: the first shock carries the part it shares
with the later ones. Without `shock_corr`, responses are to each shock alone, as before.

Files set up for estimation are estimated as Dynare would:

```python
dyn = read_mod("fs2000.mod")
dyn.priors, dyn.estimated, dyn.varobs, dyn.options   # estimated_params, varobs, estimation(...)
fit = dyn.estimate()                          # posterior mode, on the datafile named in estimation(...)
post = fit.mcmc(draws=10000, chains=2)        # as mh_replic, mh_nblocks
fit.laplace(); post.marginal_likelihood()     # Dynare's two log data densities
dyn.measurement_sd                            # measurement errors: stderr on a varobs variable in shocks
dyn.log_posterior(dyn.mode_file())            # at a mode file's values, as mode_compute=0 reports it
```

`estimated_params` is read in all three forms (initial values and bounds, priors, or both);
`stderr e` is the shock size `sd_e`, and `corr e1, e2` the correlation `corr_e1_e2` (within (-1, 1); a correlation
matrix that is not positive definite is ruled out). Dynare's priors map to pymetrix's, including the inverse
gamma of type 1 (`inv_gamma_pdf` -> `InvGamma1`, the usual prior on a standard deviation, with
an infinite standard deviation allowed). With `loglinear`, every variable is written `exp(x)`,
so the model is solved in logs, and the data are logged unless `logdata` is given. Data files
may be `.csv`, MATLAB `.mat` files, or simple MATLAB `.m` files (matrices, column selection,
`diff`, `log`...); `first_obs` and `nobs` select the sample, `presample` leaves the first periods
out of the likelihood, and `lik_init` sets the filter's start (2: variance 10 I, as Dynare).
Prior shapes may be written in any case (`BETA_PDF`), and a shape the reader does not know is an
error. A parameter without a calibrated value takes its `estimated_params` initial value.
Dynare's own `fs2000` example gives the same posterior mode, log posterior and Laplace density
as Dynare. Smets and Wouters (2007), from Johannes Pfeifer's DSGE_mod replication, gives Dynare's
decision rules (to 1e-12) and log posterior (to 1e-9 at Dynare's mode) for the 40-variable model.

## IRIS models

```python
qpm = read_iris("qpm.model", params={"b1": 0.7, "std_shock_y": 0.5})   # values missing from the file
qpm.solve().irf(20).plot()
system = qpm.system()                         # measurement equations from the file
qpm.estimate(data)                            # like any template model
```

The file is read as text; IRIS is not needed. These are read:

- transition and measurement equations
- `x{-1}` timing
- `diff` and `difflog`
- `!log_variables` (those variables are solved in logs, so responses are log deviations, as in IRIS)
- `!substitutions` and `!for` loops

Shock sizes come from `std_` parameters; measurement shocks become measurement errors.
Steady-state references `&x` are read: the steady state is found with `&x` as `x`, then the
model holds it as a fixed parameter `ss_x` (re-read the file for other parameter values).
`!if`/`!elseif`/`!else` blocks choose by parameter values from `params=` or the file.
`!dtrends` (`obs += g*ttrend`) become deterministic trends of the observed series, taken out by
the filter and the likelihood and added to forecasts; give `trend_base="2020Q1"` (IRIS's
`baseYear`, where `ttrend` is 0) when they use `ttrend`. In code, any measurement map takes
them: `MeasurementMap([...], trends={"rate": "0.3 + 0.05*ttrend"}, trend_base="2001Q1")`.
`!reporting_equations` (`"Output gap, percent" gap = 100*y_gap;`) become the measurement map's reported series
(`qpm.measurement.reported`): shown with the smoothed history, forecasts and draws, never fitted; one may use those
before it. A file with reporting equations and no measurement equations gets a map that only reports (no state-space
form until measurement equations are given). Parameter descriptions become the model's parameter metadata
(`qpm.model.spec("b1").label`), and those of `std_<shock>` the labels of the shock sizes (`sd_<shock>`).
**Model → Import → IRIS file…** in the app.

**Inspecting a file before reading it.** `inspect_model_file(path)` (pymetrix-macro; IRIS `.model` or Dynare `.mod`,
or the text with `dialect=`) reads what a file declares without evaluating, solving or running anything: `symbols`
(each name's role, spelling, description and line), `equations` by block with their lines, `mapping()` (endogenous
variables, shocks, measurement shocks, parameters, exogenous variables, and each observable with the model
variables it measures), Dynare's `commands` (listed, never run) and `diagnostics` (a stable code, a severity, a
message, the line and the symbol: unknown sections or statements, unresolved names, names declared twice, equation
counts, measurement variables with no equation). It uses `read_iris`'s and `read_mod`'s own parsing, and
`compare(model)` checks its mapping against what the reader built. The file is not changed and nothing is recorded.

```python
report = inspect_model_file("qpm.model")
report.ok, report.mapping()["observables"]       # {"obs_l_gdp": ["l_gdp"], ...}
report.diagnostics                               # code, severity, message, line, symbol
report.compare(read_iris("qpm.model"))           # [] when the mapping is the model's
```

## Systems of equations

```python
system = System([Equation("c ~ y + c[-1]"), Equation("i ~ y[-1] + i[-1]"), Equation("y = c + i + g")])
fit = system.fit(data, method=ThreeSLS())     # or SUR(), SUR(iterate=True), SystemOLS(), TwoSLS()
fit["c"]                                      # each equation as a FittedEquation
fit.wald("c.y = 0.5"), fit.test_diagonal()
fit.model().solve(data, span)                 # the estimated equations and the identity, as a model
```

Identities are not estimated but make their left-hand sides endogenous; the
instruments are the constant and every regressor without a current endogenous
variable, plus `instruments=`. Linear-form coefficients are `equation.coefficient`;
explicit-form parameters shared between equations, and `restrictions="c.y = i.y"`,
impose cross-equation restrictions. **Estimate → System of equations…** in the app.

## Forward-looking models

```python
model = Model([Equation("y ~ y[+1] - s*(i - pi[+1]) + ey", params=["s"]),
               Equation("pi ~ b*pi[+1] + k*y + epi", params=["b", "k"]),
               Equation("i ~ r*i[-1] + (1-r)*(phi*pi + 0.5*y) + ei", params=["r", "phi"])],
              params=dict(s=1, b=0.99, k=0.1, r=0.8, phi=1.5))   # calibrated
model.steady_state()
re = model.linearize(shocks=["ey", "epi", "ei"]).solve()       # x(t) = P x(t-1) + Q e(t)
re.rules(); re.irf(20).plot(); re.simulate(200, {"ei": 0.25})
re.filter(data, ["pi", "i"], {"ey": 0.5, "ei": 0.2})          # unobserved variables by the Kalman smoother
model.solve(data, span, solver=PerfectForesight(terminal="steady_state"))   # anticipated, non-linear paths
```

Model equations are compiled to NumPy the first time a model is solved, and the code is reused for new parameter
values, so a 270-equation annual model simulates 60 years of perfect foresight in about a tenth of a second.
Equations with group-wise functions fall back to the interpreter, which gives the same results.

First-order solutions use Dynare's reduced form: variables that appear only in the current period are taken out
before the generalised Schur (QZ) step, which then works only on the lagged and led variables. The likelihood
filters only the states that the observed series depend on. On a 300-equation model, one trial value of an
estimation (steady state, linearise, solve, filter) takes about 0.3–0.6 s, depending on how many
variables are identities (on an Intel Core Ultra 7 256V laptop). Metropolis-Hastings on the New Keynesian template takes about 9 s for two chains of
1000 draws, each after 1000 of burn-in.
`python benchmarks/model_speed.py` times each step by model size.

At these sizes the linear-algebra library's threads cost more than they save, and on a busy laptop far
more (on the machine above, a 300 x 300 solve took 2-6 ms on one thread and 40-190 ms on all eight). So
estimation, Metropolis-Hastings, identification and sweeps run with one BLAS thread, and restore the
library's setting afterwards; `pymetrix.set_blas_threads(4)` changes that, and `set_blas_threads(None)`
leaves the library alone. Parallel chains get their speed from processes, one thread each. On a Mac,
whose NumPy uses Apple's Accelerate, one thread means one thread there too (macOS 15 or later); Accelerate
takes no thread count, so a limit above one leaves it to decide.

Perfect foresight takes surprises too: `Scenario(unanticipated=[...])` with
`solver=PerfectForesight()` solves the model again each time a surprise arrives, from the
path so far, with what is known by then (expectation errors, as in Dynare). On a linear model
this equals the first-order plan; with a lower bound, a surprise can make it bind. Models
without leads have no expectations, so there it changes nothing.

Models may use `max` and `min`, e.g. an effective lower bound on the policy rate,
`i ~ max(i_rule, floor)`. Perfect foresight solves them exactly, the bound binding
where it should; a first-order solution sees only the side that holds at the
steady state. Derivatives use `step`, so Newton's method works on either side of
a kink.

**Second order.** `solve(order=2)` on a template or a Dynare or IRIS model gives the
second-order approximation of Schmitt-Grohé and Uribe (Dynare's `stoch_simul(order=2)`),
with the model's shock sizes: risk now matters.

```python
s = templates.rbc().solve(order=2)
s.ghxx, s.ghxu, s.ghuu, s.ghs2   # the second-order terms, in Dynare's names
s.mean()                         # the ergodic mean: above the steady state for capital (precaution)
s.irf(20, shock_sd={"e": -0.05}) # responses from the stochastic steady state: size and sign matter
s.simulate(200, seed=1)          # pruned, so it stays stable
s.rules()
```

In the app: **Model → Solution → Second-order solution…**.

**Third order.** `solve(order=3)` adds the cubic terms and the corrections for risk to the responses to states and
shocks (Dynare's `stoch_simul(order=3)`; ghxxx, ghxxu, ghxuu, ghuuu, ghxss, ghuss).

```python
s = templates.rbc().solve(order=3)
s.simulate(200, seed=1)                        # pruned (Andreasen et al.); pruning=False for the plain rule
s.irf(20, draws=500)                    # generalised responses, averaged over the other shocks
s.irf(20, state={"k": 30})                     # from a given state rather than the stochastic steady state
s.moments()                                    # mean, standard deviation, skewness, kurtosis: a long simulation
```

In the app: **Model → Solution → Second-order solution…**, Order 3.

**The particle filter, and estimating second-order solutions.** A second-order solution is
not linear, so the Kalman filter cannot give its likelihood. The particle filter can: particles
follow the pruned decision rules with drawn shocks (exactly as `simulate`), are weighted by how
likely each makes the period's data under the measurement equations (evaluated exactly, with
transforms, trends and lags) and their measurement errors, and are resampled (systematic) when
the effective sample size falls below half of them.

```python
s = rbc.solve(order=2)
pf = s.particle_filter(data, measurement, particles=5000, seed=1)   # every observed series needs an error
pf.loglike; pf.filtered; pf.quantiles; pf.ess                    # likelihood, filtered means, bands, diagnostics
s.particle_filter(data, measurement, proposal="guided")          # shocks drawn given the data: less noise
fit = model.estimate(data, measurement, estimate=["rho", "sd_e"], order=2, particles=1000, seed=0)
fit.particle; fit.nonlinear                                      # the filter and the solution at the estimates
fit.smoothed                                                     # the particle smoother's means (all the data)
pf = s.particle_filter(data, measurement, smooth_paths=200)      # the smoother too: pf.smoothed, pf.smoothed_shocks
post = fit.mcmc(draws=5000)                                      # particle marginal Metropolis-Hastings
```

The likelihood is an estimate. Each evaluation uses the same random numbers (from `seed`), so it
moves smoothly enough with the parameters for a derivative-free mode search (Nelder-Mead on
transformed parameters, restarted), but it stays noisy: check its spread over seeds
(`pymetrix.models.particle.loglike_spread`) and raise `particles` until it is well below one.
Standard errors come from a Hessian taken over about one standard error of each parameter.
`mcmc` then draws fresh random numbers at every proposal and keeps the current draw's estimate
(pseudo-marginal), so its draws are from the exact posterior; more noise means slower mixing.
`filter="particle"` at `order=1` gives the same filter on the first-order solution, a check
against the Kalman filter. In the app: **Model → Estimation → Estimate model…**, Advanced, Particle filter.

The particle smoother uses all of the data for each period, as the Kalman smoother does. A pruned
second-order model moves deterministically once its shocks are known, so it works in the shocks
(backward simulation, Godsill, Doucet and West 2004): from a particle drawn at the end of the
sample, it draws the particle of the period before in proportion to its filter weight times the
likelihood of the later data when the model runs on from that particle with the path's shocks,
and so on back to the start. Each path is a start and its shocks, re-simulated, so it is one the
model can produce; `smoothed` holds the means over `smooth_paths` paths (100 for an estimate,
Smooth paths in the dialog; 0 keeps the filtered means), `smoothed_quantiles` their quantiles and
`smoothed_shocks` the shocks' means. Each period's particle is chosen among `candidates` (200)
drawn from the filter's; the cost grows as the sample's length squared, a few seconds for a
hundred periods.

**Optimal policy.** In place of the model's policy rule, the instrument can be set to
minimise a quadratic loss, the discounted sum of weighted squares:

```python
nk = templates.new_keynesian()
com = optimal_policy(nk, "i", {"pi": 1.0, "y": 0.25}, kind="commitment")   # timeless perspective
dis = optimal_policy(nk, "i", {"pi": 1.0, "y": 0.25}, kind="discretion")
com.loss(), dis.loss()          # weighted unconditional variances: commitment does better
com.irf(20).plot(); com.summary(); com.solution.rules()
best = osr(nk, ["phi_pi", "phi_y"], {"pi": 1.0, "y": 0.25}, bounds={"phi_pi": (1.01, 10), "phi_y": (0, 5)})
best.values; best.template.solve()                                          # the best simple rule
```

The equation that determines the instrument is dropped (`rule=` names it otherwise).
Commitment solves the constraints with the first-order conditions in Lagrange multipliers,
which carry the history of policy; discretion is the Markov-perfect equilibrium (Dennis
2007); `osr` chooses a rule's coefficients, as Dynare's `osr`. In the app: **Model → Policy → Optimal
policy…** and **Model → Policy → Optimal simple rule…**.

**Occasionally binding constraints (OccBin).** `occbin` gives the piecewise-linear
solution of Guerrieri and Iacoviello (2015), as Dynare's OccBin does, using the model's
own `max` and `min` as the constraints:

```python
nk = templates.new_keynesian(lower_bound=0.0)          # i ~ max(rule, floor): the rate at least 0%
path = occbin(nk, {"ey": {1: -4.0, 2: -4.0}}, periods=40)   # shocks by period, counted from 1
path.summary()             # when each constraint binds
path.frame; path.binding   # levels with the constraints; True where they bind
path.plot(["y", "pi", "i"])  # with the unconstrained path, dashed
occbin(nk, shocks, anticipated=True)   # the whole shock path known from period 1
```

Each constraint gives two regimes, linearised around the steady state where it is
slack; the periods in which it binds are found by iterating on a guess, checking the
`max` or `min` in levels along the path. Shocks are surprises period by period (Dynare's
default), or anticipated. On a model that is linear apart from its `max`, the result is
the exact perfect-foresight solution. In the app: **Model → Solution → Occasionally binding
constraints…**.

**The OccBin filter and estimation.** With data, the OccBin filter estimates the model's
variables and shocks and the periods at the bound, and gives the likelihood of the data:

```python
result = occbin_filter(nk, data)             # the template's measurement equations and shock sizes
result.smoothed; result.filtered             # levels (the smoothed ones with the shocks)
result.binding                               # the regimes used: True where each constraint binds
result.ex_post                               # the constraint checked on the smoothed path
result.loglike; result.summary()
fit = nk.estimate(data, ["kappa", "rho"], occbin=True)   # maximum likelihood or posterior mode with it
fit.mcmc(draws=2000)                                      # Metropolis-Hastings on the same likelihood
fit.forecast(span, Scenario(set={"ey": {"2025Q1": -3.0}}))  # forecasts that respect the floor (OccBin)
fit.forecast(span, draws=500)                              # draws, each solved by OccBin: the fan stops at the floor
fit.forecast(span, occbin=False)                           # the linear forecast instead
fit.forecast(span, Scenario(hold={"y": {"2025Q1": -2.0}}, free=["ey"]))  # a held target, with the floor respected
post = fit.mcmc(draws=2000); post.forecast(span, draws=200)   # each posterior draw filtered and forecast by OccBin
result = occbin_filter(nk, data, smoother="iterated")    # regimes worked out again on the smoothed path
result.regimes                                           # the regimes the smoother settled on
result.decompose()                                       # shock decomposition with the regimes held at the smoothed ones
```

As Dynare 6's piecewise Kalman filter: each period uses the decision rule of the regimes
expected from the filtered state, solved again with the shock the update estimates, until
the regimes settle; near the bound, where the guesses can cycle, the regime under which the
period's data are likelier is taken. A rate at its floor observed without measurement error is
allowed: the likelihood is that of the other series. Forecasts from a model estimated this way
run OccBin from the smoothed state at the end of the data (any fitted model, with `occbin=True`):
the scenario's shock paths are anticipated unless all are named unanticipated, and draws are
surprises in each period. Targets held by free shocks are solved for by Newton's method through
the piecewise solution, with the shocks anticipated and without draws; a target a shock cannot reach
while a constraint binds (a rate below its floor, held with the policy shock) is refused. Posterior
forecasts filter and forecast with OccBin at each draw, by default when the model was estimated with
the OccBin filter (`occbin=` chooses).

The default smoother keeps the regimes the filter chose with data up to each period, and its
smoothed path can contradict them (a rate smoothed below its floor). `smoother="iterated"` works
the regimes out again from the smoothed state and shock of each period, and smooths again with
them, until they settle, as Dynare 6's OccBin smoother: the smoothed path then satisfies the
constraints period by period. A shock a binding regime mutes (the policy shock at the floor) is
not seen in the data; it takes the value nearest zero consistent with the regime. The likelihood
is the filter's either way. `decompose()` splits the smoothed path into the shocks' contributions
through the smoother's rules, with the regimes held at the smoothed ones; the constants the binding
regimes carry (the floor itself) are a part of their own, "binding constraints", so the parts add
up to the path. A model's response to a shock depends on the regimes, so this is the decomposition
given them, not one of a linear model. Moments still use the linear solution. In the app: **Model → Solution → OccBin filter…**, and OccBin under
Advanced in **Model → Estimation → Estimate model…** and **Model → Analysis → Forecast from estimated model…**.

Correlated shocks and known-date regimes work with OccBin too:

```python
occbin_filter(nk, data, shock_corr={("ey", "ei"): 0.3})        # the filter's Q in full
nk.estimate(data, ["rho", "corr_ey_ei"], shock_corr={("ey", "ei"): 0.3}, occbin=True)
fit.forecast(span, draws=500)                                   # draws correlated as estimated, each solved by OccBin
occbin(nk, shocks, regimes=[Regime(5, {"phi_pi": 2.0})])        # a new rule from period 5, with the floor
occbin_filter(nk, data, regimes=[Regime("2009Q1", {"phi_pi": 1.2})])
nk.estimate(data, ["phi_pi@2009Q1"], regimes="2009Q1: phi_pi=1.2", occbin=True)
fit.forecast(span, regimes="2025Q1..2025Q4: rho=1, phi_pi=0", occbin=True)
occbin(nk, shocks, regimes=[Regime(5, equations={"policy": "i = rule"}, end=8)])  # the floor switched off, periods 5-8
occbin(nk, shocks, regimes="5 surprise: phi_pi=2")              # unknown until period 5: solved again from there
```

The filter takes the shocks' covariance in full, and the smoothed shocks are the likeliest given the smoothed states
(least squares without correlations, as before). Decompositions with correlated shocks are of the shocks
orthogonalised by the Cholesky factor of their covariance in the model's order, as impulse responses are
(`decompose(orthogonal=False)` for the shocks' own contributions). With regimes, each period's matrices come from both
its known regime and the constraint's regime, and each period's `max` is checked with its regime's parameters (a floor
that changes is a regime too). A regime's equations may rewrite a `max` or `min`, leave one out (switched off for a
while: it never binds then) or bring one in: OccBin works over the constraints of all the regimes, matched by the
equation each is in, and a constraint a period's regime lacks is slack in it. A surprise regime (`expected=False`,
or `surprise` after its start in text) is unknown until it starts: the path is solved again from the state it finds,
with the regime believed to hold for good, as perfect foresight does. `occbin` numbers its
periods from 1, so its regimes start at period numbers (`Regime(5, ...)`, or `"5..8: rho=1"`).

**Regimes with known dates.** Parameters that change at known dates, and alternative policy
rules, as in DSGE.jl's regime-switching parameters and temporary alternative policies:

```python
from pymetrix import Regime, regime_filter

post = Regime("2009Q1", {"phi_pi": 1.2}, name="post")            # a new policy response, for good
peg = Regime("2025Q1", {"rho": 1.0, "phi_pi": 0.0}, end="2026Q4")  # a peg for two years; then the rule before it
alt = Regime("2027Q1", equations={"policy": "i = 0.9*i[-1] + 0.2*pi + ei"})   # another rule, by equation name
nk.solve().solve(None, ("2025Q1", "2030Q4"), regimes=[peg, alt])   # the path, the regimes known in advance
fit = nk.estimate(data, regimes=[post])                            # phi_pi@post estimated with phi_pi
fit.forecast(("2025Q1", "2027Q4"), regimes="2025Q1..2025Q4: rho=1, phi_pi=0")   # text works too
regime_filter(fit, data).regime                                    # the regime of each period
Regime("2026Q1", {"phi_pi": 2.0}, expected=False)                  # a surprise: believed permanent when it comes
```

Regimes go in order of their starts. Each changes the parameters and equations it names and
keeps the rest as they were before it; the base model holds before the first. Agents know the
whole path of regimes, so a peg announced for two years moves inflation now. The decision
rules are found backwards from the last regime, which holds for good, and every regime is
linearised at the steady state of the one in force before the first period, with the constant its
equations leave there: a regime with a new inflation target takes the path to its own steady
state, and a peg for a while needs no stable solution of its own. With nothing changing in the
periods solved, the result is the ordinary solution. In estimation each regime's values are
estimated as `<parameter>@<regime>` (`phi_pi@2009Q1` when the regime has no name), with the
parameter's bounds and prior unless `specs=`, `priors=` or `bounds=` name them; regimes
filtered or estimated start inside the sample, after its first period. In the app: Regimes
under Advanced in **Model → Estimation → Estimate model…**, **Model → Analysis → Forecast from estimated model…** (an
estimated model or its posterior) and **Model → Solution → Solve model…** (first-order solver or perfect foresight),
written as `2009Q1: phi_pi=1.2; 2025Q1..2026Q4: rho=1, phi_pi=0` (`2026Q1 surprise: phi_pi=2` for a surprise).

```python
model.solve(data, span, solver=PerfectForesight(), regimes=[post, peg])  # the nonlinear model, its equations switching
post_draws = fit.mcmc(draws=5000); post_draws.forecast(span, regimes="2025Q1..2025Q4: rho=1, phi_pi=0")
fit.decompose()                       # through the regimes' rules; their constants a part of their own, "regimes"
solution.decompose(path, regimes=[post, peg])   # any path, through the rules of the regimes over it
fit.moments(regime="post"); fit.fevd(20, regime="post")   # one regime held for good, at its own steady state
```

Perfect foresight with regimes solves the nonlinear model itself: each period's equations are those of the regime in
force then, known in advance, and the terminal steady state is the last regime's. A surprise regime is solved as an
unanticipated shock is: the path believed before it is kept until it starts, and the model is solved again from the
state reached, the surprise believed to hold for good (a temporary one's end is another surprise); on a model whose
equations are linear this is the first-order solution with the same surprise. A posterior's forecasts solve
each draw with that draw's values of the regimes' parameters (`phi_pi@post`), filtered and forecast through their
rules. Decompositions go through the time-varying rules; the regimes' constants (a new inflation target, a peg away
from the rule) are a part of their own, so the parts add up to the path, and with nothing changing it is the linear
decomposition. Moments and variance decompositions are of one regime at a time, held for good at its own steady state
(default: the base model). The identification check of a model estimated with regimes differentiates the moments of
every period of the sample, which change with the rules: from the reference regime's stationary distribution before
the sample, each period's mean, variance and autocovariances follow from the time-varying rules, stacked over the
sample (divided by the square root of its length, so moments that never change weigh as one period's). A regime's
parameter is identified only if its regime is in the sample (or foreseen in it); with nothing changing in the sample
the check is the one without regimes. Before any data, `Model.identification(..., regimes=, span=)` and
`Template.identification(params, span=)` (the template's own regimes) check the same over a sample's dates.

```python
fit.identification()                                                     # through the fit's regimes
nk.identification(["phi_pi", "phi_pi@post"], regimes=[post], span=("1990Q1", "2019Q4"))
```

The rational-expectations solution uses the QZ decomposition and checks the
Blanchard-Kahn conditions, explaining failures (e.g. a Taylor rule with a
coefficient on inflation below one is indeterminate). Leads and lags beyond one
become auxiliary variables. Perfect foresight solves every period at once, with
the last value, the data or the steady state beyond the span. **Model →
Solution → Rational expectations…** and **Model → Solution → Solve model…** (with Params for calibrated values and the
Perfect foresight solver) in the app. Rational expectations also takes a template model (Model →
Template model…) or a Dynare model as it is, with its own shocks and parameters (`re = nk.solve()`),
and picks the newest one when the dialog opens. **Model → Analysis → Impulse responses…** traces a solution's
responses to one shock: choose the solution, the shock (its list follows the solution), its size (one unit by
default; the shock's standard deviation for a one-standard-deviation shock) and the horizon. It records
`irf = re.irf(periods=20, shock_sd={'ei': 0.25}, shocks=['ei'])`; `shocks=` keeps only those shocks' responses,
each as it is among all of them (correlated shocks orthogonalised over all).

### Writing a model as text: the model editor

```python
src = ModelSource("""
parameters
    beta = 0.99        "discount factor"
    kappa = 0.1
    sigma = 1
    rho = 0.8
shocks
    ey = 0.5           "demand"
    epi = 0.3
    ei = 0.2
equations
    IS: y = y[+1] - (1/sigma)*(i - pi[+1]) + ey
    Phillips: pi = beta*pi[+1] + kappa*y + epi
    policy: i = rho*i[-1] + (1 - rho)*(1.5*pi + 0.5*y) + ei
measurement
    infl = 4*pi  error 0.1  "inflation, annual"
""")
src.check()                     # problems at their line and column, and the symbols: nothing is solved
nk = src.build()                # a Template: the model, shocks and sizes, measurement equations
ModelSource(mod_text, syntax="dynare").build()   # a .mod file's text: a DynareModel, as read_mod gives
```

A model can be written in pymetrix's syntax or in Dynare's. In pymetrix's, each section (`parameters`,
`shocks`, `exogenous`, `variables`, `equations`, `measurement`) is a keyword on its own line followed by
one entry a line; a description in double quotes may end an entry and `#` starts a comment. Each
equation determines the variable on its left, `x[-1]` is a lag and `x[+1]` a lead, and an equation may
run over several lines while a bracket is open. Parameter values may use the parameters above them;
a shock's value is its standard deviation, an exogenous variable's its steady-state value.

**Model → Model editor…** in the app checks the text as it is typed: each problem is underlined where it
is (red for errors, amber for warnings) and listed beside the text with its line and column, and a
click goes there. An unknown name comes with the nearest declared one. The Symbols list shows each name's
role, value, description and the lines that use it. Apply builds the model into the session as a step
that keeps the text as written, so a saved project keeps your comments and layout and builds the model
from the text when it opens.

Typing two characters of a word (or Ctrl+Space) offers the names the text declares, the equations' names, the
functions and the keywords of the syntax, never inside a comment or a description; typing a function's bracket
shows its signature. Hovering a name shows its role, value, description, estimation settings and the lines that use
it; hovering a function, its signature and what it does; hovering an underlined problem, its message. The same help
is there in code: `src.completions(line, column)` and `src.hover(line, column)`.

#### Correlated shocks and regimes in the text

```python
src = ModelSource("""
...
shocks
    ey = 0.5           "demand"
    ei = 0.2
    corr ey, ei = 0.3  prior uniform(-0.9, 0.9)     # estimated as corr_ey_ei
...
regimes
    2009Q1 post: phi_pi = 1.2                  "post-crisis rule"
    2025Q1..2026Q4 peg: rho = 1, phi_pi = 0    # for a while; the rule before it resumes after 2026Q4
    2030Q1 alt: policy: i = 0.9*i[-1] + 0.2*pi + ei
    2032Q1 hawk surprise: phi_pi = 2           # not known until it starts
""")
nk = src.build()
nk.shock_corr, nk.regimes          # {("ey", "ei"): 0.3}, the four Regime objects
nk.solve().solve(data, ("2025Q1", "2035Q4"))   # the path through the regimes
fit = nk.estimate(data)            # regimes inside the sample estimated with (phi_pi@post); later ones for forecasts
fit.forecast(("2025Q1", "2035Q4"))
```

A correlation is a line `corr a, b = r` in `shocks`, with estimation settings after it as for a shock's size; all of
them together must make a valid correlation matrix, and the editor says on which line they stop doing so. A regime
is a line in `regimes`: its start (or `start..end` for a temporary one), optionally a name and `surprise`, a colon,
then parameter values and equations replaced by name (`label: lhs = rhs`), separated by `;`. The editor checks the
periods, their order and overlaps, and every name, where they are typed. Writing the model in pymetrix's syntax
writes both back; IRIS's syntax has the correlations as `corr_ey__ei` parameters, Dynare's as `corr` in the shocks
block, and neither has a place for regimes (the translation's notes say so).

#### IRIS's syntax, and writing a model in another syntax

```python
ModelSource(iris_text, syntax="iris").build()   # a .model file's text: a Template, as read_iris gives
out = src.export("dynare")      # a Translation: the text, its notes, and whether it solves the same
print(out.text)
out.notes                       # what did not carry across: comments, loops, measurement as observed variables...
out.checked, out.difference     # the written text built again and compared: responses and steady state
export_model(templates.new_keynesian(), "iris")   # any template, Dynare model or Model with named parameters
```

The editor reads IRIS's syntax too: blocks such as `!transition_variables` and `!transition_equations`, a
description in quotes before a name, `!!` steady-state parts. **Write as** in the editor writes the model in
pymetrix's syntax, Dynare's, IRIS's or EViews's (below) and opens it in a second editor, with the notes beside it. The text
is written from the model, so comments do not carry across, `!for` loops are written out, Dynare's
estimation settings and commands are left out, and in Dynare measurement equations become equations for
observed variables with their errors as shocks. Reported series are written to IRIS as `!reporting_equations`
(Dynare has no equivalent). Each written text is built and solved again and compared
with the original; a difference larger than 1e-8 is reported in the notes. Equations with comparisons or
`step()` have no equivalent in Dynare or IRIS and are refused, as are the distribution and moving-window functions
other than `normcdf`, `normpdf` and `erf`; estimated equations are written once their
coefficients are named parameters.

#### EViews's syntax: model text and programs

Task page: [Bring an EViews model across, then check and solve it](../src/pymetrix/howto/bring-in-an-eviews-model.md).


```python
src = ModelSource(eviews_text, syntax="eviews")    # model text or a .prg: checked as typed, built into a Template
read_eviews("macro.prg", data=data)                # its "equation eq.ls" specifications fitted to the data first
export_model(templates.gap_model(), "eviews")      # a program: model m, m.append ..., the coefficients' values
read_eviews_xml("frbus_package/mods/model.xml")    # the XML model format of the Fed's FRB/US package
read_eviews_sspace(sspace_text)                    # an EViews state-space object as a StateSpace, where it maps
```

The editor reads an EViews model as its Text view shows it, or as a program builds it:

```
' a small macro model
model macro
macro.append cons = c(1) + c(2)*inc + c(3)*cons(-1)
macro.append dlog(inv) = c(4) + c(5)*dlog(gdp(-1))
macro.append @identity gdp = cons + inv + gov
macro.append @identity inc = gdp - tax
macro.append @add cons cons_a
macro.append @innov inv 0.02
c(1) = 10
c(2) = 0.6
c(3) = 0.2
param c(4) 0.01 c(5) 0.3
```

Names are read in lower case, as EViews treats them. Lags are `x(-1)`, leads `x(+1)` or `x(1)`; `'` starts a comment
and a line ending in ` _` continues. The variable an equation determines is the first series of the current period
on its left (`dlog(inv) = ...` determines `inv`; `y - y_aerr = ...` determines `y`, the add factor moved to the
right). Coefficients `c(1)` and those of vectors declared with `coef(n) beta` become parameters `c_1` and `beta_1`,
with values from `c(1) = ...`, `param`, `scalar`, or `read_eviews(params=...)`; one without a value is an error at
its place. `@identity` marks an identity (no coefficients, no add factor); `@add y y_a` adds the series `y_a` to the
equation for `y` (EViews's intercept shift; `@add(v)` only where `y` is alone on the left); `@innov y sd` gives it a
shock `y_innov` of that size, the template's shocks. In a program, `equation eq.ls cons c inc cons(-1)` is a least-
squares specification (c the intercept, its coefficients c(1), c(2) ... in the order listed), merged with `m.merge
eq` or linked as `:eq`; `read_eviews(text, data=...)` fits it on its `smpl` (or `span=`), and without data it uses the
values given to `c`. Constant series (`series g = 20`) are exogenous values or starting guesses.

**Functions read**

- Arithmetic: `log`, `exp`, `abs`, `sqr` (the root), `@sqrt`, `@inv`
- Differences and growth: `d(x, n, s)`, `dlog(x, n, s)`, `@pch` (a fraction, `x/x(-1) - 1`) and `@pc`
- With the data's frequency (`read_eviews(frequency="Q")`, `wfcreate q`, a dated `smpl`, or the data): `@pchy`,
  `@pcy`, `@pcha` and `@pca`
- Moving windows: `@movav`, `@movsum`, `@movmax`, `@movmin`
- Distributions: `@cnorm`/`@dnorm`/`@qnorm` and the t, chi-squared and F families
- Choices (`@recode`): `@recode(a > b, a, b)` as `max(a, b)` (or `min`); any other `@recode` as
  `(c)*(a) + (1 - (c))*(b)`
- Comparisons in brackets, 1 or 0, as in `(t <= 2004)`

**Made into series from the data's dates** (by `eviews_series(model, data)`)

| EViews | Becomes |
|---|---|
| `@trend(60:1)` | `trend_1960_1` |
| `@trend` | `trend_start` |
| `@seas(2)` | `seas_2` |
| `@elem(x, "2004q4")` | `x_at_2004q4` |
| `@elem(@trend(60:1), "2004q4")`, the book's way of stopping a trend | the number itself (179) |

**Refused, with an error at the line**

- `@max` (a sample's maximum)
- moving variances and standard deviations
- `and`/`or`
- `-a^b` and `a^b^c` (written differently in different languages: give the brackets)
- EViews's programming language (`for`, `if`, `!n`, `%s`, `{%s}`, `subroutine`, `include`)
- estimation methods other than `.ls`

**Ignored, with a note:** workfile, data and display commands (`wfcreate`, `fetch`, `m.solve`, `.append assign`,
series generation).

**Write as → EViews** writes a program:

- the coefficients and scalars
- constant series for exogenous values and guesses
- `model m` and an `m.append` line for each equation (identities as `@identity`, a shock that is the last term added
  to one equation as its `@innov`, `max`/`min` as `@recode`, `pch(x)` as `100*@pch(x)`)

Names EViews would read
differently are renamed (`c` → `c_v`: EViews's coefficient vector), and the notes say what does not carry across:
measurement equations, priors and bounds, regimes, reported series, descriptions, the sizes of other shocks.
`export_model(..., "eviews", form="text")` writes the model's text alone. The subset was confirmed against
J.-L. Brillet's *Structural Econometric Modelling: Methodology and Tools with Applications under EViews* (its model
listings read: the very basic model of chapter 5, the estimated small model of section 6.3.7 and the larger model of
chapter 11, which needs `frequency="Q"` for its `@pchy`) and the Federal Reserve's FRB/US packages; EViews itself
was not run. What neither settles (moving variances, `@add(v)` inside a function, the programming language) stays
refused.

**FRB/US.** `read_eviews_xml` reads the XML model format of the Federal Reserve Board's public FRB/US package
(`mods/model.xml`, as its own `read_xml_model` add-in reads it): each variable's EViews equation through the reader
above, its coefficients (`y_ecd(1)` as `y_ecd_1`, the names of the Fed's Python version), definitions as labels, kinds
and sectors; `mce=True` (or a list of groups) takes the model-consistent-expectations versions. The standard
(VAR-expectations) model has no leads. With tracking add factors from the package's LONGBASE
(`Scenario(adjust=model.add_factors(data, span))`, as EViews's `addinit`), `Model.solve` reproduces the baseline
projection by Newton or Gauss-Seidel, and a scenario's shocks read as deviations from it. The model-consistent version
is solved by `PerfectForesight` over 240 quarters at once. [The FRB/US tutorial](tutorials/frbus.md) runs the Fed's
example programs this way: a funds-rate shock, a federal-purchases shock, a policy-rule switch, and model-consistent
against VAR expectations. The format, equations and data are the Federal Reserve's; the packages are not part of
pymetrix. `read_eviews_sspace` reads an
EViews state-space object (`@signal`, `@state`, `@ename`, `@evar var(e) = beta(3)^2`, `[var = ...]`) as a
`StateSpace`, data in a signal moved to the observed side; regressions in signals (data with estimated coefficients),
covariances of errors and variances of other forms are refused where they are.

In the app: **Model → Import → FRB/US XML file…** and **Model → Import → EViews state-space object…**;
**Model → Solution → Add factors…** computes the tracking add factors over a span and **Model → Solution → Solve model…** takes them under
Scenario (advanced, Add factors), its Equations box taking the model read; **Model → Policy → Optimal control…**
runs `optimal_control` (instruments, loss weights, desired values, the control span, add factors for the baseline).
**Model → Export model…** writes a template, Dynare model or Model in another syntax, with the notes and the check.

#### The equations in algebraic notation, and the solution check

```python
for eq in src.algebraic():      # name, variable, and the equation: yₜ = yₜ₊₁ − (1 / σ) (iₜ − πₜ₊₁) + eyₜ
    print(eq.name, eq.text)
print(src.latex())              # align blocks, each equation tagged with its name, for a paper or slides
found = src.check_solution()    # the steady state, the roots, and a unique stable solution or not
found.verdict                   # "unique", "no stable solution", "indeterminate" or "no steady state"
found.roots_table()             # the roots' moduli: as many stable ones as predetermined variables
```

The editor's **Equations** tab shows the equations as an economist writes them (a click goes to the
equation's line), and **Copy LaTeX** puts them on the clipboard. **Check solution** finds the steady
state and the roots of the model linearised there and says whether the Blanchard-Kahn conditions hold:
too few stable roots means no stable solution (an explosive model), too many means many solutions (often
a policy rule that responds too weakly to inflation). The roots are listed either way, so you can see
how far a root is from the unit circle. When the solution is unique, the Solution tab also draws the impulse
responses (20 periods, one-standard-deviation shocks, correlated shocks orthogonalised as `LinearSolution.irf`
does): choose the shock, and tick the variables (the first six endogenous ones to start with). A model with regimes
shows its base regime's responses, and says so. In code: `ModelSource(text).check_solution().irf(20)`.

### Trending models: steady states with growth, and calibration

```python
ss = model.steady_state(growth=True)          # a balanced growth path: levels and growth per period
ss.growth                                     # e.g. {"l_y": 0.5, "l_y_bar": 0.5}: log output x100, 2% a year
ss.undetermined                               # levels the model does not pin down (only their growth)
model.steady_state(growth=True, fix={"l_y": 460})
sol = model.linearize(ss).solve()             # unit roots allowed, as trending models need
sol.solve(data, ("2025Q1", "2030Q4"), scenario)     # levels follow the trend; plans work as before
model.solve(data, span, scenario, solver=FirstOrder(growth=True))

cal = model.calibrate({"k/y": 10, "c/y": 0.8}, ["beta", "delta"])   # parameters for steady-state targets
cal.values, cal.model, cal.steady, cal.summary()
```

Gap-trend models write levels as logs times 100, so trends are additive: on a balanced
growth path each variable moves by a constant amount each period. The steady state
solves for levels and growth rates together and checks that the path is balanced;
levels of variables with unit roots are reported as undetermined and can be fixed.
Simulations add the trend back, so results are in levels; every model equation holds
on the simulated path. The state-space form and the Kalman filter work along the trend
(`solution.system(...)`, `filter`, `loglike`; states with unit roots start diffuse), so
trending models can be filtered, tuned and estimated (`model.estimate(..., growth=True)`).
Variables in levels that grow by a factor each period: `model.in_logs("y", "k")` (or all)
writes them as `exp(x)`, so their logs grow by `log(1 + g)` on the balanced growth path, as
IRIS's log variables do; levels the model does not pin down stay at their starting values
(`guess=`) or `fix=`. Perfect foresight on a growing path: `PerfectForesight(terminal="growth")`
continues each variable beyond the last period on the balanced growth path, so the end of a
simulation does not bend.

Calibration chooses parameters so the steady state hits targets: any expression of
the variables (a level, a ratio, a spread), one target for each free parameter, with
or without growth. **Model → Estimation → Calibrate model…** in the app.

### Simulation plans: anticipated and unanticipated shocks, exogenize and endogenize

```python
sol = nk.solve()                                   # any first-order solution: a template's, a fitted model's, re above
sol.solve(None, ("2025Q1", "2034Q4"), Scenario(
    set={"ei": {"2026Q1": 0.25}},                  # announced now, happens in 2026Q1: news moves things early
    hold={"i": {"2025Q1": 0.5, "2025Q2": 0.5}},    # hold the policy rate for two quarters (exogenize i) ...
    free=["ei"],                                   # ... with the policy shock (endogenize ei)
    unanticipated=["ey"],                          # surprises, known only when they happen
))
model.solve(data, span, scenario, solver=FirstOrder())   # the same from a Model: linearised at its steady state
```

**`set`, `fix` and `hold`, side by side.** All three put a variable on a path, but they differ in which variable
moves and what gives way:

| | Put on a path | What gives way | Solvers |
|---|---|---|---|
| `set` (and `shift`) | an **exogenous** variable or shock (`set` replaces its path, `shift` adds to it) | nothing: the model responds to the new input | all |
| `fix` | an **endogenous** variable | its own equation, which is dropped for those periods | nonlinear (Newton, Gauss-Seidel, perfect foresight) |
| `hold` | an **endogenous** variable | the exogenous variable or shock named in `free`, which takes whatever values put it on the path; its equation still holds | all (with `free`) |

For example, in a model where consumption `c` depends on income and government spending `g` is exogenous:

```python
Scenario(set={"g": {"2026Q1": 110}})              # spend more in 2026Q1: the model works out c, y, ... given g
Scenario(fix={"c": {"2026Q1": 1.2}})              # c is 1.2 in 2026Q1 whatever its equation says: the equation is dropped
Scenario(hold={"c": {"2026Q1": 1.2}}, free=["g"])  # c is 1.2 in 2026Q1, and g is whatever it takes to get there
```

`fix` asks "what if this equation were wrong in these periods?"; `hold` asks "what would it take to get this
outcome?", and reports the answer in the free variable (the policy path that delivers an inflation target, say).

Shocks and exogenous paths are **anticipated** unless named in `unanticipated`:
announced in the first simulated period and known from then on, as with perfect
foresight. An unanticipated shock is known only in its own period. Each `hold`
is paired, in order, with one `free` shock, which takes the values that put its
variable on the target in the periods given; missing periods are free to move.
An anticipated free shock is an announced policy path; an unanticipated one is
a period-by-period conditioning. Starting values come from `data` in levels (only
variables that appear lagged need them; a fitted model's smoothed variables have
them all), or the steady state when `data` is `None`. Results are a `Solution`
in levels, with the shock paths actually used. `fix=` and `adjust=` need the
nonlinear solvers. In the app: **Model → Solution → Solve model…** with the First order solver and
the Hold, Free and Unanticipated fields; Set, Shift and Hold take `i=0.5` for every
period, `i[2025Q1:2025Q4]=0.5` for a range, or `ey[2025Q1]=-1` for one period.

Checks: unanticipated shocks reproduce impulse responses; announced shocks match
the stacked perfect-foresight solver to machine precision; the shocks that hold a
target, given to the perfect-foresight solver, hit it; unanticipated holds match a
period-by-period closed form.

**Least-norm plans and soft holds.** With more free shocks than holds, or with
`free_sd` or `hold_sd`, a plan is a least-norm conditional forecast (as Waggoner and
Zha's): every free shock is free in each period up to the last held one, and the
plan takes the smallest shocks, in units of `free_sd` (default 1), that meet the holds.
A hold with a standard deviation in `hold_sd` is soft, met more closely the smaller it
is; none, or 0, is exact. First-order solutions only.

```python
sol.solve(None, span, Scenario(hold={"i": {"2025Q1": 0.5, "2025Q2": 0.5}, "y": {"2025Q4": -1.0}},
                               free=["ei", "ey", "epi"], free_sd=nk.shock_sd,      # weighted by the shocks' sizes
                               hold_sd={"y": {"2025Q4": 0.25}}, unanticipated=["ei", "ey", "epi"]))
```

**Ranges.** `hold_lower` and `hold_upper` keep a variable within bounds in the periods
given; the free shocks (least-norm) move only as far as needed, so a range that does not
bind leaves the plan as it was and one that binds puts the variable on its bound. This is
the deterministic counterpart of a VAR's range conditions (which draw from the truncated
distribution). First-order solutions only.

```python
sol.solve(None, span, Scenario(set={"ey": {"2025Q1": -1.0}}, hold_lower={"y": {"2025Q1": -0.2, "2025Q2": -0.2}},
                               free=["ei"]))           # policy cushions the fall in output to 0.2 at most
```

Checks: the shocks equal numpy's weighted minimum-norm and soft solutions on the
responses from separate simulations; square plans give the paired result; a binding range
gives the minimum-norm shocks of its active bound, and a slack one changes nothing.
In the app, Model → Solution → Solve model and Model → Analysis → Forecast from estimated model take `hold_sd`,
`free_sd`, `hold_lower` and `hold_upper` under Advanced.

### Fixing in some periods, missing inputs and convergence by period

```python
sc = Scenario(fix={"c": {"2026Q3": 1.2, "2026Q4": 1.3}}, partial=True)   # c fixed in two quarters, solved after
sol = model.solve(data, ("2026Q3", "2028Q2"), sc)                     # Newton, Gauss-Seidel or PerfectForesight
Scenario(hold={"y": {"2026Q3": 1.5}}, free=["g"], partial=["y"])      # a hold in one quarter: g at its data after
model.missing_inputs(data, ("2026Q3", "2028Q2"), sc)                  # period, equation, input: what the solve lacks
sol.convergence                                                       # by period: iterations, residual, equation, converged
```

A fixed (`fix=`) or held (`hold=`) variable needs a value in every period of the span, unless the scenario says
`partial=True` (every fixed and held variable) or `partial=["c"]` (some). Then in a period with a value (not NaN) the
variable is exogenous at it, its equation dropped (or, held, its free variable solved for); in a period without one,
its equation determines it as usual and a held variable's free partner keeps its data. A fix at the data's values
(`fix={"c": None}`) applies where the data have values. The period-by-period solvers (Newton, Gauss-Seidel, compiled
or interpreted) solve each period's own set of equations, so a fix over two quarters gives what solving those two
quarters fixed and then the rest free gives; a fix covering the whole span gives what it gave without `partial`.
`PerfectForesight` takes partial fixes (in a fixed period the variable's equation in the stacked system is
`x = value`; solved by the interpreted stacked system, slower for a large model) but not partial holds, which it
refuses. A first-order solution holds variables only in the periods their paths give in any case. Optimal control
refuses partial fixes. Model → Solution → Solve model: **Hold only where given** (Advanced settings) applies the holds only where given.

`model.missing_inputs(data, span, scenario)` lists, before solving, each period, equation and input it cannot
evaluate (`x`, `c[-1]`): the exogenous series and the starting values before the span. Endogenous values the solve
determines in the span, and leads past it, are not inputs; the scenario's set paths, fixes (partial ones too), holds
and free variables are applied first. A fixed variable without a value is listed against its equation. `model.check(data,
span)` keeps it as `ModelCheck.missing` (its rows are as before), shown as Missing inputs in the result window.

`Solution.convergence` is a DataFrame by solved period: the solver's `iterations`, the largest absolute `residual`
at the end and the `equation` it belongs to, and `converged`; `converged` and `iterations` on the solution stay the
overall values. Perfect foresight has one row per period with its residuals there and the stacked system's
iterations in each. A period that does not converge stops the solve with a `ModelError` whose `convergence` holds the
periods solved before it and that period, marked `converged=False` (the missing-values error too, its row with no
residual). With draws, the table is the deterministic solution's; the draws that fail are counted in
`simulation.info["failed"]`. A first-order solution has none (`None`). Shown as Convergence in the result window,
and saved with the solution in a project.

### Solver options: convergence test, fallback, line search, Jacobian reuse and blocks

```python
from pymetrix import Fallback, GaussSeidel, Newton

model.solve(data, span, solver=Newton(convergence="step"))          # stop on the scaled step, whatever the units
model.solve(data, span, solver=Newton(line_search=True))            # Armijo backtracking from a far start
model.solve(data, span, solver=Newton(refresh="period"))            # one Jacobian a period, again if it slows
solver = Fallback(GaussSeidel(convergence="step"),                   # a period Gauss-Seidel cannot solve is
                  GaussSeidel(damping=0.5, max_iter=400),            # solved again, from its starting values,
                  Newton(line_search=True, refresh="period"))        # by the next solver
sol = model.solve(data, span, solver=solver, ordering="blocks")      # recursive equations once, iterate on blocks
sol.convergence[["iterations", "test", "solver", "jacobians", "blocks", "recursive"]]
sol.convergence.attrs["blocks"]                                      # the blocks by equation, in solution order
```

Newton and Gauss-Seidel stop by default when the largest absolute residual is below `tol` (`convergence="residual"`),
a test in the equations' units: an equation written a million times larger needs its residual a million times
smaller relative to its terms. `convergence="step"` stops instead when the largest scaled step,
`|x_new - x_old| / (1 + |x_old|)`, is below `tol`, which does not depend on how the equations are scaled (the same
iterations either way); `"both"` asks for both. The step test needs one step past the last that moved, so it can take
one more iteration than the residual's.

`Fallback(a, b, c)` tries `a` on every period and, where it fails, `b` and then `c`, each from the period's starting
values; the periods `a` solves are exactly as `a` alone solves them. `Solution.convergence`'s `solver` column names
the solver that solved each period and `iterations` counts every attempt's; when every solver fails the error
lists each attempt with its worst equation. `Newton(line_search=True)` halves the step (Armijo's sufficient
decrease of the squared residuals) until the residuals fall, where plain Newton would overshoot; near the solution it
takes Newton's full steps. `Newton(refresh="period")` keeps the period's first Jacobian (factorised once) while each
step cuts the largest residual to a quarter or less, and evaluates it again when convergence slows: fewer Jacobian
evaluations (the `jacobians` column) for the same solution.

`ordering="blocks"` splits each period's equations into blocks, the strongly connected components of "this equation
needs that variable in the same period" (with holds, each equation is paired with an unknown by matching first), in
an order where each block needs only those before it. An equation that is a block of its own and linear in its own
variable (identities, fitted equations written for their variable) is solved once, by one evaluation; every other
block is solved by the solver given, alone (a `Fallback` tries its solvers block by block). The solution is the
joint solution; a model whose equations are mostly recursive evaluates far fewer equations. The `residual` column is
then the largest left in the blocks iterated on (the equations solved once hold to rounding), and `blocks` and
`recursive` count the blocks iterated on and the equations solved once. With draws, the blocks give the
deterministic solution; the draws are solved by Newton as before.

These options add the columns `test`, `solver` and `jacobians` (and `blocks`, `recursive`) to
`Solution.convergence`; without them the table, and every number, are as before. In the app: Model → Solution →
Solve model, Advanced settings, Solver settings: **Ordering** and **Fallback** (retry a failed period with damped
Gauss-Seidel, then Newton with a line search) and, under the solver's name, its own settings, shown for the solver
chosen (Newton's Convergence, Line search and Refresh).

Every period-by-period solve also records the seconds each period's solve took, in
`Solution.convergence.attrs["seconds"]` (one a row, by `time.perf_counter` around the solver's call), outside the
table's columns. The task page
[Solve a large backward-looking model](../src/pymetrix/howto/solve-a-large-backward-looking-model.md) says when to use
each option, how they combine, a starting configuration for a model of mostly identities with a few simultaneous blocks, and how to
read the table; `python benchmarks/solve_options.py` times the options on a generated model of 200 equations, or on
your own (`--model`, `--data`, `--span`).

### Stochastic simulation

```python
sol = model.solve(data, ("2025Q1", "2027Q4"), draws=1000, seed=1)   # the fitted equations' errors drawn
sol.quantiles([0.05, 0.5, 0.95]); sol.mean(); sol.sd(); sol.fan(["c", "y"])
model.solve(data, span, draws=1000, errors="bootstrap")             # resampled residuals, a period at a time
model.solve(data, span, draws=1000, coefficients=True)              # parameter uncertainty too
model.solve(data, span, draws=1000, shock_sd={"rule": 0.25})        # an equation's size, or a calibrated one's
nk.solve().solve(None, span, draws=1000, shock_sd=nk.shock_sd)      # a first-order solution: shocks drawn
fit.forecast(("2025Q1", "2027Q4"), draws=1000)                      # an estimated model: its shocks, and observables
```

A backward-looking model draws each fitted equation's error in every period
(normal, with its standard error and the residuals' correlations, or the residuals
resampled), adds it to the equation as an add factor, and solves again: nonlinear
equations are solved exactly in each draw. Fixed variables and targets hold in
every draw. A first-order solution adds the response to shocks drawn in each
period to the deterministic path. The `Solution` is the deterministic one, with
the draws in `sol.simulation`; draws that cannot be solved are dropped and
counted in `sol.simulation.info`. With `coefficients=True` each fitted equation's coefficients are drawn from
their estimated covariance, once per draw; the equations of a system estimated together (SUR, 3SLS, FIML) are drawn
jointly, from the system's covariance with its cross-equation blocks. Equations with ARMA errors enter the model with
their AR terms and, for MA terms, their innovations (`e_<equation>`, zero ahead);
with GARCH variance, each draw follows its own variance path. A sample of residuals given (`errors=` a DataFrame,
periods by equation; a Dataset of them, over its active sample; or `add_factors` over a historical span) is resampled
a period at a time, as the Fed's stochsim.prg draws FRB/US's historical errors; `error_scale={"2026Q2": 0.5}` scales
some periods' errors and `workers=4` solves the draws in four processes. In the app: **Model → Solution → Solve model…**, Stochastic
simulation under Advanced settings (Error draws: The data's residuals, with the residuals, their series and periods,
Error scale and Parallel processes), and **Model → Analysis → Forecast from estimated model…**.

### Solving for each country of a panel

```python
model = Model([cons, inv, gdp], over="country")                          # the same equations for each country
sol = model.solve(panel, ("2025Q1", "2027Q4"))                            # a PanelSolution: every country's solution
sol = model.solve(panel, span, entity_params={"UK": {"cons.y": 0.6}},     # a country's own parameters
                  scenario={"FR": Scenario(set={"g": 120})})              # and its own scenario (others: baseline)
sol.solved(); sol.solution("UK"); sol.solution("UK").simulation           # the panel, one country, its draws
```

Each country is solved on its own series. In the app: **Model → Solution → Solve model…**, the entity axis under Advanced.

#### Linking the countries: foreign variables and world aggregates

```python
trade = Matrix([[0, .6, .4], [.5, 0, .5], [.3, .7, 0]], rows=["DE", "FR", "UK"], cols=["DE", "FR", "UK"])
eq = Equation("y ~ a + b*y[-1] + c*ys + d*ys[-1] + e*oils + g", params=["a", "b", "c", "d", "e"])
model = Model([eq], over="country", params={...},
              links=[Link("ys", "y", trade),                                   # each country's foreign output
                     Link("oils", "oil", {"DE": .4, "FR": .35, "UK": .25})])  # one weighted oil price for all
sol = model.solve(panel, ("2025Q1", "2027Q4"), scenario={"FR": Scenario(shift={"g": 5})})
sol.solved().frame.loc["DE", ["y", "ys"]]        # DE's output responds to FR's spending through trade
sol.rounds                                       # rounds until the links settled
```

A link is a variable each country takes from the others: `ys` for country i is the sum over j of
`trade[i, j] * y[j]`. The weights are a matrix with a row for each country (usually trade shares, zero on the
diagonal), or one set of weights for every country, a world aggregate. Before the span the links are worked out
from the data, so `ys[-1]` is there. Over the span the countries are solved jointly: each with its links as given
paths, then the links worked out again from every country's solution, until they settle. This is the solution of
the whole multi-country model at once. A scenario shifts the variables the links are made from, never the links
themselves. In the app: **Model → Solution → Solve model…**, Advanced → Panel → Links, written `ys = trade @ y`, where `trade` is a
matrix in the session.

With `draws=` (and `seed=`), a backward-looking linked model is simulated stochastically: each country's errors are
drawn as when solved alone (`shock_sd` by equation, seed plus the country's position), and each draw is solved
jointly, so a shock in one country reaches its partners within the draw. `sol.solution("DE").simulation` holds the
draws, links included. Coefficient draws, GARCH errors and first-order solutions are not drawn with links.

## Heterogeneous-agent models (the pymetrix-ha plugin)

Models whose households differ in income and wealth, such as Krusell and Smith's, are in the `pymetrix-ha` plugin
(`pip install "pymetrix[ha]"`, or `pip install -e packages/pymetrix-ha` in a clone; experimental). It wraps sequence-jacobian:

```python
from pymetrix_ha.examples import krusell_smith

ks = krusell_smith()                    # sequence-jacobian's Krusell-Smith notebook, as an HAModel
ss = ks.steady_state()                  # ss.table(): the aggregates, the unknowns found, the targets met
lin = ks.linearize(ss)                  # the general-equilibrium Jacobians G
lin.irf(40).plot()                      # impulse responses, a pymetrix IRF
path = ks.solve(steady=ss)              # the nonlinear transition after a TFP shock, a Solution
```

Your own model is `HAModel(blocks, calibration=..., steady_state=..., equilibrium=..., shocks=...)`, with blocks
written as sequence-jacobian's `@simple` and `@het` functions. The help topic *Heterogeneous-agent models* covers
the method, writing blocks and what is checked.

## Debt sustainability analysis (the pymetrix-fiscal plugin)

The `pymetrix-fiscal` plugin (`pip install -e packages/pymetrix-fiscal` in a clone; experimental) does the
deterministic debt sustainability analysis. It is PyMetrix's implementation of the published guidance (the IMF's Debt
Dynamics Tool manual, the SRDSF and 2013 MAC DSA guidance notes), not an IMF or World Bank product:

```python
from pymetrix_fiscal import DSA, Assumptions, DebtProfile, StressTests, layout

path = layout.example_file()                 # a fictional country in the documented layout (CSV or Excel)
profile = DebtProfile.read(path)             # history: the debt ratio, its composition and its drivers
profile.check()                              # the identity on history: the years it does not explain
dsa = DSA(profile, Assumptions.read(path))   # the file's later years are the assumptions
baseline = dsa.project()                     # a DebtPath
baseline.decomposition("mac2013")            # each year's change by component ("srdsf" too)
dsa.stress(StressTests.ddt2021()).summary()  # the Debt Dynamics Tool's scenarios
```

The Fiscal menu has the same three steps (Debt profile…, Debt sustainability…, Stress tests…). The help topic *Debt
sustainability analysis (pymetrix-fiscal)* covers the identity, the decompositions, the stress tests and the checks.
The plugin's `docs/data-layout.md` lists the layout's columns.

The plugin also gives the cyclically adjusted and structural budget balance, three ways: the IMF's aggregate
elasticities (Fedelino, Ivanova and Horton 2009), elasticities by item that you give, and the European Commission's
semi-elasticity (Mourre, Astarita and Princen 2014). The output gap is a series, or comes from real GDP with potential
output or a trend filter:

```python
from pymetrix import Dataset, Hamilton
from pymetrix_fiscal import cyclically_adjusted_balance

data = Dataset.example("cab_example")        # a simulated budget, by item, with real and nominal GDP
cab = cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", interest="interest",
                                  one_offs="one_offs", real_gdp="real_gdp")    # IMF method; the gap from an HP filter
cab.frame[["gap", "balance", "cyclical", "cab", "structural", "stance"]]
ham = cyclically_adjusted_balance(data, revenue="revenue", expenditure="expenditure", real_gdp="real_gdp",
                                  filter=Hamilton())
eu = cyclically_adjusted_balance(data, method="eu", balance="balance", gap="output_gap", semi_elasticity="ec2014:DE")
```

Fiscal → Cyclically adjusted balance… is the same step; the help topic *Cyclically adjusted and structural balances
(pymetrix-fiscal)* has the formulas, the choice of GDP to divide by, and the checks.

## Inspecting and checking a model

```python
system = model.compile()        # equations, variables by role, parameters, lead and lag structure
system.parameters               # values with status: estimated (named by equation, e.g. cons.y), calibrated, fixed
system.incidence                # where each variable appears: {"c": (-1, 0), ...}
model.check(data, ("2025Q1", "2026Q4"))                 # before solving
model.check(shocks=["ey", "epi", "ei"])                  # forward-looking: steady state and Blanchard-Kahn too
```

Every way of solving a model (simulation, perfect foresight, rational expectations, Dynare import)
works from the compiled model. The check reports, one row each:
- whether every equation contains the variable it determines;
- the recursive and simultaneous blocks;
- parameters without values or outside their bounds;
- the timing of lags, leads and shocks;
- with data and a period, whether the data supply the starting values and exogenous paths. An
  exogenous path a scenario will set is a warning, not an error.

With data and a period, `check.missing` also lists each period, equation and input the solve would lack
(`model.missing_inputs`; `scenario=` to apply one first), and the result window shows it as Missing inputs.

Parameters can be given as a `ParameterSet` with `Param` metadata (bounds, priors, symbols), and
`fix(...)` marks those to hold when a model is estimated. **Model → Check model…** in the app.

## Measurement, state space and template models

```python
from pymetrix import MeasurementMap, templates

nk = templates.new_keynesian()            # also rbc(), gap_model(), qpm(), mvf(); nk.model is an ordinary Model
nk.check(); solution = nk.solve()
m = MeasurementMap(["infl = pi_ss + 4*pi", "rate = r_ss + pi_ss + 4*i", "growth = g + 4*(y - y[-1])"],
                   params={"pi_ss": 2, "r_ss": 1, "g": 2}, errors={"growth": 0.5})
system = solution.system(m, nk.shock_sd)  # or nk.system(): the template's own measurement equations
system.filter(data)                       # the model's variables from the data, in levels, and fitted observables
system.loglike(data)                      # the likelihood
m.apply(solution_paths)                   # model paths in the units of the data
```

Measurement equations link the data to the model in the model's own language. Each has an
observed series on the left (`sources` names the data series if different) and model variables
and their lags on the right, with the map's own parameters. Leads are not allowed: an
observation depends on the present and the past.

For the Kalman filter, measurement equations are linearised at the steady state (exact when they
are linear), and lags in them add lagged copies of the states. The state-space system shows its
measurement, transition and shock matrices and the shock sizes. The likelihood agrees with
statsmodels' Kalman filter.

In the app: **Model → Template model…**, **Model → Analysis → State-space form…** (from a template or a
rational-expectations solution) and **Model → Analysis → Kalman filter…**.

#### From raw data and back, and reported series

```python
m = MeasurementMap(["infl = pi_ss + 4*pi", "rate = r_ss + pi_ss + 4*i", "growth = g + 4*(y - y[-1])"],
                   params={"pi_ss": 2, "r_ss": 1, "g": 2},
                   transforms={"growth": "400*dlog(gdp)", "infl": "400*dlog(cpi)"},   # made from raw levels
                   reported=["gap = 100*y", "real_rate = 4*(i - pi)"],                 # reported, not fitted
                   labels={"gap": "output gap, percent"})
fit = replace(nk, measurement=m).estimate(raw)      # raw: gdp, cpi and rate, as published
fc = fit.forecast(("2025Q1", "2027Q4"))            # growth and infl, gdp and cpi levels, gap and real_rate
fit.smoothed["gap"]                                # the output gap over the history
m.observed(raw); m.reverse(forecast_growth, raw)   # either direction by hand
```

A **transform** says how an observed series is made from raw data, in the same expression language:
`400*dlog(gdp)` for annualised growth, `100*(cpi/cpi[-4] - 1)` for year-on-year inflation,
`400*dlog(gdp/pop)` for per-capita growth (with `sources={"growth": "gdp"}`, the series it is rebuilt
into). The filter and estimation then take the raw data, and forecasts come back as raw series too:
each period beyond the data, the transform is solved for the raw value given its past, so no inverse
needs writing. Every draw of a stochastic forecast is rebuilt the same way, so fan charts of GDP
levels are there.

A **reported** series is a quantity of interest in the model's variables (the output gap, the real
rate, potential output) that is not fitted to data. It is reported with the smoothed history,
forecasts and their draws, with its label and units. In the model text: `growth = g + 4*(y - y[-1])
from 400*dlog(gdp)` in the measurement section, and a `reported` section of `name = expression` entries.

#### The quarterly projection model (QPM)

```python
from pymetrix import Dataset, ForecastRound, Scenario, scenarios, templates

qpm = templates.qpm()                         # Berg, Karam and Laxton (2006), small open economy; open=False: closed
qpm.check(); qpm.steady_state().growth        # a balanced growth path: 100*log GDP grows by g_ss/4 a quarter
data = Dataset.example("sample_open_economy") # obs_l_gdp, obs_l_cpi, obs_rs, obs_l_s and the foreign series
smoothed = qpm.system().filter(data)          # gaps and trends (y_gap, z_gap, rr_bar, g_bar ...) behind the levels
sol = qpm.solve()
baseline = sol.solve(smoothed, ("2025Q1", "2027Q4"))        # the forecast from the filtered state
tight = Scenario(shift={"e_rs": {"2025Q1": 1.0}}, unanticipated=["e_rs"])
c = scenarios(sol, {"baseline": Scenario(), "tighter": tight}, ("2025Q1", "2027Q4"), data=smoothed)
round_ = ForecastRound.from_forecast("2025Q1 QPM", baseline.solved(), ["y_gap", "pi4", "rs", "z_gap"], data=smoothed)
```

The QPM of Berg, Karam and Laxton (2006; IMF Working Papers 06/80 and 06/81), the core of the IMF's forecasting and
policy analysis systems:

- an IS curve (the output gap on its lead and lag, the lagged real interest-rate and real exchange-rate gaps and the
  foreign gap)
- a Phillips curve (year-on-year inflation four quarters ahead and a quarter ago, the lagged gap and the change in
  the real exchange rate)
- uncovered interest parity with partly backward-looking expectations and their equilibrium risk premium
- a policy rule that reacts to expected inflation four quarters ahead and the output gap

The trends (potential output and growth, the equilibrium real rate, the equilibrium real
exchange rate and its trend, the inflation target) have shocks of their own, and a foreign block (gap, inflation,
rate) is autoregressive. Levels are 100 times logs and grow on a balanced growth path (the template's `growth`), so
the filter takes GDP, the CPI and the exchange rate as levels; give raw series with a transform, e.g.
`replace(qpm, measurement=MeasurementMap([...], transforms={"obs_l_gdp": "100*log(gdp)"}))`. The defaults are BKL's
calibration for Canada (their how-to guide's Table 1); the trends' persistence and the shock sizes are pymetrix's
own. The equations, and the two terms added so that a trending real exchange rate stays balanced, are in the help
(*The quarterly projection model*) and the template's docstring. An IRIS file of the model reads back with
`read_iris(path, growth=True)`. **Model → Template model…**, Template: qpm, in the app; the How do I page *Build a
QPM forecast for a small open economy* goes from the data to a policy scenario.

#### Potential output with a multivariate filter (MVF)

```python
from pymetrix import read_iris, templates

mvf = templates.mvf(g_ss=1.8, u_ss=6.5)       # Blagrave et al. (2015), annual: GDP, CPI inflation, unemployment
fit = mvf.estimate(data)                      # obs_l_gdp (100*log real GDP), obs_pi, obs_u; the posterior mode
smoothed = fit.system.filter(data, se=True)   # y_gap and y_gap_se, l_gdp_bar, g_bar, u_bar (the NAIRU) ...
band = (smoothed["y_gap"] - 1.645 * smoothed["y_gap_se"], smoothed["y_gap"] + 1.645 * smoothed["y_gap_se"])
fit.contributions()                           # what GDP, inflation and unemployment each did to the gap
hp = templates.mvf(inflation=False, unemployment=False, theta=0, phi=0,
                   shock_sd={"e_l_gdp_bar": 0, "e_g_bar": 1, "e_y_gap": 10})   # the HP filter, lambda = 10^2 = 100
read_iris(templates.model_file("mvf_annual"), growth=True)                     # the same model as an IRIS file
bands = fit.mcmc(draws=5000, seed=1).smoothed()   # y_gap, y_gap_lo90, y_gap_hi90 ...: parameter uncertainty too
templates.mvf(consensus="both")               # consensus forecasts you supply: obs_growth_c0..c5, obs_pi_c0, obs_pi_c1
q = templates.mvf(variant="quarterly")        # Benes et al. (2010): obs_l_gdp, obs_pi4, obs_u, obs_c; US priors
```

The multivariate filter of Blagrave, Garcia-Saltos, Laxton and Zhang (2015; IMF Working Paper 15/79) estimates
potential output and the output gap from annual real GDP, CPI inflation and the unemployment rate: potential output
with level shocks and a growth rate that returns to `g_ss`, an autoregressive gap, a Phillips curve with next year's
and last year's inflation, and Okun's law around a NAIRU that drifts back to `u_ss`. The gap must explain inflation
and unemployment as well as GDP, which is what moves it away from a univariate filter's. The defaults are the
paper's priors (its Table B1) and calibration (Table B2, advanced economies; `emerging=True` for its emerging-market
shock sizes); `estimate` frees what the paper estimates (`template.estimated`) and keeps the other shock sizes, as
the paper does. `inflation=False` and `unemployment=False` leave blocks out; with both out, `theta=0`, `phi=0` and
no level shock the model is the Hodrick-Prescott filter, its lambda the gap's shock variance over the growth shock's.
`filter(data, se=True)` gives each smoothed variable's standard error at the parameters (`<variable>_se`);
`Posterior.smoothed()` adds parameter uncertainty, pooling the smoother's distributions at posterior draws into
bands named as fan charts take them. `consensus=` adds the paper's equations 10-11: consensus forecasts of growth
and inflation as observations of what the model expects, each with an estimated error, from series you supply
(they are proprietary; pymetrix neither ships nor downloads them). `variant="quarterly"` is the quarterly model of
Benes et al. (2010; IMF Working Paper 10/285): core inflation, dynamic Okun's law, capacity utilisation, a NAIRU with
hysteresis that moves potential output through the labour share, and their steady-state prior on potential growth
(`ss_prior_sd`), with their priors for the United States; `expectations=True` observes long-term inflation
expectations from a series you supply. **Model → Template model…**, Template: mvf or mvf_quarterly, in the app; the
help topic *Potential output with a multivariate filter* has the equations and where pymetrix departs from the papers.

#### Monetary policy rule benchmarks

```python
from pymetrix import Dataset, policy_rules, templates

rules = policy_rules(data, rate="ffr", inflation="core_pce4", unemployment="ur", long_run_unemployment=4.2,
                     neutral_rate=0.75)                       # the Monetary Policy Report's rules, unemployment-gap form
rules.summary()                                               # the last quarter: each rule, the deviation, the range
rules.plot()                                                  # the actual rate, each rule and the shaded range
rules.to_frame()                                              # by period: the rate, each rule, low, median, high
filtered = templates.qpm().system().filter(Dataset.example("sample_open_economy"))
qpm_rules = policy_rules(filtered, rate="rs", inflation="pi4", gap="y_gap", inflation_target="pi_tar",
                         neutral_rate="rr_bar", custom={"smoothed": {"inflation": 2.0, "gap": 0.5, "smoothing": 0.5}})
```

The prescriptions of the simple rules central banks consult, as the Federal Reserve's Monetary Policy Report
publishes them: Taylor (1993), r* + pi + 0.5(pi - pi*) + 0.5 gap; the balanced approach, with 1.0 on the gap; the
adjusted Taylor (1993) rule, held at the effective lower bound (0.125) until the accommodation the bound denied is
made up; the inertial rule, 0.85 of last quarter's rate and 0.15 of the balanced approach; and the first-difference
rule, last quarter's rate moved by 0.5 of the inflation gap and half the change in the output gap over the year (with
the unemployment rate, less its change). `custom=` adds rules of your own. Slack is the output `gap`, or the
`unemployment` rate and its longer-run level, turned into a gap as 2(u* - u), the Report's Okun factor. Inflation is
four-quarter inflation (the Fed uses core PCE); the target and the neutral real rate are numbers or series. Each
period's prescription takes the conditions of the time as given, with last quarter's actual rate. The result has the
`range` across the rules, the `deviations` of the actual rate from each, the `inputs` and each rule's formula and
source; `vintages=` (tables from `read_vintages`) gives real-time prescriptions, from the data as first published.
From a QPM, the filtered `y_gap`, `rr_bar` and `pi_tar` are the inputs. **Model → Policy → Policy rule benchmarks…**
in the app; the help topic *Monetary policy rule benchmarks* has the formulas and their sources.

### Estimating a linearised model

```python
from pymetrix.estimation.priors import Beta, Gamma, InvGamma, Normal

fit = nk.estimate(data)                                    # every calibrated parameter and shock size, by maximum likelihood
fit = nk.estimate(data, estimate=["rho", "sd_ei"], span=("1990Q1", None))
fit = nk.estimate(data, estimate=["kappa", "rho"], priors={"kappa": Gamma(0.1, 0.05), "rho": Normal(0.8, 0.1)})  # posterior mode
fit = model.estimate(data, measurement, shocks=["ey", "epi", "ei"])                     # any model, with a measurement map
fit = nk.estimate(data, estimate=["kappa", "rho"], priors=priors, starts=8, seed=1)     # from 8 points: is there another mode?
fit = nk.estimate(data, cov="none")                                                    # the mode only: no Hessian, no standard errors

fit.summary()                      # estimates, standard errors, priors, bounds; log likelihood, AIC, BIC
fit.params, fit.parameters         # the estimates with their covariance; every parameter with its status
fit.shock_sd, fit.solution, fit.system, fit.smoothed, fit.provenance
```

At each trial value the model takes the new parameter values (`model.with_parameters(values)`,
which reuses its compiled equations rather than building it again), its steady state is found,
and it is linearised, solved and filtered. Values with no steady state or no unique stable solution are ruled out. Free by
default: calibrated parameters and shock sizes (`sd_<shock>`). Measurement-error sizes
(`sd_<series>`) are free only if named. Fixed parameters (`ParameterSet.fix`) and coefficients
fitted equation by equation are held. Bounds come from each `Param` (or `bounds=`). Priors
come from `Param.prior` or `priors=`; with any prior, the estimate is the posterior mode.
Standard errors come from the inverse Hessian; a parameter at a bound gets none.

**A model that carries its estimation set-up.** Each parameter, shock size and measurement error can
carry its prior, bounds, starting value, description, symbol and whether it is fixed, so `estimate()`
needs nothing more:

```python
model = Model(eqs, params={...}, roles=..., specs=[
    Param("rho", prior=Beta(0.7, 0.1), bounds=(0, 1), label="policy smoothing", symbol="ρ"),
    Param("kappa", fixed=True),                         # held at its value
    Param("sd_ey", prior=InvGamma1(0.5, 2), start=0.4), # a shock's size
    Param("phi_y", transform="log")])                   # positive: bounds (0, inf)
fit = replace(nk, model=model).estimate(data)            # the free parameters, priors and bounds from the specs
model.spec("rho"); model.parameters.table()             # the metadata, and a table with priors and descriptions
```

The same can be written in a model's text (`rho = 0.8  bounds 0 1  prior beta(0.7, 0.1)  symbol ρ
"policy smoothing"`; on a shock, the settings are for its size) and is read from Dynare files: `$\rho$`
names, `long_name` descriptions and `estimated_params`. Explicit `priors=`, `bounds=` and `estimate=`
still take precedence.

The optimiser is BFGS on transforms of the parameters that keep them within their bounds (a full
quasi-Newton picture of the curvature, like Dynare's csminwel), settled by L-BFGS-B. Medium-sized
models can have more than one mode: Smets and Wouters (2007) has one 0.54 log points below the
best (a persistent risk-premium shock with little habit, against a short-lived one with strong
habit), which a limited-memory optimiser reached from the file's starting values. `starts=n`
optimises from the starting values and from `n - 1` draws from the priors (within the bounds,
where the model solves), keeps the best, and says in the summary how many reached it and where
the others stopped; each start's origin and result are in `fit.provenance.method["starts"]`.
When the first start takes more than a few seconds, the others run in parallel processes
(`workers=` sets how many). In the app:
**Model → Estimation → Estimate model…** (priors can be typed there, e.g. `kappa=Gamma(0.3, 0.1); rho=Beta(0.8, 0.1)`).

### The posterior: Metropolis-Hastings, marginal likelihood, identification

```python
fit = nk.estimate(data, estimate=["kappa", "rho", "sd_ei"],
                  priors={"kappa": Gamma(0.3, 0.1), "rho": Beta(0.8, 0.1), "sd_ei": InvGamma(0.2, 0.1)})
post = fit.mcmc(draws=20000, chains=2, seed=1)     # random-walk Metropolis-Hastings from the mode; chains run in parallel
post.summary()                  # mode, mean, median, HPD intervals, R-hat, effective draws, acceptance
post.marginal_likelihood()      # log marginal data density (modified harmonic mean); post.laplace() at the mode
post.irf(20).plot()             # impulse responses: posterior median and 90% band
post.forecast(("2025Q1", "2027Q4"), draws=500).fan()   # forecasts with parameter and shock uncertainty
post.forecast(("2025Q1", "2027Q4"), draws=500, shocks=False)   # parameter uncertainty alone
post.plot(); post.trace()       # prior and posterior densities; the chains
post["kappa"], post.to_frame()  # the draws
post = fit.smc(particles=2000, seed=1)   # sequential Monte Carlo: from the prior, any number of modes; the same Posterior
post = fit.mcmc(draws=1000, chains=2, seed=1, sampler="nuts")   # the No-U-Turn sampler; burn = its warmup
post.marginal_likelihood()      # from the same run (method="mhm": the harmonic mean of its draws)
fit.identification().summary()  # Iskrev: can the data's moments tell the parameters apart?
nk.identification(["kappa", "rho"])          # the same before any data: at the calibration (or at=)
fit.identification(elasticity=True).pairwise # each parameter's closeness to the one most like it
```

As in Dynare, every estimated parameter needs a prior; priors are given by mean and standard
deviation (`InvGamma1` is Dynare's `inv_gamma_pdf` for standard deviations, `InvGamma`/`InvGamma2`
its `inv_gamma2_pdf`). Each parameter is kept where its prior is positive. The proposal is normal with the inverse Hessian at the mode, its scale tuned during
burn-in (as many draws again as are kept) towards an acceptance rate of about 0.3. Each chain
starts from an overdispersed point near the mode. R-hat near 1 and large effective sample
sizes suggest the chains have converged; compare models by their log marginal data densities.

Sequential Monte Carlo (Herbst and Schorfheide, as Dynare 6's) starts from particles drawn from the
prior and moves them to the posterior through the likelihood raised to rising powers: each step keeps
the weights' effective sample size near `ess_fraction` of the particles (half by default; a higher share
means more, smaller steps; called `target=` before 0.1.0a14), resamples when it
falls below half, and moves the particles by `steps` Metropolis-Hastings steps. It needs no mode to
start from and finds posteriors with several modes or long ridges, and its marginal data density
comes from the same run. Its effective sample size is the particles', at the end; there is one
"chain", so no R-hat. **Model → Estimation → Sequential Monte Carlo…** in the app.

The No-U-Turn sampler (`sampler="nuts"`; Hoffman and Gelman, as Stan runs it) moves along the posterior by its
gradient, on the parameters mapped off their bounds (logistic between two, log above one), and a draw takes
2^depth leapfrog steps (the summary reports the mean tree depth). The gradient is analytic: the steady state, the
linearised equations, the solution, the measurement equations, the shocks' covariance and the Kalman filter are
differentiated exactly (`pymetrix.models.kalman_score`; the filter in reverse mode), at the cost of about two
log posteriors on a small model and three to six on Smets and Wouters (2007), however many parameters there are. Where that does not apply (known-date regimes, the OccBin filter, DSGE-VARs, diffuse starts, growth
models), or with `gradient="numerical"`, it is by central differences, 2k + 1 solutions of the model a step for k
parameters. The same gradient drives the posterior mode's BFGS search, and the Hessian behind the standard errors
is the difference of exact gradients (`gradient=` in `estimate` too); `fit.gradient()` shows it at the estimates
or elsewhere (`at={...}`), with `method="numerical"` for comparison. Timings on the New Keynesian template are in
the validation notes. Its burn-in is Stan's warmup (step size by dual averaging towards `target_accept`,
0.8, and the mass matrix in windows); `metric="dense"` (the default) adapts the posterior's whole covariance from the
inverse Hessian at the mode, so linearly correlated parameters cost about what independent ones do, `metric="diag"` only their
variances, and `metric="mode"` keeps the inverse Hessian and tunes the step size alone (then a burn-in of 150 can do;
good when the posterior is near Gaussian, poor when it is not). Divergent transitions are counted and noted, and a point where the
model cannot be solved stops a trajectory. Its chains run at once in other processes as Metropolis-Hastings chains do
(`workers=`, by default when the run is long enough), with the same draws as one after another. **Model →
Estimation → Metropolis-Hastings…** with sampler NUTS in the app.

Which sampler? A gradient costs two to six log posteriors (the filter is differentiated backwards, once for all
parameters), and a NUTS draw takes 2^depth of them, against one log posterior a Metropolis-Hastings draw. With numba
installed (`pip install "pymetrix[fast]"`) the filter's loops run compiled, which roughly halves both on small models.
Measured (validation notes, one chain): on the New Keynesian template (7 parameters) NUTS with its dense metric gives
2.5 times Metropolis-Hastings's smallest effective draws a second (10.5 against 4.1; 16 with `metric="mode"`), and on
Smets and Wouters (36 parameters) about four times (0.023 against 0.005), with posterior means that agree with
Dynare's long run where an equal-time Metropolis-Hastings chain's do not. Try NUTS first for a model whose gradient
is analytic, with several chains on several cores (`workers=`); keep Metropolis-Hastings where the gradient is by
differences (regimes, OccBin, diffuse starts), and compare `post.summary()`'s effective draws per second of run time
before long runs.

Identification needs no data: `Template.identification` and `Model.identification(measurement, params,
shocks=, shock_sd=)` test at the calibration, as fitting and testing at the same point would. Collinearity
is each parameter's multiple correlation with all the others, near one for most parameters of a large
model; `pairwise` says which single parameter each is most like, and how much (the |cosine| of their
effects, as Dynare reports). `elasticity=True` measures each moment's change relative to its size, so
the largest variances do not make every pair look alike. `pymetrix.models.bayes.moments(system, lags)`
is the moments vector the test differentiates.
Each chain has its own random stream from `seed`, and long runs put each chain in its own process
(`workers=` sets how many at once; `workers=1` runs them here, one after another): the draws are the
same either way. Halfway through burn-in each chain's proposal takes the shape of its own
draws so far (`adapt=False` turns this off): on a long curved ridge, such as Smets-Wouters'
risk-premium shock against habit, the curvature at the mode is a poor guide. The summary
names any parameter whose chains disagree (R-hat above 1.1).

A posterior with several modes needs more than a random walk: one scaled to one mode rarely
crosses to another far away. Estimate with several starts, and the sampler jumps between the
modes they found:

```python
fit = sw.estimate(starts=8, seed=1)              # the starts' ends are in fit.provenance.method["starts"]; about half an hour
post = fit.mcmc(draws=40000, chains=4, seed=1)   # jumps between the distinct modes found
post = fit.mcmc(draws=40000, chains=4, modes=[other])   # or give other modes: {name: value} for every estimated parameter
```

The modes jumped between are the starts' ends within 5 of the best log posterior, highest first;
lower ones hold little of the posterior. On 5% of steps (`jump=`) the sampler proposes moving the
draw by the difference between two of the modes. The reverse move is as likely, so the draws keep each mode's share of the posterior
exactly; chains start around the modes in turn, and the summary reports the jumps accepted.
`modes=False` turns jumps off. Smets and Wouters (2007) is such a posterior: two modes of almost
equal height, with the risk-premium shock's persistence at 0.14 or 0.82. Dynare finds the same
two, and without jumps the chains cross only about once in 10,000 draws. Each draw starts the model's solution from the previous draw's (a few cheap
iterations instead of the generalised Schur form), with Blanchard-Kahn checked on the result and QZ
as the fallback.
Identification uses the observables' means and autocovariances: a parameter that moves no
moment, or moves them only as others do, is flagged. In the app: **Model → Estimation → Metropolis-Hastings…**
and **Model → Analysis → Identification…**.

### Parameter sweeps and scenario lists

```python
s = sweep(nk, {"phi_pi": [1.2, 1.5, 2.0], "kappa": [0.05, 0.1]}, "irf", periods=20)  # every combination
s.table("y", "ei", horizon=4); s.plot("y", "ei"); s[{"phi_pi": 1.5, "kappa": 0.1}]
sweep(nk, {"sd_ei": [0.1, 0.2]}, "moments").table("i")                          # shock sizes too
sweep(nk, {"phi_pi": [1.2, 2.0], "kappa": [0.05, 0.1]}, "steady_state", grid="zip")  # pairwise
c = scenarios(fit, {"baseline": Scenario(), "tight": tight}, ("2025Q1", "2027Q4"))
c.table("y"); c.difference("tight", "baseline"); c.plot(["y", "pi"])
compare_solutions(baseline=sol1, tight=sol2)                                      # already solved
c.impact(["y", "pi"], at="average")      # a scenario per row: its departure from the baseline ("end", "peak", a period)
c.plot(["y", "pi"], deviations=True)     # each scenario less the baseline
c.with_baseline("tight")                 # the same scenarios, compared with another
c = c.with_loss({"pi": 1, "ygap": 0.5}, desired={"pi": 2}, discount=0.99)   # a loss to rank them by
c.losses()                               # each scenario's loss, by variable, and less the baseline's
Report.from_template("policy_brief", {"Monetary policy options": c}).save("brief.docx")
```

A sweep runs a template (or a Dynare or IRIS model) once per set of parameter values and
computes impulse responses, moments, variance decompositions, steady states, solutions or
anything a function returns; a run that fails is listed with its error and the others are
kept. `scenarios` solves an estimated model or a solution under each scenario. Both take
`workers=n` to run in parallel processes, which pays when each run takes a while. In the
app: **Model → Scenarios → Parameter sweep…** and **Model → Scenarios → Compare scenarios…**.

**A scenario set** is the scenarios against one baseline: the scenario named in `baseline=` (Compare scenarios'
Baseline), else one named "baseline", else the first. Its window has the scenarios with the baseline marked, an
**Impact** table (each scenario less the baseline, on average over the periods solved, a scenario per row and a
variable per column), the paths, the paths **Less the baseline**, a table per variable and each scenario less the
baseline period by period. **A loss** ranks the scenarios: `with_loss(loss, desired, discount)` (Compare scenarios'
Loss, Desired values and Discount) sets, as optimal control's, the sum over the periods solved and the variables
weighted of discount^t × weight × (value − desired)², and `losses()` (the window's **Loss** tab) gives each scenario's,
split by variable, and less the baseline's: negative is better than the baseline. The `policy_brief` report template
puts the scenarios, the Impact table, the loss (when one is set) and both graphs in a report.

### Forecasts, decompositions, moments and tunes

```python
fit.forecast(("2025Q1", "2026Q4"))                         # from the Kalman-smoothed state; observed series in data units
fit.forecast(span, Scenario(hold={"i": {"2025Q1": 0.0}}, free=["ei"]))  # with a simulation plan
fit.forecast(span, data=newer, tunes={"y": {"2024Q4": -1.0}})              # judgement imposed in the filter
fit.system.filter(data, tunes={"y_gap": {"2024Q4": -1.0}})                 # the filter with tunes
fit.system.filter(data, tunes={"y_gap": {"2024Q4": (-1.0, 0.25)}})         # a soft tune: value, standard deviation
fit.system.filter(data, shocks=True)                                       # the smoothed shocks as extra columns
fit.decompose().plot(["y", "pi"])                           # each shock's contribution to the filtered history
fit.contributions(horizon=8).plot(["y"])                    # each observed series' contribution, history and forecast
fit.moments().summary(); fit.moments().table(); fit.fevd(20).table("y")   # theoretical moments, variance decompositions
solution.moments(shock_sd); solution.fevd(20, shock_sd); solution.decompose(paths)
solution.decompose(paths, start="presample")               # the first row is x(-1): its shocks count as the shocks'
```

In the app: **Model → Analysis → Shock decomposition…** (`fit.decompose`, with the start and, advanced, OccBin)
and **Model → Analysis → Data contributions…** (an estimated model, or a state-space form or template with the data
to filter). **Model → Analysis → Kalman filter…** filters a state-space form or an estimated model; both dialogs take
tunes (`g_bar[2024Q4]=3.1`) and their standard deviations (`g_bar=0.3`, or by period).

A tune is an exact observation of a model variable in a period: the filter makes
everything else consistent with it. With a standard deviation (or `tune_sd=`) it is
soft: an observation with that error, in its own period only, met more closely the
smaller the standard deviation. `shocks=True` adds the smoothed shocks e(t) of
x(t) = P x(t-1) + Q e(t), from the smoothed state disturbances, so the shocks need not
be carried as states. Where a variable is known only up to a constant
(output observed only through its growth), a tune sets that constant. The shock
decomposition recovers the shocks from the smoothed path and adds up to it exactly,
with a column for the starting point. Moments solve the Lyapunov equation of the
solution, as Dynare's `stoch_simul` reports them; models with unit roots have none
(use `fevd` by horizon).

Weak identification is common: in the New Keynesian template, the slope of the Phillips curve
and the Taylor-rule response to inflation trade off against each other in 100 years of
quarterly data. Fix them, give them priors, or check the standard errors before trusting the
estimates.

## Panel data tools

```python
data.pivot("region", "time", "infl", agg=["mean", "count"], margins=True)   # pandas pivot_table
data.wide("gdp")                       # gdp_AUS, gdp_NZL, ...: time series per country
sheet.long(entity="country", name="gdp")   # a column per country -> a panel
data.entity("WSM"); data.cross_section("2020Q1")
data.coverage("gdp"); data.balance(keep="periods"); data.complete()
data.describe_panel("gdp")             # overall, between and within variation
data.derive(gap="y - mean(y, time)", dev="demean(y, country)", w="share(gdp, time)")
data.derive(high="kmeans(y, 3, country) == 3")   # each country's highest of three k-means clusters
data.add_from(weo, "gdp")              # another dataset's series: annual GDP in each quarter, by country code
```

Panels are long pandas frames with a MultiIndex (entity, time); `data.frame` gives
the frame itself for any pandas operation. Group-wise functions (`mean`, `sum`, `sd`,
`min`, `max`, `median`, `count`, `demean`, `share`, `rank`) take an axis or a
category series to group by, as `mean(y, country)` or `mean(y, by=country)`, and
work in expressions, derived series and regressors. `max` and `min` group only
with `by=`: `max(a, b)` is the larger of two values, period by period.
`kmeans(y, k, country)` is each value's cluster among its group's values, from 1
(the lowest centre) to k (the highest): one-dimensional k-means, the best of ten
seeded starts, so the same each time. `add_from` (**Data → Panel → Add series from another
dataset…**) brings another dataset's series in, matched by entity code and period;
a lower-frequency series (annual GDP) is repeated in each period it covers. **Data → Panel → Pivot table…, Panel to wide…, Wide to panel…, One entity or
period…, Balance panel…, Panel statistics…** in the app.

## Selections and loops

A selection is an ordered set of series names, chosen like the column selectors
of R's tidyselect, polars and Julia; templates use `{s}` for the series name.

```python
s = data.series("c", "i", "g")                # or data.series("*_cycle"), data.series(units="USD bn")
data = data.derive(**s.formulas("d{s}", "dlog({s})"))
fits = s.fit("d{s} ~ d{s}[-1] + dlog(y)", data, method=OLS(cov="hac"))
fits.coefficients()                           # side by side; rows line up as d{s}[-1]
adf = s.test(data, "adf", lags=4)             # one table of statistics and p-values
for name in s:                                # or an ordinary Python loop
    show(data[name].describe())
```

Results are a `Results` collection (by series, dict-like) with `coefficients()`,
`stats()`, `tests()` and `failures()` (with `errors="collect"`). The menus have
**Data → Select series**, **Data → Calculate series** (For each),
**Estimate → Equation for each selected series** and **Test → Test each
selected series**. (`data.group(...)` still works, as an older name.)

## Your own estimators and solvers

NumPy, pandas and SciPy are ready in the Immediate and Code windows as `np`,
`pd` and `sp` (scripts get the import lines when they use them), and arrays and
tables made there open as tables in the app. `pymetrix.toolkit` has the
building blocks pymetrix's own estimators use:

```python
from pymetrix import toolkit

d = toolkit.design("c ~ y + c[-1]", data)        # y, X, names, rows used (lags, fe(), missing values done)
beta, u = toolkit.least_squares(d.y, d.X)
V = toolkit.covariance("hac", d.X, u, d.df_resid)  # classic, white, hac, Cluster(...)
fit = toolkit.result(eq, data, d, method, beta, V, u)   # a FittedEquation with statistics and provenance
```

Also `arrays`, `sandwich`, `hessian`, `gradient`, `fit_stats`, the Kalman filter
and smoother, and the solver interface (`PeriodSystem`). An estimator is a
frozen dataclass of settings with `estimate(eq, data, ...)`; a solver has
`solve_period(system)`. After `toolkit.register("methods", ...)` (or
`"solvers"`) it appears in the dialogs and works in scripts, projects, loops
over selections and `Results` tables. See `examples/custom_estimator.py` (ridge
regression) and `examples/custom_solver.py` (damped Newton);
`pymetrix.testing.check_entry` checks yours.

## Programs

A pymetrix program is an ordinary Python file starting `from pymetrix import *`.
It runs anywhere: the command line, VS Code, Jupyter, or the app's Code window.
In the Code window each top-level statement is a step in the history (a loop
or a function definition is one step), and a run stops at the first failing
statement, which is highlighted. `show(obj)` opens a result's window in the
app, displays it in a notebook, and prints it in a terminal; it stays quiet
while a project is reopened or results are recomputed.

## Workspaces: the app arranged for each stage of the work

The bar under the menus picks a workspace: **All** · **Explore** · **Estimate** · **Model** · **Forecast** ·
**Report** (Ctrl+1 to Ctrl+6, or **View → Workspace**). Each shows the menus, panels and shortcuts of one stage
and hides the rest; the row under it holds that stage's most used commands. Shortcuts of the app itself (Undo,
Redo, Save, Open, Find anything...) work in every workspace, whichever menus it shows.

| Workspace | Menus (with File, Edit, Data, View, Calculate, Help) | Panels | Shortcuts |
|---|---|---|---|
| All | every menu | as you arrange them | none |
| Explore | Test | Objects, History | Load data, Spreadsheet, Plot series, Check data, Select series, Run test, Correlogram, Seasonal adjustment, Filter |
| Estimate | Estimate, Test | Objects, History, Problems | Equation, VAR, Local projections, Run test, Coefficient plot, Forecast |
| Model | Model | Objects, History, Problems | Define equation, Template model, Check, Solve, Estimate model, Parameter sweep, Compare scenarios |
| Forecast | Forecast, Estimate | Objects, History | Make forecast, Make round, Adjust round, Save round, Compare rounds, Conditional forecast, Combine forecasts, Backtest |
| Report | none more | Objects, Report, History | Export report, Plot series, Save result, Export data, Save chart, Export script |

- **A lens, not a gate.** Work rarely runs in a line (a data revision sends you back, forecasting draws on
  estimation, reporting goes on throughout), so switching is instant, the session stays as it is, everything is
  still one search away (**Find anything**, Ctrl+K, reaches hidden menus too) and **All** shows the whole app.
- **Code alongside.** **Code** (Ctrl+\`) adds the Script, Immediate and Problems panels to any workspace.
- **Each workspace keeps its arrangement.** Move or close panels in a workspace and it is that way when you come
  back; **View → Reset layout** sets the current one as it first shows. The workspace you were in, and Code, are
  remembered for the next session.
- **The window in front stands out.** Its title bar is in your theme's accent colour, with a thin frame of the same
  colour, and the other windows' titles are greyed; the panel you are typing in has an accent line along its top.
  The app takes its colours from the system's light or dark theme: errors red, warnings amber, successes green,
  links blue and secondary text grey, each chosen to read clearly (a contrast of at least 4.5:1) on that theme.
- **An icon for each kind of object.** Rows of the Objects panel, the windows' title bars (and their tabs in tabbed
  view) and the objects in **Find anything** carry a small icon of what the object is: a dataset (a cylinder), a
  series (a line on axes), an equation or fitted equation (points and a line), a system or VAR result (three linked
  nodes), a model, its solution or scenarios (a cube), a forecast (a line opening into a fan), a figure (bars), a
  report (a page), a test result (a tick), a table or matrix (a grid), and anything else (a diamond). The shapes
  differ, not only the colours, and the colours follow the light or dark theme. Plugins' objects show the diamond
  unless they derive from one of pymetrix's own kinds.

## Views of a result

A result window lists its views down its left side: a fitted equation's thirteen (Summary, Graph, Coefficients,
Residuals, Diagnostics, Provenance, Fields...) all in view, each name in full, under the headings **Summary**,
**Tables**, **Graphs**, **Diagnostics** and **Provenance** (a window of a few views lists them without headings; a
single view, such as a figure, fills the window). Click a view, or move with Up and Down in the list (Ctrl+PgDown and
Ctrl+PgUp from anywhere in the window). The view you pick is the one the next window of that kind of result opens on,
and a window keeps its view when its result is recalculated. Copy summary, Next ▸ and Add to report sit above the view.

## Next: from a result to the next stage

The stages connect through their results. Each result window (and a dataset's) has **Next ▸** in its corner: the
steps that usually follow, each opening its dialog with the result filled in.

| A window of | Next |
|---|---|
| a dataset | Plot series, Check data, Select series, Seasonal adjustment, Test each series, Estimate an equation |
| a fitted equation | Test, Coefficient plot, Forecast, Backtest, Solve as a model |
| a VAR (or VECM) | Impulse responses, Variance decomposition, Historical decomposition, Test, Forecast, Conditional forecast, Backtest |
| an equation | Check, Solve, Rational expectations |
| a model template, Dynare model | Estimate model, State-space form, Parameter sweep |
| an estimated model | Data contributions, Identification, Metropolis-Hastings |
| a state-space system | Kalman filter |
| a solution | Make a forecast round, Compare scenarios |
| a forecast round | Adjust round, Fan chart, Save round |

In a stage's workspace, choosing a step moves to that step's workspace (a forecast from Estimate goes to
Forecast); in All, the app stays as it is. The steps are recorded as the dialogs record them.

## The report outline: collect as you go

Reports are put together throughout the work, not only at the end. **Add to report** is under every figure and
every table, and in the corner of every result window (its summary and graph); each adds an item to the **report
outline**, from any workspace. The **Report** panel (shown in the Report workspace) lists the outline:

- **Up** and **Down** order it; **Remove** takes an item out; **Heading…** and **Text…** add headings and paragraphs;
  double-click an item to give it a caption or change its text.
- **Export…** opens **Export report** on the outline: Word, HTML, Markdown or Excel, with a title, a theme and the
  appendix of where the numbers come from. The export is the recorded step, and its code writes every item out, so
  the report can be written again without the app:

```python
report = Report('Consumption')
report.heading('Results', 2)
report.add(fit, caption='Consumption fit', sections=['Graph'])
report.text('Consumption follows income.')
report.save('consumption.docx')
```

Putting the outline together is not recorded; the outline is saved with the project. In code:
`session.add_to_report("fit", "Graph")`, `add_report_heading`, `add_report_text`, `move_report_item`,
`remove_report_item`.

## Long steps, the start page and the stage bar's badges

- **Long steps run in the background.** A step started from a dialog runs while the window stays live: other
  windows can be read and moved. After a moment the status bar shows how far it is, what it is doing and
  **Cancel**. MCMC chains, bootstrap bands, backtests, sweeps and rolling windows stop at their next check when
  cancelled, and nothing is recorded: the results the step had already made or replaced are taken back with their
  versions, so the session, the saved project and the script keep the last step that finished (a step that fails
  does the same, and stays in the History as failed). A computation without checks finishes. While a step runs, another cannot be
  started and the Immediate window waits, so the session never changes under it. In code, a long computation reports
  with `pymetrix.progress.report(fraction, message)`.
- **The start page** of an empty session keeps **Load a data file…**, **Open a project…** and **Help contents** at
  the top, then asks *What would you like to do?*: a tour of seven tasks (Forecast, Data, Estimation, Nowcasting,
  Models, Reproducibility and Demos). Each shows a title, a line on what the task is, a small preview of its result
  (packaged with the app, so it works offline) and two actions that open what the app already has: a demo project,
  the task's How do I page in the help window beside it, or a dialog. **Demos** lists every demo project with an
  **Open** button, under a readable title (its id, as code opens it, in small text); a demo whose plugin is not installed (the modelling demos need `pymetrix-macro`) is shown
  disabled, saying so, and the Models task then offers the model guide first. Click a task, use the arrow keys in
  the row of tasks, or **Previous** and **Next**; the tour never moves on its own. The preview fades in briefly,
  or changes at once with **Reduce motion** in **Edit → Preferences…**. On a wide workspace the preview sits beside the
  task; on a narrow one or with a large font it goes below, with no sideways scrolling. An action that is
  cancelled or fails leaves the start page open; opening a demo or a project replaces it. Where the
  `pymetrix-assistant` plugin is installed and no course turns it off, **Ask Assistant about this task** opens its
  **Ask** tab with a suggested question to edit and send: nothing is sent until you choose **Ask**. **More ways to
  start** has **Load example data…**, the recent projects and (with the Assistant) **Connect an external agent…**,
  which opens its **Connect** tab with connections still off. **Help → Start here** opens the start page again at
  any time, over an open project, without changing it. It opens centred in the workspace's free area, never under a
  panel, and keeps fitting it as panels change until you move it; run from a checkout of the repository, its
  **Chart gallery** link opens `examples/gallery/chart_gallery.ipynb`. **Drop a file on the window** to open it: a `.pymx` project
  opens; a data file (CSV, Excel, Parquet, Stata, SPSS, JSON) opens **Load data** with it filled in.
- **Badges on the stage bar** count each stage's results that are out of date or not computed, after a data
  revision for instance: "Estimate · 2". Their names are in the tooltip, All counts them all, and choosing a stage
  with a badge opens the Problems panel, which lists them; **Calculate → Recalculate** brings them up to date.
- **While a step runs**, its dialog waits: OK does nothing more, and Cancel, Esc or closing it stops the step (as the
  status bar's Cancel does). If Cancel stops the automatic recalculation after a step rather than the step itself,
  the step is kept and the dialog says the results after it are out of date. A step with no point at which to stop
  finishes anyway, and the dialog says it was recorded. Dropping several files opens one; the
  status bar says how many were left. Cancel stops model estimation, state-space fits and optimal-rule searches
  within one evaluation of the likelihood or loss, seasonal adjustment between series, and a long Kalman filter.

## Autosave and recovery

While a session has unsaved changes, the app writes a copy of it every 2 minutes to `recovery` in `~/.pymetrix`, as
an ordinary project file; the session itself is not saved, renamed or marked as saved. If pymetrix stops without
closing (a crash, a power cut), the next start offers the copy back: it opens with its original file name, marked
unsaved, until you save it. Saving, closing normally or opening another project deletes the copy. **Autosave for
recovery** in **Edit → Preferences…** turns it off and on. A copy is never written over the project itself, and it remembers which
revision of the project the session had: recovered work saves over the project only if nobody has saved it since;
otherwise Save says the workfile changed on disk and offers to save a copy (see [Projects](#projects)).

## Report a problem

**Help → Report a problem…** makes a report file for the maintainers,
to email to **feedback@pymetrix.org**. pymetrix sends nothing: the dialog saves a zip
(`pymetrix-report-YYYYMMDD-HHMMSS.zip`, in Downloads unless you choose another folder), opens your email program on a
message to that address with the subject (`[pymetrix report] <version> <title>`), your description and the versions
filled in, and asks you to attach the file, since an email link cannot attach one. **Save only** just saves it, and
**Show in folder** finds it.

What goes in is your choice, part by part, and the dialog lists every file, with the text ones readable, before
anything is saved:

| Part | Ticked to start with | Files |
|---|---|---|
| Screenshots of pymetrix's own windows (never the rest of the screen; they may show numbers from your data) | yes | `screenshots/*.png` |
| The session's script and its recent steps, with their status, warnings and errors | yes | `session.py`, `history.json` |
| Versions: pymetrix and its build, plugins, Python, NumPy, pandas, SciPy, statsmodels, PySide6, the operating system, Qt and the screens | yes | in `report.json` |
| The data (the datasets' values), with its size shown | **no** | `data/*.parquet` |
| The project file, as saved, with its size shown | **no** | `project.pymx` |
| Usage summary: how often you used each command (below); no data, names or paths | **no** | `usage.json` |

Every report also has `README.md` (what it is and how to reproduce the problem) and `report.json` (your title,
description and steps, the time, the versions, which parts were included, and the traceback if there was one); the
steps are always listed in `history.json`, by dialog and what they made, with their code only when the script is
included. In every text part your home folder becomes `~` and your login name `<user>`. A project whose assistant
setting (`pymetrix.disclosure`) lets only metadata leave the computer keeps its code, data, project file and
screenshots out of a report; the usage summary holds no data, so it may still go in when ticked, and `report.json`
(`included_notes`) says so.

When pymetrix hits an error it did not expect, it offers the dialog with the traceback filled in (`crash.txt`); a
failed step's message has a **Report a problem…** button for such errors. A hard crash (Python itself stopping) is
written to `crashes` in `~/.pymetrix` and offered at the next start, once.

From code, the same file:

```python
import pymetrix

path = pymetrix.report_problem(session, "The forecast chart is empty after Re-run",
                               title="Empty forecast chart", include={"script", "environment"})
# include adds "data" or "project" only when named; error=exc adds a traceback; path= a folder or a .zip
```

It is not a step of the session and is not recorded. The address is `pymetrix.feedback.FEEDBACK_ADDRESS`.

### Usage summary

The app keeps a count, on this computer only, of how you use it, so that a reviewer can show the maintainers which
commands they used and which failed. For each command and dialog, by its stable ID (`pymetrix:fit_equation`, a
recorded call's `pymetrix:equation.fit`, a plugin's own), it counts the runs, the successes, the failures by the
error's **type** only (`SpecificationError`, `KeyError`), the cancellations, and the total and longest time in
seconds. It also counts the sessions and their interface (app or Python), the pymetrix versions and plugins (names
and versions), the first and last day used (dates only, no times), the data frequencies used (`Q`, `M`), the kinds of
window opened (`Dataset`, `FittedEquation`), and how often steps were undone and projects opened and saved.

It **never** records names of series, datasets, objects, columns or files, values, formulas or equations, paths,
error messages, or anything typed. Nothing is sent: the counts stay in `usage.json` in the pymetrix folder
(`~/.pymetrix`, or the folder `PYMETRIX_HOME` names) and leave the computer only if you tick **Usage summary** in a
problem report and email that report yourself; the report's preview shows the whole file first.

**Help → Usage summary…** shows the counts as a table, with the totals; **Clear** forgets them, and **Count usage**
switches counting off or on (kept with the app's settings for the next start). Counting is on in the app unless
switched off, and off in Python, scripts, notebooks and the MCP server unless asked for:

```python
import pymetrix

pymetrix.count_usage(True)     # count in this Python process too; count_usage(False) stops
pymetrix.usage_summary()       # the counts, as a dict
pymetrix.clear_usage()         # forget them
```

None of these is a step of the session. The environment variable `PYMETRIX_USAGE=0` keeps the app from counting as
well (and `PYMETRIX_USAGE=1` counts in Python from the start). Counts are written at most every 30 seconds and when
pymetrix closes, atomically and merged with what other pymetrix windows wrote; if the file cannot be written,
counting stops quietly for that run and your work carries on.

## Checking for a newer version

Once a day, when it opens, the app asks pypi.org whether a newer pymetrix, or a newer release of an installed plugin
(a package named `pymetrix-...`), is out. It asks in the background, so the app never waits for it, and keeps the
answer for the rest of the day. Nothing about you is sent: only the plain request for each package's page
(`https://pypi.org/pypi/pymetrix/json`), with no identifier. If PyPI cannot be reached, nothing is said. The first
time it runs, a line at the top of the window says what it contacts and how to switch it off.

When there is a newer version, a bar at the top of the workspace names it and the version you have, with any plugin
that has a newer release too:

- **What's new** shows that version's release notes (its section of the changelog, from the release on GitHub).
- **Install and restart** closes the app (asking about unsaved work first, as on closing), runs
  `python -m pip install --upgrade pymetrix==<new> pymetrix-<plugin>==<new>` with the Python the app runs on, and
  starts the app again with the project that was open. On Windows a window shows pip's output. If pip does not
  complete, the app starts as it was and the bar shows the error, with **Details…** and **Copy command**.
- In a clone of the repository installed with `pip install -e`, the button is **Pull the latest code**: `git pull
  --ff-only` on the checked-out branch, as `pymetrix-gui --latest` does, then `pip install -e` again for a package
  whose `pyproject.toml` the pull changed.
- In a conda environment, a folder your account cannot write to, or an install the app does not recognise, nothing is
  run: **How to update…** shows the command, with **Copy command**.
- **Not now** hides the bar; that version is not mentioned again, a newer one is.

**Help → Check for updates…** asks at once, whatever was kept, and says what it found: up to date, a newer version
(shown in the bar), or why PyPI could not be asked. To stop the check on opening, untick **Check for a newer version
on opening** in **Edit → Preferences…**, or set the environment variable `PYMETRIX_NO_UPDATE_CHECK=1` (for a
classroom or a locked-down computer); Help → Check for updates… still works.

## Help in the dialogs

**Load data** shows the file's first rows and what they suggest: the column of periods and their frequency (years,
quarters like 2001Q1, months, dates and their spacing) and, for a panel or cross section, the column that
identifies the units. The guesses go into the fields that are still empty; a field you set yourself is never
changed. **Estimate → Equation…** looks at the dependent variable and suggests a likelihood that suits it: logit or
probit for 0/1, Poisson or negative binomial for counts, ordered models for a few ranked values, Tobit for a
pile-up at the lowest value. **Use it** sets the method and family; nothing changes without it.

Each field is labelled in words (**Exogenous series**, **Error distribution**, **Replications**); its tooltip, and its
label's, ends with the Python argument it sets (*Python: exog=*), so a script can be written from the dialog. Fixed
choices show their names (**FM-OLS (fully modified)**, **Drop rows with missing values**) while the step records the
code (`method='fmols'`, `missing='drop'`); each choice's tooltip gives it. Settings most steps leave alone sit in one
collapsed section at the bottom of every dialog, **▸ Advanced settings**, with the advanced settings of a chosen
method or test (Method settings, Test settings) under it too. A dialog shows the essentials: the data or object it
acts on, the formula, variables or series, the method, the sample (Start and End) and the name of the result.
Tolerances, iteration limits, optimisers, starting values, seeds and draw counts, rarer covariance variants, display
and precision options and plugins' tuning go in the section. A setting the step cannot run without is never there.
The section opens by itself when a reopened step changed one of its settings or one holds a value that is not valid;
while closed, its header counts the settings changed from their defaults (**▸ Advanced settings (2 changed)**). It
has an access key of its own, a hidden field's access key opens it and goes to the field, and whether you left it
open is remembered for each dialog (it starts closed). Help pages list every field, the advanced ones marked so.

## Terms used in pymetrix

The app uses one word for each idea, in menus, dialogs, results and help. Scripts keep the argument names of the
Python API (`fit`, `span=`, `exog=`): each field's tooltip gives its argument, e.g. *Python: exog=*.

| Term | Meaning | Not |
|---|---|---|
| **series** | A column of data: one variable observed over periods (and, in a panel, over entities). Dialogs say Series for the columns they use. | variable (for a column of data) |
| **variable** | A model's variable: endogenous (explained by the model's equations) or exogenous (given to it). A model's variables are usually filled from series of the same name. | series (for a model's variables) |
| **dataset** | A table of series with its time (and entity) axes, metadata and active sample. Fields that pick one are labelled Data. | data table, frame |
| **sample** | The active window of a dataset: the periods (and entities, or a condition on the rows) that estimation, tests and graphs use unless a step says otherwise. Data → Sample → Set active sample… sets it. | span, range |
| **Start and End** | The first and last period a step uses; left empty, the sample's first and last. | first and last, from and to |
| **period** | One date of a time series: 2020Q1, 2024-03. Time series have periods; cross-sections have rows. | row (for a time series), observation date |
| **estimate** | Fit a model to data: the Estimate menu, Model → Estimation → Estimate model…. Code calls it fit. | fit (in the app) |
| **estimated model** | The result of estimating: a fitted equation, VAR, VECM, BVAR... Fields that pick one are labelled Estimated model, Estimated VAR or Estimated equation. | fit, source, result (as labels) |
| **horizon** | How many periods ahead: of a forecast, of impulse responses, of a decomposition. | periods, steps (for steps ahead) |
| **draws** | Simulations from a Bayesian posterior (or a model's random errors). | reps |
| **replications** | Bootstrap or Monte Carlo repetitions, for standard errors, bands and p-values. | reps, draws (for a bootstrap) |
| **seed** | The number that starts the random-number generator: the same seed gives the same draws. |  |
| **step** | One thing done in the session (a dialog run, a command typed), recorded in History, undone by Undo and written to the session's script. | action |
| **command** | A menu item and its dialog: Estimate → Equation… is a command; running it records a step. | dialog (in lists of them) |
| **Advanced settings** | Settings most steps leave at their defaults: in every dialog, a collapsed section at the bottom of the form, opened with ▸ Advanced settings. | Advanced tab |
| **judgement** | A forecaster's adjustment to a model's forecast, recorded with its reason (Forecast → Adjust round…). |  |

Spelling is British (normalise, colour, annualise), as in the rest of the documentation. Labels are in sentence case,
with units in brackets where they help: Expiry (years), Width (inches).

In the app: **Help → Help contents**, *Terms used in pymetrix*.

## Undo and Redo

**Edit → Undo** (Ctrl+Z) takes back the last step made from a dialog: the objects are as they were before it (a
replaced result comes back, a new one goes), and the step leaves the History and the script, with any recalculation
it caused. It can go back 20 steps. Undo refuses, and says why, once objects have changed since the step, by typed
code or by hand, since that work would be lost, and after Clean up history or a freeze; typed code and opening a
project start afresh. If a spreadsheet of a dataset Undo takes away has edits not applied, it asks first. In a text field, the
spreadsheet or a Code window, Ctrl+Z undoes typing there while there is typing to undo. In code, `session.undo()` does the same.

**Edit → Redo** (Ctrl+Y or Ctrl+Shift+Z, and the platform's own Redo keys) runs the step undone again, as it was
recorded, with the recalculation after it; the menu names it ("Redo fig = figure_of(fig).restyle(…)"). Several
steps undone are redone in order, last undone first. A new step clears what can be redone once it is recorded; a
step that is cancelled, or fails, changes nothing and leaves Redo as it was (a failed step stays in the History,
greyed, and the redone step follows it). Redo refuses, and says why, once objects have changed since the Undo. In code, `session.redo()`. Plugins that observe the session
(the lab book) hear of a step redone as of any step run. Edits to a figure, from its Edit… dialogs or made on the
figure itself (dragging a note, deleting a band), are steps like any other, so Undo and Redo take them back and make
them again; there is no separate undo inside a figure window.

## Keyboard shortcuts

**Help → Keyboard shortcuts** lists every shortcut: the menus' (read from the menus themselves, so the list is always
current), the workspaces' (Ctrl+1 to Ctrl+6, Ctrl+\` for Code), and those of dialogs and panels (F1 for a dialog's
help, Enter and Esc in the spreadsheet's edit line, Ctrl+F in Code windows). Type in its box to narrow the list.

In a dialog, Alt and the underlined letter of a field's label goes to that field (each dialog's letters are its
own, none of them OK's, Cancel's or Help's). A formula is checked as you type: a mistake shows in red under the field
and OK waits for it; a name the data do not have shows in grey, with the nearest name.

## Find anything (Ctrl+K)

**View → Find anything…** (Ctrl+K) is one search box over the whole app: every menu item (shown with its
place, "Data → Transform → Seasonal adjustment…"), the workspace's objects and the help pages. Type a few letters
of any words ("seas adj", "var lag", "gdp") and press Enter, or choose another with the arrows. It opens what the
menu would; nothing more is recorded.

It knows EViews', IRIS's and Dynare's names too: `genr` offers **Calculate series… (EViews: genr)**, `smpl` **Set active sample…**, `ls` **Equation…**, `sstate` **Check model…**, `stoch_simul` **Rational expectations…** and
`estimated_params` **Estimate model…**. They come after whatever pymetrix's own names match, so they never push
those down. The names come from the tables of the help pages **Coming from EViews** and **Coming from MATLAB/IRIS
and Dynare** (`pymetrix.coming_from`), so the palette and the pages agree.

## Large Parquet files: reading part of one

A dataset lives in memory, so a Parquet file too large to read whole is read in part. Look first, from the metadata
only, then read the columns and rows needed:

```python
from pymetrix.io import scan

print(scan("trade.parquet"))     # rows, row groups, files; each column's type, min, max and missing values
trade = Dataset.read("trade.parquet", columns=["exports", "imports"],
                     where="reporter in ['DEU', 'FRA'] and exports > 0", span=("2000", "2019"),
                     time="year", entity=["reporter", "partner"], freq="Y")
trade.meta.extra["loads"][-1]["selection"]   # what was read: filter pushed down, rows and row groups read of those in the file
Dataset.read("trade_by_year/", where="year >= '2015'", time="year", entity="reporter", freq="Y")  # a partitioned folder
```

pyarrow reads only the columns named (and the time, entity and condition columns), and skips the partition folders
and row groups whose statistics rule the condition out: comparisons with values, `in [...]`, and order comparisons
with a period or date on the time axis are pushed down; arithmetic, functions, `not` and comparisons of two columns
are applied after reading. The whole condition is then applied exactly as `select(where=...)` applies it, so the
result is the same as reading everything and selecting. In the app, **File → Load data…** on a Parquet file larger than
100 MB shows **Part of a large file**: the columns to tick, **Rows where**, **From** and **To**. A project keeps the
data as read, so a selection is saved, not the file; untick **Keep a copy in the project** (`embed=False`) to keep
only the file's path and fingerprint: opening the project reads the file again and refuses if it has changed
(`load_project(path, changed_data="read")` reads it as it is). Help topic: **Large Parquet data**.

**Confidential rows.** Microdata whose rows name outlets, households or enterprises can be marked:
`quotes = quotes.mark_confidential()` (`quotes.confidential` is then true; the mark is kept in Parquet files and
projects). A result made from such data still records how many rows it used and dropped, and why
(`provenance.dropped_rows["by_reason"]`), its sample and the data's fingerprint, but never which rows: no row list, no
runs of rows, no presample, and the units' labels written as `[withheld]` in its warnings and messages. Its Provenance
tab says "rows counted, not named", and an AI assistant is told the object is confidential and sent no row, nor the
code of a step that used it. Aggregates made for publication are not confidential: `mark_confidential(False)`.

## Large datasets: working sets and searchable lists

A dataset with hundreds or thousands of series makes every list of series long. Two things keep the app manageable:

- **A working set.** Right-click a dataset in the workspace → **Working set…**, and give names and patterns
  (`gdp_*, cpi*, u`) or a selection (**Data → Select series…**; or right-click the selection → **Use as working
  set…**). Every dialog's series lists, the spreadsheet and the dataset's window then show only those series, and
  say so ("150 of 2,140 series (working set: gdp_*)"); **Show all** in a list, or **Working set only** in the
  spreadsheet, shows every series for a moment. **Clear working set** goes back to all of them. A series already
  ticked stays ticked when it is outside the working set.
- **Search in every series list.** Type in **Filter series…** to see only the series that match; **Ticked only**
  shows what is chosen; the count says how many are ticked. A list choosing one series narrows as you type.

- **The series browser.** A dataset window's **Variables** tab lists its series with their label, units, source,
  first and last observation, observations and gaps. Filter it by any of those, sort by any column, pick series
  (Ctrl- or Shift-click), then **Plot…**, **Edit in spreadsheet** (only those series shown), **New selection…**
  or **Use as working set**, from the buttons or a right-click.

A working set is a view, not a step: commands still record the series they use by name, so scripts run the same
with or without it. It is saved with the project. In code: `session.set_working_set("data", "gdp_*")`. A dataset
of more than 300 series without one suggests it in its window's header.

## Spreadsheet editor

**Data → Spreadsheet editor…** (Ctrl+E), or right-click a dataset → **Edit as
spreadsheet**. Periods are rows and series columns; for panels, choose an
entity or show all rows. Type values or paste blocks from Excel (thousands
separators and NA are understood), with Undo/Redo. The **edit line** above the
table names the selected cell (entity, period and series: "Entity B · 2024Q1 · x")
and shows its value in full: type
a new value there, then **✓** (or Enter, which also moves down a row) to accept
it or **✗** (or Esc) to put the old one back; empty means missing. A value too
large or infinite (`1e309`, `inf`) is refused. A derived
series' cell is shown but not editable. Enter only stages an edit: edits stay
pending, with derived series already showing their effect, until **Apply 3 edits**
(at the end of the edit line, beside **Discard pending edits**; Ctrl+Enter, which
also takes a value still in the edit line) records them as one step. A paste that
does not all fit (past the last row or column, into a derived series) lists what
it would skip first, with **Cancel** to change nothing; a copy of separate blocks
of cells (series that are not next to each other) is refused, as in Excel:

```python
data = data.edit({'c': {'2020Q1': 1.2, '2020Q2': None}})   # panels: {('FRA', '2020Q1'): ...}
data = data.rename(i='inv')                                 # recipes that use i follow
data = data.drop('x')
data = data.with_info('c', units='USD bn', measure='flow')
data = data.freeze('share')                                 # derived -> plain, so it can be edited
```

Shading shows pending edits, cells edited earlier (flagged `edited`, saved with
the data), derived series (read-only) and other flagged observations. An edit
keeps the series' vintage, because a vintage is a release date. New series
come from a formula, fixed or kept updated (**Data → Calculate series…** in
the menus). If the dataset changes elsewhere while edits are pending, the
editor says so and Apply puts the edits on the new version.

**Right-click in the spreadsheet.** On the cells: **Copy**, **Paste**, **Fill down** (each column's first selected
value into the cells selected below it) and **Clear (make missing)**, each one change for Undo and pending until
Apply. Then, for the selected series (or the cell's, when the right-click is outside the selection): **Plot…**,
**Describe…** (descriptive statistics), **New series from it…** (Calculate series, a formula for each), **Keep … as a
new dataset…**, **Rename…**, **Remove**, **Freeze** for a derived series, and **Series info**. A right-click on a
series' heading offers the same for that series (or the columns selected with it), and **Copy the column**.

## History, Immediate and Code windows

Task page: [Run a script in the app](../src/pymetrix/howto/run-a-script-in-the-app.md).


- **Immediate** (bottom panel) is a Jupyter console sharing the session's
  objects: dialog results are there to use, and objects made there appear in
  the Objects panel. It needs `pip install "pymetrix[qt]"` (qtconsole).
- **Code windows** (File → New script, New script from session, Open script)
  edit `.py` files. They offer syntax colouring, line numbers, auto-indent,
  Tab/Shift+Tab block indent, Ctrl+/ to comment, bracket matching, and find
  and replace. Completion (Ctrl+Space or `.`) and signature hints come from
  Jedi and see the live objects, so `fit.` offers `params`. pyflakes marks
  problems as you type. F5 runs the script and F9 the selection or current
  line, through the Immediate window; a failing line is highlighted.
- **Dialogs** mark with * the fields a step needs; OK waits until they are
  filled, and the line above the buttons says which are missing. A field that
  picks a result (an estimated model, a dataset) says when there is none yet, with
  a button to the dialog that makes one. When a step fails, the message is titled
  after its dialog, says what went wrong and what to try, and keeps the technical
  text under **Show Details…**; the dialog stays open to correct.
- **History** lists every step, from dialogs and code alike, with failed steps
  in red. A dialog's read from a file or a data service that fails (a file not
  there, a connector that refuses) is not kept: it made nothing and would only
  fail again, and its message says that nothing was added to History. Select steps to copy their code (Ctrl+C, imports included), send them
  to the Immediate or Code window, drag them, re-run them, or reopen a step's
  dialog filled in as it was. It shows From (the dialog; its tooltip gives the
  menu path, the step's number and time), Code and Made; right-click the header
  to show the step number (#) and Time columns too.

- **Objects** has a filter box (**View → Find object…**, Ctrl+Shift+F): type part
  of a name, a type (`fitted`, `round`) or a status (`out of date`). Right-click
  an object for **Show the step in History** and **Copy the step's code**.
- **Problems** (next to Script and Immediate) lists what needs attention:
  out-of-date or uncomputed results, steps that failed or used out-of-date
  results, and results' own warnings.
  Right-click a line for what it is about: a step's **Show the step in History**,
  **Open its dialog, filled in…** (to correct and run it again) and **Copy its code**;
  an out-of-date result's **Open**, **Recalculate** and **Recalculate everything out of
  date**; a plugin's **Plugins…**; and **Copy the problem**. A double-click does the first.
- **Right-click elsewhere.** In the **Report** panel: edit an entry's caption or words,
  open its result, move it (up, down, to the top or the end), add a heading or a
  paragraph after it, remove it. In a **Code** window, besides cut, copy and paste:
  **Run this line** (or the selection), **Run the whole script**, **Comment or
  uncomment**, **Find…** and **Help on "name"** for the name under the mouse (its
  documentation, from the session's live objects). In the **Script** panel: **Copy the
  whole script** and **Open in a Code window**. In the **Lab book** panel, on an entry:
  **Add a note on entry N…** (the note records the entry's number), **Copy the entry**
  and **Copy its full record (JSON)**. On a window's title bar, or its tab in tabbed
  view: **Copy the window as an image**, **Add to the report**, **Close the other
  windows**, **Tile** and **Cascade**. The Immediate window keeps its console's own menu.
- The **status bar** shows the dataset in focus (series, frequency), its sample,
  the selected object and whether the last step worked.
- A dataset window shows a one-line summary above its views: series, frequency,
  periods, sample, series kept up to date and with a source, missing values. Its
  **Variables** tab is the data dictionary, sources and vintages included.
- **View → Zoom in / Zoom out / Actual size** (Ctrl+= or Ctrl++, Ctrl+-, Ctrl+0)
  enlarges the active window only (tables, figures, the spreadsheet, Code
  windows), for projectors and screen sharing; menus and panels keep their size.
  Zoom is view state: it is never saved in projects.
- **View → Text size** (Smaller, Normal, Larger, Largest) sets the size of all the
  app's text at once: menus, dialogs, panels, tables, help, the Code windows, the
  Immediate window, the charts on screen and the objects' icons. Normal is your system's font; the
  others are 85%, 115% and 130% of it. The change applies at once and is kept for
  next time. Zoom works on top of it, window by window. Saved and copied figures
  keep their own sizes whatever the text size, so a report looks the same on every
  machine. The text size has no keyboard shortcut (the zoom has Ctrl+=, Ctrl+- and
  Ctrl+0).
- **File → Examples → Open demo project…** lists the demos, each with what it shows and the windows it opens (Up and Down
  move, Enter or a click opens one), and opens a session with the demo's steps already
  run (`forecast_round`, Lab 3; `consumption`, Lecture 1; `forecast_comparison`, rival forecasts of US inflation
  backtested and compared (Diebold-Mariano, Clark-West, a combination, density tests), the forecasting course pack in
  miniature, with an [instructor's walkthrough](teaching-forecasting.md); `nk_estimation`, a New
  Keynesian model estimated on US data (how strongly has the Fed responded to
  inflation?) with its posterior, identification and data contributions; `policy_and_nonlinear`, the lower bound, optimal policy, the best
  simple rule, a sweep and second order; `capital_inflows`, surges and sudden stops
  of capital flows to 56 emerging markets on the IMF's balance of payments;
  `debt_sustainability`, the pymetrix-fiscal plugin's debt sustainability analysis
  and cyclically adjusted balances for Brazil, India, Italy, Japan and South Africa
  on the IMF's World Economic Outlook; `treasury_curve`, the pymetrix-finance plugin's
  yield-curve tools on US Treasury yields since 1982 (how unusual was the inversion of
  2022-25?): the spread beside the NBER's recessions, Nelson-Siegel factors and a
  dynamic Nelson-Siegel forecast; `gdp_nowcast`, a real-time nowcast of US GDP
  on FRED's and ALFRED's data), with its history and script, and its
  headline results open (the round's fan chart, the dynamic consumption function,
  the posterior, the zero-lower-bound episode, the surge heatmap, the debt paths,
  the Treasury spread, the nowcast's backtest),
  as the status bar says. A plugin's demo says when the plugin is missing
  ("Requires the fiscal plugin.", "Requires the finance plugin.") and how to install it. In code:
  `pymetrix.demo("forecast_round")`. The window title names the demo; **File → Examples →
  Reload demo project** opens it again as it first was, after trying things in
  it; its steps are in Script, and **File → Export → Script…** saves them as a
  Python file. Each demo's script is tested in a fresh Python process with no
  display: it reproduces the session's results and loads no Qt or plotting
  library.

Everything typed is recorded, so the script and projects replay sessions that
mix dialogs and code. Cells in IPython-only syntax (`%timeit`, `x?`) are
recorded but appear in the script as comments.

**Out-of-date results.** Each step records which objects it read and wrote.
When an input changes, results built on it are marked **out of date** in the
Objects panel, with the reason (for example "c in data has changed"), and
**Recompute** re-runs the steps that made them. For datasets the check is per
series: dialog steps record the series they use, so a fit of `c ~ y` goes out
of date when `c` or `y` changes, but not when another series changes or one is
added. A forecast reads the series its fit uses (a single equation's series, a
VAR's variables and exogenous terms, an ARIMA's series and regressors), so the
forecast of `w ~ x` is not out of date when `y` changes; forecasts of other models
count every series. (Typed code is checked against every series of the dataset.) A series
changes when any value moves, two values swapped between dates included, or its
metadata changes in a way that can change results (its release lag, flow or
stock...), but not its label or description. The series a row condition reads
count as used, and an active sample changes when the rows it selects change.
Steps that use a whole dataset (Check data, Data as of, Convert frequency) also
go out of date when a series is added. In code: `session.stale()` and
`session.recompute()`; `session.recompute(["forecast"])` brings one result up to
date together with the out-of-date results it depends on.

**Calculation, as in a spreadsheet.** The **Calculate** menu sets the mode:
**Manual** (the default) marks results out of date when their inputs change, and
**Recalculate** (F9) brings them up to date in dependency order; **Automatic**
recomputes them after every step. Right-click a result to **Freeze** it: it is then
never recomputed, even when its inputs change (it shows as "frozen; inputs changed"),
until you unfreeze it. **Clean up history…** removes dead ends: steps whose results
were later replaced or deleted and that nothing current uses. In code:
`session.set_mode("automatic")`, `session.freeze("fit")`, `session.dead_ends()`,
`session.prune()`. A step that uses results that are out of date, frozen while their
inputs changed, or not computed says so: the app warns after it runs, the step records it
(`record.cautions`), and a report made from them prints it at the top. Results computed
from a frozen result whose inputs have changed, directly or through others, say so too
("Forecast fa uses frozen fit a, whose inputs have changed"), on the step that made them,
in Problems and in reports; `session.frozen_inputs()` lists them.

## Projects

Task page: [Save, reopen and share a project, and replay its script](../src/pymetrix/howto/save-and-share-a-project.md).


**File → Save project** writes one `.pymx` file: the data the session started
from (embedded, with metadata), the command history, and the Python script.
**File → Open project** restores the data and replays the commands, rebuilding
every result exactly. In code: `save_project(session, "work.pymx")` and
`load_project("work.pymx")` from `pymetrix.commands`.

Saving never silently replaces someone else's save. A session remembers which revision of its file it opened or last
saved (the SHA-256 of the file's bytes). File → Save project checks, under a short lock on the file (a
`.work.pymx.lock` file beside it while the check and the replacement run, on Windows, macOS and Linux alike), that the
file is still that revision. If another window, process or person saved it meanwhile, the save is refused and the
file is left as it was: "This workfile changed on disk. Save your changes to a copy or reopen the latest version."
**Save a copy…** saves your changes to another file, which the window then works on; **Reopen the latest version…**
opens the file as it is now, after the usual question about unsaved changes. In code, `save_project` raises
`ProjectChangedOnDisk` (from `pymetrix.errors`) and keeps the session's unsaved changes; save to another path, open
the file again, or pass `overwrite=True` to replace it regardless, losing what was saved there since. Nothing is
merged. A new project, Save as to another file, a file deleted since it was opened, and autosave copies save without
the check.

A model imported from a file (Model → Import Dynare file…, Import IRIS file…, or `read_mod` and `read_iris` in
code) is kept the same way: the project holds a copy of the `.mod` or `.model` file, and of every file it
`@#include`s, with its original path and SHA-256, and opening reads the model from the copy. The project opens where
the files are missing or have moved, and gives the same model if they have been edited since: then the step says the
file has changed and the copy was used (a warning, and a caution in History), and **File → Refresh data…**
(`session.refresh("nk")`) reads the file as it is now.

Vintages read from a real-time database (Data → Real-time data → Vintages from ALFRED…, `read_vintages`, and the
`philly://`, `ecb-rtd://`, `ons-rt://` and other addresses) are kept too: the project holds the vintage table as the
step read it, and opening restores it without asking the database. The project opens offline, and gives the same
revision analysis and real-time backtest after the database has published new vintages or revised old ones.
**File → Refresh data…** (`session.refresh("gdp")`) reads the database again for the vintages published since. A
script exported with its inputs (File → Export → Script with its inputs…) gets the same copy,
`inputs/vintages/gdp.json`, which its step reads with `VintageTable.read`, so it too runs offline with the project's
vintages (`VintageTable.write(path)` writes such a file from any table).
Projects saved before 0.1.0a32 keep no such copy: opening reads the database again, and where it cannot be reached
the step is listed as not computed, with a note naming the host, until you compute it.

Opening does only the work needed. Dead ends stay in the history and the script but
are not run. Results of slow steps (two seconds or more, such as Metropolis-Hastings
or a long backtest) are saved in the project and taken from it, without running the
step again, when you saved them and the project is opened by the same version of
pymetrix. Trusting a project's code does not admit results someone else saved: reading
them back runs code that nobody could read first, so they are computed again. Otherwise, in Manual mode, slow steps and the steps that use their results
are listed as **not computed** until you compute them (Calculate → Compute results
not computed, or double-click one); a slow step whose inputs a later step changes
runs in its place, so it gives the result it had. The calculation mode and frozen
results are saved with the project.

A program can record a step the same way without running it: `session.add(cmd,
deferred=True)` (any dialog's command, or a `Call`) adds it as **not computed**, as
Manual mode defers a slow step on opening, and `session.compute()` runs it in its
place when asked. History lists it as not computed, the script marks it, and a saved
project keeps it deferred (Automatic mode runs it when the project is opened).
`session.add(cmd)` without `deferred` runs the step now, exactly as `session.run(cmd)`.

What a deferred step uses is read from its command when it is added (the objects its
fields name, its call's references, the names typed code reads), so the steps that make
them are never dead ends, and `session.compute()` runs it against them as they were at
its place, even if a later step has made one of them again since: a model defined, an
estimate of it added deferred, the model redefined; computing the estimate uses the first
model, and the estimate is then out of date, as it would be had it run at once. A
project whose deferred step names an object that is missing when it is opened still
opens, with the step not computed and a note saying what is missing (in History and the
Problems list): opening never fails because of a pending step.

```python
s.add(FitEquation("c ~ y + c[-1]", name="slow"), deferred=True)   # recorded; s.pending() == {"slow": ...}
s.add(RunCode("slope = float(slow.params.values[1])"), deferred=True)   # it uses a pending result: waits too
s.compute(["slope"])   # runs both, in their places
```

The objects a deferred step will make are read from it (a call's `output`, a dialog's
`name`, the names typed code assigns); `outputs=["a", "b"]` says them when they cannot
be.

**Compatibility.** Each step is saved as its command's stable ID (for example
`pymetrix:fit_equation`; a plugin's commands carry the plugin's prefix), a schema
version and its fields. When a command's fields change, its schema version rises
and a migration (`pymetrix.commands.registry.migration`) turns old steps into new
ones, so older projects keep opening. A project from a newer pymetrix, or one that
needs a plugin that is not installed, is refused with a message that says what to
install. Projects from before October 2026 (format 1) still open.

**Trust.** Code typed in the Code or Immediate windows is Python, and Python can do
anything a program can. So a project's typed code runs on opening only when the
project is trusted: projects you saved yourself, or ones you trust after reading
their code. Otherwise the app shows the code and asks. **Open without running the
code** restores the data and dialog steps, and keeps the code, marked *not run*.
Trust is remembered by a fingerprint of the code (in `~/.pymetrix`, or
`PYMETRIX_HOME`), so any change to the code asks again. In code:
`project_code(path).steps` to read it, `load_project(path, trust=True)` to run it. Pass
the fingerprint you read, `load_project(path, trust=True,
approved=project_code(path).fingerprint)`, and opening is refused if the file's code is
no longer the code you read (the app does this).

**Exports.** Steps that write files outside the project (Export report, Save figure,
Save round, a recorded `figure_of(fit).save(...)`) never run when a project is opened,
whoever saved it. They stay in History as **not run**, with a note saying which file
they write, and nothing that uses them is lost. To write the file, right-click the step
and choose **Run export…** (in code, `session.run_held(step)`, or
`session.run_held(step, "elsewhere.docx")` to write somewhere else; `session.held()`
lists them). For a project you did not save, the app first asks where to write,
offering the file's name but not the folder it was saved with.

A comparison of saved rounds (Compare rounds) reads the store its held Save round steps
write, so it waits for them. Under **Objects**, beside it, the window says "Comparison
waiting for two saved rounds" with **Choose round-store folder…**: choose a folder once,
confirm (for a project you did not save), and both rounds are written there and the
comparison follows them; then **Recalculate comparison**. The status bar says "Report
export waiting for comparison" while the held report export uses it, and offers **Export
report…** once it can run. A held step is never reported as a failed one. Each step's own
**Run export…** stays in History.

Opening checks the file before reading anything from it: a project with more than
20,000 files in it, a file that would unpack to more than 2 GiB, more than 4 GiB in
all, or a file packed far more tightly than real data is, is refused.

Opening a project that is not trusted also reads nothing outside it. Its steps
replay from the copies it keeps: the original data files are not looked at (so
there is no notice that one has changed since), and a model's `@#include` is
found only among the model files the project keeps. A step whose file or data
service the project keeps no copy of (data kept as a reference, a load or an
included file the project did not keep) is not run on opening: it is listed as
**not computed**, with a note naming the file or service it reads, until you
compute it (Calculate → Compute results not computed; `session.compute()` in
code), which reads it. Projects you save yourself are trusted for this: they
remember what they read, and open as before. A project opened untrusted stays
untrusted when you save it again. To trust it, choose **File → Trust this
project…**: it lists the steps waiting and what each reads (and any typed code),
then opens the project again, trusted, reading them. In code,
`info = project_code(path)` says whether it is confined (`info.confined`) and
`load_project(path, trust=True, approved=info.fingerprint,
approved_reads=info.reads_fingerprint)` trusts it, refusing a project that
changed after you looked; `outside_reads(session)` lists the steps waiting.

A project can also carry course material: in **Help → Course material…**
choose a folder and **Include in project** (in code,
`session.attach_course("week3")`). The folder's notes, notebooks, slides and
data files are saved inside the `.pymx` file. Whoever opens the project gets
them in the help, unpacked to a cache folder (`PYMETRIX_CACHE` to move it), so
an assignment's data, commands and notes travel as one file.

### Saving a single result

To send one estimate, test, forecast or solution to someone, or keep it outside a project,
**File → Save result…** writes the active window's result (or the one selected in Objects) to a
`.pymxr` file. **File → Open result…** reads one back: the same tabs, a **Saved** tab saying what
it was and when it was saved, and Copy summary. In code:

```python
save_result(fit, "consumption.pymxr")
theirs = load_result("consumption.pymxr")
theirs.summary(); theirs.to_frame("Coefficients"); theirs.provenance
```

A dataset is kept with the project; to hand it on as a spreadsheet, **File → Export → Data…** (or **Export data…**
on its right-click menu in Objects) writes it to an Excel, CSV or Parquet file, by the extension chosen
(`data.write("data.xlsx")` in code). In an Excel file, text such as `=3+4` or `-2` is written as text, never as a
formula; a CSV file holds values exactly as they are, so a spreadsheet that opens it may read such a cell as a
formula. **File → Export → Chart…** saves the chart of the active window as PNG, SVG or PDF,
as the chart's own **Save…** button and its right-click **Save chart…** do. Find anything finds both by "export
data", "excel", "export chart" or "png".

A saved result is a record of the result as it was, not the live object: its tables and figures
can be read, copied and redrawn (in any theme), but it cannot be forecast from or estimated again.
The project that made it can. The file holds only JSON and text, so opening one runs nothing,
whoever sent it. Projects keep a copy of each result they open, so they still open when the file
has moved.

A result made by a step of a session (a dialog, or typed code recorded as calls) keeps the call
that made it in its provenance: `provenance["call"]` holds the function's ID, its arguments as
recorded (the span and row condition as they were given, settings in full) and the name the result
was kept under; `provenance["call_uses"]` names the datasets and results it read. Given those
objects, the call makes the result again:

```python
from pymetrix.calls import Call

saved = load_result("consumption.pymxr")
fit = Call(**saved.provenance["call"]).invoke({"data": data})   # the same coefficients as saved
```

A result made in a plain script has no recorded call; give it one with `save_result(fit, path,
call=make_call("pymetrix:equation.fit", Equation("c ~ y"), data=Ref("data")))`.

## Reading and writing projects from programs

Another program (a pipeline, a notebook tool, a review script) can build a session's steps,
save them as a project the app opens, and read projects and saved results back, through a small
set of names. They are a **public interface, provisional before 1.0**: they are documented and
tested as public, but their names and details may still change before version 1.0. Saved projects
keep opening as they do (each step is versioned and migrated), but no further stability is
promised yet.

| Name | Where | What it is |
| --- | --- | --- |
| `Call` | `pymetrix.calls` | one call of a public function: `function` (its stable ID), `version`, `receiver`, `arguments` (encoded as below), `output` (the name its result is kept under). `call.invoke(objects)` runs it on named objects and returns the result; `call.to_code()` is its Python |
| `make_call(call_id, receiver, output=..., **arguments)` | `pymetrix.calls` | the `Call` of a function, defaults applied, as recording it would give; name workspace objects with `Ref("data")` |
| `call_of(result)`, `call_record(call)` | `pymetrix.calls` | the call a session step made a result with; a call as plain JSON (`Call(**record)` rebuilds it) |
| `encode(value)`, `decode(value, refs)`, `Ref`, `SerialisationError` | `pymetrix.codec` | settings and specifications as JSON and back (`{"$type": "pymetrix:OLS", ...}`, `{"$ref": "data"}`) |
| `to_json(command)`, `from_json(value)` | `pymetrix.commands.registry` | a dialog's command as JSON and back, migrated |
| `Session`, `CommandRecord`, `save_project`, `load_project` | `pymetrix.commands` | a session: `run`, `add` (with `deferred=True`, a step not computed yet), `compute`, `pending`, `history` (each record's `call`), `script`, `save_log`, and `attachments` |
| `Session.attachments` | `pymetrix.commands` | a program's own files in the project: `{key: {file name: bytes}}`, saved under `attachments/<key>/`, reopened as they were |
| `save_result`, `load_result`, `SavedResult` | `pymetrix.saved` | one result in a `.pymxr` file; its provenance keeps its call |
| `build_info()` | `pymetrix.build` | the pymetrix commit (and whether it was changed) recorded beside the version |

**Writing.** A program builds calls and runs them in a session, or records slow ones without
running them, then saves the project. The app opens it like any other: the steps, their code
and their results.

```python
from pymetrix import Dataset, Equation, OLS
from pymetrix.calls import make_call
from pymetrix.codec import Ref
from pymetrix.commands import Session, save_project

s = Session()
s.objects["data"] = Dataset.example("sample_macro")
s.run(make_call("pymetrix:equation.fit", Equation("c ~ y + c[-1]"), output="fit", data=Ref("data"),
                method=OLS(cov="hac")))
s.add(make_call("pymetrix:equation.fit", Equation("c ~ y"), output="later", data=Ref("data")), deferred=True)
s.attachments["mytool"] = {"run.json": b'{"pipeline": "nightly"}'}
save_project(s, "work.pymx")
```

**Reading.** A project is a zip file: `commands.json` lists the steps. A step recorded as a call
has the id `pymetrix:call` and the call's fields; a dialog built on a call also carries it, as
`"call"`. Neither needs the session to be opened, so nothing is run:

```python
import json, zipfile
from pymetrix.calls import Call
from pymetrix.codec import decode

with zipfile.ZipFile("work.pymx") as z:
    steps = json.loads(z.read("commands.json"))
    log = json.loads(z.read("manifest.json"))["save_log"]
calls = [Call(**(step["fields"] if step["id"] == "pymetrix:call" else step["call"])) for step in steps
         if step["id"] == "pymetrix:call" or "call" in step]
calls[0].to_code()                       # "fit = Equation('c ~ y + c[-1]').fit(data, method=OLS(cov='hac'))"
decode(calls[0].arguments["method"])     # OLS(cov='hac')
[step.get("deferred", False) for step in steps]   # [False, True]: the second is not computed yet
log[-1]["pymetrix"], log[-1]["commit"]   # the version that saved it, and its commit (None from a wheel)
```

Opening it replays the steps (`load_project`), with the program's files as they were saved:

```python
from pymetrix.commands import load_project

s = load_project("work.pymx")
s.attachments["mytool"]["run.json"]      # b'{"pipeline": "nightly"}'
s.pending()                              # {"later": ...}: s.compute() runs it
s.history[0].call.invoke(s.objects)      # the fit again, from its call
```

## Plugins (Extension API v1)

Estimation methods, models, variance models, tests, filters, solvers, data
readers, result views and dialog commands are all registered extensions.
Menus, dialogs, scripts and projects read the registries, so a plugin's
components appear and behave exactly like built-in ones.

```python
from pymetrix import registry, plugin_table

registry("methods").labels()          # ['OLS', 'IV', 'ML', 'LIML', 'IV-GMM', ...]
registry("variances").get("GJR-GARCH").build(dist="t")
plugin_table()                        # installed plugins, licences, status (Help → Plugins)
```

A plugin is a package with a `PLUGIN = PluginInfo(...)` and entry points:

```toml
[project.entry-points."pymetrix.filters"]
demean = "my_package:Demean"
```

Settings are frozen dataclass fields with `Annotated[..., Widget(help=...)]`;
plugins write no UI code. Help comes from the same declarations: the docstring
(usage), `wraps` and `docs` (the wrapped library's reference), and `topics` and
`references` (background; see `pymetrix.help`). `pymetrix.testing` is the
conformance kit (`check_plugin`, `check_entry`, `check_result`,
`check_project`, `check_determinism`, `crosscheck`); `tests/sample_plugin.py`
is a minimal example. The linearmodels and arch adapters in `pymetrix.ext`
are the bundled reference plugins. [Wrapping another library](wrappers.md) gives the general form of a
wrapper, with a worked example in `examples/custom_wrapper.py`.

**The app's extension points (API 1.2).** Besides methods, tests, readers, views and dialogs, a plugin can add a
workspace, lay out its own menu, dock a panel and add a report template (1.2):

```python
from pymetrix.extension import register
from pymetrix.extension import AppPanel, MenuLayout, Workspace   # plain classes: no window or Qt needed to register

register("workspaces", Workspace("risk", "Risk", ("Risk",), ("Objects", "History", "Risk monitor"), ("ValueAtRisk",), "market risk"))
register("menus", MenuLayout("Risk", ["ValueAtRisk", None, ("Backtests", ["KupiecTest"])]))
register("panels", AppPanel("Risk monitor", lambda app: RiskMonitor(app), area="right"))

from pymetrix.report import ReportTemplate                       # the views to report, by tab title, in order
register("report_templates", ReportTemplate("risk_pack", "VaR and its backtests", ("Backtests", "Graph")))
```

A panel's `create(app)` gets an `AppInterface`:

- `app.session`
- `app.selected()`
- `app.open_dialog(cls, initial)`
- `app.run(command)` (as a dialog runs it: recorded, in the background with Cancel, undoable)
- `app.on_history_changed(callback)`
- `app.status(text)`
- (API 1.7) `app.open_demo(name)`, which opens a demo project (`pymetrix.demos()`) as File → Examples → Open demo project does:
  the app asks to save unsaved work first, and an unknown name raises `NotFoundError` with the demos there are

An interface made without the app (in a plugin's own
tests) raises `NotSupportedError`, an `AttributeError`; a panel that must also run on an earlier API looks the method up
with `getattr(app, "open_demo", None)` and catches that error. A result class sets `stage = "forecast"` and
`next_steps = (("Plot it…", "PlotSeries", "data", "explore"),)` to place its badges and its Next ▸ menu.

A panel that proposes steps, such as an assistant, opens each one inside `with app.session.proposing(CommandClass,
"Claude"):` (API 1.9). The step the user then runs from that dialog has `CommandRecord.proposed_by` set. It is saved
with the project, History shows "proposed" after the dialog's name, and the exported script has a comment line above
it.

**Observing sessions (API 1.3).** A plugin that keeps its own record of the work, such as a lab book or an activity
log, registers a `SessionObserver`. Every session then tells it what happens, in scripts, notebooks, the app and the
MCP server alike:

```python
from pymetrix.extension import SessionObserver
from pymetrix.extension import register

def handle(event):                  # a SessionEvent
    if event.kind == "step":        # also "failed", "cancelled", "undone", "removed", "opened", "saving"
        print(event.during, [r.code for r in event.records])     # during: "work", "recalculation" or "opening"
    elif event.kind == "saving":    # the project is about to be written: keep your files in it
        event.session.attachments["mylog"] = {"log.jsonl": b"..."}

register("observers", SessionObserver("mylog", handle))
```

`session.attachments[key]` (file name -> bytes) is saved in the project under `attachments/<key>/` and reopened
with it. It is kept as it is when the plugin is missing. The project's `save_log` notes, at each save, which observers
keeping a record (`records=True`, the default) were active. An observer that raises is reported once, as a warning,
and the session carries on.

**What a plugin imports.** Everything a plugin needs from pymetrix's inside comes from `pymetrix.extension`, under
names that stay put as pymetrix changes:

- `PluginInfo`, `plugin_context`, `register` (registration)
- `api` (a recorded, replayable call: `@api("myplugin:fit")`; `secrets=("api_key",)` names credential arguments,
  used by the call and never recorded), `make_call` and `Ref` (a dialog's call)
- `Command`, `Widget`, `command` (dialogs)
- `register_view`, `figure_views`, `frame_table`, `views_frame` (a result's window and `to_frame`)
- `report_progress`, `check_cancelled`
- `add_help_topic`
- `ReportTemplate`, `ExampleDataset`, `Workspace`, `MenuLayout`, `AppPanel`
- `SessionObserver`, `SessionEvent`
- `numerical_hessian`, `point_estimate`
- (API 1.4) `migration`, `call_migration` and `renamed_arguments`, for renaming a dialog's fields or a call's
  arguments without breaking saved projects and scripts
- (API 1.10) the core EViews reader's text helpers, for a plugin that translates EViews programs:
    - `eviews_blank_comments` and `eviews_statements` (a program's statements with their offsets)
    - `parse_eviews_expression` (an expression as a tree of `EViewsNumber`, `EViewsName`, `EViewsCoefficient`,
      `EViewsCall`, `EViewsNegative`, `EViewsBinary` and `EViewsBrackets` nodes, each with its offset)
    - `walk_eviews_expression`
    - `render_eviews_expression` (a tree as `convert_expression` writes it)
    - `EViewsExpressionError` (what does not read, with `.at` and `.length`)
    - `Diagnostic` and `line_and_column` to report it at a line and column
- (API 1.11) `Translation`, `TranslationReport`, `TranslationOutcome`, `TranslationPanelSpec` and
  `translation_panel`, for a plugin that translates programs written for other software (the help topic "Writing a
  translator for another language"; `examples/translation_toy.py`)
- (API 1.13):
    - `capture` (a block's warnings, for a result's provenance)
    - `blas_threads` (BLAS limited as `set_blas_threads` says)
    - `require` (an optional library, or an ImportError saying how to install it)
    - `register_reader` (a file extension or address scheme the plugin reads, for Load data)
    - `sniff_data_file` (the period and unit columns Load data would guess)
    - `eviews_functions`
    - `view_sections` (a result's views)
    - `json_schema` and `menu_label`
- (API 1.14), for a plugin that compiles official statistics:
    - `read_selected` (part of a large Parquet file or folder: `columns=`, `where=`, `span=`, the read recorded),
      `scan_parquet` (a `ParquetScan` of its columns, rows and row groups, from its footer) and
      `parquet_fingerprint`; `pymetrix.io` itself is still not a stable module
    - `conversion_matrix` and `solve_balancing(criterion, constraints, initial, weights=, fixed=)`: a table balanced
      to row, column and other linear totals (supply and use), by least squares, reliability weights or a
      criterion's own matrix, as `reconcile` balances
    - `seasonally_adjust(series, method)`, `seasonal_method(name, **settings)`, `seasonal_methods()`,
      `seasonal_components` and `seasonal_apply`: the methods `Dataset.seasonal_adjust` uses, plugins' included
    - `is_confidential` and `withhold_row_labels`, beside `Dataset.mark_confidential()`: a result made from
      confidential data records how many rows were used and dropped and why, never which
- (API 1.15) `open_archive(path)`: a zip archive (a project, say) opened as pymetrix opens its own, refused with a
  `SpecificationError` before anything in it is read if it holds too many files, unpacks to too much, is packed far
  more tightly than real data, or names a path outside itself (absolute, or through `..`); and the trading
  calendar pymetrix counts days on: `trading_calendar`, `on_trading_calendar`, `next_trading_days`, `holiday_dates`
  and `weekdays_only` (daily data with weekends and listed holidays not counted as gaps)
- (API 1.18) the report's statement of AI use: `CommandRecord.agent` (the AI agent that took a step through the MCP
  server), `Report.ai_use(lines)`, and the `ai_use` group, where `AIUseNote(name, lines)` adds a plugin's sentences
  about how AI was used (`lines(session)`: an assistant's questions, its model and what it was sent), as the
  assistant plugin does
- (API 1.19) the hit tests of quantile forecasts, `kupiec(hits, level)` and `dynamic_quantile(hits, quantile, level)`,
  each returning a `TestResult`, as pymetrix-finance's VaR backtests use them
- (API 1.20) `solve_balancing(None, constraints, initial, covariance=S)`: balancing by a covariance (the conditional
  mean given the constraints; a cell with no variance does not move), and `constraints` as a `Constraints`, whose
  soft rows are met to about their standard deviations
- (API 1.21) `solve_balancing(..., bounds=(lower, upper))`: the balanced cells kept within bounds (an exact quadratic
  programme; bounds the totals cannot meet are an error giving the least relaxation that would let them)
- (API 1.22) `TemporalDisaggregation(..., engine="state-space")`: Chow-Lin and Fernandez by the Kalman filter and
  smoother, with GLS's estimates; draws from the simulation smoother. `pymetrix.extension.TimeVaryingSystem` (the
  time-varying state-space engine: exact diffuse filter, smoother, likelihoods, simulation smoother) and
  `conversion_for` (how a series' low-frequency values aggregate its periods), as the mixed-frequency plugin uses
- (API 1.23) `register_writing_call(call_id, destination="path")`: a plugin's recorded call that writes a file or
  folder (named by the argument `destination`, or `"$receiver"` for the object the method is called on) is held when
  a project opens, typed as code or nested in another call, as the core's exports are, and can be run to another
  file; as pymetrix-official-stats's `write_sdmx_file` is. A dialog step that writes says so itself
  (`writes_files = True`)
- (API 1.24) `@maturity("beta")`: a function's or recorded call's maturity tier (stable, beta or experimental), as a
  class declares its own with `maturity: ClassVar[str]`; `help()` shows it, and a recorded call writes it into its
  result's provenance (`Provenance.maturity`). A plugin states its package's tier once, `__maturity__ = "beta"` in
  its top-level module, which its public names without one of their own take (no API version needed: an older
  pymetrix ignores it); its dialogs and settings classes still declare their own. A plugin that supports a pymetrix
  before 1.24 imports `maturity` and `positional` with a fallback, as the first-party plugins' `_beta.py` does
- (API 1.24) `@positional(n)`: the arguments a public function takes by position (default: those without a default);
  passing one of the rest by position warns `DeprecationWarning` until 0.2 makes them keyword-only. Recorded calls
  (`@api`) are checked without it, their methods taking what they work on, their data and span by position
- (API 1.24) `SUPPORTED` and `PROVISIONAL`: the names a plugin can rely on within major 1, and those (a core feature's
  internals, for one first-party plugin) that may change in a minor version of pymetrix

Its other imports come from the stable modules,
`pymetrix.extension.STABLE`: `pymetrix` itself, `errors`, `data`, `output`, `figures`, `estimation`, `statespace`,
`metadata`, `commands`, `translation` (the translation framework: the representation a statement becomes, the
report, the script, steps mode and the panel) and (1.13) `disclosure` (what a project may tell an AI assistant), and no
name starting with `_`. Every first-party plugin in `packages/` is held to this by a test (`tests/test_plugin_imports.py`).

A plugin gives the oldest extension API it works with in `PluginInfo.api` (`api="1.13"`); left out, it is the API of
the pymetrix it is loaded in. A plugin written for a newer minor version than the installed pymetrix's is listed in
Help → Plugins as unavailable, with the upgrade to make, and none of its extensions is loaded; import the newer
names inside the functions that use them, so its module still imports on an older pymetrix and this can be shown.

**Starting a plugin.** `pymetrix-new-plugin pymetrix-myname "What it does"` (or `pymetrix.plugin_template.new_plugin`)
writes a working plugin laid out as the finance plugin is:

- a `pyproject.toml` with its entry points
- a recorded call returning a result with a summary, a graph and `to_frame`
- a dialog under its own menu
- a help topic
- tests (an independent check, the dialog's recorded code, the public-surface guard, the tutorial run as written)
- a tutorial
- a validation table
- a BSD-3-Clause `LICENSE` in the author's name, which `license-files` puts in the sdist and wheel (change the
  licence there, in `LICENSE` and in `PLUGIN` together)

A plugin that bundles data or code from
elsewhere adds a `THIRD-PARTY-NOTICES.md` to `license-files`, as the finance plugin does. `cd pymetrix-myname`, `pip install -e .` and `python -m pytest` pass at once; then replace the
example with the plugin's own work, keeping the pattern.

**Managing plugins.** **Help → Plugins…** lists each plugin with its status, what it provides (methods, tests,
dialogs and their menus, data readers and their address schemes) and its licence, and can enable or disable it or
copy the command that installs it; **Check plugin** runs the conformance kit on it. A plugin's dialogs and History
steps say which plugin they come from, and Problems lists any plugin that could not load. The app asks before a
newly installed plugin first runs, from its package's
metadata alone, and asks again when a third-party plugin's installed version is not the one enabled. Scripts, which
cannot stop to ask, load such a plugin with a warning that it was loaded without your approval; in strict mode
(`PYMETRIX_PLUGINS=strict` in the environment, or `pymetrix.plugins.strict(True)` before anything is loaded) they
load only approved plugins, pymetrix's own and those enabled at their installed version, and leave the others out
with a warning saying how to enable them. Opening a shared project from a script is safest in strict mode. A
disabled plugin stays disabled in the app and in
scripts (`pymetrix.plugins.enable(name)`, which records the installed version, and `disable(name)` do the same from
code): a bundled one's methods
leave the menus and lookups by name at once, an installed one is not loaded from the next start. A class imported
directly in a script (`from pymetrix import LIML`) still works. A project that needs a plugin that is missing or
disabled still opens: those steps, and the ones using what they made, stay in the History marked as not run,
with what to install, and saving keeps them.

## Help and course material

Every dialog has a **Help** button (or F1). It opens a pane beside the form
with the page for the dialog and for whatever is chosen in it (the method,
variance model, filter or test), and follows the choices as they change. Links lead to the
wrapped library's own documentation and to background topics on the
econometrics. **Help → Help contents** is a searchable browser of every page. Its contents page lists one page
per line, under headings that open and close (**Open all**, **Close all**); in notebooks `show_help()` shows the
same sections folded.

For users of other packages, **Help → Coming from EViews** and **Help → Coming from MATLAB/IRIS** (linked at the top
of the contents too) say where the familiar things are: the objects (a workfile is a project, a page a dataset, an
equation object a fitted equation, a model object a Model, a spool the report; an IRIS model a template, a databank
a dataset), a table of the everyday commands and menu items with the menu path and the Python call for each, the
defaults that differ, what is different by design (every step recorded, scripts, Undo, projects) and how to bring
models across. In code, `pymetrix.help.topic("coming-from-eviews")` and `topic("coming-from-iris")`.

In notebooks, forms have a Help toggle, and `show_help(OLS)` or
`show_help("garch")` from `pymetrix.ui.jupyter` show a page.

Instructors can add their own material: a folder of lecture notes (`.md`)
and example notebooks (`.ipynb`). Front matter links each note to the help
pages it belongs to, and the note then appears on those pages under
**Course material**, in the contents and in search:

```markdown
---
title: Lecture 6. Volatility
course: ECON 5010 Applied Time Series
links: [garch, variances/GJR-GARCH, dialog/FitEquation]
references:
  - Tsay, R. (2010). Analysis of Financial Time Series, chapter 3.
---
```

Add folders with **Help → Course material…**, or for a lab list them in the
`PYMETRIX_COURSES` environment variable. A course can also be published as a
package with a `pymetrix.courses` entry point. `pymetrix.testing.check_course(folder)`
reports links that match no page and missing files. `examples/course` is a
small example.

A course can also limit the AI assistant (the `pymetrix-assistant` plugin) while it is loaded. Add
`assistant: explain` to any note's front matter, and the assistant explains methods and results but proposes no
steps; "Allow connections" for an outside assistant is off too. `assistant: off` turns the assistant off
altogether. The strictest rule any loaded course sets applies, and the Assistant panel says which course set it.

**Guided case studies** (the `pymetrix-guide` plugin, `pip install "pymetrix[guide]"`; experimental): a note with
`pymetrix-step` blocks becomes a case study the **Guide** panel (View → Guide) takes a trainee through, one step at
a time, opening each step's dialog filled in and ticking it when its result appears. Lab 3 ships as the first.
[Writing a case study](case-studies.md) shows how to make one.

A notebook can keep its front matter in its metadata, `{"pymetrix": {"title": ..., "links": [...]}}`, instead of in
its first cell. Then it opens on its own title in Jupyter, with no `---` block showing.

**A reference cell for a lab:** `pymetrix.testing.write_api_reference(notebook)` runs a notebook and adds, as its
last cell, a table of every pymetrix function, class and method the notebook calls. The table gives each one's
arguments and the first line of its documentation. `check_api_reference(notebook)` fails, in your own tests, when
that table is out of date with the code, describes something that has no docstring, or misses a name the notebook
imports. The forecasting course pack (`examples/forecasting`) uses both.

## Writing an exercise pack

**Help → Exercises…** lists guided exercises: each step says what to do in the app, with hints, the same step as
code (**Show the code**), and a **Check** that reads the session's results and marks each check green or red with a
message. Exercises come in **packs**: a folder you open with **Open folder…**, or a plugin. When an exercise starts,
its data load into the session once you agree, as File → Load data… steps (recorded, and Undo takes them back), and
the **Exercise** panel docks on the right. The format and `pymetrix.exercises` are provisional before 1.0; the full
reference is [the exercise pack format](exercise-packs.md).

Start a pack with the command line, then check it:

```
pymetrix-exercises new my-pack
pymetrix-exercises check my-pack
```

A pack is:

- `pack.toml` (`[pack]` with `name`, `title`, `version`, `description`, `requires_pymetrix` and, optionally,
  `audience`, free text shown in the list, and `classification`, free text such as "internal" that the app and the
  CLI show and nothing enforces)
- an optional `data/` folder of `.parquet` or `.csv` files
- an optional `models/` folder (`.mod` Dynare, `.model` IRIS, `.pymodel` pymetrix's model syntax)
- `exercises/01-<slug>/` folders

A model is
imported under its file's name without the extension unless `pack.toml` names it: `[models.nk_2019]` with
`name = "nk"` imports `models/nk_2019.model` as `nk`. Each exercise has an `exercise.md` (`level` is `beginner`,
`intermediate` or `advanced`; `models: [rbc]` lists the models it uses, which the Exercise panel offers to import
with their dialogs filled in):

~~~markdown
---
title: A wage equation with robust standard errors
level: beginner
minutes: 15
data: [mroz]
---

## Step 1: Fit the wage equation

Choose Estimate → Equation…, with Data: mroz, Formula: `lwage ~ educ + exper + expersq`, Method: OLS and
Save as: fit.

```python
fit = Equation("lwage ~ educ + exper + expersq").fit(mroz)
```

> Hint: `lwage` is the log of the hourly wage.
~~~

and a `checks.toml`, one `[[check]]` per value to check:

```toml
[[check]]
id = "educ"
step = 1
object = "fit"
value = "params.educ"
expected = 0.1075
abs_tol = 0.0005
message = "The formula is lwage ~ educ + exper + expersq."
```

`data` names a file of the pack's `data/` (a CSV file also needs a `[data.<name>]` table in `pack.toml` naming its
time or entity column) or one of pymetrix's example datasets. `value` is a dotted path into the object (the reference
lists each, checked on real results):

- for an estimate: `params.educ`, `se.educ`, `tvalues.educ`, `pvalues.educ`, `nobs`, `stats.r2`, `method.cov`
- for a test: `statistic`, `p_value`, `critical_values.5%`, `details.lags used`

Checks are data: a path is followed by attribute and key lookup only, never calling
anything, and names starting with `__` are refused, so opening a pack from any folder runs nothing.

Write the in-app instructions with the menu paths and the dialogs' own field labels, as the How do I… pages do, and
choose tolerances from the numbers' meaning (a coefficient to its third decimal, a statistic to its second) so a
library's next release does not fail the check.

An optional `solution.py` completes the exercise in a fresh session, with the pack's folder as its working directory
and `PACK_DIR` (that folder) defined, so `load_model(PACK_DIR, "rbc")` reads a model of the pack. It is code, so only
`pymetrix-exercises check` runs it, on the pack you name: it loads each exercise's data, runs the solution (or, without one, the steps' code
blocks in order) and every check, and exits 1 when one fails (2 when the pack cannot be read). Run it in the pack's
own CI to catch drift between the pack and a new pymetrix.

To ship a pack in a plugin, put the folder in the package and point the entry-point group `pymetrix.exercises` at a
function returning it:

```toml
[project.entry-points."pymetrix.exercises"]
intro = "pymetrix_intro.exercises:pack_folder"
```

```python
from importlib.resources import files

def pack_folder():
    return files("pymetrix_intro") / "intro-pack"
```

A plugin's pack follows the plugin: disabled, it is not listed; new, it waits for your answer in Help → Plugins.

In code:

```python
from pymetrix.commands import Session
from pymetrix.exercises import check, data_commands, load_pack

pack = load_pack("my-pack")                 # every problem in one SpecificationError
ex = pack.exercise("first-regression")
session = Session()
for cmd in data_commands(ex):               # the data, as recorded steps
    session.run(cmd)
session.run_code('fit = Equation("c ~ y").fit(sample_macro)')
[(r.id, r.passed, r.actual) for r in check(ex, session, step=1)]
```

## Using pymetrix from an AI assistant (MCP)

`pip install "pymetrix[mcp]"` adds `pymetrix-mcp`, a Model Context Protocol server. With it, an AI assistant that
speaks MCP (Claude Desktop, Claude Code, VS Code and others) can work in a pymetrix session for you:
- load data;
- estimate, forecast, backtest and test;
- read the results as pymetrix's own tables and charts.

Every step is a recorded pymetrix command, so at the end `export_script` gives the Python that reproduces the
session, and `save_project` gives a project that replays in the app.

**Setup:** add it to the assistant's MCP settings. In Claude Desktop, that is the `mcpServers` entry of its
configuration file:

```json
{"mcpServers": {"pymetrix": {"command": "pymetrix-mcp", "args": ["--root", "C:/work/forecasts"]}}}
```

**What it may do:** the server is closed by default.
- **Files:** it reads only inside the `--root` folder.
- **Writing:** it writes nothing unless started with `--allow-writes`.
- **Python:** it runs no Python unless started with `--allow-code`.
- **Network data:** it fetches nothing (`fred://`, `worldbank://`, `sdmx://`) unless started with `--allow-network`.
- **Approval:** the assistant's client asks you before each step.

**The tools:**

| Tool | What it does |
|---|---|
| `list_commands`, `describe_command` | The app's dialogs and their settings |
| `run_command` | Run one, e.g. `FitEquation` with `{"formula": "c ~ y + c[-1]", "cov": "hac"}` |
| `list_objects`, `show_object` | What the session holds, and a result's tabs as tables or charts |
| `export_script`, `save_project` | The session as Python, or as a project |
| `search_help`, `read_help` | The in-app help |

In code, `pymetrix.mcp_server.build_server(session, Policy(...))` gives the server over a session of your own. The
design, and what comes next, is in [docs/notes/mcp-server.md](notes/mcp-server.md).
