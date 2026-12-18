# Teaching a forecasting session

For lecturers and trainers. This page sets up and runs one class of two and a half hours on evaluating and comparing
forecasts, built on the first two labs of the [forecasting course pack](../examples/forecasting/README.md) and on
the app's **Comparing forecasts** demo. The labs follow the topics of Elliott and Timmermann's *Economic
Forecasting* (Princeton University Press, 2016), chapters 2, 3, 15, 16 and 17. The book is not reproduced here and
is not needed to run the session; cite it, and set its chapters as reading, as you would any text.

The session has three parts:

- **Lab F1**, loss functions and the properties of a good forecast: the best forecast depends on the loss, and an
  efficient forecast leaves nothing predictable in its errors.
- **Lab F2**, comparing forecasts: Diebold-Mariano, and why nested models need Clark-West.
- **The same on real data**, in the desktop app: four rival forecasts of US inflation, the demo
  `forecast_comparison` (**File → Examples → Open demo project…**, then **Comparing forecasts**), which the class can rebuild from the
  **Forecast** menu.

Each lab simulates its data from a model it states, so every answer is known in advance; the demo then shows the
same tests on data where nothing is known. Every number on this page was produced by pymetrix 0.1.0a30 from the
labs and the demo as they are in the repository; the tests check the demo's numbers
(`tests/test_demo_forecast_comparison.py`) and the labs' conclusions (`tests/test_forecasting_course.py`).

## 1. Before the class: set up

Do this on your own machine first, then send the students the same instructions a week ahead. The full instructions,
with the options, are in [Installing pymetrix](install.md).

### Install

pymetrix needs Python 3.11 or later, 64-bit (3.13 is the main test platform), on Windows, macOS or Linux. Install
it into a virtual environment of its own. Name the version, so everyone runs the one the session was written for.

Windows (PowerShell):

```powershell
py -3.13 -m venv pymetrix-env
pymetrix-env\Scripts\Activate.ps1
python -m pip install "pymetrix[arch,ml,qt]==0.1.0a30" jupyterlab
```

macOS and Linux:

```bash
python3 -m venv pymetrix-env
source pymetrix-env/bin/activate
python -m pip install "pymetrix[arch,ml,qt]==0.1.0a30" jupyterlab
```

What each part is for:

| Part | Needed for |
|---|---|
| `pymetrix` | every lab; it brings NumPy, pandas, SciPy, statsmodels and matplotlib |
| `[arch]` | lab F2's SPA, model confidence set and StepM, and **Forecast → Evaluate → Compare many forecasts** in the app |
| `[ml]` | lab F5's ridge and lasso (scikit-learn); not this session, but the rest of the pack |
| `[qt]` | the desktop app (PySide6, about half the download) |
| `jupyterlab` | a notebook program to open the labs in (pymetrix does not install one) |

`"pymetrix[all]==0.1.0a30"` instead of `[arch,ml,qt]` installs all of these and the first-party plugins (about
1.3 GB). Without `arch` or scikit-learn the labs still run: the cells that need them print "skipped" and say why.

### Get the labs

The labs are notebooks in the repository's `examples/forecasting` folder; they are not installed with the package.
They read no data files (each simulates its own), so the folder is all a student needs.

- **Download:** the repository at the release's tag as a ZIP file,
  `https://github.com/GeoffHeenan/pymetrix/archive/refs/tags/v0.1.0a30.zip`, and unzip it. The labs are in
  `pymetrix-0.1.0a30/examples/forecasting`.
- **Or clone it** (git must be installed):
  `git clone --branch v0.1.0a30 https://github.com/GeoffHeenan/pymetrix.git`.

Either way, keep the labs at the same version as the package. `00_start_here.ipynb` is the pack's README as a
notebook: the list of labs, what each needs and the chapter map.

**In the app's help.** **Help → Course material…** adds the folder to the app's help: each lab then appears on the
help pages it links to: F1 and F2 on the help of the Backtest and Compare backtests dialogs and the forecasting
workflow, F2 also on Compare many forecasts. In a script, `pymetrix.help.load_course("examples/forecasting")` does the same, and
`pymetrix.testing.check_course("examples/forecasting")` checks its links. A folder named in the `PYMETRIX_COURSES`
environment variable is loaded when the app starts, which suits a computer lab.

### Check it works

With the environment active, in the `examples/forecasting` folder:

```bash
python -c "import pymetrix; print(pymetrix.__version__)"
jupyter nbconvert --to notebook --execute F1_loss_and_efficiency.ipynb --output F1_check.ipynb
jupyter nbconvert --to notebook --execute F2_comparing_forecasts.ipynb --output F2_check.ipynb
python -c "import pymetrix; print(pymetrix.demo('forecast_comparison')['cw_mean_ar'])"
pymetrix-gui --demo forecast_comparison
```

The first line prints `0.1.0a30`. The next two run labs F1 and F2 from start to finish and write copies with their
outputs (about 10 and 20 seconds, starting the kernel included); an error in any cell stops the command and names
the cell. Open `F2_check.ipynb`: if the cell of section 5 prints "skipped: ...", `arch` is missing. The fourth line
builds the demo without the app (about ten seconds) and prints its Clark-West test, with a p-value of 0.0225. The
last opens the app on the same demo; close it when its three windows have appeared.

In a clone of the repository, `python -m pytest tests/test_forecasting_course.py` runs all six labs and checks their
conclusions (pytest is not installed with pymetrix: `python -m pip install pytest` first).

## 2. A plan for the session

Two and a half hours, with a break. Students work in pairs, each pair with lab F1 and F2 open in JupyterLab and the
app open on the demo. Run the cells named below yourself, on a projector, and let the students run the rest.

| Time | Part | What happens |
|---|---|---|
| 0:00 | Opening | The question, on real data: can we tell which forecast of US inflation is best? |
| 0:10 | Lab F1, sections 1-2 | Backtests; the best forecast depends on the loss |
| 0:40 | Lab F1, section 3 | Efficiency: Mincer-Zarnowitz, and overlapping errors |
| 1:00 | Break | |
| 1:10 | Lab F2, sections 1-3 | Diebold-Mariano; nested models and Clark-West; the Monte Carlo of their size |
| 1:45 | Lab F2, sections 4-5 | Encompassing; many forecasts at once |
| 2:00 | The demo in the app | The same tests on US inflation, rebuilt from the Forecast menu |
| 2:25 | Close | What the evidence can and cannot say |

### 0:00 Opening (10 minutes)

Open the demo (**File → Examples → Open demo project…**, then **Comparing forecasts**). It opens on `forecasts`, a chart of the
forecasts and the outturns: each quarter's inflation from 2000Q1 to 2019Q4, and beside it the forecasts the mean, the
AR(4) and the combination made of it a quarter before. Show **History**: every step is a dialog, and **Script**
shows them as Python. Say what the four rivals are (the average of inflation so far, an AR(4), the AR(4) with the
output gap, exponential smoothing), that each was re-estimated every quarter and asked to forecast the next, and that
the scores are over those 80 quarters. On the chart the mean is a nearly flat line, the AR(4) follows inflation a
quarter late, and every forecast misses the fall at the end of 2008 by several points: a few quarters like it
weigh heavily in squared errors. Open `combination`'s **Accuracy** and the
four backtests' **Accuracy** side by side: the RMSEs are 1.69, 1.66, 1.68 and 1.70 points of annualised inflation,
and the combination's 1.63.

Ask: *which forecast is best?* Take answers, and leave the question open: the session is about whether those
differences mean anything.

### 0:10 Lab F1, sections 1-2: backtests and loss (30 minutes)

The data: 240 quarters of an AR(1), y = 1 + 0.6 y[-1] + e, with standard normal shocks, so the RMSE of the best
h-step forecast is known.

- **Run live:** the data cell and section 1's backtest. The backtest's RMSEs, 0.98, 1.16, 1.26 and 1.33 at one to
  four quarters, sit close to the true 1.00, 1.17, 1.22 and 1.24. Say why they are a little different: 96 origins
  are a sample, and the model's coefficients are estimated at each origin.
- **Say:** a forecast is good or bad only under a loss. Under lin-lin loss with tau = 0.8, an under-forecast costs
  four times as much as an over-forecast, and the best forecast is the 80% quantile, not the mean.
- **Run live:** the table of section 2. The mean forecast wins under squared loss (0.95 against 1.72), the quantile
  forecast under lin-lin loss (0.27 against 0.39); Diebold-Mariano rejects equal accuracy under each (statistics
  -4.57 and -3.14, p below 0.01).
- **Students run:** the "check it yourself" cell (the Diebold-Mariano statistic by hand) and the search for the best
  shift.
- **Ask:** *the best shifts found from the backtest are not exactly the theoretical ones; why not, and would they get
  closer with more forecasts?* **Expected:** the search finds 0.87 for lin-lin (theory 0.84) and 0.42 for linex
  (theory 0.5). They are estimates from 96 one-step errors, whose spread is not exactly 1; with more forecasts they
  converge on the theory, though slowly, since the shift depends on the tail of the errors.

### 0:40 Lab F1, section 3: efficiency (20 minutes)

- **Say:** under squared loss an efficient forecast leaves nothing predictable in its errors. Mincer and Zarnowitz
  regress the outcome on the forecast and test intercept 0 and slope 1.
- **Run live:** the comparison with the "no change" forecast. The AR(1)'s forecasts pass (slope 1.02, p 0.92); the
  no-change forecast fails (slope 0.65, p 0.0005): the series reverts to its mean, so the last value moves too much.
- **Students run:** the statsmodels check (the same Wald statistic, 15.28) and the cell comparing standard errors.
- **Ask:** *why do h-step errors overlap, and what goes wrong with White standard errors?* **Expected:** forecasts
  made a quarter apart, four quarters ahead, share three quarters of shocks, so their errors are correlated (an
  MA(3)). White's standard errors ignore that and are too small: 0.65 against Newey-West's 0.78 for the slope, so a
  test with them rejects too often.
- **Ask:** *is the 80% quantile forecast efficient by Mincer-Zarnowitz? Should it be?* **Expected:** no: its slope is
  1.02 but its intercept is -0.93, and the test rejects (p far below 0.001). It should not pass: it is biased on
  purpose, because it is optimal for lin-lin loss, not squared loss. Efficiency is a property under a loss.

### 1:10 Lab F2, sections 1-3: Diebold-Mariano and Clark-West (35 minutes)

The data: 240 quarters of y = 0.5 + 0.3 y[-1] + e, a series only a little predictable. Five forecasts: the mean,
AR(1) (the true model), AR(2), AR(4) and exponential smoothing, each re-estimated at every origin from 1995Q1 to
2023Q4.

- **Run live:** section 1's RMSE table. One quarter ahead the AR(1)'s 0.957 is barely below the mean's 0.969.
- **Run live:** Diebold-Mariano, AR(1) against the mean (section 2): statistic -0.94, p 0.35. Ask the class whether
  the true model is no better than the mean, then go on.
- **Say:** the mean is the AR(1) with its slope set to zero. When that is true, the AR(1) still estimates the
  slope, which adds noise, so its MSE is expected to be higher: Diebold-Mariano, centred on equal MSE, is undersized
  and has little power. Clark and West correct the larger model's MSE for that noise and test one-sided.
- **Run live:** Clark-West, the mean against the AR(1) (section 3): statistic 1.90, p 0.028. The same forecasts; a
  different verdict.
- **Students run:** the Clark-West statistic by hand, then the Monte Carlo (a few seconds).
- **Ask:** *which test is closer to 10%, and what does that say about Diebold-Mariano's power here?* **Expected:**
  at a nominal 10%, one-sided Diebold-Mariano rejects 2% of the time with no predictability, Clark-West 6%. A test
  that rejects too rarely under the null also rejects too rarely when the larger model is slightly better, as here.

### 1:45 Lab F2, sections 4-5: encompassing and many forecasts (15 minutes)

- **Run live:** section 4. Giacomini-White does not reject equal conditional accuracy of the AR(1) and smoothing
  (p 0.73). The AR(1) encompasses smoothing (p 0.19); smoothing does not encompass the AR(1) (p 0.037), so a
  combination could improve on smoothing, not on the AR(1).
- **Run live:** section 5 (needs `arch`). SPA finds no model better than the mean (p 0.34); the model confidence set
  keeps all five; StepM finds none of the four superior.
- **Ask:** *Clark-West found the AR(1) better than the mean, but SPA and StepM find no model better than the mean.
  Are these inconsistent?* **Expected:** no. Clark-West tests one pair chosen in advance, and corrects for nesting.
  SPA and StepM allow for having searched over four models, and compare unadjusted MSEs, which the noise of
  estimating nested models works against. They answer different questions, and with a predictability this weak the
  stricter question cannot be answered from 116 forecasts.
- **Set as exercises** the lab's two other questions. **Expected:** the AR(4) is not significantly better than the
  AR(1) by Clark-West (p 0.19), and its RMSE is almost the same (0.955 against 0.957): in this sample the extra lags
  cost little. Four quarters ahead the true forecast is almost the mean (0.3 to the fourth power is 0.008), so the
  RMSEs converge (0.962 for both) and Clark-West's p-value rises from 0.028 to 0.15.

### 2:00 The demo in the app (25 minutes)

Back to the opening question, now with the tools. The demo opens on three windows: the chart of forecasts and
outturns on top, Clark-West's test of the mean against the AR(4) behind it, and Diebold-Mariano's of the same pair.
Students can open the
demo themselves, or rebuild it from the dialogs (section 3 below) in pairs and check that they reach the same
numbers.

- **Ask:** *Diebold-Mariano says the mean and the AR(4) cannot be told apart (p 0.85). Clark-West says the AR(4) is
  better (one-sided p 0.023). Which do you believe?* **Expected:** Clark-West, for the reason of lab F2: the mean is
  nested in the AR(4), and Diebold-Mariano is undersized for nested models.
- **Ask:** *does the output gap help forecast inflation?* (`cw_ar_pc`) **Expected:** no: Clark-West's p is 0.60, in
  line with Atkeson and Ohanian (2001), who found that Phillips curves did not beat simple forecasts of US inflation.
  Nor can smoothing and the AR(4) be told apart (`dm_ets_ar`, p 0.60).
- **Ask:** *the equal-weight combination has the lowest RMSE, 1.63; is it better than the AR(4)?* **Expected:** not
  significantly: Diebold-Mariano's p is 0.42 (`dm_combination_ar`). It is still the safer choice, the "combination
  puzzle" of lab F3: equal weights rarely lose by much.
- **Density check.** Open `bt_ar`'s **Tests** and **PIT** views. The AR(4)'s 90% intervals hold 90% of the outcomes,
  but its PITs fail Berkowitz's test (p 0.000005): the histogram is lumpy, the spread of inflation was not constant
  over 2000-2019, and the fall of 2008Q4 was nine of the forecast's standard errors below it, a PIT of about 1e-20,
  which no normal density allows. The mean's forecasts fail too (p 0.00006) and are biased (mean error -0.61); the
  combination's pooled density fails least badly (p 0.027) and has the best log score (-1.95). Lab F4 takes
  densities further.
- **If `arch` is installed:** **Forecast → Evaluate → Compare many forecasts** on all five backtests, variable `pi`, horizon 1:
  the model confidence set keeps all five (each MCS p-value above 0.4, with the default seed). Eighty quarters
  cannot rank forecasts this close.
- **Extension:** run the backtests to 2026Q2 (End 2026Q2 in **Forecast → Evaluate → Backtest**): over the 107 quarters the AR(4)
  edges past the combination (RMSE 1.64 against 1.65) and the mean falls behind (1.85). Ask what the pandemic's
  quarters do to squared-error comparisons.

### 2:25 Close (5 minutes)

Three points to leave with: a forecast is judged under a loss, and the best forecast depends on it; out-of-sample
comparisons need the test that fits the models (Clark-West for nested ones) and enough forecasts to have power; and
when the tests cannot tell forecasts apart, an equal-weight combination is hard to beat. Set lab F3 (combination)
and lab F4 (densities) for the following week.

## 3. The same in the desktop app

Every step of the demo is a dialog, so the class can rebuild it. **File → New session** starts afresh (or keep
the demo open and name the new objects differently). The steps:

1. **Data.** **File → Examples → Load example data…** and `us_macro`, the FRED snapshot the demo reads (save it as `data`).
   **Data → Calculate series…**: `pi` = `400*dlog(pcepi)` (PCE inflation, annualised) and `gap` =
   `100*log(gdpc1/gdppot)` (the output gap against the CBO's potential).
2. **Four models**, each with Start 1985Q1 and End 1999Q4 (the first origin's sample):
   - **Estimate → Equation…**: `pi ~ 1` (`mean`), `pi ~ pi[-1] + pi[-2] + pi[-3] + pi[-4]` (`ar`), and the same
     with `+ gap[-1]` (`pc`);
   - **Estimate → Time series → Exponential smoothing…**: series `pi`, no trend, no season (`ets`).
3. **Forecast → Evaluate → Backtest…** for each: Start 1999Q4, End 2019Q3, Longest horizon 1 (`bt_mean`, `bt_ar`, `bt_pc`,
   `bt_ets`). Each origin's model is re-estimated on all the data from 1985Q1 (Advanced: Window 0, an expanding
   window). The
   result's views are **Accuracy** (RMSE, MAE, mean error), **Forecasts and outturns** (the forecasts against what
   happened), **Graph** (the RMSE by horizon), **Density scores** (log score, CRPS, coverage), **PIT**, **Tests**
   (Mincer-Zarnowitz, Berkowitz, Christoffersen) and **Forecasts** (every forecast and error).
4. **Forecast → Evaluate → Compare backtests…**, variable `pi`, horizon 1, squared loss: `bt_mean` against `bt_ar` with
   Diebold-Mariano and again with Clark-West (the first backtest is the smaller, nested model); `bt_ar` against
   `bt_pc` with Clark-West; `bt_ets` against `bt_ar` with Diebold-Mariano. For Diebold-Mariano a negative
   statistic favours the first backtest.
5. **Forecast → Evaluate → Combine forecasts…**: the four backtests, method equal (`combination`). Inverse MSE and regression
   weights are the other methods, estimated in real time; lab F3 compares them. Then **Compare backtests** of
   `combination` against `bt_ar`.
6. **Forecast → Evaluate → Plot forecasts and outturns…**: `bt_mean`, `bt_ar` and `combination`, variable `pi`, horizon 1
   (`forecasts`): one chart with each backtest's forecasts beside the outturn, their RMSEs in the footnote.
7. **Forecast → Evaluate → Compare many forecasts…** (needs `arch`): the model confidence set over any backtests chosen from
   the list.

**History** lists the steps and **Script** shows them as Python; **File → Export → Script…** saves them, so a
student's work can be rerun and marked. Opening the demo again (**File → Examples → Reload demo project**) puts back the
demo as it first was.

## 4. Common problems

- **pip says there is no matching version, or installs another:** pymetrix is a pre-release, so name the version
  (`==0.1.0a30`) or add `--pre`. Check that Python is 3.11 or later and 64-bit: `python --version`.
- **Windows refuses to run `Activate.ps1`:** PowerShell's execution policy blocks scripts. Run
  `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once, or use the Command Prompt and
  `pymetrix-env\Scripts\activate.bat`.
- **`import pymetrix` fails in JupyterLab, or prints another version:** the notebook runs a kernel from another
  Python. Start JupyterLab from the activated environment (`python -m jupyterlab`) and choose that environment's
  kernel.
- **A cell prints "skipped: ..." in lab F2 (or F5):** `arch` (or scikit-learn) is not installed:
  `python -m pip install "pymetrix[arch,ml]==0.1.0a30"` in the same environment, then restart the kernel.
- **`pymetrix-gui` is not found:** the environment is not active; activate it, or run `python -m pymetrix.ui.qt`.
- **The app does not start on Linux:** PySide6 needs the system's OpenGL and XCB libraries
  (`sudo apt install libegl1 libxkbcommon-x11-0 libxcb-cursor0` on Ubuntu).
- **Numbers differ from this page:** check the version first (`pymetrix.__version__`) and that the labs come from
  the same tag. The labs draw their data from fixed seeds; changing a seed is a good exercise (which conclusions
  survive?), but the numbers above are for the seeds as written. The demo reads a snapshot of FRED installed with
  pymetrix (ALFRED's vintage of 11 December 2026), so it gives the same numbers offline on every machine;
  `pymetrix.demo("forecast_comparison", live=True)` reads the same vintage from FRED.
- **A notebook was saved with its outputs and is large:** clear the outputs before handing labs back (in
  JupyterLab's **Edit** menu, **Clear Outputs of All Cells**); the repository's copies are saved without them.

## References

- Atkeson, A. and Ohanian, L. E. (2001), "Are Phillips curves useful for forecasting inflation?", Federal Reserve
  Bank of Minneapolis Quarterly Review 25(1).
- Clark, T. E. and West, K. D. (2007), "Approximately normal tests for equal predictive accuracy in nested
  models", Journal of Econometrics 138(1).
- Diebold, F. X. and Mariano, R. S. (1995), "Comparing predictive accuracy", Journal of Business and Economic
  Statistics 13(3).
- Elliott, G. and Timmermann, A. (2016), *Economic Forecasting*, Princeton University Press.
- Mincer, J. and Zarnowitz, V. (1969), "The evaluation of economic forecasts", in J. Mincer (ed.), *Economic
  Forecasts and Expectations*, NBER.
