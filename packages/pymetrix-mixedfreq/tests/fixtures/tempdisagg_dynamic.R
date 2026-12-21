# Reference values in tempdisagg_dynamic.json: R's tempdisagg (Sax and Steiner 2013, GPL-3), method "dynamic-maxlog"
# and "dynamic-fixed" (Santos Silva and Cardoso 2001: a quarterly regression with a lagged dependent variable,
# estimated from annual sums), on synthetic data made here. Only numbers (the inputs and tempdisagg's outputs) enter
# the repository, never tempdisagg's code. tests/test_replications.py compares MixedFrequencyRegression (lags=1) and
# MixedFrequencyECM (which is the same regression with regressors x[-1] and d(x)) with them.
#
#     Rscript tests/fixtures/tempdisagg_dynamic.R > tests/fixtures/tempdisagg_dynamic.json
#
# Needs tempdisagg (CRAN) and jsonlite. The data come from set.seed(2027) and R's default generator; they are written
# into the JSON, so the test never depends on R's generator.
suppressPackageStartupMessages({library(tempdisagg); library(jsonlite)})
set.seed(2027)

# 2000Q1-2019Q4: 80 quarters, 20 years (no extrapolation). y = 0.5 y[-1] + 5 + 1.2 x + white noise, observed as annual
# sums; the ECM data: d y = 2 - 0.3 (y[-1] - 1.5 x[-1]) + 0.8 d x + white noise.
nq <- 81
x <- 50 + cumsum(rnorm(nq, 0.4, 1))
y <- numeric(nq); y[1] <- 5 / 0.5 + 1.2 * x[1] / 0.5
for (t in 2:nq) y[t] <- 0.5 * y[t - 1] + 5 + 1.2 * x[t] + rnorm(1, 0, 0.5)
w <- 40 + cumsum(rnorm(nq, 0.3, 1))
e <- numeric(nq); e[1] <- 2 / 0.3 + 1.5 * w[1]
for (t in 2:nq) e[t] <- e[t - 1] + 2 - 0.3 * (e[t - 1] - 1.5 * w[t - 1]) + 0.8 * (w[t] - w[t - 1]) + rnorm(1, 0, 0.5)

q <- function(v) ts(v[2:nq], start = c(2000, 1), frequency = 4)  # the first value is a presample start only
xq <- q(x); wq <- q(w)
wlag <- ts(w[1:(nq - 1)], start = c(2000, 1), frequency = 4); dw <- ts(diff(w), start = c(2000, 1), frequency = 4)
ya <- ta(q(y), conversion = "sum", to = "annual")
ea <- ta(q(e), conversion = "sum", to = "annual")

one <- function(name, model, call, target, indicators) {
  s <- summary(model)$coefficients
  list(name = name, call = call, target = target, indicators = indicators, method = model$method,
       values = as.numeric(predict(model)), coefficients = as.list(setNames(s[, 1], rownames(s))),
       std_errors = as.list(setNames(s[, 2], rownames(s))), rho = model$rho, loglik = model$logl %||% NA,
       s_2 = model$s_2 %||% NA, s_2_gls = model$s_2_gls %||% NA, rss = model$rss %||% NA)
}
`%||%` <- function(a, b) if (is.null(a)) b else a
cases <- list(
  one("dynamic-maxlog", td(ya ~ xq, to = "quarterly", method = "dynamic-maxlog"),
      'td(y_annual ~ x, to = "quarterly", method = "dynamic-maxlog")', "y", list("x")),
  one("dynamic-fixed rho 0.5", td(ya ~ xq, to = "quarterly", method = "dynamic-fixed", fixed.rho = 0.5),
      'td(y_annual ~ x, to = "quarterly", method = "dynamic-fixed", fixed.rho = 0.5)', "y", list("x")),
  one("dynamic-maxlog, ECM regressors", td(ea ~ wlag + dw, to = "quarterly", method = "dynamic-maxlog"),
      'td(e_annual ~ w_lag + d_w, to = "quarterly", method = "dynamic-maxlog")', "e", list("w_lag", "d_w")))

out <- list(
  source = paste0("R ", R.version$major, ".", R.version$minor, ", tempdisagg ", packageVersion("tempdisagg"),
                  " (GPL-3; only its numbers are recorded here), jsonlite ", packageVersion("jsonlite")),
  script = "packages/pymetrix-mixedfreq/tests/fixtures/tempdisagg_dynamic.R",
  data = list(quarterly = list(start = "1999Q4", x = x, w = w),
              annual = list(start = "2000", y = as.numeric(ya), e = as.numeric(ea)),
              truth = list(start = "2000Q1", y = y[2:nq], e = e[2:nq])),
  cases = cases)
cat(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE, na = "null"))
