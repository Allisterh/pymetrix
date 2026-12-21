# The reference values in tempdisagg_reference.json: R's tempdisagg (Sax and Steiner 2013, GPL-3) on synthetic data
# made here, so that only numbers (the inputs and tempdisagg's outputs), never tempdisagg's code, enter the repository.
# tests/test_disaggregation_tempdisagg.py compares pymetrix's TemporalDisaggregation with them.
#
#     Rscript tests/fixtures/reference/tempdisagg_reference.R > tests/fixtures/reference/tempdisagg_reference.json
#
# Needs tempdisagg (CRAN) and jsonlite. The data come from set.seed(2026) and R's default generator; they are written
# into the JSON, so the test never depends on R's generator. Each case records tempdisagg's call, the disaggregated
# series (predict), the coefficients and standard errors (summary), rho and, where tempdisagg reports them, the log
# likelihood and the residual variance.
suppressPackageStartupMessages({library(tempdisagg); library(jsonlite)})
set.seed(2026)

# Quarterly: 2000Q1-2019Q4 (80 quarters, 20 years) plus three quarters of indicator past the last year (2020Q1-Q3),
# so the regression methods extrapolate. The target is 10 + 2 x + AR(1)(0.7) noise, observed as annual sums, means,
# first and last values.
nq <- 83
x1 <- 100 + cumsum(rnorm(nq, 0.5, 1))
x2 <- 50 + cumsum(rnorm(nq, 0.2, 0.7))
u <- as.numeric(arima.sim(list(ar = 0.7), n = nq))
yq <- 10 + 2 * x1 + 0.5 * x2 + u
q1 <- ts(x1, start = c(2000, 1), frequency = 4)
q2 <- ts(x2, start = c(2000, 1), frequency = 4)
yq_ts <- ts(yq[1:80], start = c(2000, 1), frequency = 4)
annual <- list(sum = ta(yq_ts, conversion = "sum", to = "annual"), average = ta(yq_ts, conversion = "average", to = "annual"),
               first = ta(yq_ts, conversion = "first", to = "annual"), last = ta(yq_ts, conversion = "last", to = "annual"))

# Monthly: 2005M01-2014M12 (120 months, 40 quarters) plus two months past the last quarter.
nm <- 122
m1 <- 80 + cumsum(rnorm(nm, 0.3, 1))
um <- as.numeric(arima.sim(list(ar = 0.8), n = nm))
ym <- 5 + 1.5 * m1 + um
m1_ts <- ts(m1, start = c(2005, 1), frequency = 12)
quarterly <- ta(ts(ym[1:120], start = c(2005, 1), frequency = 12), conversion = "sum", to = "quarterly")

`%||%` <- function(a, b) if (is.null(a)) b else a
one <- function(name, model, call, low, conversion, indicators, frequency) {
  s <- tryCatch(summary(model)$coefficients, error = function(e) NULL)
  list(name = name, call = call, low = low, conversion = conversion, indicators = indicators, frequency = frequency,
       method = model$method, values = as.numeric(predict(model)),
       coefficients = if (is.null(s)) list() else as.list(setNames(s[, 1], rownames(s))),
       std_errors = if (is.null(s)) list() else as.list(setNames(s[, 2], rownames(s))),
       rho = model$rho %||% NA, truncated_rho = model$truncated.rho %||% NA, loglik = model$logl %||% NA,
       s_2 = model$s_2 %||% NA, s_2_gls = model$s_2_gls %||% NA, rss = model$rss %||% NA)
}
cases <- list()
add <- function(...) cases[[length(cases) + 1]] <<- one(...)

for (m in c("chow-lin-maxlog", "chow-lin-minrss-ecotrim", "chow-lin-minrss-quilis", "fernandez", "litterman-maxlog",
            "litterman-minrss")) {
  a <- annual$sum
  add(paste0(m, ", sum, one indicator"), td(a ~ q1, conversion = "sum", to = "quarterly", method = m),
      sprintf('td(annual ~ x1, conversion = "sum", to = "quarterly", method = "%s")', m), "sum", "sum", list("x1"), "Q")
}
a <- annual$sum
add("chow-lin-maxlog, sum, two indicators", td(a ~ q1 + q2, conversion = "sum", to = "quarterly", method = "chow-lin-maxlog"),
    'td(annual ~ x1 + x2, conversion = "sum", to = "quarterly", method = "chow-lin-maxlog")', "sum", "sum", list("x1", "x2"), "Q")
add("chow-lin-fixed rho 0.5", td(a ~ q1, conversion = "sum", to = "quarterly", method = "chow-lin-fixed", fixed.rho = 0.5),
    'td(annual ~ x1, conversion = "sum", to = "quarterly", method = "chow-lin-fixed", fixed.rho = 0.5)', "sum", "sum", list("x1"), "Q")
add("litterman-fixed rho 0.5", td(a ~ q1, conversion = "sum", to = "quarterly", method = "litterman-fixed", fixed.rho = 0.5),
    'td(annual ~ x1, conversion = "sum", to = "quarterly", method = "litterman-fixed", fixed.rho = 0.5)', "sum", "sum", list("x1"), "Q")
for (conv in c("average", "first", "last")) {
  a <- annual[[conv]]
  add(paste0("chow-lin-maxlog, ", conv), td(a ~ q1, conversion = conv, to = "quarterly", method = "chow-lin-maxlog"),
      sprintf('td(annual_%s ~ x1, conversion = "%s", to = "quarterly", method = "chow-lin-maxlog")', conv, conv), conv, conv,
      list("x1"), "Q")
}
# Denton-Cholette moves the indicator (no intercept: annual ~ 0 + x1) in first differences (h = 1), additive or
# proportional; the original Denton (method "denton") is kept to document that pymetrix's Denton is the Cholette variant.
a <- annual$sum
q1_in <- window(q1, end = c(2019, 4))  # Denton does not extrapolate here: the indicator over the benchmarked years only
for (crit in c("additive", "proportional")) {
  for (m in c("denton-cholette", "denton")) {
    add(paste0(m, ", ", crit), td(a ~ 0 + q1_in, conversion = "sum", to = "quarterly", method = m, criterion = crit, h = 1),
        sprintf('td(annual ~ 0 + x1, conversion = "sum", to = "quarterly", method = "%s", criterion = "%s", h = 1)', m, crit),
        "sum", "sum", list("x1"), "Q")
  }
}
# Denton-Cholette in second differences (h = 2)
for (crit in c("additive", "proportional")) {
  add(paste0("denton-cholette, second differences, ", crit),
      td(a ~ 0 + q1_in, conversion = "sum", to = "quarterly", method = "denton-cholette", criterion = crit, h = 2),
      sprintf('td(annual ~ 0 + x1, conversion = "sum", to = "quarterly", method = "denton-cholette", criterion = "%s", h = 2)', crit),
      "sum", "sum", list("x1"), "Q")
}
# quarterly from monthly
for (m in c("chow-lin-maxlog", "fernandez")) {
  add(paste0(m, ", monthly from quarterly"), td(quarterly ~ m1_ts, conversion = "sum", to = "monthly", method = m),
      sprintf('td(quarterly ~ m1, conversion = "sum", to = "monthly", method = "%s")', m), "quarterly_sum", "sum", list("m1"), "M")
}

out <- list(
  source = paste0("R ", R.version$major, ".", R.version$minor, ", tempdisagg ", packageVersion("tempdisagg"),
                  " (GPL-3; only its numbers are recorded here), jsonlite ", packageVersion("jsonlite")),
  script = "tests/fixtures/reference/tempdisagg_reference.R",
  data = list(quarterly = list(start = "2000Q1", x1 = x1, x2 = x2),
              annual = list(start = "2000", sum = as.numeric(annual$sum), average = as.numeric(annual$average),
                            first = as.numeric(annual$first), last = as.numeric(annual$last)),
              monthly = list(start = "2005-01", m1 = m1),
              quarterly_low = list(start = "2005Q1", quarterly_sum = as.numeric(quarterly))),
  cases = cases)
cat(toJSON(out, digits = NA, auto_unbox = TRUE, pretty = TRUE, na = "null"))
