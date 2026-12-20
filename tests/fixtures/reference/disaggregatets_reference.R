# The reference values in disaggregatets_reference.json: R's DisaggregateTS 3.0.1 (Mosley, Eckley and Gibberd; GPL-3)
# on synthetic data made here, so that only numbers (the inputs and DisaggregateTS's outputs), never its code, enter the
# repository. tests/test_disaggregation_penalised.py compares TemporalDisaggregation(method="sparse-chow-lin") (spTD),
# "sparse-chow-lin-adaptive" (adaptive-spTD) and "chow-lin" with them.
#
#     Rscript tests/fixtures/reference/disaggregatets_reference.R > tests/fixtures/reference/disaggregatets_reference.json
#
# Needs DisaggregateTS (CRAN) and jsonlite. Quarterly: 20 years (80 quarters) plus two quarters of indicators past the
# last year. Twelve AR(1) indicators around 20, of which x1 and x2 matter: y = 10 + 3 x1 - 2 x2 + AR(1)(0.6) noise,
# observed as annual sums. X holds a column of ones first (DisaggregateTS has no intercept of its own), so the
# formula is y ~ x1 + ... + x12 with its constant. A second case has 30 indicators (more than the 20 annual values).
suppressPackageStartupMessages({library(DisaggregateTS); library(jsonlite)})
set.seed(2026)
make <- function(p, years = 20, extra = 2) {
  nq <- 4 * years + extra
  X <- sapply(1:p, function(j) 20 + as.numeric(arima.sim(list(ar = 0.8), n = nq)))
  u <- as.numeric(arima.sim(list(ar = 0.6), n = nq, sd = 0.5))
  yq <- 10 + 3 * X[, 1] - 2 * X[, 2] + u
  Y <- matrix(colSums(matrix(yq[1:(4 * years)], nrow = 4)), ncol = 1)
  list(X = X, Y = Y, years = years)
}
run <- function(d, methods) {
  Xc <- cbind(1, d$X)
  out <- lapply(methods, function(m) {
    r <- disaggregate(d$Y, Xc, aggMat = "sum", aggRatio = 4, method = m)
    list(method = m, series = as.numeric(r$y_Est), coefficients = as.numeric(r$beta_Est), rho = r$rho_Est)
  })
  list(X = d$X, Y = as.numeric(d$Y), years = d$years, results = out)
}
cases <- list(run(make(12), c("spTD", "adaptive-spTD", "Chow-Lin")), run(make(30), c("spTD", "adaptive-spTD")))  # Chow-Lin needs p < m
cat(toJSON(list(call = "disaggregate(Y, cbind(1, X), aggMat = 'sum', aggRatio = 4, method = m)",
                DisaggregateTS = as.character(packageVersion("DisaggregateTS")), cases = cases),
           digits = NA, auto_unbox = TRUE, pretty = FALSE))
