# The reference values in foreco_reconciliation.json: R's FoReco (GPL-3, Girolimetto and Di Fonzo) on a small
# hierarchy, so that only numbers enter the repository. tests/test_reconcile_paths.py compares shrinkage_covariance,
# reconcile (constraints= with covariance=, fixed=, bounds=) and reconcile_paths with them.
#
#     Rscript tests/fixtures/reference/foreco_reconciliation.R > tests/fixtures/reference/foreco_reconciliation.json
#
# Five series, upper first as FoReco orders them: total = A + B, A = AA + AB (bottom: AA, AB, B). Thirty in-sample
# errors, correlated across series; base forecasts for four horizons, AB's near zero so that some are negative.
# Cross-sectional reconciliation treats each horizon on its own with the same n by n covariance: pymetrix's stacked
# covariance is that matrix Kronecker the identity over the horizons.
suppressPackageStartupMessages({library(FoReco); library(jsonlite)})
set.seed(909)
agg <- rbind(c(1, 1, 1), c(1, 1, 0))
nb <- 3; h <- 4; Tn <- 30
L <- matrix(c(1, 0.5, 0.2, 0, 1, 0.4, 0, 0, 1), 3, 3)
eb <- matrix(rnorm(Tn * nb), Tn, nb) %*% L
res <- cbind(eb %*% t(agg) + matrix(rnorm(Tn * 2, 0, 0.5), Tn, 2), eb)  # upper errors are not quite the sums
base <- cbind(matrix(c(20, 21, 19.5, 22), h) + rnorm(h, 0, 1), matrix(c(12, 11, 12.5, 13), h) + rnorm(h, 0, 1),
              matrix(c(9, 8.5, 9.5, 10), h) + rnorm(h), matrix(c(0.6, -0.4, 0.3, -0.2), h) + rnorm(h, 0, 0.2),
              matrix(c(7, 7.5, 6.5, 8), h) + rnorm(h))
colnames(base) <- colnames(res) <- c("total", "A", "AA", "AB", "B")
sh <- shrink_estim(res)
strip <- function(x) unname(as.matrix(unclass(x)[seq_len(nrow(x)), seq_len(ncol(x))]))
tight <- osqp::osqpSettings(eps_abs = 1e-10, eps_rel = 1e-10, polishing = TRUE, max_iter = 100000L, verbose = FALSE)
nn_bpv <- csrec(base, agg_mat = agg, comb = "sam", res = res, nn = "bpv")  # the sample covariance turns AB negative
bnds <- rbind(c(5, 7.6, Inf), c(4, 0.1, Inf))  # B at least 7.6, AB at least 0.1
out <- list(
  names = colnames(base), res = unname(res), base = unname(base),
  shrink = list(lambda = attr(sh, "lambda"), cov = as.matrix(sh)),
  ols = strip(csrec(base, agg_mat = agg, comb = "ols")),
  wls = strip(csrec(base, agg_mat = agg, comb = "wls", res = res)),
  shr = strip(csrec(base, agg_mat = agg, comb = "shr", res = res)),
  sam = strip(csrec(base, agg_mat = agg, comb = "sam", res = res)),
  shr_immutable_total = strip(csrec(base, agg_mat = agg, comb = "shr", res = res, immutable = 1)),
  sam_nonnegative = strip(nn_bpv),
  shr_bounds = strip(csrec(base, agg_mat = agg, comb = "shr", res = res, bounds = bnds, settings = tight)),
  bounds = bnds
)
cat(toJSON(out, digits = NA, auto_unbox = TRUE, matrix = "rowmajor"))
