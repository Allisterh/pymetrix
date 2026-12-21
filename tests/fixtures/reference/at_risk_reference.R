# The reference values in at_risk_reference.json, for tests/test_at_risk.py:
#     Rscript at_risk_reference.R > at_risk_reference.json
# 1. quantreg's rq (Barrodale-Roberts) and rq.fit.fnc (inequality-constrained) on synthetic data made here (seed 20261221):
#    each quantile's coefficients and check-loss objective, unconstrained and with an inflation-at-risk style constraint
#    (a + b = 1 as two inequalities, 0 <= a, b <= 1).
# 2. sn's skewed t (qst, pst, dst, st.cumulants) at the 188 parameter sets atRisk 0.2.0 ships (data_param_histo_US: its
#    one-quarter-ahead skewed-t fits) and a few more: quantiles, the distribution function, expected shortfall and
#    longrise by integrate(), and the moments. Only atRisk's recorded parameters are used, not its data (no NFCI).
library(quantreg)
library(sn)
library(atRisk)
library(jsonlite)
set.seed(20261221)
n <- 160
a <- runif(n, 0, 4); b <- runif(n, 0, 4); c <- rnorm(n)
y <- 0.3 + 0.7 * a + 0.5 * b - 0.5 * c + (1 + 0.3 * abs(c)) * rt(n, 5)
X <- cbind(1, a, b, c)
check <- function(u, tau) sum(u * (tau - (u < 0)))
fits <- list()
for (tau in c(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)) {
  f <- rq(y ~ a + b + c, tau = tau, method = "br")
  R <- rbind(c(0, 1, 1, 0), c(0, -1, -1, 0), c(0, 1, 0, 0), c(0, -1, 0, 0), c(0, 0, 1, 0), c(0, 0, -1, 0))
  r <- c(1, -1, 0, -1, 0, -1)
  g <- rq.fit.fnc(X, y, R = R, r = r, tau = tau)
  fits[[length(fits) + 1]] <- list(tau = tau, coef = unname(coef(f)), objective = check(y - X %*% coef(f), tau),
                                   constrained = unname(g$coefficients), constrained_objective = check(y - X %*% g$coefficients, tau))
}
data("data_param_histo_US", package = "atRisk")
P <- as.matrix(data_param_histo_US)
extra <- rbind(c(1, 2, -3, 6), c(0, 0.5, 1.5, 20), c(-2, 1, 0, 4), c(0.3, 1.2, 8, 3), c(2, 1.5, -0.4, 50))
params <- rbind(P, extra)
levels <- c(0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
dist <- lapply(seq_len(nrow(params)), function(i) {
  p <- params[i, ]
  q <- qst(levels, xi = p[1], omega = p[2], alpha = p[3], nu = p[4], tol = 1e-12, method = 0)
  pts <- p[1] + p[2] * c(-3, -1, 0, 1, 3)
  d <- function(x) dst(x, xi = p[1], omega = p[2], alpha = p[3], nu = p[4])
  es <- integrate(function(x) x * d(x), -Inf, q[2], rel.tol = 1e-10)$value / 0.05
  lr <- integrate(function(x) x * d(x), q[8], Inf, rel.tol = 1e-10)$value / 0.05
  k <- if (p[4] > 4) st.cumulants(xi = p[1], omega = p[2], alpha = p[3], nu = p[4], n = 4) else rep(NA, 4)
  list(params = unname(p), quantiles = q, points = unname(pts),
       cdf = pst(pts, xi = p[1], omega = p[2], alpha = p[3], nu = p[4], method = 2),
       shortfall = es, longrise = lr,
       moments = if (p[4] > 4) c(k[1], sqrt(k[2]), k[3] / k[2]^1.5, k[4] / k[2]^2 + 3) else NULL)
})
sn_q <- lapply(c(-6.8, -1, 0, 2.5), function(al) qsn(levels, xi = 3.4, omega = 2.3, alpha = al, tau = 0, solver = "RFB"))
out <- list(
  name = "At risk: quantreg's quantile regressions (synthetic data) and sn's skewed t at atRisk's recorded parameters",
  source = paste0("R ", R.version$major, ".", R.version$minor, ", quantreg ", packageVersion("quantreg"), ", sn ",
                  packageVersion("sn"), ", atRisk ", packageVersion("atRisk"),
                  ": rq(method = 'br'), rq.fit.fnc; qst(method = 0, tol = 1e-12), pst(method = 2), dst, st.cumulants, qsn; ",
                  "atRisk's data_param_histo_US (rows 1-188) and five more parameter sets"),
  data = list(y = y, a = a, b = b, c = c),
  quantreg = fits,
  levels = levels,
  skewt = dist,
  skewnormal = list(xi = 3.4, omega = 2.3, alpha = c(-6.8, -1, 0, 2.5), quantiles = sn_q))
cat(toJSON(out, digits = NA, auto_unbox = TRUE))
