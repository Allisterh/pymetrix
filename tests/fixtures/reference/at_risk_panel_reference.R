# The reference values in at_risk_panel_reference.json, for tests/test_at_risk_panel.py:
#     Rscript at_risk_panel_reference.R > at_risk_panel_reference.json
# quantreg's panel quantile regressions on a synthetic panel made here (seed 20261222): 6 entities by 50 periods, two
# regressors, entity effects that differ in location and in scale (so they differ by quantile).
# 1. Fixed effects as dummies: rq(y ~ x + z + factor(entity) - 1, method = "br"), each quantile's coefficients and
#    check-loss objective (the coefficients can be non-unique; the objective is).
# 2. Koenker's (2004) penalised effects: rq.fit.lasso on [1, x, z, dummies] with lambda zero except on the dummies.
#    rq.fit.lasso minimises twice the check loss plus sum lambda_j |b_j|, so pymetrix's penalty is lambda / 2; the
#    objective recorded is pymetrix's: the check loss plus (lambda / 2) sum |a_i|.
library(quantreg)
library(jsonlite)
set.seed(20261222)
N <- 6; T <- 50
entity <- rep(sprintf("e%d", 1:N), each = T)
period <- rep(1:T, N)
loc <- rep(seq(-1, 1.5, length.out = N), each = T)
sc <- rep(seq(0.6, 1.6, length.out = N), each = T)
x <- rnorm(N * T); z <- runif(N * T, -1, 1)
y <- loc + 0.8 * x - 0.4 * z + sc * (1 + 0.3 * x^2)^0.5 * rt(N * T, 6)
d <- data.frame(entity = factor(entity), period = period, y = y, x = x, z = z)
check <- function(u, tau) sum(u * (tau - (u < 0)))
D <- model.matrix(~ entity - 1, d)
X1 <- cbind(1, d$x, d$z, D)
dummies <- list(); lasso <- list()
for (tau in c(0.05, 0.25, 0.5, 0.75, 0.95)) {
  f <- suppressWarnings(rq(y ~ x + z + entity - 1, tau = tau, data = d, method = "br"))
  b <- unname(coef(f))
  dummies[[length(dummies) + 1]] <- list(tau = tau, coef = b, objective = check(d$y - cbind(d$x, d$z, D) %*% b, tau))
  for (penalty in c(0.5, 1)) {
    lam <- c(0, 0, 0, rep(2 * penalty, N))
    g <- rq.fit.lasso(X1, d$y, tau = tau, lambda = lam)
    cf <- unname(g$coefficients)
    lasso[[length(lasso) + 1]] <- list(tau = tau, penalty = penalty, coef = cf,
                                       objective = check(d$y - X1 %*% cf, tau) + penalty * sum(abs(cf[4:(3 + N)])))
  }
}
cat(toJSON(list(name = "quantreg panel quantile regressions", source = paste("R", getRversion(), "quantreg", packageVersion("quantreg")),
                data = list(entity = entity, period = period, y = y, x = x, z = z), dummies = dummies, lasso = lasso),
           digits = NA, auto_unbox = TRUE))
