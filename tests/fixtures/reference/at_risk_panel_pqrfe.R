# The reference values in at_risk_panel_pqrfe.json, for tests/test_at_risk_panel.py:
#     Rscript at_risk_panel_pqrfe.R > at_risk_panel_pqrfe.json
# pqrfe's quantile regression with fixed effects, pqr(effect = "fixed"), on the synthetic panel that
# at_risk_panel_reference.R makes (the same seed and draws, so the same data). pqrfe minimises the log of the check
# loss with L-BFGS-B, a smooth optimiser on a kinked loss, so it reaches an approximate optimum: the test checks that
# pymetrix's exact linear programme does no worse, and that the two fits are close.
# pqrfe's effect = "lasso" is left out: it minimises check loss / n + 1 * sum |a_i| with lambda fixed at 1 and, with no
# column of ones, no intercept, so it is not Koenker's (2004) programme; rq.fit.lasso checks that one.
library(pqrfe)
library(jsonlite)
set.seed(20261222)
N <- 6; T <- 50
entity <- rep(sprintf("e%d", 1:N), each = T)
period <- rep(1:T, N)
loc <- rep(seq(-1, 1.5, length.out = N), each = T)
sc <- rep(seq(0.6, 1.6, length.out = N), each = T)
x <- rnorm(N * T); z <- runif(N * T, -1, 1)
y <- loc + 0.8 * x - 0.4 * z + sc * (1 + 0.3 * x^2)^0.5 * rt(N * T, 6)
subj <- as.integer(factor(entity))
check <- function(u, tau) sum(u * (tau - (u < 0)))
fixed <- list()
for (tau in c(0.05, 0.25, 0.5, 0.75, 0.95)) {
  f <- pqr(cbind(x, z), y, subj, tau = tau, effect = "fixed")
  b <- as.vector(f$beta); a <- as.vector(f$alpha)
  fixed[[length(fixed) + 1]] <- list(tau = tau, coef = c(b, a), objective = check(y - cbind(x, z) %*% b - a[subj], tau))
}
cat(toJSON(list(name = "pqrfe quantile regression with fixed effects", source = paste("R", getRversion(), "pqrfe", packageVersion("pqrfe")),
                y = y, fixed = fixed), digits = NA, auto_unbox = TRUE))
