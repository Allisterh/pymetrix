# The reference values in penalised_disaggregation_glmnet.json: R's glmnet (GPL-2) on a Chow-Lin regression whitened
# here, independently of pymetrix, so that only numbers enter the repository.
# tests/test_disaggregation_penalised.py compares TemporalDisaggregation(..., penalty="lasso", rho=0.6, alpha=a) with
# them.
#
#     Rscript tests/fixtures/reference/penalised_disaggregation_glmnet.R > tests/fixtures/reference/penalised_disaggregation_glmnet.json
#
# Quarterly 2000Q1-2011Q4 (48 quarters, 12 years) plus two quarters of indicators past the last year. Eight indicators,
# correlated random walks; y = 10 + 2 x1 - x2 + 0.5 x3 + AR(1)(0.6) noise, observed as annual sums. With rho fixed at
# 0.6: Sigma = rho^|i-j| / (1 - rho^2), V = C Sigma C', V = L L', Z = L^-1 C X, t = L^-1 Y. The constant is not
# penalised (penalty.factor 0; glmnet rescales the factors to sum to the number of columns, so lambda = alpha k/(k+1));
# the other columns are standardised to unit root mean square after the constant is partialled out, as pymetrix
# does, and glmnet is called with standardize = FALSE, intercept = FALSE. The lasso's objective, (1/2m) RSS +
# lambda sum |b|, does not depend on glmnet's internal scaling of y.
suppressPackageStartupMessages({library(glmnet); library(jsonlite)})
set.seed(2026)
nq <- 50; years <- 12; k <- 8
common <- cumsum(rnorm(nq, 0.3, 1))
X <- sapply(1:k, function(j) 40 + 0.6 * common + cumsum(rnorm(nq, 0.2, 1)))
u <- as.numeric(arima.sim(list(ar = 0.6), n = nq))
yq <- 10 + 2 * X[, 1] - X[, 2] + 0.5 * X[, 3] + u
C <- kronecker(diag(years), t(rep(1, 4))); C <- cbind(C, matrix(0, years, nq - 4 * years))
Y <- as.numeric(C %*% yq)
rho <- 0.6
S <- rho^abs(outer(1:nq, 1:nq, "-")) / (1 - rho^2)
V <- C %*% S %*% t(C); L <- t(chol(V))
Xc <- cbind(1, X)
Z <- forwardsolve(L, C %*% Xc); tt <- forwardsolve(L, Y)
zu <- Z[, 1]; Zp <- Z[, -1]
Zr <- Zp - zu %*% (t(zu) %*% Zp) / sum(zu^2)
s <- sqrt(colMeans(Zr^2))
A <- cbind(zu, sweep(Zp, 2, s, "/"))
pf <- c(0, rep(1, k))
alphas <- c(0.5, 0.1, 0.02)
cases <- lapply(alphas, function(a) {
  g <- glmnet(A, tt, family = "gaussian", alpha = 1, lambda = a * k / (k + 1), penalty.factor = pf, standardize = FALSE,
              intercept = FALSE, thresh = 1e-20, maxit = 1e7)
  b <- as.numeric(coef(g))[-1]
  beta <- c(b[1], b[-1] / s)
  r <- Y - C %*% Xc %*% beta
  series <- as.numeric(Xc %*% beta + S %*% t(C) %*% solve(V, r))
  list(alpha = a, coefficients = beta, series = series)
})
cat(toJSON(list(call = "glmnet(A, t, alpha = 1, lambda = alpha * k / (k + 1), penalty.factor = c(0, 1, ...), standardize = FALSE, intercept = FALSE)",
                glmnet = as.character(packageVersion("glmnet")), rho = rho, X = X, Y = Y, years = years, cases = cases),
           digits = NA, auto_unbox = TRUE, pretty = FALSE))
