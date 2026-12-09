# Multinomial version of the logistic model, for outcomes with several
# mutually exclusive categories (for instance the shares of Democratic,
# Republican and unaffiliated registrants). For group r and category k,
# zeta_grk = a_rk + F_gr' d_rk, and the expected category shares of group r
# are the softmax of (zeta_gr1, ..., zeta_grK, 0), in which the last category
# is the reference. The expected category shares of unit g are
# gamma_gc = sum_r X_gr eta_grc.


# Estimation on unit-level inputs. Y is a matrix of category shares with one
# column for each category, including the reference category in the last
# column. Returns the estimates and the influence scores.
lbisg_ei_core_multi <- function(Y, X, n, features, lambda = NULL,
                                lambda.grid = 10^(-6:-1), folds = 5,
                                seed = 1, cluster = NULL, level = 0.95) {
  m <- nrow(Y)
  R <- ncol(X)
  K <- ncol(Y) - 1
  groups <- colnames(X)
  categories <- colnames(Y)
  if (is.null(lambda)) {
    if (ncol(features[[1]]) == 0) {
      lambda <- 0
    } else {
      lambda <- lbisg_cv_lambda_multi(Y, X, n, features, lambda.grid, folds,
                                      seed)
    }
  }
  theta <- lbisg_multi_fit(Y, X, n, features, lambda)
  eta <- lbisg_multi_eta(theta, features, K)
  gamma <- lbisg_multi_gamma(eta, X)

  ## Jacobian of the category shares of each unit with respect to the
  ## coefficients, ordered by group, then free category, then (1, F_gr)
  w <- n / sum(n)
  with_int <- lapply(features, function(f) cbind(1, f))
  q <- ncol(with_int[[1]])
  P <- R * K * q
  block <- function(r, k) ((r - 1) * K + (k - 1)) * q + seq_len(q)
  jac <- lapply(seq_len(K + 1), function(c) {
    J <- matrix(0, m, P)
    for (r in seq_len(R)) {
      for (k in seq_len(K)) {
        d <- eta[, r, c] * ((c == k) - eta[, r, k])
        J[, block(r, k)] <- X[, r] * d * with_int[[r]]
      }
    }
    J
  })
  penalized <- rep(rep(c(0, rep(1, q - 1)), K), R)
  H <- diag(2 * lambda * penalized + 1e-12, P)
  score <- matrix(0, m, P)
  for (c in seq_len(K + 1)) {
    H <- H + crossprod(jac[[c]] * (w / gamma[, c]), jac[[c]])
    score <- score + jac[[c]] * (w * (Y[, c] / gamma[, c] - 1))
  }
  H_inv_score <- solve(H, t(score))

  ## Influence function of the plug-in estimate of each group and category
  z <- stats::qnorm(1 - (1 - level) / 2)
  rows <- list()
  for (r in seq_len(R)) {
    u <- n * X[, r] / mean(n * X[, r])
    for (k in seq_len(K + 1)) {
      v <- numeric(P)
      for (k2 in seq_len(K)) {
        d <- eta[, r, k] * ((k == k2) - eta[, r, k2])
        v[block(r, k2)] <- colMeans(u * d * with_int[[r]])
      }
      psi <- eta[, r, k] * u + m * as.numeric(v %*% H_inv_score)
      se_cl <- NA_real_
      if (!is.null(cluster)) {
        sums <- rowsum(psi - mean(psi), as.character(cluster))
        se_cl <- sqrt(sum(sums^2)) / m
      }
      rows[[length(rows) + 1]] <- data.frame(
        group = groups[r], category = categories[k],
        estimate = mean(eta[, r, k] * u), onestep = mean(psi),
        se = stats::sd(psi) / sqrt(m), se.cluster = se_cl
      )
    }
  }
  est <- do.call(rbind, rows)
  se <- if (!is.null(cluster)) est$se.cluster else est$se
  est$lower <- est$estimate - z * se
  est$upper <- est$estimate + z * se
  dimnames(eta) <- list(NULL, groups, categories)
  list(estimates = est, eta = eta, gamma = gamma, lambda = lambda,
       theta = theta, Y = Y, X = X, n = n, features = features)
}


# Expected category shares: an array of units by groups by categories, with
# the reference category last.
lbisg_multi_eta <- function(theta, features, K) {
  R <- length(features)
  m <- nrow(features[[1]])
  p <- ncol(features[[1]])
  coef <- array(theta, c(p + 1, K, R))
  zeta <- array(0, c(m, R, K + 1))
  for (r in seq_len(R)) {
    design <- cbind(1, features[[r]])
    zeta[, r, seq_len(K)] <- design %*% coef[, , r]
  }
  top <- apply(zeta, c(1, 2), max)
  ez <- exp(sweep(zeta, c(1, 2), top))
  sweep(ez, c(1, 2), apply(ez, c(1, 2), sum), "/")
}


# Expected category shares of each unit.
lbisg_multi_gamma <- function(eta, X) {
  gamma <- apply(eta, 3, function(e) rowSums(X * e))
  gamma <- pmax(gamma, 1e-9)
  gamma / rowSums(gamma)
}


# Fit of the multinomial model: minimizes the weighted multinomial
# quasi-likelihood with ridge penalty 'lambda' on the slopes.
lbisg_multi_fit <- function(Y, X, n, features, lambda) {
  R <- ncol(X)
  K <- ncol(Y) - 1
  p <- ncol(features[[1]])
  w <- n / sum(n)
  y <- pmax(Y, 1e-5)
  slope_mask <- rep(c(0, rep(1, p)), K * R)
  objective <- function(theta) {
    gamma <- lbisg_multi_gamma(lbisg_multi_eta(theta, features, K), X)
    -sum(w * rowSums(y * log(gamma))) + lambda * sum((theta * slope_mask)^2)
  }
  gradient <- function(theta) {
    eta <- lbisg_multi_eta(theta, features, K)
    gamma <- lbisg_multi_gamma(eta, X)
    g_gamma <- -w * y / gamma
    out <- array(0, c(p + 1, K, R))
    for (r in seq_len(R)) {
      g_eta <- X[, r] * g_gamma
      total <- rowSums(g_eta * eta[, r, ])
      design <- cbind(1, features[[r]])
      for (k in seq_len(K)) {
        out[, k, r] <- crossprod(design, eta[, r, k] * (g_eta[, k] - total))
      }
    }
    as.numeric(out) + 2 * lambda * theta * slope_mask
  }
  ybar <- pmax(colSums(Y * n) / sum(n), 1e-3)
  start <- array(0, c(p + 1, K, R))
  start[1, , ] <- log(ybar[seq_len(K)] / ybar[K + 1])
  opt <- stats::optim(
    as.numeric(start), objective, gradient, method = "L-BFGS-B",
    control = list(maxit = 20000, factr = 10, pgtol = 1e-9)
  )
  opt$par
}


# Penalty with the smallest squared error of the predicted category shares in
# held-out units, summed over categories and weighted by unit size.
lbisg_cv_lambda_multi <- function(Y, X, n, features, grid, folds, seed) {
  K <- ncol(Y) - 1
  fold <- lbisg_with_seed(
    seed, sample(rep(seq_len(folds), length.out = nrow(Y)))
  )
  error <- vapply(grid, function(lambda) {
    sum(vapply(seq_len(folds), function(j) {
      train <- fold != j
      test <- !train
      theta <- lbisg_multi_fit(
        Y[train, , drop = FALSE], X[train, , drop = FALSE], n[train],
        lapply(features, function(f) f[train, , drop = FALSE]), lambda
      )
      eta <- lbisg_multi_eta(
        theta, lapply(features, function(f) f[test, , drop = FALSE]), K
      )
      gamma <- lbisg_multi_gamma(eta, X[test, , drop = FALSE])
      sum(n[test] * rowSums((Y[test, , drop = FALSE] - gamma)^2))
    }, numeric(1)))
  }, numeric(1))
  grid[which.min(error)]
}
