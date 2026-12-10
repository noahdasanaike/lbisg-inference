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
                                lambda.grid = 10^(-6:2), folds = 5,
                                seed = 1, cluster = NULL, level = 0.95,
                                control = list(),
                                cv.control = list(factr = 1e7), cores = 1,
                                intercept.penalty = 0) {
  m <- nrow(Y)
  R <- ncol(X)
  K <- ncol(Y) - 1
  groups <- colnames(X)
  categories <- colnames(Y)
  with_int <- lapply(features, function(f) cbind(1, f))
  if (is.null(lambda)) {
    if (ncol(features[[1]]) == 0) {
      lambda <- 0
    } else {
      lambda <- lbisg_cv_lambda_multi(Y, X, n, with_int, lambda.grid, folds,
                                      seed, cv.control, cores,
                                      intercept.penalty)
    }
  }
  theta <- lbisg_multi_fit(Y, X, n, with_int, lambda, control,
                           intercept.penalty)
  eta <- lbisg_multi_eta(theta, with_int, K)
  gamma <- lbisg_multi_gamma(eta, X)

  ## Jacobian of the category shares of each unit with respect to the
  ## coefficients, ordered by group, then free category, then (1, F_gr)
  w <- n / sum(n)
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
  for (k in seq_len(K)) {
    intercepts <- vapply(seq_len(R), function(r) block(r, k)[1], numeric(1))
    H[intercepts, intercepts] <- H[intercepts, intercepts] +
      2 * intercept.penalty * (diag(R) - 1 / R)
  }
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
        se = stats::sd(psi) / sqrt(m), se.cluster = se_cl,
        share = sum(n * X[, r]) / sum(n), max.share = max(X[, r])
      )
    }
  }
  est <- do.call(rbind, rows)
  se <- if (!is.null(cluster)) est$se.cluster else est$se
  est[c("lower", "upper")] <- lbisg_logit_interval(est$estimate, se, z)
  dimnames(eta) <- list(NULL, groups, categories)
  list(estimates = est, eta = eta, gamma = gamma, lambda = lambda,
       theta = theta, Y = Y, X = X, n = n, features = features)
}


# Expected category shares: an array of units by groups by categories, with
# the reference category last. 'designs' is a list with the design matrix
# (1, F_gr) of each group.
lbisg_multi_eta <- function(theta, designs, K) {
  R <- length(designs)
  m <- nrow(designs[[1]])
  coef <- array(theta, c(ncol(designs[[1]]), K, R))
  zeta <- lapply(seq_len(K), function(k) {
    vapply(seq_len(R), function(r) {
      as.numeric(designs[[r]] %*% coef[, k, r])
    }, numeric(m))
  })
  zeta[[K + 1]] <- matrix(0, m, R)
  top <- Reduce(pmax, zeta)
  ez <- lapply(zeta, function(z) exp(z - top))
  total <- Reduce(`+`, ez)
  array(unlist(lapply(ez, `/`, total)), c(m, R, K + 1))
}


# Expected category shares of each unit.
lbisg_multi_gamma <- function(eta, X) {
  gamma <- vapply(seq_len(dim(eta)[3]), function(k) {
    rowSums(X * matrix(eta[, , k], nrow(X)))
  }, numeric(nrow(X)))
  gamma <- pmax(matrix(gamma, nrow(X)), 1e-9)
  gamma / rowSums(gamma)
}


# Fit of the multinomial model: minimizes the weighted multinomial
# quasi-likelihood with ridge penalty 'lambda' on the slopes. The expected
# shares are computed once for each value of the coefficients and shared by
# the objective and the gradient.
lbisg_multi_fit <- function(Y, X, n, designs, lambda, control = list(),
                            intercept.penalty = 0) {
  control <- lbisg_optim_control(control)
  R <- ncol(X)
  K <- ncol(Y) - 1
  q <- ncol(designs[[1]])
  w <- n / sum(n)
  y <- pmax(Y, 1e-5)
  slope_mask <- rep(c(0, rep(1, q - 1)), K * R)
  intercept_dev <- function(theta) {
    a <- matrix(array(theta, c(q, K, R))[1, , ], K, R)
    a - rowMeans(a)
  }
  cache <- new.env(parent = emptyenv())
  evaluate <- function(theta) {
    if (!identical(theta, cache$theta)) {
      cache$theta <- theta
      cache$eta <- lbisg_multi_eta(theta, designs, K)
      cache$gamma <- lbisg_multi_gamma(cache$eta, X)
    }
    cache
  }
  objective <- function(theta) {
    e <- evaluate(theta)
    -sum(w * rowSums(y * log(e$gamma))) +
      lambda * sum((theta * slope_mask)^2) +
      intercept.penalty * sum(intercept_dev(theta)^2)
  }
  gradient <- function(theta) {
    e <- evaluate(theta)
    g_gamma <- -w * y / e$gamma
    out <- array(0, c(q, K, R))
    for (r in seq_len(R)) {
      eta_r <- e$eta[, r, ]
      g_eta <- X[, r] * g_gamma
      total <- rowSums(g_eta * eta_r)
      g_zeta <- eta_r[, seq_len(K), drop = FALSE] *
        (g_eta[, seq_len(K), drop = FALSE] - total)
      out[, , r] <- crossprod(designs[[r]], g_zeta)
    }
    out[1, , ] <- out[1, , ] + 2 * intercept.penalty * intercept_dev(theta)
    as.numeric(out) + 2 * lambda * theta * slope_mask
  }
  ybar <- pmax(colSums(Y * n) / sum(n), 1e-3)
  start <- array(0, c(q, K, R))
  start[1, , ] <- log(ybar[seq_len(K)] / ybar[K + 1])
  opt <- stats::optim(as.numeric(start), objective, gradient,
                      method = "L-BFGS-B", control = control)
  opt$par
}


# Penalty with the smallest squared error of the predicted category shares in
# held-out units, summed over categories and weighted by unit size. The fits
# for each penalty and fold run in parallel on 'cores' cores.
lbisg_cv_lambda_multi <- function(Y, X, n, designs, grid, folds, seed,
                                  control = list(), cores = 1,
                                  intercept.penalty = 0) {
  # Evaluate the inputs before they are sent to the workers of a cluster.
  force(Y)
  force(X)
  force(n)
  force(designs)
  force(control)
  force(intercept.penalty)
  K <- ncol(Y) - 1
  fold <- lbisg_with_seed(
    seed, sample(rep(seq_len(folds), length.out = nrow(Y)))
  )
  tasks <- expand.grid(lambda = grid, fold = seq_len(folds))
  error <- lbisg_parallel_map(seq_len(nrow(tasks)), function(i) {
    train <- fold != tasks$fold[i]
    test <- !train
    theta <- lbisg_multi_fit(
      Y[train, , drop = FALSE], X[train, , drop = FALSE], n[train],
      lapply(designs, function(d) d[train, , drop = FALSE]),
      tasks$lambda[i], control, intercept.penalty
    )
    eta <- lbisg_multi_eta(
      theta, lapply(designs, function(d) d[test, , drop = FALSE]), K
    )
    gamma <- lbisg_multi_gamma(eta, X[test, , drop = FALSE])
    sum(n[test] * rowSums((Y[test, , drop = FALSE] - gamma)^2))
  }, cores)
  total <- tapply(unlist(error), tasks$lambda, sum)
  as.numeric(names(total)[which.min(total)])
}
