#' Ecological inference with lBISG probabilities and own-group covariates
#'
#' Estimates the rate of an outcome in each group from the outcome shares of
#' units, using the individual lBISG probabilities for the composition of each
#' unit and the features of the members of each group, such as their names,
#' as covariates. The expected
#' rate of group \eqn{r} in unit \eqn{g} is
#' \deqn{\eta_r(Z_g, q_{gr}) = \Lambda(a_r + F_{gr}^\top d_r), \quad
#'   F_{gr} = (\Phi_g, q_{gr}),}
#' where \eqn{\Lambda} is the logistic function, \eqn{\Phi_g} is a
#' tensor-product Sobolev basis of the unit covariates (omitted when there are
#' none), and \eqn{q_{gr}} are the own-group covariates of
#' \code{\link{lbisg_group_covariates}}. The expected outcome share of unit
#' \eqn{g} is \eqn{\gamma_g = \sum_r X_{gr}\eta_r}, where \eqn{X_{gr}} is the
#' average probability of group \eqn{r} among the people in unit \eqn{g}. This
#' model satisfies coarsening at random given the unit covariates and the
#' group covariates (McCartan and Kuriwaki 2025).
#'
#' The coefficients minimize the quasi-binomial negative log-likelihood of the
#' outcome shares, weighted by the number of people in each unit, with a ridge
#' penalty on the slopes. The penalty is chosen by cross-validation over units.
#' The estimate of the rate of group \eqn{r} is the plug-in
#' \eqn{\hat\beta_r = \sum_g n_g X_{gr}\hat\eta_{gr} / \sum_g n_g X_{gr}},
#' which lies between zero and one. The standard errors are obtained from the
#' influence function
#' \eqn{\psi_{gr} = \hat\eta_{gr}u_{gr} + \hat\omega_{gr}(Y_g - \hat\gamma_g)},
#' in which \eqn{\hat\omega_{gr}} is the Riesz weight implied by the fitted
#' model. The mean of \eqn{\psi_{gr}} over units is the one-step estimate,
#' which corrects the plug-in estimate for the bias of the penalty.
#'
#' @param probs Group probabilities with one row for each person: an object of
#'   class \code{"lbisg"}, the output of
#'   \code{wru::predict_race(model = "lBISG")}, or a matrix with the groups as
#'   column names (see \code{\link{lbisg_probs}}).
#' @param unit Unit identifier of each person, for instance the precinct.
#' @param y Observed outcome share of each unit: a numeric vector named by
#'   unit identifier, or a data frame with the columns \code{unit} and
#'   \code{y}. For an outcome with several mutually exclusive categories, such
#'   as the shares of Democratic, Republican and unaffiliated registrants,
#'   \code{y} is a data frame with the column \code{unit} and one column for
#'   each category, or a matrix with the unit identifiers as row names. The
#'   model is then multinomial: the expected category shares of each group
#'   are a softmax of one linear index for each category, the shares of each
#'   group sum to one, and the last category is the reference. When the shares
#'   of a unit sum to less than one, a residual category \code{other} is
#'   added as the reference.
#' @param features Features of individuals with one row for each person,
#'   usually from \code{\link{lbisg_features}}: the components of embedded
#'   text fields, such as first names and surnames, and other attributes, such
#'   as age or sex. Each feature is averaged over the members of each group in
#'   each unit and enters the model of that group (see
#'   \code{\link{lbisg_group_covariates}}). With \code{NULL}, the model uses
#'   no own-group covariates. The features should be determined before the
#'   outcome. A feature close to the outcome, such as turnout in an earlier
#'   election for an outcome of turnout, can make the estimates of small
#'   groups unstable.
#' @param covariates Optional unit covariates: a data frame with one row for
#'   each unit and the unit identifiers as row names or as a column
#'   \code{unit}. The numeric columns enter the basis.
#' @param cluster Optional cluster of each unit for the standard errors, for
#'   instance the county: a vector named by unit identifier, or the name of a
#'   column of \code{covariates}.
#' @param n Optional number of people in each unit, named by unit identifier.
#'   By default, the number of rows of \code{probs} in each unit.
#' @param basis.terms Number of terms of the tensor-product Sobolev basis of
#'   the unit covariates (\code{bases::b_tpsob}).
#' @param lambda Ridge penalty. With \code{NULL}, the penalty is chosen by
#'   cross-validation from \code{lambda.grid}, which requires one fit for each
#'   candidate penalty and fold. Supplying a penalty, for instance one chosen
#'   by cross-validation for a similar outcome, replaces these fits with a
#'   single fit.
#' @param lambda.grid Candidate penalties.
#' @param folds Number of folds of units for the cross-validation.
#' @param shrink Shrinkage constant of \code{\link{lbisg_group_covariates}}.
#' @param seed Seed for the assignment of units to folds.
#' @param level Confidence level of the intervals.
#' @param control Options of the optimizer \code{stats::optim} (method
#'   \code{"L-BFGS-B"}): \code{maxit}, \code{factr} and \code{pgtol}. The
#'   default \code{factr} of 10 stops the optimizer close to machine
#'   precision. A larger value, such as the default of \code{optim} (1e7),
#'   is faster but can stop the optimizer early along the flat directions of
#'   the objective for small groups, which moves their estimates.
#' @param cv.control Options of the optimizer for the fits of the
#'   cross-validation, which only rank the candidate penalties. The default
#'   \code{factr} of 1e7 makes these fits several times faster than the final
#'   fit, which uses \code{control}.
#' @param intercept.penalty Penalty on the deviations of the intercepts of the
#'   groups from their mean, which pulls the baseline rate of each group
#'   towards the common baseline. The default of 0 leaves the intercepts
#'   unpenalized. A positive value stabilizes groups with little geographic
#'   variation, but it biases the differences between groups towards zero, for
#'   large groups as well as small ones. Use it only where the diagnostics
#'   \code{share} and \code{max.share} show groups that the data cannot
#'   identify, and report it.
#' @param cores Number of cores for the cross-validation fits. Forked
#'   processes are used where available, and a socket cluster on Windows,
#'   where the package must be installed for the workers to load it.
#' @return An object of class \code{"lbisg_ei"}, a list with
#'   \code{estimates} (a data frame with the plug-in estimate, the one-step
#'   estimate, the standard errors, the confidence interval, computed on the
#'   logit scale so that it lies between zero and one, and two diagnostics of
#'   identification for each group: \code{share}, the share of the group among
#'   all people, and \code{max.share}, the largest share of the group in any
#'   unit. A group whose largest share is small varies little across units,
#'   and its rate depends heavily on the model),
#'   \code{units} (the composition, outcome share and size of each unit),
#'   \code{eta} (the fitted expected rates), \code{lambda}, and the inputs
#'   that \code{\link{lbisg_ei_sensitivity}} requires.
#' @references McCartan, C. and S. Kuriwaki (2025). Identification and
#'   semiparametric estimation of conditional means from aggregate data.
#'   arXiv:2509.20194.
#' @export
lbisg_ei <- function(probs, unit, y, features = NULL, covariates = NULL,
                     cluster = NULL, n = NULL, basis.terms = 100,
                     lambda = NULL, lambda.grid = 10^(-6:2), folds = 5,
                     shrink = 3, seed = 1, level = 0.95, control = list(),
                     cv.control = list(factr = 1e7), cores = 1,
                     intercept.penalty = 0) {
  if (is.matrix(probs) && !any(grepl("^pred\\.", colnames(probs)))) {
    if (is.null(colnames(probs))) {
      stop("A probability matrix requires the groups as column names.")
    }
    probs <- probs / rowSums(probs)
  } else {
    probs <- lbisg_probs(probs)
  }
  if (length(unit) != nrow(probs)) {
    stop("'unit' requires one entry for each person.")
  }
  groups <- colnames(probs)

  ## Composition, size and outcome of each unit
  unit_f <- factor(unit)
  ids <- levels(unit_f)
  unit_idx <- as.integer(unit_f)
  counts <- tabulate(unit_idx, length(ids))
  X <- rowsum(probs, unit_idx) / counts
  rownames(X) <- ids
  size <- if (is.null(n)) counts else as.numeric(lbisg_align(n, ids, "n"))
  Y <- lbisg_align_outcome(y, ids)
  multinomial <- ncol(Y) > 1
  keep <- stats::complete.cases(Y)
  if (!all(keep)) {
    warning(sum(!keep), " units without an outcome share are dropped.")
  }

  ## Basis of the unit covariates
  Phi <- NULL
  clusters <- NULL
  if (!is.null(covariates)) {
    covariates <- lbisg_align_covariates(covariates, ids)
    if (is.character(cluster) && length(cluster) == 1 &&
        cluster %in% names(covariates)) {
      clusters <- covariates[[cluster]]
      covariates[[cluster]] <- NULL
    }
    numeric_cols <- vapply(covariates, is.numeric, logical(1))
    Z <- covariates[, numeric_cols, drop = FALSE]
    if (ncol(Z) > 0) {
      Z[] <- lapply(Z, function(v) {
        v[!is.finite(v)] <- stats::median(v, na.rm = TRUE)
        v
      })
      Phi <- bases::b_tpsob(as.matrix(Z), p = basis.terms)
      Phi <- scale(Phi[, apply(Phi, 2, stats::sd) > 1e-10, drop = FALSE])
    }
  }
  if (is.null(clusters) && !is.null(cluster)) {
    clusters <- lbisg_align(cluster, ids, "cluster")
  }

  ## Own-group covariates: averages of the features of individuals
  Q <- NULL
  if (!is.null(features)) {
    if (nrow(lbisg_feature_matrix(features)) != nrow(probs)) {
      stop("'features' requires one row for each person.")
    }
    Q <- lbisg_group_covariates(probs, features, unit, shrink = shrink)
    Q <- lapply(Q, function(q) lbisg_drop_constant(q[ids, , drop = FALSE]))
  }
  features <- lapply(groups, function(r) {
    cbind(matrix(0, length(ids), 0), Phi, if (!is.null(Q)) Q[[r]])
  })
  names(features) <- groups

  core <- if (multinomial) lbisg_ei_core_multi else lbisg_ei_core
  fit <- core(
    Y = if (multinomial) Y[keep, , drop = FALSE] else Y[keep, 1],
    X = X[keep, , drop = FALSE],
    n = size[keep],
    features = lapply(features, function(f) f[keep, , drop = FALSE]),
    lambda = lambda, lambda.grid = lambda.grid, folds = folds, seed = seed,
    cluster = if (!is.null(clusters)) clusters[keep] else NULL,
    level = level, control = control, cv.control = cv.control, cores = cores,
    intercept.penalty = intercept.penalty
  )
  fit$multinomial <- multinomial
  fit$units <- data.frame(unit = ids[keep], n = size[keep],
                          Y[keep, , drop = FALSE],
                          X[keep, , drop = FALSE], check.names = FALSE)
  fit$covariates <- list(
    Phi = if (!is.null(Phi)) Phi[keep, , drop = FALSE] else NULL,
    Q = if (!is.null(Q)) lapply(Q, function(q) q[keep, , drop = FALSE])
  )
  fit$settings <- list(lambda.grid = lambda.grid, folds = folds, seed = seed,
                       level = level,
                       cluster = if (!is.null(clusters)) clusters[keep],
                       control = control, cv.control = cv.control,
                       cores = cores, intercept.penalty = intercept.penalty)
  fit$call <- match.call()
  class(fit) <- "lbisg_ei"
  fit
}


#' @export
print.lbisg_ei <- function(x, ...) {
  cat("lBISG ecological inference for", nrow(x$units), "units, penalty",
      format(x$lambda), "\n")
  print(x$estimates, row.names = FALSE, digits = 4)
  invisible(x)
}


# Estimation on unit-level inputs: Y (outcome shares), X (composition), n (unit
# sizes) and 'features', a list with one matrix of unit features for each
# group (all with the same number of columns). Returns the estimates, the
# influence scores and the Riesz weights.
lbisg_ei_core <- function(Y, X, n, features, lambda = NULL,
                          lambda.grid = 10^(-6:2), folds = 5, seed = 1,
                          cluster = NULL, level = 0.95, control = list(),
                          cv.control = list(factr = 1e7), cores = 1,
                          intercept.penalty = 0) {
  m <- length(Y)
  R <- ncol(X)
  groups <- colnames(X)
  if (is.null(lambda)) {
    if (ncol(features[[1]]) == 0) {
      lambda <- 0
    } else {
      lambda <- lbisg_cv_lambda(Y, X, n, features, lambda.grid, folds, seed,
                                cv.control, cores, intercept.penalty)
    }
  }
  theta <- lbisg_logit_fit(Y, X, n, features, lambda, control = control,
                           intercept.penalty = intercept.penalty)
  eta <- lbisg_logit_eta(theta, features)
  colnames(eta) <- groups
  gamma <- pmin(pmax(rowSums(X * eta), 1e-9), 1 - 1e-9)

  ## Influence function of the plug-in estimate
  w <- n / sum(n)
  slope <- eta * (1 - eta)
  with_int <- lapply(features, function(f) cbind(1, f))
  q <- ncol(with_int[[1]])
  D <- do.call(cbind, lapply(seq_len(R), function(r) {
    X[, r] * slope[, r] * with_int[[r]]
  }))
  wt <- w / (gamma * (1 - gamma))
  penalized <- rep(c(0, rep(1, q - 1)), R)
  H <- crossprod(D * wt, D) + diag(2 * lambda * penalized, R * q) +
    diag(1e-12, R * q)
  intercepts <- (seq_len(R) - 1) * q + 1
  H[intercepts, intercepts] <- H[intercepts, intercepts] +
    2 * intercept.penalty * (diag(R) - 1 / R)
  H_inv_D <- solve(H, t(D * wt))

  psi <- matrix(NA_real_, m, R, dimnames = list(NULL, groups))
  omega <- psi
  est <- data.frame(group = groups, estimate = NA_real_, onestep = NA_real_,
                    se = NA_real_, se.cluster = NA_real_)
  for (r in seq_len(R)) {
    u <- n * X[, r] / mean(n * X[, r])
    v <- numeric(R * q)
    v[(r - 1) * q + seq_len(q)] <- colMeans(u * slope[, r] * with_int[[r]])
    omega[, r] <- m * as.numeric(v %*% H_inv_D)
    psi[, r] <- eta[, r] * u + omega[, r] * (Y - gamma)
    est$estimate[r] <- mean(eta[, r] * u)
    est$onestep[r] <- mean(psi[, r])
    est$se[r] <- stats::sd(psi[, r]) / sqrt(m)
    if (!is.null(cluster)) {
      sums <- rowsum(psi[, r] - mean(psi[, r]), as.character(cluster))
      est$se.cluster[r] <- sqrt(sum(sums^2)) / m
    }
  }
  z <- stats::qnorm(1 - (1 - level) / 2)
  se <- if (!is.null(cluster)) est$se.cluster else est$se
  est[c("lower", "upper")] <- lbisg_logit_interval(est$estimate, se, z)
  est$share <- colSums(n * X) / sum(n)
  est$max.share <- apply(X, 2, max)

  list(estimates = est, eta = eta, gamma = gamma, psi = psi, omega = omega,
       lambda = lambda, theta = theta, Y = Y, X = X, n = n,
       features = features)
}


# Fit of the logistic model: minimizes the quasi-binomial negative
# log-likelihood weighted by unit size, with ridge penalty 'lambda' on the
# slopes. The intercepts are not penalized. 'start' optionally gives the
# starting coefficients (intercepts first, then the slopes of each group).
lbisg_logit_fit <- function(Y, X, n, features, lambda, start = NULL,
                            control = list(), intercept.penalty = 0) {
  R <- ncol(X)
  p <- ncol(features[[1]])
  w <- n / sum(n)
  y <- pmin(pmax(Y, 1e-5), 1 - 1e-5)
  slopes <- function(theta) matrix(theta[-seq_len(R)], p, R)
  cache <- new.env(parent = emptyenv())
  fitted <- function(theta) {
    if (!identical(theta, cache$theta)) {
      cache$theta <- theta
      cache$eta <- lbisg_logit_eta(theta, features)
      cache$mu <- pmin(pmax(rowSums(X * cache$eta), 1e-9), 1 - 1e-9)
    }
    cache
  }
  objective <- function(theta) {
    f <- fitted(theta)
    a <- theta[seq_len(R)]
    -sum(w * (y * log(f$mu) + (1 - y) * log(1 - f$mu))) +
      lambda * sum(slopes(theta)^2) + intercept.penalty * sum((a - mean(a))^2)
  }
  gradient <- function(theta) {
    f <- fitted(theta)
    g_eta <- (-w * (y / f$mu - (1 - y) / (1 - f$mu))) * X * f$eta *
      (1 - f$eta)
    g_slopes <- numeric(0)
    if (p > 0) {
      g_slopes <- vapply(seq_len(R), function(r) {
        as.numeric(crossprod(features[[r]], g_eta[, r]))
      }, numeric(p))
    }
    a <- theta[seq_len(R)]
    c(colSums(g_eta) + 2 * intercept.penalty * (a - mean(a)),
      as.numeric(g_slopes) + 2 * lambda * as.numeric(slopes(theta)))
  }
  if (is.null(start)) {
    a0 <- stats::qlogis(min(max(stats::weighted.mean(Y, n), 0.01), 0.99))
    start <- c(rep(a0, R), rep(0, R * p))
  }
  opt <- stats::optim(start, objective, gradient, method = "L-BFGS-B",
                      control = lbisg_optim_control(control))
  opt$par
}


# Fitted expected rates (one column for each group) from the coefficients.
lbisg_logit_eta <- function(theta, features) {
  R <- length(features)
  p <- ncol(features[[1]])
  a <- theta[seq_len(R)]
  d <- matrix(theta[-seq_len(R)], p, R)
  m <- nrow(features[[1]])
  linear <- vapply(seq_len(R), function(r) {
    if (p == 0) {
      return(rep(a[r], m))
    }
    a[r] + as.numeric(features[[r]] %*% d[, r])
  }, numeric(m))
  stats::plogis(linear)
}


# Penalty with the smallest squared error of the predicted outcome shares in
# held-out units, weighted by unit size. The fits for each penalty and fold
# run in parallel on 'cores' cores.
lbisg_cv_lambda <- function(Y, X, n, features, grid, folds, seed,
                            control = list(), cores = 1,
                            intercept.penalty = 0) {
  # Evaluate the inputs before they are sent to the workers of a cluster.
  force(Y)
  force(X)
  force(n)
  force(features)
  force(control)
  force(intercept.penalty)
  fold <- lbisg_with_seed(
    seed, sample(rep(seq_len(folds), length.out = length(Y)))
  )
  tasks <- expand.grid(lambda = grid, fold = seq_len(folds))
  error <- lbisg_parallel_map(seq_len(nrow(tasks)), function(i) {
    train <- fold != tasks$fold[i]
    test <- !train
    theta <- lbisg_logit_fit(
      Y[train], X[train, , drop = FALSE], n[train],
      lapply(features, function(f) f[train, , drop = FALSE]),
      tasks$lambda[i], control = control,
      intercept.penalty = intercept.penalty
    )
    eta <- lbisg_logit_eta(
      theta, lapply(features, function(f) f[test, , drop = FALSE])
    )
    sum(n[test] * (Y[test] - rowSums(X[test, , drop = FALSE] * eta))^2)
  }, cores)
  total <- tapply(unlist(error), tasks$lambda, sum)
  as.numeric(names(total)[which.min(total)])
}


# Evaluate 'expr' with a given seed, restoring the random number state.
lbisg_with_seed <- function(seed, expr) {
  if (exists(".Random.seed", envir = globalenv())) {
    old <- get(".Random.seed", envir = globalenv())
    on.exit(assign(".Random.seed", old, envir = globalenv()))
  }
  set.seed(seed)
  expr
}


# Drop the constant columns of a matrix.
lbisg_drop_constant <- function(M) {
  M <- as.matrix(M)
  M[, apply(M, 2, stats::sd) > 1e-12, drop = FALSE]
}


# Confidence interval on the logit scale (delta method), which lies inside
# (0, 1).
lbisg_logit_interval <- function(estimate, se, z) {
  b <- pmin(pmax(estimate, 1e-9), 1 - 1e-9)
  se_logit <- se / (b * (1 - b))
  data.frame(lower = stats::plogis(stats::qlogis(b) - z * se_logit),
             upper = stats::plogis(stats::qlogis(b) + z * se_logit))
}


# Standardize the columns of a matrix, dropping constant columns.
lbisg_scale <- function(M) {
  M <- as.matrix(M)
  sds <- apply(M, 2, stats::sd)
  scale(M[, sds > 1e-12, drop = FALSE])
}


# A per-unit input, given as a vector named by unit identifier or as a data
# frame with a column 'unit' and a value column (named 'what', or else the
# first other column), aligned to the unit identifiers 'ids'.
lbisg_align <- function(x, ids, what) {
  if (is.data.frame(x)) {
    if (!("unit" %in% names(x))) {
      stop("A data frame for '", what, "' requires a column 'unit'.")
    }
    col <- if (what %in% names(x)) what else setdiff(names(x), "unit")[1]
    x <- stats::setNames(x[[col]], as.character(x$unit))
  }
  if (is.null(names(x))) {
    stop("'", what, "' must be named by unit identifier.")
  }
  out <- x[match(ids, names(x))]
  names(out) <- ids
  if (what != "y" && anyNA(out)) {
    stop("'", what, "' is missing for some units.")
  }
  out
}


# Outcome shares aligned to the unit identifiers 'ids', as a matrix with one
# column for each category. A single outcome share gives one column. With
# several categories whose shares do not sum to one, a residual category
# 'other' is added; the last column is the reference category.
lbisg_align_outcome <- function(y, ids) {
  if (is.data.frame(y) && sum(names(y) != "unit") > 1) {
    if (!("unit" %in% names(y))) {
      stop("A data frame for 'y' requires a column 'unit'.")
    }
    Y <- as.matrix(y[, setdiff(names(y), "unit"), drop = FALSE])
    rownames(Y) <- as.character(y$unit)
  } else if (is.matrix(y) && ncol(y) > 1) {
    if (is.null(rownames(y))) {
      stop("An outcome matrix requires the unit identifiers as row names.")
    }
    Y <- y
  } else {
    Y <- matrix(lbisg_align(y, ids, "y"), ncol = 1,
                dimnames = list(ids, "y"))
    return(Y)
  }
  if (is.null(colnames(Y))) {
    stop("The outcome categories require column names.")
  }
  Y <- Y[match(ids, rownames(Y)), , drop = FALSE]
  rownames(Y) <- ids
  total <- rowSums(Y)
  if (any(total > 1 + 1e-6, na.rm = TRUE)) {
    stop("The outcome shares of some units sum to more than one.")
  }
  if (any(total < 1 - 1e-6, na.rm = TRUE)) {
    Y <- cbind(Y, other = pmax(0, 1 - total))
  }
  Y
}


# Unit covariates aligned to the unit identifiers 'ids'.
lbisg_align_covariates <- function(covariates, ids) {
  covariates <- as.data.frame(covariates)
  key <- if ("unit" %in% names(covariates)) {
    as.character(covariates$unit)
  } else {
    rownames(covariates)
  }
  covariates$unit <- NULL
  idx <- match(ids, key)
  if (anyNA(idx)) {
    stop("'covariates' has no row for ", sum(is.na(idx)), " units.")
  }
  covariates[idx, , drop = FALSE]
}
