make_units <- function(G = 200, seed = 3) {
  set.seed(seed)
  X <- matrix(stats::runif(G * 3), G, 3)
  X <- X / rowSums(X)
  colnames(X) <- c("a", "b", "c")
  features <- replicate(3, matrix(stats::rnorm(G * 2), G, 2), simplify = FALSE)
  list(X = X, features = features, n = rep(100, G))
}


test_that("the multinomial gradient matches a numerical derivative", {
  u <- make_units(G = 40)
  Y <- cbind(d = stats::runif(40, 0.2, 0.4), r = stats::runif(40, 0.2, 0.4))
  Y <- cbind(Y, other = 1 - rowSums(Y))
  K <- 2
  p <- 2
  w <- u$n / sum(u$n)
  designs <- lapply(u$features, function(f) cbind(1, f))
  objective <- function(theta) {
    gamma <- lbisginfer:::lbisg_multi_gamma(
      lbisginfer:::lbisg_multi_eta(theta, designs, K), u$X
    )
    -sum(w * rowSums(Y * log(gamma)))
  }
  theta <- stats::rnorm(3 * K * (p + 1), sd = 0.3)
  # the analytic gradient of lbisg_multi_fit with lambda = 0
  eta <- lbisginfer:::lbisg_multi_eta(theta, designs, K)
  gamma <- lbisginfer:::lbisg_multi_gamma(eta, u$X)
  g_gamma <- -w * Y / gamma
  analytic <- array(0, c(p + 1, K, 3))
  for (r in 1:3) {
    g_eta <- u$X[, r] * g_gamma
    total <- rowSums(g_eta * eta[, r, ])
    design <- designs[[r]]
    for (k in 1:K) {
      analytic[, k, r] <- crossprod(design, eta[, r, k] * (g_eta[, k] - total))
    }
  }
  numerical <- vapply(seq_along(theta), function(i) {
    h <- 1e-6
    e <- replace(numeric(length(theta)), i, h)
    (objective(theta + e) - objective(theta - e)) / (2 * h)
  }, numeric(1))
  expect_equal(as.numeric(analytic), numerical, tolerance = 1e-6)
})


test_that("constant category rates are recovered with known composition", {
  u <- make_units()
  rates <- rbind(a = c(0.2, 0.5, 0.3), b = c(0.7, 0.1, 0.2),
                 c = c(0.4, 0.3, 0.3))
  colnames(rates) <- c("d", "r", "other")
  Y <- u$X %*% rates
  out <- lbisginfer:::lbisg_ei_core_multi(Y, u$X, u$n, u$features,
                                          lambda = 1e-4)
  est <- out$estimates
  got <- est$estimate[order(est$group, match(est$category, colnames(rates)))]
  expect_equal(got, as.numeric(t(rates)), tolerance = 1e-4)
  sums <- tapply(est$estimate, est$group, sum)
  expect_equal(as.numeric(sums), rep(1, 3), tolerance = 1e-8)
})


test_that("with one free category the multinomial model equals the binary", {
  u <- make_units()
  y <- as.numeric(u$X %*% c(0.3, 0.6, 0.45)) +
    stats::rnorm(nrow(u$X), sd = 0.02)
  binary <- lbisginfer:::lbisg_ei_core(y, u$X, u$n, u$features, lambda = 1e-3)
  multi <- lbisginfer:::lbisg_ei_core_multi(
    cbind(y = y, other = 1 - y), u$X, u$n, u$features, lambda = 1e-3
  )
  first <- multi$estimates[multi$estimates$category == "y", ]
  expect_equal(first$estimate, binary$estimates$estimate, tolerance = 1e-5)
  expect_equal(first$se, binary$estimates$se, tolerance = 1e-4)
})


test_that("parallel cross-validation chooses the same penalty as serial", {
  skip_on_cran()
  skip_if_not_installed("lbisginfer")
  u <- make_units(G = 120)
  y <- as.numeric(u$X %*% c(0.3, 0.6, 0.45)) +
    stats::rnorm(nrow(u$X), sd = 0.02)
  grid <- c(1e-4, 1e-2)
  # inputs passed as unevaluated expressions, as from a calling function
  run <- function(cores) {
    lbisginfer:::lbisg_cv_lambda(y + 0, u$X[, , drop = FALSE], u$n * 1,
                                 lapply(u$features, identity), grid, 3, 1,
                                 cores = cores)
  }
  serial <- run(1)
  parallel <- run(2)
  expect_equal(parallel, serial)
})
