# Simulated data: people in units, with three groups whose shares vary across
# units. Within each group, a subtype is more common where the group is
# concentrated and has a different outcome rate, and the names of each person
# indicate the group and the subtype.
simulate_units <- function(G = 300, seed = 2, confounded = TRUE) {
  set.seed(seed)
  groups <- c("whi", "bla", "his")
  units <- sprintf("u%03d", seq_len(G))
  size <- sample(150:400, G, replace = TRUE)
  comp <- t(vapply(seq_len(G), function(g) {
    a <- stats::rgamma(3, shape = c(3, 1, 0.7))
    a / sum(a)
  }, numeric(3)))
  colnames(comp) <- groups

  unit <- rep(units, size)
  race <- unlist(lapply(seq_len(G), function(g) {
    sample(groups, size[g], replace = TRUE, prob = comp[g, ])
  }))
  share_own <- comp[cbind(match(unit, units), match(race, groups))]
  subtype <- stats::rbinom(length(unit), 1, stats::plogis(-1 + 3 * share_own))
  base <- c(whi = -0.8, bla = 1.5, his = 0)
  effect <- if (confounded) 1.2 else 0
  y_ind <- stats::rbinom(length(unit), 1,
                         stats::plogis(base[race] + effect * subtype))

  # 40 names for each group and subtype, with embeddings that separate them
  cell <- paste(race, subtype)
  person_names <- paste0(cell, "_", sample(1:40, length(unit), replace = TRUE))
  uniq <- unique(person_names)
  centers <- matrix(stats::rnorm(6 * 8), 6, 8,
                    dimnames = list(sort(unique(cell)), NULL))
  emb <- centers[sub("_.*", "", uniq), ] +
    matrix(stats::rnorm(length(uniq) * 8, sd = 0.3), length(uniq), 8)
  rownames(emb) <- lbisg_clean_names(uniq)

  probs <- t(vapply(seq_along(race), function(i) {
    p <- 0.15 + 0.7 * (groups == race[i])
    p / sum(p)
  }, numeric(3)))
  colnames(probs) <- paste0("pred.", groups)

  list(
    probs = as.data.frame(probs), unit = unit, names = person_names,
    emb = emb, y = tapply(y_ind, unit, mean),
    truth = tapply(y_ind, race, mean)[groups],
    covariates = data.frame(unit = units, x1 = stats::rnorm(G),
                            county = rep(1:30, length.out = G))
  )
}


test_that("lbisg_probs reads the columns of wru and normalizes them", {
  d <- data.frame(
    surname = c("A", "B"), pred.whi = c(0.5, 0.2), pred.bla = c(0.3, 0.2),
    pred.his = c(0.1, 0.5), pred.asi = c(0.05, 0.05),
    pred.oth = c(0.05, 0.05), pred.cuban = c(0.02, 0.3)
  )
  probs <- lbisg_probs(d)
  expect_equal(colnames(probs), c("whi", "bla", "his", "asi", "oth"))
  expect_equal(unname(rowSums(probs)), c(1, 1))

  fit <- structure(
    list(posterior = data.frame(pred.a = 1:2, pred.b = 2:1)),
    class = "lbisg"
  )
  expect_equal(colnames(lbisg_probs(fit)), c("a", "b"))
})


test_that("name components use supplied embeddings and are standardized", {
  s <- simulate_units(G = 60)
  comps <- lbisg_embed_components(list(surname = s$names), J = 3,
                                 embeddings = list(surname = s$emb))
  expect_equal(dim(comps$scores), c(length(s$names), 3L))
  expect_equal(unname(round(colMeans(comps$scores), 8)), rep(0, 3))
})


test_that("group covariates are computed for each unit and group", {
  probs <- cbind(a = c(1, 1, 0, 0), b = c(0, 0, 1, 1))
  comp <- matrix(c(1, 3, 5, 7), ncol = 1, dimnames = list(NULL, "c1"))
  q <- lbisg_group_covariates(probs, comp, unit = c("u1", "u1", "u2", "u2"),
                              shrink = 0)
  expect_equal(rownames(q$a), c("u1", "u2"))
  expect_true(is.finite(q$a["u1", 1]))
})


test_that("the estimator recovers constant group rates with known composition", {
  set.seed(1)
  G <- 200
  X <- matrix(stats::runif(G * 3), G, 3)
  X <- X / rowSums(X)
  colnames(X) <- c("a", "b", "c")
  beta <- c(0.2, 0.7, 0.5)
  Y <- as.numeric(X %*% beta)
  features <- replicate(3, matrix(stats::rnorm(G * 2), G, 2), simplify = FALSE)
  out <- lbisginfer:::lbisg_ei_core(Y, X, rep(100, G), features,
                                    lambda = 1e-4)
  expect_equal(out$estimates$estimate, beta, tolerance = 1e-4)
})


test_that("lbisg_ei and lbisg_ei_sensitivity run on simulated data", {
  s <- simulate_units(G = 300, confounded = TRUE)
  comps <- lbisg_embed_components(list(surname = s$names), J = 4,
                                 embeddings = list(surname = s$emb))
  with_names <- lbisg_ei(
    s$probs, s$unit, s$y, features = comps, covariates = s$covariates,
    cluster = "county", lambda.grid = c(1e-5, 1e-3)
  )
  without_names <- lbisg_ei(
    s$probs, s$unit, s$y, features = NULL, covariates = s$covariates,
    cluster = "county", lambda.grid = c(1e-5, 1e-3)
  )
  est <- with_names$estimates
  expect_true(all(est$estimate > 0 & est$estimate < 1))
  expect_true(all(is.finite(est$se.cluster)))
  expect_lt(mean(abs(est$estimate - s$truth)),
            mean(abs(without_names$estimates$estimate - s$truth)) + 0.02)

  sens <- lbisg_ei_sensitivity(with_names, delta = 0.05)
  expect_true(all(c("S", "RV.0.05", "Cg2.features", "bound.features") %in%
                    names(sens)))
})


test_that("intervals lie in (0, 1) and the diagnostics are reported", {
  set.seed(4)
  G <- 150
  X <- matrix(stats::runif(G * 3), G, 3)
  X <- X / rowSums(X)
  colnames(X) <- c("a", "b", "c")
  y <- as.numeric(X %*% c(0.02, 0.9, 0.5)) + stats::rnorm(G, sd = 0.02)
  y <- pmin(pmax(y, 0.001), 0.999)
  features <- replicate(3, matrix(stats::rnorm(G * 2), G, 2), simplify = FALSE)
  out <- lbisginfer:::lbisg_ei_core(y, X, rep(100, G), features, lambda = 1e-3)
  est <- out$estimates
  expect_true(all(est$lower > 0 & est$upper < 1))
  expect_true(all(est$lower <= est$estimate & est$estimate <= est$upper))
  expect_equal(est$max.share, unname(apply(X, 2, max)))
})


test_that("a zero intercept penalty leaves the fit unchanged", {
  set.seed(5)
  G <- 120
  X <- matrix(stats::runif(G * 3), G, 3)
  X <- X / rowSums(X)
  colnames(X) <- c("a", "b", "c")
  y <- as.numeric(X %*% c(0.3, 0.6, 0.45)) + stats::rnorm(G, sd = 0.02)
  features <- replicate(3, matrix(stats::rnorm(G * 2), G, 2), simplify = FALSE)
  a <- lbisginfer:::lbisg_ei_core(y, X, rep(100, G), features, lambda = 1e-3)
  b <- lbisginfer:::lbisg_ei_core(y, X, rep(100, G), features, lambda = 1e-3,
                                  intercept.penalty = 0)
  expect_equal(a$estimates, b$estimates)
  shrunk <- lbisginfer:::lbisg_ei_core(y, X, rep(100, G), features,
                                       lambda = 1e-3, intercept.penalty = 1)
  spread <- function(e) diff(range(e$estimates$estimate))
  expect_lt(spread(shrunk), spread(a))
})


test_that("attributes are averaged within groups and enter the model", {
  set.seed(6)
  people <- 4000
  probs <- matrix(stats::runif(people * 2), people, 2)
  probs <- probs / rowSums(probs)
  colnames(probs) <- c("a", "b")
  unit <- sample(sprintf("u%03d", 1:80), people, replace = TRUE)
  attrs <- data.frame(age = stats::rnorm(people, 50, 15),
                      sex = sample(c("f", "m"), people, replace = TRUE))
  attrs$age[1:50] <- NA
  q <- lbisg_group_covariates(probs, attrs, unit)
  expect_equal(colnames(q$a), c("age", "sexm"))
  expect_false(anyNA(q$a))
  # without shrinkage, the weighted mean of the raw average is recovered
  raw <- lbisg_group_covariates(probs, attrs[, "age", drop = FALSE], unit,
                                shrink = 0)
  expect_equal(sum(raw$a * rowsum(probs[, "a"], unit)), 0, tolerance = 1e-8)

  y <- tapply(stats::rbinom(people, 1, 0.4), unit, mean)
  feats <- lbisg_features(attrs, attributes = c("age", "sex"))
  expect_s3_class(feats, "lbisg_features")
  fit <- lbisg_ei(probs, unit, y, features = feats, lambda = 1e-3)
  expect_equal(ncol(fit$covariates$Q$a), 2)
  expect_error(lbisg_ei(probs, unit, y, features = attrs[1:10, ]),
               "one row for each person")
})


test_that("lbisg_features combines embedded text and attributes", {
  set.seed(7)
  people <- 300
  pool <- c("ALPHA", "BETA", "GAMMA", "DELTA", "EPSILON", "ZETA")
  emb <- matrix(stats::rnorm(length(pool) * 8), length(pool), 8,
                dimnames = list(pool, NULL))
  d <- data.frame(first = sample(pool, people, replace = TRUE),
                  occupation = sample(tolower(pool), people, replace = TRUE),
                  age = stats::runif(people, 18, 90),
                  bracket = cut(stats::runif(people), c(0, 0.3, 0.7, 1)))
  feats <- lbisg_features(d, embed = c("first", "occupation"),
                          attributes = c("age", "bracket"), J = 2,
                          embeddings = list(first = emb, occupation = emb))
  expect_equal(nrow(feats$scores), people)
  expect_equal(ncol(feats$scores), 2 + 2 + 1 + 2)
  expect_equal(feats$attributes, c("age", "bracket(0.3,0.7]", "bracket(0.7,1]"))
  expect_error(lbisg_features(d, embed = "missing"), "not found")
})
