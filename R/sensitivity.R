#' Omitted-variable sensitivity of the group rates
#'
#' Bounds the bias that an omitted confounder \eqn{U_g} would introduce if
#' coarsening at random held only conditional on \eqn{U_g} as well (McCartan
#' and Kuriwaki 2025, Section 4.2):
#' \deqn{|\beta_r^* - \beta_r| \le \rho\, S\, C_\gamma C_\omega, \quad
#'   S^2 = E[(Y_g - \gamma_g)^2]\, E[\omega_{gr}^2],}
#' where \eqn{\beta_r^*} is the quantity that coarsening at random given the
#' observed covariates identifies, \eqn{C_\gamma^2} is the share of the
#' residual variation in the outcome share that \eqn{U_g} explains,
#' \eqn{C_\omega^2 = (1 - R^2_\omega)/R^2_\omega} with \eqn{R^2_\omega} the
#' share of the variation in the weights with \eqn{U_g} that the weights
#' without \eqn{U_g} explain, and \eqn{|\rho| \le 1}. The weight
#' \eqn{\omega_{gr}} is the Riesz weight implied by the fitted logistic model.
#' The bound holds the estimated composition fixed. The bound therefore
#' concerns violations of coarsening at random, and errors in the lBISG
#' composition are a separate source of error.
#'
#' @param fit An object of class \code{"lbisg_ei"}.
#' @param delta Thresholds for the bias, on the scale of the rates (for
#'   instance 0.05 for five percentage points), at which the robustness values
#'   are computed.
#' @param benchmark If \code{TRUE} and the fit includes own-group covariates,
#'   these covariates (all averaged features of individuals) are treated as
#'   the omitted confounder. The model is then refit without them, and the
#'   function reports the implied values of \eqn{C_\gamma^2} and
#'   \eqn{C_\omega^2}, the worst-case bias of the estimate for a confounder as
#'   strong as these covariates, and the change in the estimate when they are
#'   omitted. A benchmark does not bound the bias
#'   from the actual omitted confounder without further assumptions.
#' @return A data frame with one row for each group, with the estimate,
#'   \code{S}, the robustness value for each value of \code{delta} (the common
#'   value of \eqn{C_\gamma^2} and of \eqn{1 - R^2_\omega} at which the
#'   worst-case bias, with \eqn{\rho = 1}, equals \code{delta}) and, with
#'   \code{benchmark}, the columns \code{Cg2.features}, \code{Cw2.features},
#'   \code{bound.features} and \code{change.features}.
#' @references McCartan, C. and S. Kuriwaki (2025). Identification and
#'   semiparametric estimation of conditional means from aggregate data.
#'   arXiv:2509.20194.
#' @export
lbisg_ei_sensitivity <- function(fit, delta = c(0.05, 0.10),
                                 benchmark = TRUE) {
  if (!inherits(fit, "lbisg_ei")) {
    stop("'fit' must be an object of class \"lbisg_ei\".")
  }
  if (isTRUE(fit$multinomial)) {
    stop("Sensitivity bounds are not yet available for outcomes with ",
         "several categories. Fit each category as a binary outcome.")
  }
  resid_var <- mean((fit$Y - fit$gamma)^2)
  weight_var <- colMeans(fit$omega^2)
  S <- sqrt(resid_var * weight_var)
  out <- data.frame(group = colnames(fit$X),
                    estimate = fit$estimates$estimate, S = S)
  for (d in delta) {
    out[[paste0("RV.", format(d))]] <- vapply(S, function(s) {
      lbisg_robustness_value(s, d)
    }, numeric(1))
  }

  if (benchmark && !is.null(fit$covariates$Q)) {
    Phi <- fit$covariates$Phi
    reduced_features <- lapply(colnames(fit$X), function(r) {
      if (!is.null(Phi)) Phi else matrix(0, length(fit$Y), 0)
    })
    st <- fit$settings
    reduced <- lbisg_ei_core(
      fit$Y, fit$X, fit$n, reduced_features, lambda = NULL,
      lambda.grid = st$lambda.grid, folds = st$folds, seed = st$seed,
      cluster = st$cluster, level = st$level, control = st$control,
      cv.control = st$cv.control, intercept.penalty = st$intercept.penalty,
      cores = st$cores
    )
    reduced_resid_var <- mean((reduced$Y - reduced$gamma)^2)
    reduced_weight_var <- colMeans(reduced$omega^2)
    out$Cg2.features <- pmax(0, 1 - resid_var / reduced_resid_var)
    out$Cw2.features <- pmax(0, weight_var / reduced_weight_var - 1)
    out$bound.features <- S * sqrt(out$Cg2.features * out$Cw2.features)
    out$change.features <- fit$estimates$estimate - reduced$estimates$estimate
  }
  out
}


# Robustness value: the common value x of C_gamma^2 and 1 - R^2_omega at which
# the worst-case bias S * x / sqrt(1 - x) equals delta.
lbisg_robustness_value <- function(S, delta) {
  f <- function(x) S * x / sqrt(1 - x) - delta
  if (f(1 - 1e-12) <= 0) {
    return(1)
  }
  stats::uniroot(f, c(1e-12, 1 - 1e-12))$root
}
