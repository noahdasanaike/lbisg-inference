#' Own-group name covariates
#'
#' For each unit and group, averages the name components over the people in
#' the unit, weighting each person by the probability of belonging to the
#' group. Each coordinate of the average is then standardized across units,
#' weighting each unit by the expected number of members of the group,
#' \eqn{N_{gr}}, and multiplied by \eqn{N_{gr}/(N_{gr} + s)}. This factor
#' shrinks the covariates of units with few expected members of the group
#' towards zero.
#'
#' @param probs Matrix of group probabilities with one row for each person, for
#'   instance from \code{\link{lbisg_probs}}.
#' @param components Matrix of name components with one row for each person,
#'   or an object of class \code{"lbisg_components"}.
#' @param unit Vector of unit identifiers with one element for each person.
#' @param shrink The constant \eqn{s} of the shrinkage factor.
#' @return A named list with one matrix for each group. Each matrix has one row
#'   for each unit, with the unit identifiers as row names, in the order of
#'   \code{levels(factor(unit))}.
#' @export
lbisg_group_covariates <- function(probs, components, unit, shrink = 3) {
  if (inherits(components, "lbisg_components")) {
    components <- components$scores
  }
  comp <- as.matrix(components)
  probs <- as.matrix(probs)
  if (nrow(comp) != nrow(probs) || length(unit) != nrow(probs)) {
    stop("'probs', 'components' and 'unit' require one entry for each ",
         "person.")
  }
  unit_f <- factor(unit)
  unit_idx <- as.integer(unit_f)

  out <- list()
  for (r in colnames(probs)) {
    w <- probs[, r]
    expected <- as.numeric(rowsum(w, unit_idx))
    avg <- rowsum(comp * w, unit_idx) / pmax(expected, 1e-9)
    center <- colSums(avg * expected) / sum(expected)
    avg <- sweep(avg, 2, center)
    scale <- sqrt(colSums(avg^2 * expected) / sum(expected))
    cov_r <- sweep(avg, 2, pmax(scale, 1e-12), "/") *
      (expected / (expected + shrink))
    dimnames(cov_r) <- list(levels(unit_f), colnames(comp))
    out[[r]] <- cov_r
  }
  out
}
