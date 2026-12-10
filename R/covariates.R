#' Own-group covariates
#'
#' For each unit and group, averages the features of individuals (the
#' components of embedded names and any other attributes) over the people in
#' the unit, weighting each person by the probability of belonging to the
#' group. Each coordinate of the
#' average is then standardized across units, weighting each unit by the
#' expected number of members of the group,
#' \eqn{N_{gr}}, and multiplied by \eqn{N_{gr}/(N_{gr} + s)}. This factor
#' shrinks the covariates of units with few expected members of the group
#' towards zero.
#'
#' @param probs Matrix of group probabilities with one row for each person, for
#'   instance from \code{\link{lbisg_probs}}.
#' @param features Features with one row for each person: an object of class
#'   \code{"lbisg_features"} (see \code{\link{lbisg_features}}) or
#'   \code{"lbisg_components"}, a numeric matrix, or a data frame, whose
#'   factor, character and logical columns are converted to indicators of
#'   their categories. A missing value is left out of the average of its
#'   column, and a unit without any observed value of a column receives the
#'   average of that column.
#' @param unit Vector of unit identifiers with one element for each person.
#' @param shrink The constant \eqn{s} of the shrinkage factor.
#' @return A named list with one matrix for each group. Each matrix has one row
#'   for each unit, with the unit identifiers as row names, in the order of
#'   \code{levels(factor(unit))}.
#' @export
lbisg_group_covariates <- function(probs, features, unit, shrink = 3) {
  comp <- lbisg_feature_matrix(features)
  if (ncol(comp) == 0) {
    stop("'features' has no columns.")
  }
  probs <- as.matrix(probs)
  if (nrow(comp) != nrow(probs) || length(unit) != nrow(probs)) {
    stop("'probs', 'components' and 'unit' require one entry for each ",
         "person.")
  }
  unit_f <- factor(unit)
  unit_idx <- as.integer(unit_f)
  observed <- !is.na(comp)
  comp_0 <- comp
  comp_0[!observed] <- 0

  out <- list()
  for (r in colnames(probs)) {
    w <- probs[, r]
    expected <- as.numeric(rowsum(w, unit_idx))
    avg <- rowsum(observed * w * comp_0, unit_idx) /
      pmax(rowsum(observed * w, unit_idx), 1e-9)
    no_data <- rowsum(observed * w, unit_idx) < 1e-9
    if (any(no_data)) {
      fill <- colSums(observed * w * comp_0) / pmax(colSums(observed * w), 1e-9)
      avg[no_data] <- matrix(fill, nrow(avg), ncol(avg), byrow = TRUE)[no_data]
    }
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


# Numeric matrix of the features of individuals.
lbisg_feature_matrix <- function(features) {
  if (inherits(features, c("lbisg_features", "lbisg_components"))) {
    return(as.matrix(features$scores))
  }
  lbisg_attribute_matrix(features)
}


# Numeric matrix of attributes of individuals, with factor, character and
# logical columns converted to indicators of their categories.
lbisg_attribute_matrix <- function(attributes) {
  if (is.null(attributes)) {
    return(NULL)
  }
  if (is.matrix(attributes)) {
    if (!is.numeric(attributes)) {
      stop("A matrix of 'attributes' must be numeric.")
    }
    if (is.null(colnames(attributes))) {
      colnames(attributes) <- paste0("attr", seq_len(ncol(attributes)))
    }
    return(attributes)
  }
  attributes <- as.data.frame(attributes)
  cols <- lapply(names(attributes), function(v) {
    x <- attributes[[v]]
    if (is.numeric(x)) {
      out <- matrix(as.numeric(x), ncol = 1, dimnames = list(NULL, v))
    } else {
      f <- factor(x)
      lev <- levels(f)[-1]
      out <- vapply(lev, function(l) as.numeric(f == l), numeric(length(f)))
      out <- matrix(out, nrow = length(f),
                    dimnames = list(NULL, paste0(v, lev)))
    }
    out
  })
  do.call(cbind, cols)
}
