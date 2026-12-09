#' Group probabilities from the lBISG output of wru
#'
#' Extracts the matrix of individual group probabilities from the output of
#' \code{wru::lbisg()}, an object of class \code{"lbisg"} whose
#' \code{posterior} has one column \code{pred.<group>} for each group, or from
#' the output of \code{wru::predict_race(..., model = "lBISG")}, a data frame
#' with the columns \code{pred.whi}, \code{pred.bla}, \code{pred.his},
#' \code{pred.asi} and \code{pred.oth} and, for each divided group, one column
#' for each subgroup.
#'
#' @param x An object of class \code{"lbisg"}, or a data frame or matrix with
#'   \code{pred.<group>} columns.
#' @param groups Optional character vector of the groups to use, without the
#'   prefix \code{pred.}. By default, the five standard race columns of
#'   \code{predict_race} are used when all of them are present, and the
#'   subgroup columns are then ignored, because the probabilities of the
#'   subgroups are already summed into the standard columns. Otherwise, all
#'   \code{pred.} columns are used.
#' @return A numeric matrix with one row for each person and one column for
#'   each group, with each row normalized to sum to one.
#' @export
lbisg_probs <- function(x, groups = NULL) {
  if (inherits(x, "lbisg")) {
    x <- x$posterior
  }
  x <- as.data.frame(x)
  cols <- grep("^pred\\.", names(x), value = TRUE)
  if (length(cols) == 0) {
    stop("'x' has no pred.<group> columns.")
  }
  standard <- paste0("pred.", c("whi", "bla", "his", "asi", "oth"))
  if (!is.null(groups)) {
    cols <- paste0("pred.", groups)
    missing <- setdiff(cols, names(x))
    if (length(missing) > 0) {
      stop("Missing columns: ", paste(missing, collapse = ", "), ".")
    }
  } else if (all(standard %in% cols)) {
    cols <- standard
  }

  probs <- as.matrix(x[, cols, drop = FALSE])
  storage.mode(probs) <- "double"
  colnames(probs) <- sub("^pred\\.", "", cols)
  probs[!is.finite(probs) | probs < 0] <- 0
  total <- rowSums(probs)
  if (any(total <= 0)) {
    stop("Some rows have no positive probability.")
  }
  probs / total
}
