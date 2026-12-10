#' Clean names as lBISG does before embedding
#'
#' Converts names to upper case, removes leading and trailing whitespace, and
#' collapses internal whitespace, as \code{wru::lbisg()} does before it embeds
#' the names.
#'
#' @param x Character vector of names.
#' @return Character vector of cleaned names, with missing names replaced by
#'   empty strings.
#' @export
lbisg_clean_names <- function(x) {
  x <- gsub("\\s+", " ", toupper(trimws(as.character(x))))
  x[is.na(x)] <- ""
  x
}


#' Principal components of text embeddings
#'
#' Embeds each distinct value of one or more text fields, such as surnames,
#' first names or occupations, with the sentence-transformer that lBISG uses
#' (by default \code{intfloat/multilingual-e5-large}, with embeddings
#' normalized to unit length and no prefix), computes a principal component
#' analysis of the distinct values in which each value is weighted by the
#' number of people with that value, and returns the first \code{J}
#' standardized components for each person. Each field is reduced separately
#' and the components of the fields are combined. Most users call
#' \code{\link{lbisg_features}}, which calls this function.
#'
#' @param text A character vector with one value for each person, or a named
#'   list of such vectors with one element for each field, for instance
#'   \code{list(surname = voters$surname, first = voters$first)}.
#' @param J Number of components for each field.
#' @param embeddings Optional precomputed embeddings: a matrix, or a named list
#'   of matrices with one element for each field, with one row for each
#'   distinct cleaned value (see \code{\link{lbisg_clean_names}}) and the
#'   cleaned values as row names. When \code{embeddings} is \code{NULL}, the
#'   values are embedded with the embedding helper of \code{wru}, which
#'   requires the Python setup of \code{wru::setup_lbisg()}.
#' @param model Identifier of the sentence-transformer on HuggingFace.
#' @param backend Embedding backend passed to \code{wru}: \code{"auto"},
#'   \code{"sentence-transformers"}, \code{"fastembed"} or \code{"fast"}.
#' @return An object of class \code{"lbisg_components"}: a list with
#'   \code{scores}, a matrix with one row for each person and \code{J} columns
#'   for each field, and \code{fields}, which contains for each field the
#'   distinct values, the rotation, the center, the scale and the share of the
#'   variance of the embeddings of each component.
#' @export
lbisg_embed_components <- function(text, J = 20, embeddings = NULL,
                                   model = "intfloat/multilingual-e5-large",
                                   backend = getOption("wru.embedding.backend",
                                                       "auto")) {
  if (!is.list(text)) {
    text <- list(text = text)
  }
  fields <- names(text)
  if (is.null(fields) || any(fields == "")) {
    stop("'text' must be a vector or a named list of vectors.")
  }
  if (length(unique(lengths(text))) != 1) {
    stop("Each field must have one value for each person.")
  }
  if (!is.null(embeddings) && !is.list(embeddings)) {
    embeddings <- stats::setNames(list(embeddings), fields[1])
  }

  out_fields <- list()
  scores <- list()
  for (f in fields) {
    nm <- lbisg_clean_names(text[[f]])
    uniq <- unique(nm)
    idx <- match(nm, uniq)
    counts <- tabulate(idx, length(uniq))
    if (is.null(embeddings)) {
      emb <- lbisg_embed_wru(uniq, model, backend)
    } else {
      emb <- lbisg_embeddings_for(embeddings[[f]], uniq, f)
    }
    pca <- lbisg_weighted_pca(emb, counts, J)
    out_fields[[f]] <- c(list(names = uniq),
                         pca[c("rotation", "center", "scale", "share")])
    field_scores <- pca$scores[idx, , drop = FALSE]
    colnames(field_scores) <- paste0(f, seq_len(ncol(field_scores)))
    scores[[f]] <- field_scores
  }
  structure(
    list(scores = do.call(cbind, unname(scores)), fields = out_fields, J = J,
         model = model),
    class = "lbisg_components"
  )
}


#' Features of individuals for the own-group covariates
#'
#' Builds the matrix of features of individuals that
#' \code{\link{lbisg_ei}} averages over the members of each group in each
#' unit. Text fields, such as first names and surnames, are embedded and
#' reduced to their principal components (see
#' \code{\link{lbisg_embed_components}}). Other attributes enter directly.
#' A numeric attribute, such as age, enters as its value, and its average over
#' the members of a group is the probability-weighted mean. A factor,
#' character or logical attribute, such as sex or an age bracket, enters as
#' indicators of its categories, omitting the first, and its average over the
#' members of a group is the probability-weighted share of each category.
#'
#' @param data Data frame with one row for each person.
#' @param embed Names of the text columns of \code{data} to embed, for
#'   instance \code{c("first", "surname")}.
#' @param attributes Names of the columns of \code{data} that enter directly,
#'   for instance \code{c("age", "sex")}. Missing values are allowed and are
#'   left out of the averages.
#' @param J Number of components for each embedded field.
#' @param embeddings,model,backend Passed to
#'   \code{\link{lbisg_embed_components}}.
#' @return An object of class \code{"lbisg_features"}: a list with
#'   \code{scores}, a matrix with one row for each person, \code{embedded},
#'   the principal components of each embedded field, and \code{attributes},
#'   the columns of \code{scores} that come from the attributes.
#' @export
lbisg_features <- function(data, embed = NULL, attributes = NULL, J = 20,
                           embeddings = NULL,
                           model = "intfloat/multilingual-e5-large",
                           backend = getOption("wru.embedding.backend",
                                               "auto")) {
  data <- as.data.frame(data)
  missing <- setdiff(c(embed, attributes), names(data))
  if (length(missing) > 0) {
    stop("Columns not found in 'data': ", paste(missing, collapse = ", "))
  }
  if (length(c(embed, attributes)) == 0) {
    stop("Specify at least one column in 'embed' or 'attributes'.")
  }
  emb <- NULL
  if (length(embed) > 0) {
    emb <- lbisg_embed_components(as.list(data[embed]), J = J,
                                  embeddings = embeddings, model = model,
                                  backend = backend)
  }
  att <- NULL
  if (length(attributes) > 0) {
    att <- lbisg_attribute_matrix(data[attributes])
  }
  structure(
    list(scores = cbind(if (!is.null(emb)) emb$scores, att),
         embedded = emb, attributes = colnames(att)),
    class = "lbisg_features"
  )
}


# Rows of supplied embeddings for the distinct names of one field.
lbisg_embeddings_for <- function(emb, uniq, field) {
  if (is.null(emb)) {
    stop("No embeddings were supplied for the field '", field, "'.")
  }
  emb <- as.matrix(emb)
  if (is.null(rownames(emb))) {
    stop("The embeddings require the cleaned values as row names.")
  }
  missing <- setdiff(uniq, rownames(emb))
  if (length(missing) > 0) {
    stop(length(missing), " values of the field '", field,
         "' have no embedding.")
  }
  emb[uniq, , drop = FALSE]
}


# Weighted principal component analysis of the rows of 'emb', with weights
# 'w': the first J components, standardized to weighted variance one.
lbisg_weighted_pca <- function(emb, w, J) {
  emb <- as.matrix(emb)
  storage.mode(emb) <- "double"
  J <- min(J, ncol(emb), nrow(emb) - 1)
  total <- sum(w)
  center <- colSums(emb * w) / total
  centered <- sweep(emb, 2, center)
  covariance <- crossprod(centered * sqrt(w)) / total
  eig <- eigen(covariance, symmetric = TRUE)
  rotation <- eig$vectors[, seq_len(J), drop = FALSE]
  scores <- centered %*% rotation
  scale <- sqrt(colSums(scores^2 * w) / total)
  scale[scale <= 0] <- 1
  list(
    scores = sweep(scores, 2, scale, "/"),
    rotation = rotation,
    center = center,
    scale = scale,
    share = eig$values[seq_len(J)] / sum(eig$values)
  )
}


# Embed names with the embedding helper of wru, which is internal to wru, as
# lBISG does.
lbisg_embed_wru <- function(uniq, model, backend) {
  if (!requireNamespace("wru", quietly = TRUE)) {
    stop("Embedding names requires the package 'wru' (branch 'lbisg'). ",
         "Alternatively, supply 'embeddings'.")
  }
  embed <- tryCatch(
    utils::getFromNamespace("ebisg_embed_names", "wru"),
    error = function(e) NULL
  )
  if (is.null(embed)) {
    stop("This version of 'wru' has no embedding helper. Install the branch ",
         "'lbisg' of 'wru', or supply 'embeddings'.")
  }
  embed(uniq, transformer = model, backend = backend)
}
