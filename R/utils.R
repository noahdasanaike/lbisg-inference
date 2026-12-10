# Options of stats::optim for the fits, completed with the defaults. The
# default 'factr' of 10 stops the optimizer close to machine precision. With
# the default of optim (1e7), the optimizer can stop early along the flat
# directions of the objective for small groups, which moves their estimates.
lbisg_optim_control <- function(control = list()) {
  defaults <- list(maxit = 20000, factr = 10, pgtol = 1e-9)
  unknown <- setdiff(names(control), names(defaults))
  if (length(unknown) > 0) {
    stop("Unknown options in 'control': ", paste(unknown, collapse = ", "),
         ". The options are maxit, factr and pgtol.")
  }
  utils::modifyList(defaults, control)
}


# lapply over 'x' on 'cores' cores: forked processes (parallel::mclapply)
# where available, and a socket cluster on Windows, where forking is not
# available. The workers of a socket cluster load lbisginfer.
lbisg_parallel_map <- function(x, f, cores = 1) {
  if (cores <= 1 || length(x) <= 1) {
    return(lapply(x, f))
  }
  cores <- min(cores, length(x))
  if (.Platform$OS.type != "windows") {
    return(parallel::mclapply(x, f, mc.cores = cores))
  }
  cl <- parallel::makePSOCKcluster(cores)
  on.exit(parallel::stopCluster(cl))
  parallel::clusterEvalQ(cl, suppressPackageStartupMessages(
    requireNamespace("lbisginfer", quietly = TRUE)
  ))
  parallel::parLapply(cl, x, f)
}
