# lbisg-inference

The R package `lbisginfer` estimates group-level quantities from individual group probabilities produced by list-powered BISG (lBISG; Chasalow, Dasanaike and Imai, [arXiv:2610.06273](https://arxiv.org/abs/2610.06273)). The package takes as input the output of the lBISG functions in the [`wru` package, branch `lbisg`](https://github.com/kosukeimai/wru/tree/lbisg).

The current version implements ecological inference among the members of each group when the outcome is observed only as a share for each unit, such as a precinct. An estimator of group means from individual outcomes, with analytic standard errors, will be added in a later version.

## Installation

```r
# install.packages("remotes")
remotes::install_github("noahdasanaike/lbisg-inference")

# lBISG and the name embeddings require wru (branch lbisg) and its Python setup
remotes::install_github("kosukeimai/wru", ref = "lbisg")
wru::setup_lbisg()
```

## Example with wru

```r
library(wru)
library(lbisginfer)

# voters: one row per person, with the columns surname, first, state, county,
# tract, block and precinct
pred <- predict_race(
  voters, model = "lBISG", names.to.use = "surname, first",
  lists = list(surname = surname_lists, first = first_name_lists),
  census.geo = "block", census.key = Sys.getenv("CENSUS_API_KEY")
)

probs <- lbisg_probs(pred)
comps <- lbisg_name_components(
  list(surname = pred$surname, first = pred$first), J = 20
)

# precinct_results: columns unit (the precinct) and y (the outcome share)
# precinct_covariates: column unit, numeric covariates, and county
fit <- lbisg_ei(
  probs, unit = pred$precinct, y = precinct_results, components = comps,
  covariates = precinct_covariates, cluster = "county"
)
fit$estimates
lbisg_ei_sensitivity(fit, delta = c(0.05, 0.10))

# Several mutually exclusive categories: one column for each category. The
# model is then multinomial, and the shares of each group sum to one.
# party_shares: columns unit, dem, rep and npa (a residual category is added)
fit_party <- lbisg_ei(
  probs, unit = pred$precinct, y = party_shares, components = comps,
  covariates = precinct_covariates, cluster = "county"
)
```

`lbisg_probs()` also accepts the object that `wru::lbisg()` returns, whose `posterior` has one column `pred.<group>` for each group. Embedding the names requires the Python setup of `wru`. Alternatively, precomputed embeddings can be passed to `lbisg_name_components()` through the argument `embeddings`, with one row for each distinct cleaned name (see `lbisg_clean_names()`) and the cleaned names as row names. When no unit covariates are available, the argument `covariates` can be omitted, and the model then uses the name covariates only.

## Functions

| Function | Purpose |
|---|---|
| `lbisg_probs()` | Group probabilities from `wru::lbisg()` or `wru::predict_race(model = "lBISG")` |
| `lbisg_name_components()` | Weighted principal components of the name embeddings, for each name field |
| `lbisg_group_covariates()` | Averages of the components among the members of each group, standardized and shrunk |
| `lbisg_ei()` | Logistic estimator under coarsening at random, with standard errors from the influence function |
| `lbisg_ei_sensitivity()` | Omitted-variable sensitivity bounds and benchmarks |

## References

- Chasalow, K., N. Dasanaike and K. Imai (2026). lBISG: Probabilistic race and ethnicity prediction using group-specific name lists. arXiv:2610.06273.
- McCartan, C. and S. Kuriwaki (2025). Identification and semiparametric estimation of conditional means from aggregate data. arXiv:2509.20194.
