# Fit the restricted Bradley-Terry model on the neural models' split and score it on their test games.
# The model functions are the `model` chunk of the Bradley-Terry notebook as it stood on 2 October 2026
# (commit e6f520e, then analysis/model.qmd), read from git history so that this comparison stays the one
# reported in nn/analysis/nn_results.qmd.  The current notebook, bt/model/model.qmd, has a different
# interface (bt_prepare / bt_run on a prepared object); porting this script to it is still to do.
# Only the data (games, split) come from nn/scripts/bt_export.py.
#
#   Rscript nn/scripts/bt_comparison.R nn/outputs/2026regf      # from the repository root
args <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args)) args[1] else "nn/outputs/2026regf"
suppressPackageStartupMessages(library(tidyverse))

# ---- the model functions, as written in the notebook at commit e6f520e ----
qmd <- system2("git", c("show", "e6f520e:analysis/model.qmd"), stdout = TRUE)
if (!length(qmd)) stop("could not read analysis/model.qmd at commit e6f520e from git history")
qmd <- sub("\\r$", "", enc2utf8(qmd))
start <- which(qmd == "#| label: model")
end <- start + which(startsWith(qmd[(start + 1):length(qmd)], "# ---- species set"))[1]
eval(parse(text = qmd[(start + 1):(end - 1)]))         # function definitions only

# ---- the same games and split as the neural models ----
species_cols <- c(paste0("A", 1:6), paste0("B", 1:6))
games <- read_csv(file.path(out_dir, "bt_games.csv"), show_col_types = FALSE)
bt_data <- games |> select(battle_id, split, y, group, game_number, all_of(species_cols))

train_usage <- bt_data |>
  filter(split == "train") |>
  pivot_longer(all_of(species_cols), values_to = "species") |>
  count(species, sort = TRUE)

make_bt_data <- function(k) {
  d <- filter(bt_data, if_all(all_of(species_cols), ~ .x %in% head(train_usage$species, k)))
  train_species <- unique(unlist(d[d$split == "train", species_cols], use.names = FALSE))
  d |> filter(if_all(all_of(species_cols), ~ .x %in% train_species)) |> as.data.frame()
}
train_rank <- function(d) {
  tr <- d[d$split == "train", ]
  basis <- bt_train_basis(tr)
  X <- bt_design(tr, basis)
  ev <- eigen(crossprod(X), symmetric = TRUE, only.values = TRUE)$values
  c(n_train = nrow(tr), parameters = ncol(X), rank = sum(ev > 1e-10 * max(ev)))
}
search <- NULL
for (k in 25:8) {
  model_data <- make_bt_data(k)
  search <- rbind(search, c(k = k, train_rank(model_data)))
  if (search[nrow(search), "rank"] == search[nrow(search), "parameters"]) break
}
k <- search[nrow(search), "k"]
cat("species kept:", k, "\n"); print(model_data |> count(split))

# ---- fit as in model.qmd: full model (Firth for effects, ridge tuned on validation for prediction) ----
result <- bt_run(model_data, evaluate_test = TRUE)

# species scores only (Firth), refitted on training + validation like the final full fits
prep <- result$prepared
main_cols <- prep$basis$coord_block == "main"
rows <- c(prep$indices$train, prep$indices$valid)
X_all <- bt_design(model_data, prep$basis)
main_only <- brglm2::brglmFit(x = X_all[rows, main_cols], y = model_data$y[rows], family = binomial("logit"),
                              intercept = FALSE, control = brglm2::brglmControl(type = "AS_mean"))
ti <- prep$indices$test
eta_main <- drop(X_all[ti, main_cols] %*% main_only$coefficients)

preds <- result$test_predictions |>
  rename(bt_full_firth = firth_probability, bt_full_ridge = ridge_probability) |>
  mutate(bt_species_firth = plogis(eta_main)) |>
  left_join(model_data |> select(battle_id, group), by = "battle_id")
write_csv(preds, file.path(out_dir, "bt_comparison_predictions.csv"))
write_csv(as_tibble(search), file.path(out_dir, "bt_comparison_species_search.csv"))
species_scores <- bt_coefficients(result$final_effect_fit) |> filter(block == "main") |>
  transmute(species = species_i, score = estimate, lower_95, upper_95)
write_csv(species_scores, file.path(out_dir, "bt_comparison_species_scores.csv"))
summary <- tibble(k = k, train = length(prep$indices$train), valid = length(prep$indices$valid), test = length(ti),
                  share_of_games = nrow(model_data) / nrow(bt_data),
                  penalty_within = result$prediction$selected_penalties[["within"]],
                  penalty_cross = result$prediction$selected_penalties[["cross"]])
write_csv(summary, file.path(out_dir, "bt_comparison_summary.csv"))
print(summary); print(result$test_metrics)
