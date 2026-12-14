# paper_outputs.R: collects the numbers the manuscript is waiting for (its DATA-n gaps) into one folder.
#
# Run it from anywhere inside the repository (the folder that holds pokemon.Rproj), after model.qmd has
# run at least to its ridge stage and roster.qmd has run:
#
#   Rscript bt/paper/scripts/paper_outputs.R           validation-stage numbers only; the test games are NOT touched
#   Rscript bt/paper/scripts/paper_outputs.R --test    also scores the test games. Run this once, after the decisions on the
#                                     test protocol (DEC-4) are made, because the test games should be used once.
#
# It writes bt/output/paper/ (CSV files, a few text files and README.txt, which maps each file to a DATA item)
# and, if it can, bt/output/paper.zip. Upload the zip (or the folder) to the project.
#
# Nothing here changes model.qmd's or roster.qmd's saved results. The function definitions are read from
# model.qmd itself, so the numbers come from the same code that fits the model.

suppressPackageStartupMessages({ library(tidyverse); library(Matrix) })

# ---- settings ----
evaluate_test <- "--test" %in% commandArgs(TRUE)
refit_on_train_valid <- TRUE   # DEC-4: TRUE refits on training + validation games before scoring the test games
                               # (as bt_run(evaluate_test = TRUE) in model.qmd does); FALSE scores the training fit
level <- 0.90                  # interval level used in the paper

# ---- paths ----
find_root <- function(start = getwd()) {
  d <- normalizePath(start, winslash = "/", mustWork = FALSE)
  repeat {
    if (file.exists(file.path(d, "pokemon.Rproj"))) return(d)
    parent <- dirname(d)
    if (parent == d) stop("Could not find the repo root (pokemon.Rproj) above ", start)
    d <- parent
  }
}
root <- find_root()
# The Bradley-Terry files live in bt/ (bt/model, bt/output, bt/paper, bt/app). A scratch copy of the old layout
# without a bt/ folder (the simulations and the app checks build those) keeps everything at its root, as before.
bt_dir <- if (dir.exists(file.path(root, "bt"))) file.path(root, "bt") else root
model_qmd <- c(file.path(bt_dir, "model", "model.qmd"), file.path(root, "analysis", "model.qmd"))
model_qmd <- model_qmd[file.exists(model_qmd)][1]
if (is.na(model_qmd)) stop("model.qmd not found under bt/model/ or analysis/; set model_qmd at the top of this script.")
model_dir <- file.path(bt_dir, "output", "bt_model")
roster_dir <- file.path(bt_dir, "output", "roster")
processed_dir <- file.path(root, "data", "processed")
out <- file.path(bt_dir, "output", "paper")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
note <- function(...) { msg <- paste0(...); message(msg); cat(msg, "\n", file = file.path(out, "log.txt"), append = TRUE) }
unlink(file.path(out, "log.txt"))
save_csv <- function(x, name) { write_csv(x, file.path(out, paste0(name, ".csv"))); note("wrote ", name, ".csv") }
note("paper_outputs.R  ", format(Sys.time()), "  test games scored: ", evaluate_test)

# ---- the model's own functions, read from model.qmd without running its chunks ----
code_file <- tempfile(fileext = ".R")
invisible(knitr::purl(model_qmd, output = code_file, quiet = TRUE, documentation = 0))
exprs <- parse(code_file)
is_fun_def <- function(e) is.call(e) && identical(e[[1]], as.name("<-")) && is.name(e[[2]]) &&
  is.call(e[[3]]) && identical(e[[3]][[1]], as.name("function"))
is_setting <- function(e) is.call(e) && identical(e[[1]], as.name("<-")) && is.name(e[[2]]) &&
  as.character(e[[2]]) %in% c("usage_floor", "pair_cutoff", "split_fractions", "ridge_grid", "drop_forfeits",
                              "species_cols", "slot_pairs", "cross_a", "cross_b", "int_cols")
for (e in exprs[vapply(exprs, function(e) is_fun_def(e) || is_setting(e), logical(1))]) eval(e, globalenv())
log_msg <- function(...) message(paste0(...))       # quieter than model.qmd's, and writes no run.log
note("functions read from ", model_qmd)

ck <- function(name) {
  p <- file.path(model_dir, paste0(name, ".rds"))
  if (file.exists(p)) readRDS(p)$value else NULL
}
data_obj <- ck("model_data"); prepared <- ck("prepared"); identification <- ck("identification")
tuning <- ck("ridge_tuning"); main_only <- ck("main_only")
if (is.null(prepared) || is.null(tuning)) stop("bt/output/bt_model/prepared.rds or ridge_tuning.rds is missing; run model.qmd first.")
tuning$fit$basis <- prepared$basis
basis <- prepared$basis; Tmat <- basis$T
idx <- prepared$indices; tr <- idx$train; vi <- idx$valid; ti <- idx$test
y_all <- prepared$data$y
blocks <- bt_blocks(basis)

# ---- DEC-5: the paper's penalty grid (5 strength x 7 teammate x 7 matchup); refuse to score the test games with any other ----
fine <- c(1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1)
main_grid <- c(1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
same_set <- function(x, target) isTRUE(all.equal(sort(unique(x)), target))
grid_ok <- same_set(tuning$table$main, main_grid) && same_set(tuning$table$within, fine) && same_set(tuning$table$cross, fine) &&
  nrow(tuning$table) == length(main_grid) * length(fine)^2
if (!grid_ok) {
  msg <- paste("ridge_tuning.rds was fitted with a different penalty grid from the paper's (DEC-5). Set ridge_grid in",
               "model.qmd to expand.grid(main = c(0.0001, 0.0003, 0.001, 0.003, 0.01),",
               "within = c(0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1),",
               "cross = c(0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03, 0.1)) and re-render model.qmd and roster.qmd.")
  if (evaluate_test) stop(msg, " The test games were not touched.")
  note("WARNING: ", msg)
}
# a selected penalty at the edge of its grid means the grid should be widened before the test games are scored
edge <- c(main = tuning$selected_penalties[["main"]] %in% range(main_grid),
          within = tuning$selected_penalties[["within"]] %in% range(fine),
          cross = tuning$selected_penalties[["cross"]] %in% range(fine))
if (any(edge)) note("WARNING: selected penalty at the edge of the grid for: ", paste(names(edge)[edge], collapse = ", "))

# ---- DATA-2: the regulation ----
save_csv(tibble(regulation = data_obj$focus, games_in_regulation_after_cleaning = data_obj$n_focus_games,
            usage_floor = usage_floor, pair_cutoff = pair_cutoff, drop_forfeits = drop_forfeits), "regulation")

# ---- DATA-3, DATA-5, DATA-6 and the columns behind DEC-9 and DEC-16: re-read the battle records ----
if (dir.exists(processed_dir)) {
  read_pq <- function(path) {
    if (requireNamespace("arrow", quietly = TRUE)) as_tibble(arrow::read_parquet(path))
    else as_tibble(nanoparquet::read_parquet(path))
  }
  formats <- list.dirs(processed_dir, full.names = FALSE, recursive = FALSE)
  formats <- formats[file.exists(file.path(processed_dir, formats, "battles.parquet"))]
  in_focus <- formats[str_remove(str_remove(formats, "gen9vgc"), "bo3$") == data_obj$focus]
  battles <- map_dfr(in_focus, function(f) read_pq(file.path(processed_dir, f, "battles.parquet")) |>
                       mutate(format_id = f, .before = 1))
  writeLines(c("battles.parquet columns:", paste(" ", names(battles), sapply(battles, function(x) class(x)[1]))),
             file.path(out, "battle_columns.txt"))
  benign_rules <- c("Tera Type Preview", "HP Percentage Mod", "Endless Battle Clause", "Evasion Moves Clause",
                    "Sleep Moves Clause", "OHKO Clause", "Mega Rayquaza Clause", "Cancel Mod", "Evasion Clause",
                    "Evasion Abilities Clause", "Evasion Items Clause", "Sleep Clause Mod", "Accuracy Moves Clause")
  b1 <- battles |> mutate(bad_rules = map_lgl(nonstandard_rules, ~ length(.x) > 0 && !all(.x %in% benign_rules)))
  step1 <- filter(b1, !bad_rules)
  step2 <- filter(step1, !tie, result_type != "timeout", winner_side %in% c("p1", "p2"))
  if (drop_forfeits) step2 <- filter(step2, result_type != "forfeit")
  md <- data_obj$model_data
  save_csv(tibble(step = c("games in the regulation", "after removing nonstandard rules",
                       "after removing ties, timeouts and games without a winner",
                       "with two complete sheets of six different species", "of which ended in a forfeit",
                       "of which were played in a best-of-three format"),
              games = c(nrow(battles), nrow(step1), nrow(step2), nrow(md),
                        sum(step2$result_type[step2$battle_id %in% md$battle_id] == "forfeit"),
                        sum(str_detect(step2$format_id[step2$battle_id %in% md$battle_id], "bo3$")))),
       "filtering_counts")
  save_csv(count(step2, format_id, name = "games"), "games_by_format")
  # dates of each split
  ts <- step2$upload_ts[match(md$battle_id, step2$battle_id)]
  as_time <- function(x) {
    if (inherits(x, "POSIXt") || inherits(x, "Date")) return(as.POSIXct(x))
    x <- as.numeric(x); if (median(x, na.rm = TRUE) > 1e12) x <- x / 1000
    as.POSIXct(x, origin = "1970-01-01", tz = "UTC")
  }
  tt <- as_time(ts)
  save_csv(tibble(split = md$split, t = tt) |> group_by(split) |>
         summarise(games = n(), first = format(min(t, na.rm = TRUE)), last = format(max(t, na.rm = TRUE))),
       "split_dates")
  # players: any column whose name suggests a player, counted over the modelled games
  pcols <- grep("player|user|name", names(step2), ignore.case = TRUE, value = TRUE)
  pcols <- pcols[!pcols %in% c("format_id")]
  kept <- step2[step2$battle_id %in% md$battle_id, ]
  if (length(pcols)) {
    save_csv(tibble(column = pcols, distinct_values = sapply(pcols, function(cn) n_distinct(kept[[cn]])),
                missing = sapply(pcols, function(cn) sum(is.na(kept[[cn]])))), "player_columns")
    if (length(pcols) >= 2) save_csv(tibble(columns = paste(pcols, collapse = " + "),
                                        distinct_players = n_distinct(unlist(kept[pcols]))), "players")
  } else note("no column that looks like a player name; see battle_columns.txt (DATA-5)")
  # the other tables next to battles.parquet (DATA-5): battles.parquet names only the winner, so look for the players
  # in any other table that has a battle_id; columns that name species, items, moves and the like are left out
  pq_names <- function(path) {
    if (requireNamespace("arrow", quietly = TRUE)) arrow::ParquetFileReader$create(path)$GetSchema()$names
    else nanoparquet::read_parquet_schema(path)$name
  }
  read_cols <- function(path, cols) {
    if (requireNamespace("arrow", quietly = TRUE)) as_tibble(arrow::read_parquet(path, col_select = cols))
    else as_tibble(nanoparquet::read_parquet(path, col_select = cols))
  }
  other_pq <- unlist(lapply(in_focus, function(f) {
    p <- list.files(file.path(processed_dir, f), pattern = "\\.parquet$", full.names = TRUE)
    p[basename(p) != "battles.parquet"]
  }))
  tables_out <- list(); counts_out <- list(); all_names <- character(0)
  for (p in other_pq) {
    nm <- tryCatch(pq_names(p), error = function(e) character(0))
    tables_out[[p]] <- tibble(file = file.path(basename(dirname(p)), basename(p)), columns = paste(nm, collapse = ", "))
    who <- setdiff(grep("player|user|name|side", nm, ignore.case = TRUE, value = TRUE),
                   grep("species|item|move|abilit|tera|format|nature|pokemon|mon_", nm, ignore.case = TRUE, value = TRUE))
    if ("battle_id" %in% nm && length(who)) {
      x <- tryCatch(read_cols(p, c("battle_id", who)), error = function(e) NULL)
      if (!is.null(x)) {
        x <- x[x$battle_id %in% md$battle_id, , drop = FALSE]
        counts_out[[p]] <- tibble(file = file.path(basename(dirname(p)), basename(p)), column = who,
                                  rows_in_modelled_games = nrow(x),
                                  type = sapply(who, function(cn) class(x[[cn]])[1]),
                                  distinct_values = sapply(who, function(cn) n_distinct(x[[cn]], na.rm = TRUE)))
        names_only <- grep("side", who, ignore.case = TRUE, value = TRUE, invert = TRUE)
        # the distinct-player count uses only the players tables and leaves out Pokemon nicknames
        player_cols <- if (grepl("player", basename(p), ignore.case = TRUE))
          grep("nick", names_only, ignore.case = TRUE, value = TRUE, invert = TRUE) else character(0)
        all_names <- union(all_names, unlist(lapply(player_cols, function(cn) as.character(na.omit(x[[cn]])))))
        if (length(names_only) >= 2)
          counts_out[[p]] <- bind_rows(counts_out[[p]], tibble(
            file = file.path(basename(dirname(p)), basename(p)), column = paste(names_only, collapse = " + "),
            rows_in_modelled_games = nrow(x), type = "union",
            distinct_values = n_distinct(unlist(lapply(names_only, function(cn) as.character(x[[cn]]))), na.rm = TRUE)))
      }
    }
  }
  if (length(tables_out)) save_csv(bind_rows(tables_out), "other_tables")
  if (length(counts_out)) save_csv(bind_rows(c(counts_out, list(tibble(
    file = "all players tables", column = "their name columns, pooled over formats", rows_in_modelled_games = NA_integer_,
    type = "union", distinct_values = length(all_names))))), "other_table_player_columns")
  # ratings and series: how complete they are (DEC-9, DEC-16)
  rcols <- grep("rating|elo|series|game_number", names(kept), ignore.case = TRUE, value = TRUE)
  if (length(rcols)) save_csv(tibble(column = rcols, non_missing = sapply(rcols, function(cn) sum(!is.na(kept[[cn]]))),
                                 games = nrow(kept)), "rating_and_series_columns")
  rm(battles, b1, step1)
} else note("data/processed not found: skipped the filtering counts, dates and player counts (DATA-3, DATA-5, DATA-6)")

# ---- DATA-4: the identification table ----
if (!is.null(identification)) save_csv(as_tibble(identification), "identification")

# ---- DATA-11: rank of the training design without the constraints ----
D_train <- bt_rows(prepared, tr)
gram <- as.matrix(crossprod(D_train))
raw_rank <- attr(suppressWarnings(chol(gram, pivot = TRUE)), "rank")
rm(gram)
save_csv(tibble(raw_columns = ncol(D_train), raw_rank = raw_rank,
            constrained_parameters = ncol(Tmat), constrained_rank = identification$rank,
            directions_removed_by_constraints = raw_rank - identification$rank), "unconstrained_rank")

# ---- DATA-7: penalty tuning ----
save_csv(as_tibble(tuning$table), "ridge_tuning")
save_csv(enframe(tuning$selected_penalties, "block", "penalty"), "selected_penalties")

# ---- DATA-17: species usage and the support of each pair term (Figure 1) ----
train_rows <- prepared$data[tr, ]
usage <- tibble(species = unlist(train_rows[, species_cols], use.names = FALSE)) |>
  count(species, name = "training_slots") |>
  mutate(share_of_sheets = training_slots / (2 * length(tr)), own_term = species %in% basis$species) |>
  arrange(desc(training_slots))
save_csv(usage, "species_usage")
save_csv(basis$features |> filter(block != "main") |> as_tibble() |>
       transmute(block = recode(block, within = "teammate", cross = "matchup"), species_i, species_j, support),
     "pair_support")

# ---- the parts of the log-odds, block by block ----
parts_of <- function(D, coef) as.data.frame(sapply(blocks, function(bk) as.vector(D[, bk$rows] %*% coef[bk$rows])))
log_loss <- function(y, eta) mean(pmax(eta, 0) - y * eta + log1p(exp(-abs(eta))))
block_checks <- function(y, parts, label) {
  fit <- glm(y ~ main + within + cross, family = binomial, data = parts)
  z <- qnorm(1 - (1 - level) / 2)
  slopes <- as_tibble(summary(fit)$coefficients, rownames = "term") |>
    transmute(games = label, term = recode(term, `(Intercept)` = "first-player advantage", main = "species strength",
                                           within = "teammate synergy", cross = "matchups"),
              estimate = Estimate, std_error = `Std. Error`,
              lower = estimate - z * std_error, upper = estimate + z * std_error,
              lower_95 = estimate - qnorm(0.975) * std_error, upper_95 = estimate + qnorm(0.975) * std_error)
  loss <- tibble(games = label,
                 model = c("coin flip", "strength part", "strength + teammate parts", "strength + matchup parts", "all three parts"),
                 log_loss = c(log_loss(y, 0), log_loss(y, parts$main), log_loss(y, parts$main + parts$within),
                              log_loss(y, parts$main + parts$cross), log_loss(y, rowSums(parts))))
  list(slopes = slopes, loss = loss)
}
coef_train <- as.vector(tuning$fit$coefficients)
bc_valid <- block_checks(y_all[vi], parts_of(bt_rows(prepared, vi), coef_train), "validation")

# ---- DATA-10: first-player win rates ----
seat <- function(rows, label) {
  k <- sum(y_all[rows]); n <- length(rows)
  ci <- binom.test(k, n, conf.level = level)$conf.int
  tibble(games = label, n = n, first_player_wins = k, rate = k / n, lower = ci[1], upper = ci[2])
}
seat_rates <- bind_rows(seat(tr, "training"), seat(vi, "validation"))

# ---- DATA-12: the largest pair terms, with raw win rates from the training games ----
sheet_has <- function(side, s) rowSums(as.matrix(train_rows[, paste0(side, 1:6)]) == s) > 0
raw_rates <- function(i, j, kind) {
  yA <- train_rows$y
  if (kind == "teammate") {
    a <- sheet_has("A", i) & sheet_has("A", j); b <- sheet_has("B", i) & sheet_has("B", j)
    wins <- sum(yA[a]) + sum(1 - yA[b]); n <- sum(a) + sum(b)
  } else {                                   # sheets with i against sheets with j
    a <- sheet_has("A", i) & sheet_has("B", j); b <- sheet_has("B", i) & sheet_has("A", j)
    wins <- sum(yA[a]) + sum(1 - yA[b]); n <- sum(a) + sum(b)
  }
  c(sheets = n, raw_win_rate = if (n) wins / n else NA_real_)
}
top_terms <- function(file, kind) {
  p <- file.path(roster_dir, file)
  if (!file.exists(p)) { note(file, " not found in bt/output/roster (DATA-12)"); return(NULL) }
  read_csv(p, show_col_types = FALSE) |> arrange(desc(abs(estimate))) |> slice_head(n = 10) |>
    rowwise() |> mutate(kind = kind, as_tibble_row(raw_rates(species_i, species_j, kind))) |> ungroup()
}
save_csv(bind_rows(top_terms("partners.csv", "teammate"), top_terms("counters.csv", "matchup")), "top_pair_terms")

# ---- DATA-8 and DATA-13: copy roster.qmd's tables and figures ----
for (f in c("model_summary.csv", "block_slopes.csv", "block_log_loss.csv", "partners.csv", "counters.csv",
            "first_picks.csv", list.files(roster_dir, pattern = "^example_")))
  if (file.exists(file.path(roster_dir, f))) file.copy(file.path(roster_dir, f), file.path(out, paste0("roster_", f)), overwrite = TRUE)

# ---- DATA-9, DATA-18 and the test-game versions of DATA-8 and DATA-10 (only with --test) ----
if (evaluate_test) {
  note("scoring the test games (refit on training + validation games: ", refit_on_train_valid, ")")
  fit_rows <- if (refit_on_train_valid) c(tr, vi) else tr
  test_data <- prepared$data[ti, ]; y_test <- y_all[ti]
  D_test <- bt_design(test_data, basis)
  # the paper's model
  final <- if (refit_on_train_valid)
    bt_fit(prepared, "ridge", penalties = tuning$selected_penalties, rows = fit_rows, start = tuning$fit$gamma,
           label = "ridge, training + validation") else tuning$fit
  coef_final <- as.vector(final$coefficients)
  eta_full <- as.vector(D_test %*% coef_final)
  # strengths only (Firth), refitted on the same games
  mb <- blocks["main"]; mb$main$cols <- seq_along(mb$main$cols)
  so <- if (!refit_on_train_valid && !is.null(main_only)) main_only else
    bt_firth(bt_rows(prepared, fit_rows)[, mb$main$rows], mb, y_all[fit_rows],
             if (is.null(main_only)) rep(0, length(mb$main$cols)) else main_only$gamma, label = "Firth, strengths only")
  eta_strength <- as.vector(D_test[, mb$main$rows] %*% (mb$main$H %*% so$gamma))
  # the three logistic baselines (side rate, species win rate, bag of species), fitted on exactly these games and this split
  fit_games <- prepared$data[fit_rows, ]
  kept_sp <- basis$species[basis$species != "OTHER"]
  longify <- function(g) g |> mutate(r = row_number()) |> select(r, y, all_of(species_cols)) |>
    pivot_longer(all_of(species_cols), names_to = "slot", values_to = "species") |>
    mutate(side = substr(slot, 1, 1), win = if_else(side == "A", y, 1 - y),
           species = if_else(species %in% kept_sp, species, "OTHER"))
  rates <- longify(fit_games) |> group_by(species) |> summarise(win_rate = mean(win), .groups = "drop")
  team_rates <- function(g) longify(g) |> left_join(rates, by = "species") |>
    mutate(win_rate = replace_na(win_rate, 0.5)) |> group_by(r, side) |> summarise(wr = mean(win_rate), .groups = "drop") |>
    pivot_wider(names_from = side, values_from = wr, names_prefix = "wr_") |> arrange(r)
  m1 <- glm(y ~ wr_A + wr_B, family = binomial, data = bind_cols(select(fit_games, y), select(team_rates(fit_games), -r)))
  vocab <- kept_sp; if (all(longify(fit_games)$species %in% kept_sp)) vocab <- kept_sp[-1]   # a reference category
  V <- length(vocab)
  design2 <- function(g) { l <- longify(g) |> filter(species %in% vocab)
    cbind(1, sparseMatrix(i = l$r, j = match(l$species, vocab) + if_else(l$side == "A", 0L, V), x = 1, dims = c(nrow(g), 2 * V))) }
  X2 <- design2(fit_games); b2 <- numeric(ncol(X2))
  for (it in 1:25) { p <- plogis(as.numeric(X2 %*% b2))
    step <- solve(as.matrix(crossprod(X2, Diagonal(x = p * (1 - p)) %*% X2)), as.numeric(crossprod(X2, fit_games$y - p)))
    b2 <- b2 + step; if (max(abs(step)) < 1e-8) break }
  p_side <- mean(fit_games$y)
  preds <- tibble(battle_id = test_data$battle_id, y = y_test,
                  side_rate = p_side,
                  species_win_rate = predict(m1, newdata = select(team_rates(test_data), -r), type = "response"),
                  bag_of_species = plogis(as.numeric(design2(test_data) %*% b2)),
                  strengths_only = plogis(eta_strength),
                  full_model = plogis(eta_full))
  save_csv(preds, "test_predictions")
  metric_row <- function(p, y) {
    p <- pmin(pmax(p, 1e-12), 1 - 1e-12)
    slope <- if (sd(p) > 0) unname(coef(glm(y ~ qlogis(p), family = binomial))[2]) else NA_real_
    tibble(log_loss = -mean(y * log(p) + (1 - y) * log(1 - p)), brier = mean((p - y)^2),
           accuracy = mean((p > 0.5) == (y == 1)), calibration_slope = slope, games = length(y))
  }
  models <- c("side_rate", "species_win_rate", "bag_of_species", "strengths_only", "full_model")
  save_csv(map_dfr(models, ~ mutate(metric_row(preds[[.x]], y_test), model = .x, .before = 1)), "test_metrics")
  ll_game <- function(p) { p <- pmin(pmax(p, 1e-12), 1 - 1e-12); -(y_test * log(p) + (1 - y_test) * log(1 - p)) }
  save_csv(map_dfr(setdiff(models, "full_model"), function(m) { d <- ll_game(preds[[m]]) - ll_game(preds$full_model)
    tibble(compared_with = m, full_model_lower_log_loss_by = mean(d), std_error = sd(d) / sqrt(length(d))) }),
    "test_log_loss_differences")
  save_csv(preds |> select(y, strengths_only, full_model) |> pivot_longer(-y, names_to = "model", values_to = "p") |>
         group_by(model) |> mutate(bin = ntile(p, 10)) |> group_by(model, bin) |>
         summarise(games = n(), mean_predicted = mean(p), observed = mean(y), .groups = "drop"),
       "test_calibration_bins")
  bc_test <- block_checks(y_test, parts_of(D_test, coef_final), "test")
  seat_rates <- bind_rows(seat_rates, seat(ti, "test"))
  save_csv(as_tibble(enframe(final$metrics)), "final_fit_training_metrics")
} else {
  bc_test <- list(slopes = NULL, loss = NULL)
  note("test games not scored (run with --test once DEC-4 is settled)")
}
save_csv(bind_rows(bc_valid$slopes, bc_test$slopes), "block_slopes")
save_csv(bind_rows(bc_valid$loss, bc_test$loss), "block_log_loss")
save_csv(seat_rates, "first_player_rates")

# ---- DATA-19 (DEC-8): the worked examples again with uniform completions ----
roster_qmd <- file.path(dirname(model_qmd), "roster.qmd")
uniform_dir <- file.path(bt_dir, "output", "roster_uniform")
tryCatch({
  if (!file.exists(roster_qmd)) stop("roster.qmd not found next to model.qmd")
  note("running roster.qmd with uniform completions into bt/output/roster_uniform (a few minutes)")
  dir.create(uniform_dir, recursive = TRUE, showWarnings = FALSE)
  if (file.exists(file.path(roster_dir, "posterior_draws.rds")))      # same draws: their key does not involve the fill
    file.copy(file.path(roster_dir, "posterior_draws.rds"), uniform_dir, overwrite = TRUE)
  if (file.exists(file.path(roster_dir, "posterior_cov.rds")))        # Q^{-1} for the closed-form intervals (2026-12-13)
    file.copy(file.path(roster_dir, "posterior_cov.rds"), uniform_dir, overwrite = TRUE)
  rcode <- tempfile(fileext = ".R")
  invisible(knitr::purl(roster_qmd, output = rcode, quiet = TRUE, documentation = 0))
  lines <- readLines(rcode)
  i_fill <- grep('^fill <- "usage"', lines); i_out <- grep('^out_dir <- file.path\\((root|bt_dir), "output", "roster"\\)', lines)
  if (length(i_fill) != 1 || length(i_out) != 1) stop("could not find the fill and out_dir settings in roster.qmd")
  lines[i_fill] <- 'fill <- "uniform"'
  lines[i_out] <- sub('"roster")', '"roster_uniform")', lines[i_out], fixed = TRUE)
  writeLines(lines, rcode)
  local({ pdf(NULL); on.exit(dev.off()); suppressMessages(source(rcode, local = new.env())) })
  compare <- function(f, key) {
    a <- read_csv(file.path(roster_dir, f), show_col_types = FALSE)
    b <- read_csv(file.path(uniform_dir, f), show_col_types = FALSE)
    j <- inner_join(select(a, all_of(key), usage_score = score), select(b, all_of(key), uniform_score = score), by = key)
    tibble(example = sub("\\.csv$", "", f), candidates = nrow(j),
           rank_correlation = cor(j$usage_score, j$uniform_score, method = "spearman"),
           top5_in_common = length(intersect(head(a[[key]][order(-a$score)], 5), head(b[[key]][order(-b$score)], 5))),
           top_pick_usage = a[[key]][which.max(a$score)], top_pick_uniform = b[[key]][which.max(b$score)])
  }
  save_csv(bind_rows(compare("first_picks.csv", "species"), compare("example_teammates.csv", "species"),
                     compare("example_counter_picks.csv", "species")),
           "completion_sensitivity")
  for (f in list.files(uniform_dir, pattern = "^example_.*csv$"))
    file.copy(file.path(uniform_dir, f), file.path(out, paste0("roster_uniform_", f)), overwrite = TRUE)
}, error = function(e) note("uniform-completion run failed (DATA-19): ", conditionMessage(e)))

# ---- DATA-16: software ----
writeLines(c(R.version.string,
             paste(c("Matrix", "tidyverse", "knitr", "arrow", "nanoparquet", "shiny"),
                   sapply(c("Matrix", "tidyverse", "knitr", "arrow", "nanoparquet", "shiny"),
                          function(p) tryCatch(as.character(packageVersion(p)), error = function(e) "not installed"))),
             "", capture.output(sessionInfo())), file.path(out, "software.txt"))

# ---- README and zip ----
writeLines(c(
  "Files written by paper_outputs.R, and the manuscript gaps they fill.",
  "",
  "regulation.csv                 DATA-2   the regulation modelled and the settings",
  "filtering_counts.csv           DATA-3   games left after each filtering step (Table 2)",
  "games_by_format.csv            DATA-3   games per format folder (best-of-one / best-of-three)",
  "battle_columns.txt             DATA-5, DEC-9, DEC-16   the columns the battle records hold",
  "player_columns.csv, players.csv  DATA-5  distinct values of columns that look like player names",
  "other_tables.csv, other_table_player_columns.csv  DATA-5  the other processed tables and their player-like columns (counts only)",
  "rating_and_series_columns.csv  DEC-9, DEC-16   how complete the rating and best-of-three columns are",
  "split_dates.csv                DATA-6   first and last upload time in each split",
  "identification.csv             DATA-4   species, pair terms, parameters, rank, games per split",
  "unconstrained_rank.csv         DATA-11  rank of the training design without the constraints",
  "ridge_tuning.csv, selected_penalties.csv  DATA-7  validation log-loss over the penalty grid",
  "species_usage.csv, pair_support.csv       DATA-17 Figure 1",
  "block_slopes.csv, block_log_loss.csv      DATA-8  validation games (and test games with --test)",
  "first_player_rates.csv         DATA-10  first-player win rate in each split",
  "top_pair_terms.csv             DATA-12  largest teammate and matchup terms with raw win rates (Table 5)",
  "roster_*.csv, roster_*.png     DATA-8, DATA-12, DATA-13  copies of roster.qmd's outputs",
  "test_metrics.csv, test_log_loss_differences.csv, test_predictions.csv   DATA-9 (only with --test)",
  "test_calibration_bins.csv      DATA-18 (only with --test)",
  "completion_sensitivity.csv, roster_uniform_example_*.csv   DATA-19  the examples with uniform completions",
  "software.txt                   DATA-16",
  "log.txt                        what the script did"), file.path(out, "README.txt"))
old_wd <- setwd(dirname(out))
zipped <- tryCatch({
  if (requireNamespace("zip", quietly = TRUE)) zip::zip("paper.zip", "paper") else utils::zip("paper.zip", "paper")
  file.exists("paper.zip")
}, error = function(e) FALSE, warning = function(w) FALSE)
setwd(old_wd)
note(if (isTRUE(zipped)) paste("done: upload", file.path(bt_dir, "output", "paper.zip"))
     else paste("done: zip the folder", out, "and upload it"))
