# review_checks.R: follow-up analyses that need the real games.
#
# Run it from anywhere inside the repository (the folder that holds pokemon.Rproj), after model.qmd and roster.qmd
# have run and after `Rscript bt/paper/scripts/paper_outputs.R --test` has written bt/output/paper/test_predictions.csv:
#
#   Rscript bt/paper/scripts/review_checks.R                 sections 1 to 6 (mostly the separately tuned ridge fits of section 4)
#   Rscript bt/paper/scripts/review_checks.R --constraints   also section 7: the model refitted with only the strengths' sum
#                                           constrained, on the full penalty grid (245 more fits)
#
# It writes bt/output/paper/review/ (CSV files, log.txt and README.txt) and, if it can, bt/output/paper_review.zip.
# Only counts and summaries are written: no player names, battle ids or series ids. Nothing in bt/output/bt_model or
# bt/output/roster is changed; roster.qmd's examples are recomputed into bt/output/review_roster.
#
# The test games were opened when the paper's Table 4 was computed, so every test-game comparison made here is a
# follow-up analysis, not a fresh confirmation.

suppressPackageStartupMessages({ library(tidyverse); library(Matrix) })

# ---- settings ----
level <- 0.90                  # interval level used in the paper
n_boot <- 2000                 # whole-series bootstrap resamples
run_constraints <- "--constraints" %in% commandArgs(TRUE)
# Species in the logs that the official Regulation F rules do not allow, as derived by scripts/regulation_f_eligibility.R
# (Paldea Pokédex 001-398, Kitakami 001-200, Blueberry 001-239, 241 and 242, and the "Other Eligible Pokémon" list of
# sv-news.pokemon.co.jp/en/page/166.html). The paper's data/paper/review outputs were made with an earlier list of ten
# restricted and mythical species only; scripts/followup_checks.R recomputes section 5's sheet counts and refit with
# this list (and with the names that are not species names), and the paper reports those.
ineligible <- c("Aerodactyl", "Arceus-Fairy", "Arctozolt", "Armaldo", "Aurorus", "Bewear", "Calyrex-Ice", "Celesteela",
                "Diancie", "Dracovish", "Ferrothorn", "Groudon", "Heliolisk", "Ho-Oh", "Jellicent", "Jynx", "Koraidon",
                "Lopunny", "Lunala", "Magearna", "Manectric", "Maractus", "Mawile", "Melmetal", "Miraidon", "Musharna",
                "Nidoking", "Pecharunt", "Seismitoad", "Shiinotic", "Solgaleo", "Solrock", "Stakataka", "Tapu Fini",
                "Togetic", "Vanilluxe", "Yveltal", "Zekrom")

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
model_qmd <- c(file.path(bt_dir, "model", "model.qmd"), file.path(root, "analysis", "model.qmd"),
               file.path(root, "code", "roster", "model.qmd"))
model_qmd <- model_qmd[file.exists(model_qmd)][1]
if (is.na(model_qmd)) stop("model.qmd not found under bt/model/, analysis/ or code/roster/; set model_qmd at the top of this script.")
model_dir <- file.path(bt_dir, "output", "bt_model")
processed_dir <- file.path(root, "data", "processed")
paper_dir <- file.path(bt_dir, "output", "paper")
out <- file.path(paper_dir, "review")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
unlink(file.path(out, "log.txt"))
note <- function(...) { msg <- paste0(format(Sys.time(), "%H:%M:%S "), ...); message(msg); cat(msg, "\n", file = file.path(out, "log.txt"), append = TRUE) }
save_csv <- function(x, name) { write_csv(x, file.path(out, paste0(name, ".csv"))); note("wrote ", name, ".csv") }
note("review_checks.R; section 7 (constraints): ", run_constraints)

# ---- the model's own functions, read from model.qmd without running its chunks (as paper_outputs.R does) ----
code_file <- tempfile(fileext = ".R")
invisible(knitr::purl(model_qmd, output = code_file, quiet = TRUE, documentation = 0))
exprs <- parse(code_file)
is_fun_def <- function(e) is.call(e) && identical(e[[1]], as.name("<-")) && is.name(e[[2]]) &&
  is.call(e[[3]]) && identical(e[[3]][[1]], as.name("function"))
is_setting <- function(e) is.call(e) && identical(e[[1]], as.name("<-")) && is.name(e[[2]]) &&
  as.character(e[[2]]) %in% c("usage_floor", "pair_cutoff", "split_fractions", "ridge_grid", "drop_forfeits",
                              "species_cols", "slot_pairs", "cross_a", "cross_b", "int_cols")
for (e in exprs[vapply(exprs, function(e) is_fun_def(e) || is_setting(e), logical(1))]) eval(e, globalenv())
log_msg <- function(...) invisible(NULL)
ck <- function(name) { p <- file.path(model_dir, paste0(name, ".rds")); if (file.exists(p)) readRDS(p)$value else NULL }
data_obj <- ck("model_data"); prepared <- ck("prepared"); tuning <- ck("ridge_tuning")
if (is.null(prepared) || is.null(tuning)) stop("bt/output/bt_model/prepared.rds or ridge_tuning.rds is missing; run model.qmd first.")
pred_path <- file.path(paper_dir, "test_predictions.csv")
if (!file.exists(pred_path)) stop("bt/output/paper/test_predictions.csv is missing; run `Rscript bt/paper/scripts/paper_outputs.R --test` first.")
basis <- prepared$basis; blk <- basis$features$block
idx <- prepared$indices; tr <- idx$train; vi <- idx$valid; ti <- idx$test
md <- prepared$data; y_all <- md$y
n_tr <- length(tr)
pen_sel <- tuning$selected_penalties
note("functions read from ", model_qmd, "; ", nrow(md), " games; selected penalties ", paste(names(pen_sel), pen_sel, collapse = ", "))

# ---- helpers ----
log_loss_game <- function(y, p) { p <- pmin(pmax(p, 1e-12), 1 - 1e-12); -(y * log(p) + (1 - y) * log(1 - p)) }
metric_row <- function(p, y) {
  p <- pmin(pmax(p, 1e-12), 1 - 1e-12)
  slope <- if (length(y) > 10 && sd(p) > 0) unname(coef(glm(y ~ qlogis(p), family = binomial))[2]) else NA_real_
  tibble(games = length(y), log_loss = mean(log_loss_game(y, p)), brier = mean((p - y)^2),
         accuracy = mean((p > 0.5) == (y == 1)), calibration_slope = slope)
}
z <- qnorm(1 - (1 - level) / 2)
# a mean of per-game values d with standard errors that treat games, or whole series, as independent units
cluster_mean <- function(d, cl, boot = n_boot) {
  n <- length(d); m <- mean(d)
  g <- as.integer(factor(cl)); G <- max(g)
  s <- as.vector(rowsum(d - m, g)); se_series <- sqrt(sum(s^2) * G / (G - 1)) / n
  sums <- as.vector(rowsum(d, g)); cnt <- as.vector(rowsum(rep(1, n), g))
  bm <- replicate(boot, { k <- sample.int(G, G, replace = TRUE); sum(sums[k]) / sum(cnt[k]) })
  tibble(games = n, series = G, mean = m, se_game = sd(d) / sqrt(n), se_series = se_series,
         lower = unname(quantile(bm, (1 - level) / 2)), upper = unname(quantile(bm, 1 - (1 - level) / 2)))
}
glm_coef <- function(y, X) suppressWarnings(glm.fit(cbind(1, X), y, family = binomial())$coefficients)

# ======================================================================================================
# 1. Series, players and sheets across the split
# ======================================================================================================
if (!dir.exists(processed_dir)) stop("data/processed not found: this script needs the battle records.")
read_cols <- function(path, cols) {
  rds <- sub("\\.parquet$", ".rds", path)             # .rds copies are used only to test this script on simulated games
  if (!file.exists(path) && file.exists(rds)) return(as_tibble(readRDS(rds))[cols])
  if (requireNamespace("arrow", quietly = TRUE)) as_tibble(arrow::read_parquet(path, col_select = all_of(cols)))
  else if (requireNamespace("nanoparquet", quietly = TRUE)) as_tibble(nanoparquet::read_parquet(path, col_select = cols))
  else stop("install the arrow or nanoparquet package to read the battle records")
}
formats <- list.dirs(processed_dir, full.names = FALSE, recursive = FALSE)
formats <- formats[file.exists(file.path(processed_dir, formats, "battles.parquet")) | file.exists(file.path(processed_dir, formats, "battles.rds"))]
in_focus <- formats[str_remove(str_remove(formats, "gen9vgc"), "bo3$") == data_obj$focus]
note("formats read: ", paste(in_focus, collapse = ", "))
battles <- map_dfr(in_focus, function(f) read_cols(file.path(processed_dir, f, "battles.parquet"),
    c("battle_id", "series_id", "game_number", "result_type", "upload_ts", "nonstandard_rules")) |>
  mutate(format_id = f)) |>
  filter(battle_id %in% md$battle_id)
players <- map_dfr(in_focus, function(f) read_cols(file.path(processed_dir, f, "players.parquet"), c("battle_id", "side", "name"))) |>
  filter(battle_id %in% md$battle_id)
mons <- map_dfr(in_focus, function(f) read_cols(file.path(processed_dir, f, "pokemon.parquet"), c("battle_id", "side", "species", "base_species"))) |>
  filter(battle_id %in% md$battle_id)

g <- tibble(battle_id = md$battle_id, split = md$split, y = md$y) |>
  left_join(select(battles, battle_id, series_id, game_number, result_type, upload_ts, format_id, nonstandard_rules), by = "battle_id") |>
  left_join(players |> filter(side == "p1") |> distinct(battle_id, .keep_all = TRUE) |> select(battle_id, p1 = name), by = "battle_id") |>
  left_join(players |> filter(side == "p2") |> distinct(battle_id, .keep_all = TRUE) |> select(battle_id, p2 = name), by = "battle_id") |>
  mutate(cluster = if_else(is.na(series_id), paste0("game:", battle_id), paste0("set:", series_id)),
         bo3 = str_detect(format_id, "bo3$"),
         forfeit = result_type == "forfeit",
         any_rule = map_lgl(nonstandard_rules, ~ length(.x) > 0))
if (nrow(g) != nrow(md) || anyNA(g$format_id)) stop("could not match every modelled game to its battle record")
split_of <- c(train = "training", valid = "validation", test = "test")

save_csv(g |> group_by(split = split_of[split]) |>
           summarise(games = n(), best_of_three_games = sum(bo3), games_with_set_id = sum(!is.na(series_id)),
                     sets = n_distinct(series_id[!is.na(series_id)]), forfeits = sum(forfeit),
                     games_listing_a_kept_rule_clause = sum(any_rule), .groups = "drop"), "series_by_split")

# sets whose games fall in more than one part of the split
set_parts <- g |> filter(!is.na(series_id)) |> group_by(series_id) |>
  summarise(parts = paste(sort(unique(split)), collapse = "+"), games = n(), .groups = "drop")
save_csv(set_parts |> count(parts, name = "sets") |>
           left_join(set_parts |> group_by(parts) |> summarise(games = sum(games)), by = "parts") |>
           mutate(parts = str_replace_all(parts, c(train = "training", valid = "validation"))), "sets_by_parts")
crossing <- set_parts$series_id[str_detect(set_parts$parts, "\\+")]
g$crosses <- !is.na(g$series_id) & g$series_id %in% crossing

# players, sheets and matchups seen in earlier parts of the split
sheet_key <- function(s) { m <- as.matrix(md[, paste0(s, 1:6)]); m <- t(apply(m, 1, sort)); apply(m, 1, paste, collapse = "|") }
g$sheet_a <- sheet_key("A"); g$sheet_b <- sheet_key("B")
g$matchup <- ifelse(g$sheet_a < g$sheet_b, paste(g$sheet_a, g$sheet_b), paste(g$sheet_b, g$sheet_a))
seen_in <- function(later, earlier) {
  E <- g[g$split %in% earlier, ]; L <- g[g$split == later, ]
  pl <- setdiff(unique(c(E$p1, E$p2)), NA); sh <- unique(c(E$sheet_a, E$sheet_b))
  tibble(games = paste(split_of[later], "games"), seen_in = paste(split_of[earlier], collapse = " + "),
         games_n = nrow(L),
         either_player_seen = mean(L$p1 %in% pl | L$p2 %in% pl), both_players_seen = mean(L$p1 %in% pl & L$p2 %in% pl),
         either_sheet_seen = mean(L$sheet_a %in% sh | L$sheet_b %in% sh), both_sheets_seen = mean(L$sheet_a %in% sh & L$sheet_b %in% sh),
         same_matchup_seen = mean(L$matchup %in% E$matchup))
}
save_csv(bind_rows(seen_in("valid", "train"), seen_in("test", c("train", "valid"))), "recurrence")
pl_tv <- setdiff(unique(c(g$p1[g$split != "test"], g$p2[g$split != "test"])), NA)
g$new_players <- !(g$p1 %in% pl_tv) & !(g$p2 %in% pl_tv)
save_csv(g |> group_by(split = split_of[split]) |>
           summarise(distinct_players = n_distinct(c(p1, p2)), games_per_player = 2 * n() / n_distinct(c(p1, p2)), .groups = "drop"),
         "players_by_split")

# ======================================================================================================
# 2. Test-game differences with whole series resampled; subsets
# ======================================================================================================
preds <- read_csv(pred_path, show_col_types = FALSE)
test <- g[match(preds$battle_id, g$battle_id), ]
if (anyNA(test$split) || any(test$split != "test")) stop("test_predictions.csv does not match the test games")
models <- c("side_rate", "species_win_rate", "bag_of_species", "strengths_only", "full_model")
ll <- sapply(models, function(m) log_loss_game(preds$y, preds[[m]]))
save_csv(map_dfr(setdiff(models, "full_model"), function(m)
  mutate(cluster_mean(ll[, m] - ll[, "full_model"], test$cluster), compared_with = m, .before = 1)), "test_differences_by_series")

order_time <- rank(test$upload_ts, ties.method = "first")
subsets <- list(
  "all test games" = rep(TRUE, nrow(test)),
  "best-of-one" = !test$bo3, "best-of-three" = test$bo3,
  "first game of a set" = test$bo3 & test$game_number %in% 1, "later game of a set" = test$bo3 & test$game_number %in% 2:3,
  "not a forfeit" = !test$forfeit, "forfeit" = test$forfeit,
  "set wholly in the test games" = !test$crosses,
  "neither player seen before" = test$new_players, "a player seen before" = !test$new_players,
  "no kept rule clause listed" = !test$any_rule,
  "first half of test period" = order_time <= nrow(test) / 2, "second half of test period" = order_time > nrow(test) / 2)
sub_rows <- map_dfr(names(subsets), function(s) {
  k <- which(subsets[[s]] %in% TRUE)
  if (length(k) < 50) return(tibble(subset = s, games = length(k)))
  rs <- metric_row(preds$strengths_only[k], preds$y[k]); rf <- metric_row(preds$full_model[k], preds$y[k])
  d <- cluster_mean(ll[k, "strengths_only"] - ll[k, "full_model"], test$cluster[k], boot = 500)
  tibble(subset = s, games = length(k),
         strengths_log_loss = rs$log_loss, full_log_loss = rf$log_loss,
         strengths_accuracy = rs$accuracy, full_accuracy = rf$accuracy,
         strengths_calibration_slope = rs$calibration_slope, full_calibration_slope = rf$calibration_slope,
         full_lower_log_loss_by = d$mean, se_series = d$se_series, lower = d$lower, upper = d$upper)
})
save_csv(sub_rows, "test_subsets")

# ======================================================================================================
# 3. Block slopes with whole series resampled, and correlations of the three parts
# ======================================================================================================
note("refitting the paper's model on the training + validation games (as paper_outputs.R --test does)")
final <- bt_fit(prepared, "ridge", penalties = pen_sel, rows = c(tr, vi), start = tuning$fit$gamma, label = "ridge, training + validation")
coef_final <- as.vector(final$coefficients)
D_test <- bt_design(md[ti, ], basis)              # prepared$D holds only the training and validation games
parts <- sapply(c("main", "within", "cross"), function(b) as.vector(D_test[, blk == b] %*% coef_final[blk == b]))
eta_full <- rowSums(parts)
chk <- max(abs(plogis(eta_full) - preds$full_model[match(md$battle_id[ti], preds$battle_id)]))
note("refit reproduces test_predictions.csv to within ", signif(chk, 3))
if (chk > 1e-4) note("WARNING: the refit differs from test_predictions.csv; were model.qmd's outputs changed after paper_outputs.R --test?")
y_te <- y_all[ti]; cl_te <- g$cluster[ti]
slope_boot <- function(y, X, cl, boot = 1000) {
  est <- glm_coef(y, X)
  grp <- split(seq_along(y), factor(cl)); G <- length(grp)
  bs <- replicate(boot, { k <- unlist(grp[sample.int(G, G, replace = TRUE)], use.names = FALSE); glm_coef(y[k], X[k, , drop = FALSE]) })
  bs <- matrix(bs, nrow = length(est))
  se_model <- sqrt(diag(summary(glm(y ~ X, family = binomial))$cov.unscaled))
  tibble(estimate = est, lower_model = est - z * se_model, upper_model = est + z * se_model,
         lower_series = apply(bs, 1, quantile, (1 - level) / 2), upper_series = apply(bs, 1, quantile, 1 - (1 - level) / 2))
}
sl <- slope_boot(y_te, parts, cl_te)
sl_full <- slope_boot(y_te, matrix(eta_full), cl_te)
save_csv(bind_rows(mutate(sl, term = c("first-player advantage", "species strength", "teammate synergy", "matchups"), .before = 1),
                   mutate(sl_full, term = c("calibration intercept, full model", "calibration slope, full model"), .before = 1)),
         "test_block_slopes_by_series")
D_valid <- bt_rows(prepared, vi); coef_train <- as.vector(tuning$fit$coefficients)
parts_v <- sapply(c("main", "within", "cross"), function(b) as.vector(D_valid[, blk == b] %*% coef_train[blk == b]))
cors <- function(p, label) { r <- cor(p); tibble(games = label, strength_teammate = r[1, 2], strength_matchup = r[1, 3], teammate_matchup = r[2, 3],
                                                 sd_strength = sd(p[, 1]), sd_teammate = sd(p[, 2]), sd_matchup = sd(p[, 3])) }
save_csv(bind_rows(cors(parts_v, "validation (training fit)"), cors(parts, "test (training + validation fit)")), "block_correlations")

# ======================================================================================================
# 4. Nested ridge models, each tuned on its own
# ======================================================================================================
# Same games, features, basis, constraints, objective (mean log-loss + block ridge penalties), optimizer, penalty grids,
# tuning games and refit rule as the paper's model; a block that is left out is held at zero.
project_constrained <- bt_projector(basis)
project_free <- function(v) { m <- blk == "main"; v[m] <- v[m] - mean(v[m]); v }
ridge_raw <- function(rows, pen, blocks_in, start = NULL, project = project_constrained, maxit = 2000L) {
  D <- bt_rows(prepared, rows); y <- y_all[rows]; n <- length(y)
  rho <- unname(pen[blk]); rho[is.na(rho)] <- 0
  off <- !(blk %in% blocks_in)
  c0 <- if (is.null(start)) numeric(length(blk)) else start; c0[off] <- 0
  cache <- new.env(parent = emptyenv())
  upd <- function(c) if (!identical(c, cache$c)) {
    eta <- as.vector(D %*% c)
    cache$f <- bt_log_loss(y, eta) + sum(rho * c^2) / 2
    gr <- project(as.vector(crossprod(D, plogis(eta) - y)) / n) + rho * c; gr[off] <- 0
    cache$g <- gr; cache$c <- c
  }
  opt <- optim(c0, function(c) { upd(c); cache$f }, function(c) { upd(c); cache$g },
               method = "L-BFGS-B", control = list(maxit = maxit, factr = 10))
  if (opt$convergence != 0) note("WARNING: optimizer message: ", opt$message)
  opt$par
}
main_grid <- sort(unique(ridge_grid$main)); pair_grid <- sort(unique(ridge_grid$within))
nested <- list(`strengths only` = "main", `strengths + teammate terms` = c("main", "within"),
               `strengths + matchup terms` = c("main", "cross"))
tune_one <- function(blocks_in, project = project_constrained, start = NULL, label) {
  grid <- expand.grid(main = main_grid, within = if ("within" %in% blocks_in) pair_grid else NA,
                      cross = if ("cross" %in% blocks_in) pair_grid else NA)
  grid$valid_log_loss <- NA_real_; fits <- vector("list", nrow(grid)); s <- start
  for (k in seq_len(nrow(grid))) {
    pen <- c(main = grid$main[k], within = grid$within[k], cross = grid$cross[k])
    s <- ridge_raw(tr, pen, blocks_in, s, project)
    grid$valid_log_loss[k] <- bt_log_loss(y_all[vi], as.vector(D_valid %*% s)); fits[[k]] <- s
    if (k %% 10 == 0 || k == nrow(grid)) note(label, ": ", k, "/", nrow(grid), " fits")
  }
  best <- which.min(grid$valid_log_loss)
  list(grid = grid, best = grid[best, ], coef_train = fits[[best]])
}
test_row <- function(coef_tv, label, best) {
  p <- plogis(as.vector(D_test %*% coef_tv))
  bind_cols(tibble(model = label, penalty_strengths = best$main, penalty_teammates = best$within, penalty_matchups = best$cross,
                   valid_log_loss = best$valid_log_loss),
            select(metric_row(p, y_te), -games),
            transmute(cluster_mean(log_loss_game(y_te, p) - log_loss_game(y_te, plogis(eta_full)), cl_te),
                      worse_than_full_model_by = mean, se_game, se_series, lower, upper))
}
nested_rows <- list(); nested_grids <- list()
for (nm in names(nested)) {
  note("tuning ", nm)
  tn <- tune_one(nested[[nm]], label = nm)
  coef_tv <- ridge_raw(c(tr, vi), c(main = tn$best$main, within = tn$best$within, cross = tn$best$cross), nested[[nm]], tn$coef_train)
  nested_rows[[nm]] <- test_row(coef_tv, nm, tn$best); nested_grids[[nm]] <- mutate(tn$grid, model = nm, .before = 1)
}
full_best <- tuning$table[which.min(tuning$table$valid_log_loss), ]
nested_rows[["full"]] <- test_row(coef_final, "all three blocks (the paper's model)", full_best)
save_csv(bind_rows(nested_grids), "nested_tuning")
save_csv(bind_rows(nested_rows), "nested_test")

# ======================================================================================================
# 5. The pooled entry, forms of one species, ineligible species and kept rule clauses
#    (the sheet counts and the refit are superseded by section 2 of scripts/followup_checks.R)
# ======================================================================================================
listed <- setdiff(basis$species, "OTHER")
sm <- rbind(as.matrix(md[, paste0("A", 1:6)]), as.matrix(md[, paste0("B", 1:6)]))
sheets <- tibble(battle_id = rep(md$battle_id, 2), split = rep(md$split, 2), side = rep(c("p1", "p2"), each = nrow(md)))
n_pooled <- rowSums(matrix(!(sm %in% listed), nrow(sm)))
has_inel <- rowSums(matrix(sm %in% ineligible, nrow(sm))) > 0
bases <- mons |> filter(!is.na(base_species)) |> group_by(battle_id, side) |>
  summarise(n_base = n_distinct(base_species), n_mon = n(), .groups = "drop")
sheets <- sheets |> mutate(pooled = n_pooled, ineligible = has_inel) |>
  left_join(bases, by = c("battle_id", "side")) |> mutate(form_repeat = !is.na(n_base) & n_mon == 6 & n_base < 6)
save_csv(sheets |> group_by(split = split_of[split]) |>
           summarise(sheets = n(), with_a_pooled_member = sum(pooled >= 1), with_two_or_more_pooled = sum(pooled >= 2),
                     with_an_ineligible_species = sum(ineligible), with_two_forms_of_one_species = sum(form_repeat),
                     base_species_missing = sum(is.na(n_base)), .groups = "drop"), "sheet_checks")
pooled_names <- tibble(species = sm[!(sm %in% listed)], split = rep(sheets$split, 6)[!(sm %in% listed)]) |>
  count(species, split) |> pivot_wider(names_from = split, values_from = n, values_fill = 0) |>
  left_join(mons |> distinct(species, base_species) |> group_by(species) |> summarise(base_species = paste(sort(unique(na.omit(base_species))), collapse = "/")),
            by = "species") |>
  mutate(on_ineligible_list = species %in% ineligible) |> arrange(desc(rowSums(across(any_of(c("train", "valid", "test"))))))
save_csv(pooled_names, "pooled_names")
save_csv(sheets |> filter(form_repeat) |> left_join(mons, by = c("battle_id", "side"), relationship = "many-to-many") |>
           group_by(battle_id, side) |> filter(base_species %in% base_species[duplicated(base_species)]) |> ungroup() |>
           count(base_species, species, name = "sheet_slots"), "forms_of_one_species")

# a refit without the games that have an ineligible species, two forms of one species or a kept rule clause
flag_game <- sheets |> group_by(battle_id) |> summarise(bad = any(ineligible | form_repeat), .groups = "drop")
drop_game <- md$battle_id %in% c(flag_game$battle_id[flag_game$bad], g$battle_id[g$any_rule])
note("games set aside for the exclusion refit: ", sum(drop_game), " (", sum(drop_game[c(tr, vi)]), " of them in training + validation)")
keep_tv <- c(tr, vi)[!drop_game[c(tr, vi)]]
coef_excl <- if (sum(drop_game[c(tr, vi)]) > 0)
  as.vector(bt_fit(prepared, "ridge", penalties = pen_sel, rows = keep_tv, start = final$gamma, label = "exclusion refit")$coefficients) else coef_final
p_excl <- plogis(as.vector(D_test %*% coef_excl)); keep_te <- !drop_game[ti]
save_csv(bind_rows(
  mutate(metric_row(plogis(eta_full), y_te), fit = "paper's refit", test_games = "all"),
  mutate(metric_row(p_excl, y_te), fit = "refit without the set-aside games", test_games = "all"),
  mutate(metric_row(plogis(eta_full[keep_te]), y_te[keep_te]), fit = "paper's refit", test_games = "without the set-aside games"),
  mutate(metric_row(p_excl[keep_te], y_te[keep_te]), fit = "refit without the set-aside games", test_games = "without the set-aside games")) |>
  mutate(games_set_aside_in_fit = sum(drop_game[c(tr, vi)]), max_abs_change_in_coefficients = max(abs(coef_excl - coef_final))) |>
  relocate(fit, test_games), "exclusion_refit")

# ======================================================================================================
# 6. Completions and Monte Carlo error in the worked examples; prior and posterior scales
# ======================================================================================================
roster_qmd <- file.path(dirname(model_qmd), "roster.qmd")
review_roster <- file.path(bt_dir, "output", "review_roster")
dir.create(review_roster, recursive = TRUE, showWarnings = FALSE)
if (file.exists(file.path(bt_dir, "output", "roster", "posterior_draws.rds")))
  invisible(file.copy(file.path(bt_dir, "output", "roster", "posterior_draws.rds"), review_roster, overwrite = TRUE))
rcode <- tempfile(fileext = ".R")
invisible(knitr::purl(roster_qmd, output = rcode, quiet = TRUE, documentation = 0))
lines <- readLines(rcode)
i_out <- grep('^out_dir <- file.path\\((root|bt_dir), "output", "roster"\\)', lines)
if (length(i_out) != 1) stop("could not find the out_dir setting in roster.qmd")
lines[i_out] <- sub('"roster")', '"review_roster")', lines[i_out], fixed = TRUE)
writeLines(lines, rcode)
note("running roster.qmd into bt/output/review_roster (its examples, as in the paper)")
R_env <- new.env()
local({ pdf(NULL); on.exit(dev.off()); suppressMessages(sys.source(rcode, envir = R_env)) })

examples <- list(list(name = "teammates against the field", team = R_env$core, opp = character(0)),
                 list(name = "counter-picks against the common sheet", team = R_env$core, opp = R_env$rival),
                 list(name = "first picks against the field", team = character(0), opp = character(0)))
mc_rows <- list(); other_rows <- list()
for (ex in examples) {
  e <- R_env
  known <- e$ids(ex$team); opp <- e$ids(ex$opp); cand <- e$candidates(known)
  sc <- e$score_rosters(known, cand, opp, 1)                       # seed 1, as suggest_picks uses
  C <- length(cand); M <- e$n_fill
  eta <- matrix(sc$eta, C, M)                                       # candidate x completion (rows of a are candidate-major)
  w <- e$usage[cand] / sum(e$usage[cand])
  V <- rowMeans(eta) - sum(w * rowMeans(eta))
  q <- rowMeans(plogis(eta))
  o <- order(-V); i1 <- o[1]; i2 <- o[2]                          # (tibble() below would mask names like `top`)
  dif <- eta[i1, ] - eta[i2, ]
  draws <- V + sweep(as.matrix(sc$L %*% e$coef_dev), 2, colSums(as.matrix(sc$L %*% e$coef_dev) * w))
  ptop <- rowMeans(apply(-draws, 2, rank) <= 5)
  set.seed(1); own <- e$complete_rosters(known, cand, e$fill_orders(M))
  open_slots <- own[, , seq_len(6) > length(known) + 1, drop = FALSE]
  mc_rows[[ex$name]] <- tibble(example = ex$name, candidates = C,
    top = e$species[cand[i1]], second = e$species[cand[i2]], value_difference = V[i1] - V[i2],
    mc_se_of_difference = sd(dif) / sqrt(M), mc_se_of_top_value = sd(eta[i1, ] - colSums(eta * w)) / sqrt(M),
    top5_probability_top = ptop[i1], mc_se_top5_probability = sqrt(ptop[i1] * (1 - ptop[i1]) / ncol(draws)),
    rank_correlation_logodds_vs_probability = cor(V, q, method = "spearman"),
    same_top_on_both_scales = which.max(V) == which.max(q),
    top5_in_common_on_both_scales = length(intersect(head(order(-V), 5), head(order(-q), 5))),
    open_slots_filled_by_pooled_entry = if (length(open_slots)) mean(open_slots %in% e$other) else NA_real_)
}
save_csv(bind_rows(mc_rows), "examples_mc_and_scale")

# prior and posterior standard deviations of single terms (the prior is on the basis coordinates)
psd <- map_dfr(c(main = "main", within = "within", cross = "cross"), function(b) {
  H <- R_env$blocks[[b]]$H; qd <- rowSums(H^2)                       # diagonal of the projection onto the constrained space
  post <- apply(R_env$coef_dev[R_env$blocks[[b]]$rows, , drop = FALSE], 1, sd)
  tibble(block = b, terms = length(qd), coordinate_prior_sd = 1 / sqrt(n_tr * pen_sel[[b]]),
         term_prior_sd_min = min(sqrt(qd / (n_tr * pen_sel[[b]]))), term_prior_sd_median = median(sqrt(qd / (n_tr * pen_sel[[b]]))),
         term_prior_sd_max = max(sqrt(qd / (n_tr * pen_sel[[b]]))),
         term_posterior_sd_min = min(post), term_posterior_sd_median = median(post), term_posterior_sd_max = max(post))
})
save_csv(psd, "prior_posterior_sd")

# held-out completions: hide members of later sheets and score how well each completion rule predicts them
# The tool's rule is the sequential draw of roster.qmd (by usage among species that have shared a training sheet with every
# member so far; the pooled entry when nothing is left). Two comparisons: usage alone, and a pairwise co-occurrence rule
# that averages P(species | member) over the members so far, smoothed toward usage with 10 pseudo-sheets (a fixed choice,
# not tuned). The probability of a set of hidden members sums over the orders in which they could be drawn.
e <- R_env
te_rows <- e$prepared$indices$test
te_sheets <- rbind(e$sheet_index(e$prepared$data[te_rows, ], "A"), e$sheet_index(e$prepared$data[te_rows, ], "B"))
te_sheets <- te_sheets[!apply(te_sheets, 1, anyDuplicated), , drop = FALSE]          # two pooled members: left out
set.seed(7); te_sheets <- te_sheets[sample.int(nrow(te_sheets), min(nrow(te_sheets), 5000L)), , drop = FALSE]
Sx <- length(e$species); u <- e$usage
pc <- e$together_n; pc <- (pc + 10 * matrix(u, Sx, Sx, byrow = TRUE)) / (rowSums(pc) + 10)
rules <- list(
  "the tool's rule" = function(team) { ok <- !seq_len(Sx) %in% team; for (i in team) ok <- ok & e$legal_pair[i, ]
    if (sum(team %in% e$r_idx) >= e$max_restricted) ok[e$r_idx] <- FALSE
    w <- e$fill_w * ok; if (sum(w) == 0) w[e$other] <- 1; w },
  "usage only" = function(team) { w <- u; w[team] <- 0; w },
  "pairwise co-occurrence" = function(team) { w <- if (length(team)) colMeans(pc[team, , drop = FALSE]) else u; w[team] <- 0; w })
perms <- list(matrix(1L), rbind(c(1, 2, 3), c(1, 3, 2), c(2, 1, 3), c(2, 3, 1), c(3, 1, 2), c(3, 2, 1)))
set_prob <- function(f, K, H, P) sum(apply(P, 1, function(o) { team <- K; pr <- 1
  for (h in H[o]) { w <- f(team); pr <- pr * w[h] / sum(w); team <- c(team, h) }; pr }))
comp_rows <- map_dfr(c(1L, 3L), function(nh) {
  set.seed(100 + nh)
  hide <- t(replicate(nrow(te_sheets), sample.int(6L, nh)))
  if (nh == 1L) hide <- matrix(hide, ncol = 1)
  pr <- sapply(rules, function(f) vapply(seq_len(nrow(te_sheets)), function(r) {
    x <- te_sheets[r, ]; set_prob(f, x[-hide[r, ]], x[hide[r, ]], perms[[if (nh == 1L) 1 else 2]]) }, numeric(1)))
  rk <- if (nh == 1L) sapply(rules, function(f) vapply(seq_len(nrow(te_sheets)), function(r) {
    x <- te_sheets[r, ]; w <- f(x[-hide[r, 1]]); sum(w > w[x[hide[r, 1]]]) + 1 }, numeric(1))) else NULL
  common <- rowSums(pr > 0) == ncol(pr)
  map_dfr(names(rules), function(nm) tibble(hidden_members = nh, rule = nm, sheets = nrow(te_sheets),
    share_with_zero_probability = mean(pr[, nm] == 0), sheets_where_every_rule_is_positive = sum(common),
    mean_log_score_there = mean(log(pr[common, nm])),
    top1_hit = if (nh == 1L) mean(rk[, nm] == 1) else NA_real_, top10_hit = if (nh == 1L) mean(rk[, nm] <= 10) else NA_real_))
})
save_csv(comp_rows, "completion_check")

# ======================================================================================================
# 7. (--constraints) Only the strengths' sum constrained, penalties retuned
# ======================================================================================================
if (run_constraints) {
  note("section 7: tuning the model with only the strengths' sum constrained (", nrow(ridge_grid), " fits)")
  tn <- tune_one(c("main", "within", "cross"), project = project_free, start = coef_train, label = "only the strengths' sum constrained")
  # tune_one builds its grid from main_grid x pair_grid x pair_grid, the paper's 5 x 7 x 7 grid
  save_csv(mutate(tn$grid, model = "only the strengths' sum constrained", .before = 1), "free_tuning")
  coef_free <- tn$coef_train
  coef_free_tv <- ridge_raw(c(tr, vi), c(main = tn$best$main, within = tn$best$within, cross = tn$best$cross),
                            c("main", "within", "cross"), coef_free, project_free)
  row_sums <- function(cf, b) {             # largest |row sum| of Theta (b = "within") or Delta (b = "cross")
    S <- length(basis$species); key <- if (b == "within") basis$within_key else basis$cross_key
    i <- (key - 1) %/% S + 1; j <- (key - 1) %% S + 1; v <- cf[blk == b]
    max(abs(rowsum(c(v, if (b == "within") v else -v), c(i, j))))
  }
  free_rows <- bind_rows(test_row(coef_final, "zero-row-sum constraints (the paper's model)", full_best),
                         test_row(coef_free_tv, "only the strengths' sum constrained", tn$best)) |>
    mutate(max_abs_teammate_row_sum_training_fit = c(row_sums(coef_train, "within"), row_sums(coef_free, "within")),
           max_abs_matchup_row_sum_training_fit = c(row_sums(coef_train, "cross"), row_sums(coef_free, "cross")))
  save_csv(free_rows, "free_vs_constrained")
  # the worked examples with the training fit of each model (same completions)
  rec <- map_dfr(examples[1:2], function(ex) {
    e <- R_env; known <- e$ids(ex$team); opp <- e$ids(ex$opp); cand <- e$candidates(known)
    sc <- e$score_rosters(known, cand, opp, 1); w <- e$usage[cand] / sum(e$usage[cand])
    v1 <- as.vector(sc$L %*% coef_train); v1 <- v1 - sum(w * v1)
    v2 <- as.vector(sc$L %*% coef_free); v2 <- v2 - sum(w * v2)
    naive <- function(cf) { b <- cf[blk == "main"][cand]
      th <- sapply(cand, function(c) sum(vapply(known, function(j) { r <- e$theta_row[c, j]; if (r > 0) cf[r] else 0 }, numeric(1))))
      dl <- sapply(cand, function(c) sum(vapply(opp, function(k) { r <- e$delta_row[c, k]; if (r > 0) cf[r] * (if (c < k) 1 else -1) else 0 }, numeric(1))))
      b + th + dl }
    n1 <- naive(coef_train); n2 <- naive(coef_free)
    tibble(example = ex$name, candidates = length(cand),
           value_rank_correlation = cor(v1, v2, method = "spearman"), value_same_top = which.max(v1) == which.max(v2),
           value_top5_in_common = length(intersect(head(order(-v1), 5), head(order(-v2), 5))),
           top_constrained = e$species[cand[which.max(v1)]], top_free = e$species[cand[which.max(v2)]],
           naive_rank_correlation = cor(n1, n2, method = "spearman"),
           naive_top5_in_common = length(intersect(head(order(-n1), 5), head(order(-n2), 5))))
  })
  save_csv(rec, "free_vs_constrained_examples")
}

# ---- README and zip ----
writeLines(c(
  "Files written by review_checks.R (all counts and summaries; no names or ids).",
  "",
  "series_by_split.csv            games, best-of-three games, set ids, sets, forfeits and games listing a kept rule clause, per split",
  "sets_by_parts.csv              sets by the parts of the split their games fall in (training+validation etc. = crossing a boundary)",
  "recurrence.csv                 share of later games whose players, sheets or exact matchup were seen in earlier parts",
  "players_by_split.csv           distinct players and games per player in each split",
  "test_differences_by_series.csv test log-loss differences against the full model with series-level standard errors and bootstrap intervals",
  "test_subsets.csv               test metrics of the strengths-only and full models by format, game of set, forfeit, period, player novelty",
  "test_block_slopes_by_series.csv  block slopes and full-model calibration on the test games, model-based and series-bootstrap intervals",
  "block_correlations.csv         correlations and SDs of the strength, teammate and matchup parts",
  "nested_tuning.csv, nested_test.csv  separately tuned ridge models with strengths only, + teammate terms, + matchup terms",
  "sheet_checks.csv, pooled_names.csv, forms_of_one_species.csv  the pooled entry, ineligible species and two forms of one species",
  "exclusion_refit.csv            refit without games with an ineligible species, two forms of one species or a kept rule clause",
  "examples_mc_and_scale.csv      Monte Carlo error of the worked examples; log-odds vs probability ranking; pooled-entry fills",
  "prior_posterior_sd.csv         prior and posterior standard deviations of single terms",
  "completion_check.csv           held-out test sheets with 1 or 3 members hidden: how well three completion rules predict them",
  "free_*.csv                     (--constraints only) the model with only the strengths' sum constrained",
  "log.txt                        what the script did"), file.path(out, "README.txt"))
old_wd <- setwd(paper_dir)
zipped <- tryCatch({
  if (requireNamespace("zip", quietly = TRUE)) zip::zip(file.path("..", "paper_review.zip"), "review") else utils::zip(file.path("..", "paper_review.zip"), "review")
  file.exists(file.path("..", "paper_review.zip"))
}, error = function(e) FALSE, warning = function(w) FALSE)
setwd(old_wd)
note(if (isTRUE(zipped)) paste("done: upload", file.path(bt_dir, "output", "paper_review.zip")) else paste("done: zip the folder", out, "and upload it"))
