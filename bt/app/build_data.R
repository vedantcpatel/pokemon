# Builds bt/app/data/<regulation>/ from a saved fit: the engine (engine.rds) and the small tables behind the
# Pokémon, Teams, Meta and About pages.
#
#   Rscript bt/app/build_data.R          # from the repository root (RStudio: open this file and press Source)
#
# fit_source = "all_games" (the public app, decided 2026-11-26): reads bt/output/bt_model_all/, written by
# bt/app/refit_all_games.R, which refits the paper's model on every game with the paper's penalties. The About
# page then shows the paper's checks on the held-out test games (bt/output/paper/, from paper_outputs.R --test),
# because the refit leaves no game unseen.
# fit_source = "training": reads bt/output/bt_model/ (model.qmd's training fit) and checks it on the validation games.
# Reuses the posterior draws of bt/model/roster.qmd when they match the fit; otherwise computes them (a few minutes).

suppressPackageStartupMessages({ library(tidyverse); library(Matrix) })

# ---- settings ----
min_together <- 1            # a suggested Pokémon must have shared a training team sheet with every teammate at least this often
restricted <- character(0)   # species the regulation limits per team (names exactly as in the data); empty = no limit
max_restricted <- Inf        # how many of `restricted` one team may carry
fill <- "usage"              # open slots are averaged over completions drawn by "usage" or "uniform"
level <- 0.90                # interval level
n_draws <- 1000              # posterior draws kept for the app (they set the size of engine.rds); 1,000 as in the paper
fit_source <- "all_games"    # "all_games": bt/output/bt_model_all/ (refit_all_games.R); "training": bt/output/bt_model/
n_field <- 200               # most played teams that make up "the field"
n_teams <- 300               # most played teams listed on the Teams page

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
stopifnot(fit_source %in% c("all_games", "training"))
model_dir <- file.path(bt_dir, "output", if (fit_source == "all_games") "bt_model_all" else "bt_model")
if (!file.exists(file.path(model_dir, "ridge_tuning.rds")))
  stop(model_dir, "/ridge_tuning.rds not found. ", if (fit_source == "all_games")
    "Run Rscript bt/app/refit_all_games.R first (after paper_outputs.R --test), or set fit_source <- \"training\"."
    else "Render bt/model/model.qmd first.")
app_dir <- if (dir.exists(file.path(root, "bt"))) file.path(bt_dir, "app") else file.path(root, "app_bt")
source(file.path(app_dir, "R", "engine.R"), encoding = "UTF-8")
say <- function(...) cat(format(Sys.time(), "%H:%M:%S"), " ", ..., "\n", sep = "")

# ---- the fitted model ----
prep_ck <- readRDS(file.path(model_dir, "prepared.rds"))
ridge_ck <- readRDS(file.path(model_dir, "ridge_tuning.rds"))
if (!identical(ridge_ck$key[names(prep_ck$key)], prep_ck$key))
  stop("prepared.rds and ridge_tuning.rds come from different settings; re-render model.qmd.")
prepared <- prep_ck$value; tuning <- ridge_ck$value
regulation <- readRDS(file.path(model_dir, "model_data.rds"))$value$focus
out_dir <- file.path(app_dir, "data", regulation)
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
say("regulation ", regulation, ": writing to ", out_dir)

basis <- prepared$basis
species <- basis$species
S <- length(species)
other <- match("OTHER", species)
Tmat <- basis$T
coef <- as.vector(tuning$fit$coefficients)
blocks <- lapply(c(main = "main", within = "within", cross = "cross"), function(b) {
  rows <- which(basis$features$block == b); cols <- which(basis$coord_block == b)
  list(rows = rows, cols = cols, H = Tmat[rows, cols, drop = FALSE])
})
tr <- prepared$indices$train; vi <- prepared$indices$valid
D_rows <- function(rows) prepared$D[match(rows, prepared$design_rows), , drop = FALSE]
q_lo <- (1 - level) / 2; q_hi <- 1 - q_lo

# ---- posterior draws of the coefficients around the ridge estimate (Laplace; see roster.qmd) ----
roster_draws <- file.path(bt_dir, "output", "roster", "posterior_draws.rds")
saved <- if (file.exists(roster_draws)) readRDS(roster_draws)
if (!is.null(saved) && identical(saved$key$ridge, ridge_ck$key) && ncol(saved$value) >= n_draws) {
  say("posterior draws: taken from bt/output/roster/posterior_draws.rds")
  coef_dev <- saved$value[, seq_len(n_draws), drop = FALSE]
} else {
  say("posterior draws: computing for ", ncol(Tmat), " coefficients (two square matrices of that size: about ",
      signif(2 * 8 * ncol(Tmat)^2 / 1e9, 2), " GB of memory)")
  D_train <- D_rows(tr)
  pr <- plogis(as.vector(D_train %*% coef))
  info_raw <- as.matrix(crossprod(D_train, Diagonal(x = pr * (1 - pr)) %*% D_train))
  info <- matrix(0, ncol(Tmat), ncol(Tmat))
  for (bc in blocks) {
    FH <- info_raw[, bc$rows, drop = FALSE] %*% bc$H
    for (br in blocks) info[br$cols, bc$cols] <- crossprod(br$H, FH[br$rows, , drop = FALSE])
  }
  rm(info_raw, FH)
  diag(info) <- diag(info) + length(tr) * tuning$selected_penalties[basis$coord_block]
  R <- chol(info)
  rm(info)
  set.seed(20261113)
  gamma_dev <- backsolve(R, matrix(rnorm(ncol(Tmat) * n_draws), ncol(Tmat)))
  coef_dev <- matrix(0, nrow(Tmat), n_draws)
  for (bk in blocks) coef_dev[bk$rows, ] <- bk$H %*% gamma_dev[bk$cols, , drop = FALSE]
  rm(R, gamma_dev, D_train)
}
rm(saved)
coef_dev <- round(coef_dev * 4096) / 4096      # to the nearest 1/4096 of a log-odds: far below the draws' own noise, and the file is a quarter of the size

# ---- training games: who was with whom, who met whom, who won ----
say("counting pairs and teams")
slot_pairs <- utils::combn(6L, 2L)
cross_a <- rep(1:6, each = 6L); cross_b <- rep(1:6, times = 6L)
sheet_index <- function(data, s) {
  idx <- matrix(match(as.matrix(data[, paste0(s, 1:6)]), species), ncol = 6L)
  idx[is.na(idx)] <- other
  idx
}
a_tr <- sheet_index(prepared$data[tr, ], "A"); b_tr <- sheet_index(prepared$data[tr, ], "B")
y_tr <- prepared$data$y[tr]
sheets_tr <- rbind(a_tr, b_tr); won_tr <- c(y_tr, 1 - y_tr)
count_pairs <- function(i, j) matrix(tabulate((j - 1L) * S + i, S * S), S, S)
sym <- function(M) M + t(M)
team_pairs <- function(x) sym(count_pairs(x[, slot_pairs[1L, ]], x[, slot_pairs[2L, ]]))
together_n <- team_pairs(sheets_tr)
together_won <- team_pairs(sheets_tr[won_tr == 1, , drop = FALSE])
against_n <- sym(count_pairs(a_tr[, cross_a], b_tr[, cross_b]))
# beat_n[i, j]: games in which i's team beat a team with j
beat_n <- count_pairs(a_tr[y_tr == 1, cross_a], b_tr[y_tr == 1, cross_b]) + count_pairs(b_tr[y_tr == 0, cross_b], a_tr[y_tr == 0, cross_a])

slots <- tabulate(sheets_tr, S)
usage <- slots / nrow(sheets_tr)
wilson <- function(x, n, z = qnorm(q_hi)) {
  p <- x / n; centre <- (p + z^2 / (2 * n)) / (1 + z^2 / n)
  half <- z * sqrt(p * (1 - p) / n + z^2 / (4 * n^2)) / (1 + z^2 / n)
  tibble(lo = pmax(0, centre - half), hi = pmin(1, centre + half))
}

# team sheets as sets of six: games and wins of each
sorted <- t(apply(sheets_tr, 1, sort))
colnames(sorted) <- paste0("s", 1:6)
team_counts <- as_tibble(sorted) |>
  mutate(won = won_tr) |>
  group_by(across(s1:s6)) |>
  summarise(games = n(), wins = sum(won), .groups = "drop") |>
  arrange(desc(games))
team_idx <- as.matrix(team_counts[paste0("s", 1:6)])
pooled <- if (is.na(other)) rep(FALSE, nrow(team_idx)) else rowSums(team_idx == other) > 0
teams <- team_counts[!pooled, ] |> slice_head(n = max(n_teams, n_field))       # teams made only of species in the model
teams_idx <- as.matrix(teams[paste0("s", 1:6)])
team_names <- apply(teams_idx, 1, function(t) paste(species[t], collapse = ", "))
teams <- tibble(rank = seq_len(nrow(teams)), team = team_names,
                key = apply(teams_idx, 1, function(t) paste(species[t], collapse = "|")),
                games = teams$games, win = teams$wins / teams$games, wilson(teams$wins, teams$games) |> rename(win_lo = lo, win_hi = hi),
                share = teams$games / nrow(sheets_tr),
                paste = apply(teams_idx, 1, function(t) paste(species[t], collapse = "\n")))
n_field <- min(n_field, nrow(teams))

# ---- the engine ----
m <- list(regulation = regulation, species = species, within_key = basis$within_key, cross_key = basis$cross_key,
          coef = coef, coef_dev = coef_dev, together_n = together_n, against_n = against_n, usage = usage,
          sheets = unname(team_idx), sheet_n = team_counts$games,
          field_teams = unname(teams_idx[seq_len(n_field), , drop = FALSE]), field_w = teams$games[seq_len(n_field)],
          field_table = teams[seq_len(n_field), c("rank", "team", "games", "share")],
          min_together = min_together, restricted = restricted, max_restricted = max_restricted, fill = fill, level = level)
if (anyNA(match(restricted, species))) stop("`restricted` names not in the model: ", paste(setdiff(restricted, species), collapse = ", "))
saveRDS(m, file.path(out_dir, "engine.rds"))
say("engine.rds: ", round(file.size(file.path(out_dir, "engine.rds")) / 1e6, 1), " MB")
E <- make_engine(m)

# ---- Teams page: each listed team against the field ----
say("teams against the field")
teams$field_win <- vapply(seq_len(min(n_teams, nrow(teams))), function(r) E$versus(teams_idx[r, ], m$field_teams, m$field_w / sum(m$field_w))$p, 0)[seq_len(nrow(teams))]
write_csv(slice_head(teams, n = n_teams), file.path(out_dir, "teams.csv"))

# ---- Pokémon page ----
say("species, partners and matchups")
in_model <- which(species != "OTHER")
dev_q <- function(rows, q) apply(coef_dev[rows, , drop = FALSE], 1, quantile, q)
first <- E$picks("")$picks
first <- first[match(species[in_model], first$species), ]
won_slots <- tabulate(sheets_tr[won_tr == 1, ], S)
species_tab <- tibble(species = species[in_model], slots = slots[in_model], usage = usage[in_model],
                      win = won_slots[in_model] / slots[in_model],
                      wilson(won_slots[in_model], slots[in_model]) |> rename(win_lo = lo, win_hi = hi),
                      rating = coef[in_model], rating_lo = rating + dev_q(in_model, q_lo), rating_hi = rating + dev_q(in_model, q_hi),
                      value = first$score, value_lo = first$lower, value_hi = first$upper, prob_top5 = first$prob_top)
write_csv(species_tab, file.path(out_dir, "species.csv"))

pair_ij <- function(key) cbind((key - 1) %/% S + 1, (key - 1) %% S + 1)
pair_tab <- function(rows, ij) {
  est <- coef[rows]
  tibble(i = ij[, 1], j = ij[, 2], term = est, term_lo = est + dev_q(rows, q_lo), term_hi = est + dev_q(rows, q_hi))
}
w <- pair_tab(blocks$within$rows, pair_ij(basis$within_key))
partners <- bind_rows(w, mutate(w, i = w$j, j = w$i)) |>             # one row per direction, so a page filters on `a`
  transmute(a = species[i], b = species[j], pair_term = term, lo = term_lo, hi = term_hi,
            together = together_n[cbind(i, j)], share_of_a = together / slots[i],
            lift = (together / nrow(sheets_tr)) / (usage[i] * usage[j]), win_together = together_won[cbind(i, j)] / together,
            win_delta = win_together - won_slots[i] / slots[i])
write_csv(partners, file.path(out_dir, "partners.csv"))
x <- pair_tab(blocks$cross$rows, pair_ij(basis$cross_key))
matchups <- bind_rows(x, tibble(i = x$j, j = x$i, term = -x$term, term_lo = -x$term_hi, term_hi = -x$term_lo)) |>      # the same term seen from the other side
  transmute(a = species[i], b = species[j], pair_term = term, lo = term_lo, hi = term_hi,
            meetings = against_n[cbind(i, j)], win_a = beat_n[cbind(i, j)] / meetings)
write_csv(matchups, file.path(out_dir, "matchups.csv"))

# ---- Meta page: who is used with whom (classical scaling of co-occurrence among the most used species) ----
top <- in_model[order(-usage[in_model])][seq_len(min(80, length(in_model)))]
sim <- together_n[top, top] / sqrt(outer(slots[top], slots[top]))
diag(sim) <- 1
xy <- cmdscale(as.dist(1 - sim), k = 2)
write_csv(tibble(species = species[top], x = xy[, 1], y = xy[, 2], usage = usage[top], rating = coef[top]), file.path(out_dir, "map_species.csv"))

# ---- About page: how well the model predicts games it has not seen ----
# each row is a separate combination of parts, not a running total: "strength + matchup parts" leaves out the teammate part
app_names <- c("coin flip", "strength part", "strength + teammate parts", "strength + matchup parts", "all three parts")   # the paper's names
if (fit_source == "training") {
  say("validation checks")
  check_games <- "validation"
  y_valid <- prepared$data$y[vi]
  D_valid <- D_rows(vi)
  parts <- as.data.frame(sapply(blocks, function(bk) as.vector(D_valid[, bk$rows] %*% coef[bk$rows])))
  eta <- rowSums(parts); p_valid <- plogis(eta)
  slope_fit <- glm(y_valid ~ main + within + cross, family = binomial, data = parts)
  block_slopes <- as_tibble(summary(slope_fit)$coefficients, rownames = "term") |>
    transmute(term = recode(term, `(Intercept)` = "first-player advantage", main = "species strength",
                            within = "teammate synergy", cross = "matchups"),
              estimate = Estimate, std_error = `Std. Error`,
              lower_95 = estimate - qnorm(0.975) * std_error, upper_95 = estimate + qnorm(0.975) * std_error) |>
    mutate(sd_of_part = c(NA, sapply(parts, sd)))
  log_loss <- function(e) mean(pmax(e, 0) - y_valid * e + log1p(exp(-abs(e))))
  block_log_loss <- tibble(model = app_names,
                           valid_log_loss = c(log_loss(0), log_loss(parts$main), log_loss(parts$main + parts$within),
                                              log_loss(parts$main + parts$cross), log_loss(eta)))
  calibration <- tibble(p = p_valid, y = y_valid) |>
    mutate(bin = ntile(p, 10)) |>
    group_by(bin) |>
    summarise(predicted = mean(p), observed = mean(y), n = n(), .groups = "drop")
  checks <- list(games = length(vi), logloss = log_loss(eta), logloss_strength = log_loss(parts$main),
                 accuracy = mean((p_valid >= 0.5) == y_valid),
                 p05 = unname(quantile(p_valid, 0.05)), p95 = unname(quantile(p_valid, 0.95)))
} else {
  # the paper's fit (training + validation games) on the held-out test games, as paper_outputs.R --test wrote them
  say("held-out checks: taken from bt/output/paper/ (paper_outputs.R --test)")
  check_games <- "held-out test"
  paper_dir <- file.path(bt_dir, "output", "paper")
  need <- file.path(paper_dir, c("block_slopes.csv", "block_log_loss.csv", "test_metrics.csv", "test_predictions.csv",
                                 "test_calibration_bins.csv"))
  if (!all(file.exists(need))) stop("missing in bt/output/paper/: ", paste(basename(need[!file.exists(need)]), collapse = ", "),
                                    ". Run paper_outputs.R --test first.")
  rd <- function(f) read_csv(file.path(paper_dir, f), show_col_types = FALSE)
  block_slopes <- rd("block_slopes.csv") |> filter(games == "test") |>
    transmute(term, estimate, std_error, lower_95, upper_95, sd_of_part = NA_real_)
  bl <- rd("block_log_loss.csv") |> filter(games == "test")
  block_log_loss <- tibble(model = app_names,
                           valid_log_loss = bl$log_loss[match(c("coin flip", "strength part", "strength + teammate parts",
                                                                "strength + matchup parts", "all three parts"), bl$model)])
  calibration <- rd("test_calibration_bins.csv") |> filter(model == "full_model") |>
    transmute(bin, predicted = mean_predicted, observed, n = games)
  tm <- rd("test_metrics.csv") |> filter(model == "full_model")
  p_test <- rd("test_predictions.csv")$full_model
  checks <- list(games = tm$games, logloss = tm$log_loss, logloss_strength = block_log_loss$valid_log_loss[2],
                 accuracy = tm$accuracy, p05 = unname(quantile(p_test, 0.05)), p95 = unname(quantile(p_test, 0.95)))
  if (nrow(block_slopes) == 0 || anyNA(block_log_loss$valid_log_loss)) stop("bt/output/paper/ has no test-game rows; run paper_outputs.R --test.")
}
write_csv(block_slopes, file.path(out_dir, "block_slopes.csv"))
write_csv(block_log_loss, file.path(out_dir, "block_log_loss.csv"))     # column name kept for the app; it holds the check games' log-loss
write_csv(calibration, file.path(out_dir, "calibration.csv"))

meta <- list(regulation = regulation, games = nrow(prepared$data), train_games = length(tr), valid_games = length(vi),
             test_games = length(prepared$indices$test), fit_source = fit_source, check_games = check_games,
             check_n = checks$games,
             paper_train_games = if (fit_source == "all_games") sum(prepared$data$split_paper %in% c("train", "valid")) else NA,
             paper_valid_games = if (fit_source == "all_games") sum(prepared$data$split_paper == "valid") else length(vi),
             species = length(in_model), other_share = if (is.na(other)) 0 else usage[other] / 6,
             teammate_terms = length(basis$within_key), matchup_terms = length(basis$cross_key),
             usage_floor = prep_ck$key$usage_floor, pair_cutoff = prep_ck$key$pair_cutoff,
             penalties = as.list(tuning$selected_penalties),
             logloss = checks$logloss, logloss_strength = checks$logloss_strength, accuracy = checks$accuracy,
             p05 = checks$p05, p95 = checks$p95,
             level = level, n_draws = n_draws, n_field = n_field, field_share = sum(teams$share[seq_len(n_field)]),
             min_together = min_together, restricted = restricted, built = format(Sys.time(), "%Y-%m-%d"))
jsonlite::write_json(meta, file.path(out_dir, "meta.json"), auto_unbox = TRUE, digits = 6, pretty = TRUE)
say("done: ", paste(list.files(out_dir), collapse = ", "))
