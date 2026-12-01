# followup_checks.R: the follow-up checks on the real games that came after review_checks.R. It takes a few minutes.
#
# Run it from anywhere inside the repository (the folder that holds pokemon.Rproj), after model.qmd has run and after
# `Rscript bt/paper/scripts/paper_outputs.R --test` has written bt/output/paper/test_predictions.csv:
#
#   Rscript bt/paper/scripts/followup_checks.R
#
# It writes bt/output/paper/followup/ (CSV files, log.txt and README.txt) and, if it can, bt/output/paper_followup.zip.
# Only counts, summaries and per-game rows without any identifier are written: no player names, battle ids, set ids or
# times. Nothing in bt/output/bt_model, bt/output/roster or bt/output/paper/review is changed.
#
#   1. Games by month, and test games played after Regulation F stopped being the official VGC ruleset (31 March 2026).
#   2. Sheets with a species that the official Regulation F rules do not allow, or with a name that is not a species
#      name, and the evaluated model refitted without the games that hold one (replaces review_checks.R section 5,
#      whose list of excluded species was incomplete).
#   3. Ratings: how often the logs give both players' ratings before the game, and whether the team terms still add
#      to prediction once the rating difference is in the model.
#   4. test_games.csv: one row per test game, without identifiers, so that Table 4, the block slopes and the
#      set-resampled intervals can be recomputed.
#
# The test games were opened when the paper's Table 4 was computed, so every test-game comparison here is a follow-up
# analysis, not a fresh confirmation.

suppressPackageStartupMessages({ library(tidyverse); library(Matrix) })

# ---- settings ----
level <- 0.90                  # interval level used in the paper
n_boot <- 2000                 # whole-set bootstrap resamples
official_end <- as.numeric(as.POSIXct("2026-04-01 00:00:00", tz = "UTC"))   # first second after Regulation F's VGC period
# Names in the logs that the official Regulation F rules do not allow. Derived in the paper's package by
# scripts/regulation_f_eligibility.R from the official eligibility rule (Paldea Pokédex 001-398, Kitakami 001-200,
# Blueberry 001-239, 241 and 242, and the "Other Eligible Pokémon" list of sv-news.pokemon.co.jp/en/page/166.html).
ineligible <- c("Aerodactyl", "Arceus-Fairy", "Arctozolt", "Armaldo", "Aurorus", "Bewear", "Calyrex-Ice", "Celesteela",
                "Diancie", "Dracovish", "Ferrothorn", "Groudon", "Heliolisk", "Ho-Oh", "Jellicent", "Jynx", "Koraidon",
                "Lopunny", "Lunala", "Magearna", "Manectric", "Maractus", "Mawile", "Melmetal", "Miraidon", "Musharna",
                "Nidoking", "Pecharunt", "Seismitoad", "Shiinotic", "Solgaleo", "Solrock", "Stakataka", "Tapu Fini",
                "Togetic", "Vanilluxe", "Yveltal", "Zekrom")
# Names in the species column that are not species names (they look like typed nicknames); written with escapes
not_species <- c("Farigiraf®", "FlutterMane®", "Torkoal®", "Ursaluna®", "Prima-rina\U0001f380", "Rillab!oom",
                 "­Incineroar", "Sylveon :)", "Torn adus", "Rhyd on", "Porygon-2", "Venonat!", "■ Indeedee ■")
# Regional forms of species in one of the three Pokédexes that the rules do not name. The rules name regional forms only
# on their "Other Eligible" list and do not say which forms a Pokédex entry covers; regulation_f_eligibility.R counts
# these as eligible. A second exclusion refit also sets aside the games that list one, in case they were not allowed.
forms_not_named <- c("Ursaluna-Bloodmoon", "Ninetales-Alola", "Muk-Alola", "Slowking-Galar", "Vulpix-Alola", "Golem-Alola",
                     "Exeggutor-Alola", "Qwilfish-Hisui", "Sandslash-Alola", "Slowbro-Galar", "Dugtrio-Alola",
                     "Sandshrew-Alola", "Slowpoke-Galar", "Graveler-Alola", "Grimer-Alola", "Geodude-Alola", "Diglett-Alola")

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
out <- file.path(paper_dir, "followup")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
unlink(file.path(out, "log.txt"))
note <- function(...) { msg <- paste0(format(Sys.time(), "%H:%M:%S "), ...); message(msg); cat(msg, "\n", file = file.path(out, "log.txt"), append = TRUE) }
save_csv <- function(x, name) { write_csv(x, file.path(out, paste0(name, ".csv"))); note("wrote ", name, ".csv") }
note("followup_checks.R")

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
data_obj <- ck("model_data"); prepared <- ck("prepared"); tuning <- ck("ridge_tuning"); main_only <- ck("main_only")
if (is.null(prepared) || is.null(tuning)) stop("bt/output/bt_model/prepared.rds or ridge_tuning.rds is missing; run model.qmd first.")
if (is.null(main_only)) stop("bt/output/bt_model/main_only.rds is missing; run model.qmd first.")
pred_path <- file.path(paper_dir, "test_predictions.csv")
if (!file.exists(pred_path)) stop("bt/output/paper/test_predictions.csv is missing; run `Rscript bt/paper/scripts/paper_outputs.R --test` first.")
basis <- prepared$basis; blk <- basis$features$block
idx <- prepared$indices; tr <- idx$train; vi <- idx$valid; ti <- idx$test
md <- prepared$data; y_all <- md$y
pen_sel <- tuning$selected_penalties
note("functions read from model.qmd; ", nrow(md), " games")

# ---- helpers (as in review_checks.R) ----
log_loss_game <- function(y, p) { p <- pmin(pmax(p, 1e-12), 1 - 1e-12); -(y * log(p) + (1 - y) * log(1 - p)) }
metric_row <- function(p, y) {
  p <- pmin(pmax(p, 1e-12), 1 - 1e-12)
  slope <- if (length(y) > 10 && sd(p) > 0) unname(coef(glm(y ~ qlogis(p), family = binomial))[2]) else NA_real_
  tibble(games = length(y), log_loss = mean(log_loss_game(y, p)), brier = mean((p - y)^2),
         accuracy = mean((p > 0.5) == (y == 1)), calibration_slope = slope)
}
z <- qnorm(1 - (1 - level) / 2)
cluster_mean <- function(d, cl, boot = n_boot) {
  n <- length(d); m <- mean(d)
  g <- as.integer(factor(cl)); G <- max(g)
  s <- as.vector(rowsum(d - m, g)); se_series <- sqrt(sum(s^2) * G / (G - 1)) / n
  sums <- as.vector(rowsum(d, g)); cnt <- as.vector(rowsum(rep(1, n), g))
  bm <- replicate(boot, { k <- sample.int(G, G, replace = TRUE); sum(sums[k]) / sum(cnt[k]) })
  tibble(games = n, series = G, mean = m, se_game = sd(d) / sqrt(n), se_series = se_series,
         lower = unname(quantile(bm, (1 - level) / 2)), upper = unname(quantile(bm, 1 - (1 - level) / 2)))
}
set.seed(2026)

# ---- the battle records ----
if (!dir.exists(processed_dir)) stop("data/processed not found: this script needs the battle records.")
read_cols <- function(path, cols) {
  rds <- sub("\\.parquet$", ".rds", path)             # .rds copies are used only to test this script on simulated games
  if (!file.exists(path) && file.exists(rds)) return(as_tibble(readRDS(rds))[intersect(cols, names(readRDS(rds)))])
  if (requireNamespace("arrow", quietly = TRUE)) as_tibble(arrow::read_parquet(path, col_select = all_of(cols)))
  else if (requireNamespace("nanoparquet", quietly = TRUE)) as_tibble(nanoparquet::read_parquet(path, col_select = cols))
  else stop("install the arrow or nanoparquet package to read the battle records")
}
formats <- list.dirs(processed_dir, full.names = FALSE, recursive = FALSE)
formats <- formats[file.exists(file.path(processed_dir, formats, "battles.parquet")) | file.exists(file.path(processed_dir, formats, "battles.rds"))]
in_focus <- formats[str_remove(str_remove(formats, "gen9vgc"), "bo3$") == data_obj$focus]
note("formats read: ", paste(in_focus, collapse = ", "))
battles <- map_dfr(in_focus, function(f) read_cols(file.path(processed_dir, f, "battles.parquet"),
    c("battle_id", "series_id", "game_number", "result_type", "upload_ts", "battle_start_ts", "nonstandard_rules")) |>
  mutate(format_id = f)) |>
  filter(battle_id %in% md$battle_id)
players <- map_dfr(in_focus, function(f) read_cols(file.path(processed_dir, f, "players.parquet"), c("battle_id", "side", "rating_before"))) |>
  filter(battle_id %in% md$battle_id)
if (!"rating_before" %in% names(players)) stop("players.parquet has no rating_before column")
mons <- map_dfr(in_focus, function(f) read_cols(file.path(processed_dir, f, "pokemon.parquet"), c("battle_id", "side", "base_species"))) |>
  filter(battle_id %in% md$battle_id)
rating_of <- function(s) players |> filter(side == s) |> distinct(battle_id, .keep_all = TRUE) |>
  transmute(battle_id, r = suppressWarnings(as.numeric(rating_before)))
g <- tibble(battle_id = md$battle_id, split = md$split, y = md$y) |>
  left_join(select(battles, battle_id, series_id, game_number, result_type, upload_ts, battle_start_ts, format_id, nonstandard_rules), by = "battle_id") |>
  left_join(rename(rating_of("p1"), rating_p1 = r), by = "battle_id") |>
  left_join(rename(rating_of("p2"), rating_p2 = r), by = "battle_id") |>
  mutate(cluster = if_else(is.na(series_id), paste0("game:", battle_id), paste0("set:", series_id)),
         bo3 = str_detect(format_id, "bo3$"), forfeit = result_type == "forfeit",
         any_rule = map_lgl(nonstandard_rules, ~ length(.x) > 0),
         played = coalesce(as.numeric(battle_start_ts), as.numeric(upload_ts)),
         after_official = played >= official_end,
         rating_p1 = if_else(is.finite(rating_p1) & rating_p1 > 0, rating_p1, NA_real_),
         rating_p2 = if_else(is.finite(rating_p2) & rating_p2 > 0, rating_p2, NA_real_))
if (nrow(g) != nrow(md) || anyNA(g$format_id)) stop("could not match every modelled game to its battle record")
split_of <- c(train = "training", valid = "validation", test = "test")

# ======================================================================================================
# 1. Games by month; games played after 31 March 2026
# ======================================================================================================
month_of <- function(t) format(as.POSIXct(t, origin = "1970-01-01", tz = "UTC"), "%Y-%m")
save_csv(g |> mutate(month = month_of(played)) |> count(split = split_of[split], month, name = "games") |>
           arrange(month, split), "games_by_month")
save_csv(g |> group_by(split = split_of[split]) |>
           summarise(games = n(), played_after_31_march_2026 = sum(after_official %in% TRUE),
                     share_after = mean(after_official %in% TRUE), start_time_missing = sum(is.na(battle_start_ts)),
                     first_played = month_of(min(played, na.rm = TRUE)), last_played = month_of(max(played, na.rm = TRUE)),
                     .groups = "drop"), "games_by_period")

# ======================================================================================================
# 2. Sheets with a species the official rules do not allow, or a name that is not a species name; refit without them
# ======================================================================================================
sm <- rbind(as.matrix(md[, paste0("A", 1:6)]), as.matrix(md[, paste0("B", 1:6)]))
listed <- setdiff(basis$species, "OTHER")
sheets <- tibble(battle_id = rep(md$battle_id, 2), split = rep(md$split, 2), side = rep(c("p1", "p2"), each = nrow(md)),
                 pooled = rowSums(matrix(!(sm %in% listed), nrow(sm))),
                 ineligible = rowSums(matrix(sm %in% ineligible, nrow(sm))) > 0,
                 not_species = rowSums(matrix(sm %in% not_species, nrow(sm))) > 0,
                 form_not_named = rowSums(matrix(sm %in% forms_not_named, nrow(sm))) > 0)
bases <- mons |> filter(!is.na(base_species)) |> group_by(battle_id, side) |>
  summarise(n_base = n_distinct(base_species), n_mon = n(), .groups = "drop")
sheets <- sheets |> left_join(bases, by = c("battle_id", "side")) |> mutate(form_repeat = !is.na(n_base) & n_mon == 6 & n_base < 6)
note("names on the list of ineligible species found in the games: ", sum(ineligible %in% sm), " of ", length(ineligible),
     "; names that are not species names found: ", sum(not_species %in% sm), " of ", length(not_species),
     "; regional forms not named by the rules found: ", sum(forms_not_named %in% sm), " of ", length(forms_not_named))
save_csv(sheets |> group_by(split = split_of[split]) |>
           summarise(sheets = n(), with_a_pooled_member = sum(pooled >= 1), with_two_or_more_pooled = sum(pooled >= 2),
                     with_an_ineligible_species = sum(ineligible), with_a_name_that_is_not_a_species = sum(not_species),
                     with_two_forms_of_one_species = sum(form_repeat), with_a_regional_form_not_named = sum(form_not_named),
                     base_species_missing = sum(is.na(n_base)), .groups = "drop") |>
           mutate(ineligible_list = "official Regulation F rules"), "sheet_checks_official")
save_csv(tibble(species = sm[sm %in% ineligible], split = rep(sheets$split, 6)[sm %in% ineligible]) |>
           count(species, split = split_of[split], name = "sheet_slots") |> arrange(species, split), "ineligible_by_species")

note("refitting the paper's model on the training + validation games (as paper_outputs.R --test does)")
final <- bt_fit(prepared, "ridge", penalties = pen_sel, rows = c(tr, vi), start = tuning$fit$gamma, label = "ridge, training + validation")
coef_final <- as.vector(final$coefficients)
D_test <- bt_design(md[ti, ], basis)
preds <- read_csv(pred_path, show_col_types = FALSE)
test <- g[match(preds$battle_id, g$battle_id), ]
if (anyNA(test$split) || any(test$split != "test")) stop("test_predictions.csv does not match the test games")
D_test <- D_test[match(preds$battle_id, md$battle_id[ti]), , drop = FALSE]     # rows in the order of test_predictions.csv
eta_full <- as.vector(D_test %*% coef_final)
chk <- max(abs(plogis(eta_full) - preds$full_model))
note("refit reproduces test_predictions.csv to within ", signif(chk, 3))
if (chk > 1e-4) stop("the refit differs from test_predictions.csv; were model.qmd's outputs changed after paper_outputs.R --test?")
te_ord <- match(preds$battle_id, md$battle_id)                      # test games in the order of test_predictions.csv
y_te <- y_all[te_ord]
flag_game <- sheets |> group_by(battle_id) |>
  summarise(bad = any(ineligible | not_species | form_repeat), form = any(form_not_named), .groups = "drop")
rule_games <- g$battle_id[g$any_rule]
drop_sets <- list(
  "names the rules do not allow, names that are not species, two forms of one species, kept rule clauses" =
    md$battle_id %in% c(flag_game$battle_id[flag_game$bad], rule_games),
  "the same, and regional forms the rules do not name" =
    md$battle_id %in% c(flag_game$battle_id[flag_game$bad | flag_game$form], rule_games))
excl <- imap(drop_sets, function(drop_game, what) {
  note("games set aside (", what, "): ", sum(drop_game), " (", sum(drop_game[c(tr, vi)]), " of them in training + validation)")
  keep_tv <- c(tr, vi)[!drop_game[c(tr, vi)]]
  coef_excl <- as.vector(bt_fit(prepared, "ridge", penalties = pen_sel, rows = keep_tv, start = final$gamma, label = "exclusion refit")$coefficients)
  p_excl <- plogis(as.vector(D_test %*% coef_excl)); keep_te <- !drop_game[te_ord]
  bind_rows(
    mutate(metric_row(plogis(eta_full), y_te), fit = "paper's refit", test_games = "all"),
    mutate(metric_row(p_excl, y_te), fit = "refit without the set-aside games", test_games = "all"),
    mutate(metric_row(plogis(eta_full[keep_te]), y_te[keep_te]), fit = "paper's refit", test_games = "without the set-aside games"),
    mutate(metric_row(p_excl[keep_te], y_te[keep_te]), fit = "refit without the set-aside games", test_games = "without the set-aside games")) |>
    mutate(set_aside = what, games_set_aside_in_fit = sum(drop_game[c(tr, vi)]), test_games_set_aside = sum(!keep_te),
           max_abs_change_in_coefficients = max(abs(coef_excl - coef_final)), ineligible_list = "official Regulation F rules")
})
save_csv(bind_rows(excl) |> relocate(set_aside, fit, test_games), "exclusion_refit_official")

# ======================================================================================================
# 3. Test games by period, and ratings
# ======================================================================================================
ll_s <- log_loss_game(preds$y, preds$strengths_only); ll_f <- log_loss_game(preds$y, preds$full_model)
period_rows <- map_dfr(list(`played by 31 March 2026` = !(test$after_official %in% TRUE), `played from 1 April 2026` = test$after_official %in% TRUE),
  function(k) {
    k <- which(k)
    if (length(k) < 50) return(tibble(games = length(k)))
    bind_cols(tibble(games = length(k), strengths_log_loss = mean(ll_s[k]), full_log_loss = mean(ll_f[k])),
              transmute(cluster_mean(ll_s[k] - ll_f[k], test$cluster[k], boot = 1000), full_lower_log_loss_by = mean, se_series, lower, upper))
  }, .id = "period")
save_csv(period_rows, "test_by_period")

save_csv(g |> group_by(split = split_of[split], format = if_else(bo3, "best-of-three", "best-of-one")) |>
           summarise(games = n(), with_both_ratings = sum(!is.na(rating_p1) & !is.na(rating_p2)),
                     with_one_rating = sum(xor(is.na(rating_p1), is.na(rating_p2))),
                     share_with_both = mean(!is.na(rating_p1) & !is.na(rating_p2)),
                     rating_q10 = quantile(c(rating_p1, rating_p2), 0.1, na.rm = TRUE), rating_median = median(c(rating_p1, rating_p2), na.rm = TRUE),
                     rating_q90 = quantile(c(rating_p1, rating_p2), 0.9, na.rm = TRUE), .groups = "drop"), "rating_coverage")

# Linear predictors of the strengths-only (Firth) and full models: on the validation games from the training fits,
# on the test games from the refits on training + validation (the predictions of Table 4).
blocks <- bt_blocks(basis)
D_valid <- bt_rows(prepared, vi)
eta_s_v <- as.vector(D_valid[, blocks$main$rows] %*% (blocks$main$H %*% main_only$gamma))
eta_f_v <- as.vector(D_valid %*% as.vector(tuning$fit$coefficients))
val <- g[vi, ] |> mutate(eta_s = eta_s_v, eta_f = eta_f_v)
tst <- test |> mutate(eta_s = qlogis(preds$strengths_only), eta_f = qlogis(preds$full_model))
both <- function(d) !is.na(d$rating_p1) & !is.na(d$rating_p2)
val_r <- val[both(val), ] |> mutate(rdiff = (rating_p1 - rating_p2) / 100)
tst_r <- tst[both(tst), ] |> mutate(rdiff = (rating_p1 - rating_p2) / 100)
note("validation games with both ratings: ", nrow(val_r), "; test games with both ratings: ", nrow(tst_r))
if (nrow(val_r) >= 1000 && nrow(tst_r) >= 1000) {
  forms <- list(`rating difference only` = y ~ rdiff, `strengths-only model only` = y ~ eta_s, `full model only` = y ~ eta_f,
                `rating difference + strengths-only model` = y ~ rdiff + eta_s, `rating difference + full model` = y ~ rdiff + eta_f,
                `rating difference + strengths + the full model's pair part` = y ~ rdiff + eta_s + I(eta_f - eta_s))
  fits <- map(forms, ~ glm(.x, family = binomial, data = val_r))
  p_te <- map(fits, ~ predict(.x, newdata = tst_r, type = "response"))
  ll_te <- map(p_te, ~ log_loss_game(tst_r$y, .x))
  save_csv(imap_dfr(fits, function(f, nm) { s <- summary(f)$coefficients
    tibble(model = nm, term = rownames(s), estimate = s[, 1], lower = s[, 1] - z * s[, 2], upper = s[, 1] + z * s[, 2])}), "rating_coefficients")
  save_csv(imap_dfr(p_te, function(p, nm) mutate(metric_row(p, tst_r$y), model = nm, .before = 1)), "rating_test_metrics")
  pairs <- list(c("rating difference + strengths-only model", "rating difference + full model"),
                c("rating difference only", "rating difference + full model"),
                c("full model only", "rating difference + full model"),
                c("strengths-only model only", "full model only"))
  save_csv(map_dfr(pairs, function(p) mutate(cluster_mean(ll_te[[p[1]]] - ll_te[[p[2]]], tst_r$cluster),
                                             worse = p[1], better_by_this_much = p[2], .before = 1)), "rating_differences")
} else note("too few games with both ratings for the rating comparison")

# ======================================================================================================
# 4. test_games.csv: one row per test game, without identifiers
# ======================================================================================================
parts <- sapply(c("main", "within", "cross"), function(b) as.vector(D_test[, blk == b] %*% coef_final[blk == b]))
order_time <- rank(test$upload_ts, ties.method = "first")
set_no <- match(test$cluster, sample(unique(test$cluster)))              # sets relabelled at random
per_game <- tibble(y = preds$y, side_rate = preds$side_rate, species_win_rate = preds$species_win_rate,
                   bag_of_species = preds$bag_of_species, strengths_only = preds$strengths_only, full_model = preds$full_model,
                   strength_part = parts[, "main"], teammate_part = parts[, "within"], matchup_part = parts[, "cross"],
                   format = if_else(test$bo3, "best-of-three", "best-of-one"), game_of_set = test$game_number,
                   forfeit = test$forfeit, half_of_test_period = if_else(order_time <= nrow(test) / 2, "first", "second"),
                   played_after_31_march_2026 = test$after_official,
                   rating_difference = round(test$rating_p1 - test$rating_p2), set = set_no)
per_game <- per_game[sample.int(nrow(per_game)), ]                     # rows in random order, not in time order
save_csv(per_game, "test_games")
stopifnot(abs(mean(log_loss_game(per_game$y, per_game$full_model)) - mean(ll_f)) < 1e-12)

# ---- README and zip ----
writeLines(c(
  "Files written by followup_checks.R (counts, summaries and per-game rows without names, ids or times).",
  "",
  "games_by_month.csv             games in each part of the split by month played (battle start time, else upload time, UTC)",
  "games_by_period.csv            games played after 31 March 2026, when Regulation F stopped being the official VGC ruleset",
  "sheet_checks_official.csv      sheets with a pooled member, a species the official Regulation F rules do not allow, a name that",
  "                               is not a species name, or two forms of one species",
  "ineligible_by_species.csv      sheet slots of each species the official rules do not allow, by part of the split",
  "exclusion_refit_official.csv   the evaluated model refitted without the games that hold such a sheet or list a kept rule clause,",
  "                               and again without the games that also list a regional form the rules do not name",
  "test_by_period.csv             test log-loss of the strengths-only and full models before and after 31 March 2026",
  "rating_coverage.csv            how often both players' ratings before the game are recorded, and their spread",
  "rating_coefficients.csv        logistic models with the rating difference (per 100 points), fitted on the validation games",
  "rating_test_metrics.csv        their test metrics on the test games with both ratings",
  "rating_differences.csv         paired test log-loss differences between them, with set-resampled intervals",
  "test_games.csv                 one row per test game, in random order: outcome (1 = first player won), the five models'",
  "                               predictions, the three parts of the full model, format, game of set, forfeit, half of the",
  "                               test period, played after 31 March 2026, rating difference (first minus second player,",
  "                               NA if either is missing) and a random set number for resampling whole sets",
  "log.txt                        what the script did"), file.path(out, "README.txt"))
old_wd <- setwd(paper_dir)
zipped <- tryCatch({
  if (requireNamespace("zip", quietly = TRUE)) zip::zip(file.path("..", "paper_followup.zip"), "followup") else utils::zip(file.path("..", "paper_followup.zip"), "followup")
  file.exists(file.path("..", "paper_followup.zip"))
}, error = function(e) FALSE, warning = function(w) FALSE)
setwd(old_wd)
note(if (isTRUE(zipped)) "done: upload bt/output/paper_followup.zip" else "done: zip the folder bt/output/paper/followup and upload it")
