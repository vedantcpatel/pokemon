# third_review_checks.R: further follow-up analyses that need the real games.
#
# Run it from anywhere inside the repository (the folder that holds pokemon.Rproj), after model.qmd and roster.qmd
# have run and after `Rscript bt/paper/scripts/paper_outputs.R --test` has written bt/output/paper/test_predictions.csv:
#
#   Rscript bt/paper/scripts/third_review_checks.R                 sections 1 to 4 (one refit-free pass, a few minutes)
#   Rscript bt/paper/scripts/third_review_checks.R --refits 100    also section 5: the model refitted on 100 resamples of
#                                                                  whole training sets (each refit takes about as long as
#                                                                  one fit of model.qmd's tuning grid; the log says how long)
#
# Section 5 saves each refit as it finishes (bt/output/third_review_refits.rds, numbers only), so an interrupted run
# continues where it stopped when it is started again with the same --refits.
#
# It writes bt/output/paper/third/ (CSV files, log.txt and README.txt) and, if it can, bt/output/paper_third.zip.
# Only counts and summaries are written: no player names, battle ids or set ids. Nothing in bt/output/bt_model or
# bt/output/roster is changed; roster.qmd's examples are recomputed in a temporary folder.
#
#   1. Exact Laplace standard deviations of every term, beside the prior bound and the sample SDs of the 1,000 draws.
#   2. The decisions in the worked examples: the gap between the first and second candidates, its closed-form Laplace
#      interval and the posterior probability that the first beats the second (with the same read from the 1,000 draws,
#      in *_draws columns, as a check), how often each ranks first in the draws, and the single change on both scales.
#      (Closed form since 2026-12-13: every quantity linear in the coefficients is exactly normal under the Laplace
#      approximation. Win probabilities averaged over completions and ranks are not linear and stay on the draws.)
#   3. Completion policy: usage against uniform completions, and completions without the pooled entry.
#   4. Test comparisons with games that share a player treated as dependent (dyadic standard errors).
#   5. (--refits B) The training games resampled by whole sets and the model refitted at the selected penalties,
#      with the completions held fixed: how often each pick comes first, and the spread of the top-two gap.

suppressPackageStartupMessages({ library(tidyverse); library(Matrix) })

# ---- settings ----
level <- 0.90                  # interval level used in the paper
n_boot <- 2000                 # whole-set bootstrap resamples for the test comparisons
args <- commandArgs(TRUE)
n_refits <- if ("--refits" %in% args) as.integer(args[match("--refits", args) + 1]) else 0L
if (is.na(n_refits) || n_refits < 0) stop("--refits needs a whole number, for example --refits 100")
refit_seed <- 20261127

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
bt_dir <- if (dir.exists(file.path(root, "bt"))) file.path(root, "bt") else root
model_qmd <- c(file.path(bt_dir, "model", "model.qmd"), file.path(root, "analysis", "model.qmd"))
model_qmd <- model_qmd[file.exists(model_qmd)][1]
if (is.na(model_qmd)) stop("model.qmd not found under bt/model/ or analysis/; set model_qmd at the top of this script.")
model_dir <- file.path(bt_dir, "output", "bt_model")
processed_dir <- file.path(root, "data", "processed")
paper_dir <- file.path(bt_dir, "output", "paper")
out <- file.path(paper_dir, "third")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
unlink(file.path(out, "log.txt"))
rel <- function(p) {                                 # paths relative to the repository root, so that the log names no local folder
  p <- normalizePath(p, winslash = "/", mustWork = FALSE); r <- normalizePath(root, winslash = "/")
  if (startsWith(p, r)) sub("^/", "", substring(p, nchar(r) + 1)) else basename(p)
}
note <- function(...) { msg <- paste0(format(Sys.time(), "%H:%M:%S "), ...); message(msg); cat(msg, "\n", file = file.path(out, "log.txt"), append = TRUE) }
save_csv <- function(x, name) { write_csv(x, file.path(out, paste0(name, ".csv"))); note("wrote ", name, ".csv") }
note("third_review_checks.R; refits: ", n_refits)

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
idx <- prepared$indices; tr <- idx$train; ti <- idx$test
md <- prepared$data
n_tr <- length(tr)
pen_sel <- tuning$selected_penalties
q_lo <- (1 - level) / 2; q_hi <- 1 - q_lo
note("functions read from ", rel(model_qmd), "; ", nrow(md), " games; selected penalties ", paste(names(pen_sel), pen_sel, collapse = ", "))

# ---- roster.qmd, run in a temporary folder with the paper's posterior draws ----
roster_qmd <- file.path(dirname(model_qmd), "roster.qmd")
tmp_roster <- file.path(tempdir(), "third_roster")
dir.create(tmp_roster, recursive = TRUE, showWarnings = FALSE)
draws_path <- file.path(bt_dir, "output", "roster", "posterior_draws.rds")
if (!file.exists(draws_path)) stop("bt/output/roster/posterior_draws.rds is missing; render roster.qmd first.")
invisible(file.copy(draws_path, tmp_roster, overwrite = TRUE))
cov_path <- file.path(bt_dir, "output", "roster", "posterior_cov.rds")   # roster.qmd's Q^{-1}, if already saved
if (file.exists(cov_path)) invisible(file.copy(cov_path, tmp_roster, overwrite = TRUE))
rcode <- tempfile(fileext = ".R")
invisible(knitr::purl(roster_qmd, output = rcode, quiet = TRUE, documentation = 0))
lines <- readLines(rcode)
i_out <- grep('^out_dir <- file.path\\((root|bt_dir), "output", "roster"\\)', lines)
if (length(i_out) != 1) stop("could not find the out_dir setting in roster.qmd")
lines[i_out] <- sprintf('out_dir <- "%s"', normalizePath(tmp_roster, winslash = "/"))
writeLines(lines, rcode)
note("running roster.qmd in a temporary folder (its examples, as in the paper)")
e <- new.env()
local({ pdf(NULL); on.exit(dev.off()); suppressMessages(sys.source(rcode, envir = e)) })
if (!all(dim(e$coef_dev) == c(nrow(e$Tmat), e$n_draws))) stop("the posterior draws do not match the fitted model")

# ======================================================================================================
# 1. Exact Laplace standard deviations
# ======================================================================================================
# The covariance of the coordinates, Q^{-1}, is roster.qmd's post_cov: the inverse of the precision of the Laplace
# approximation (prior precision plus the information of the training games), from its posterior chunk.
if (!exists("post_cov", envir = e, inherits = FALSE))
  stop("roster.qmd did not define post_cov; bt/model/roster.qmd predates the closed-form intervals of 2026-12-13.")
Cinv <- e$post_cov
note("covariance ready (", ncol(Cinv), " coordinates)")

sd_rows <- list(); term_sd <- list()
for (b in names(e$blocks)) {
  bk <- e$blocks[[b]]; H <- bk$H
  exact <- sqrt(pmax(rowSums((H %*% Cinv[bk$cols, bk$cols, drop = FALSE]) * H), 0))
  prior <- sqrt(rowSums(H^2) / (n_tr * pen_sel[[b]]))
  sample <- apply(e$coef_dev[bk$rows, , drop = FALSE], 1, sd)
  live <- prior > 1e-8                                   # terms that the constraints do not hold at zero
  ratio <- sample[live] / exact[live]
  term_sd[[b]] <- tibble(block = b, prior = prior, exact = exact, sample = sample)
  sd_rows[[b]] <- tibble(block = b, terms = length(prior), terms_held_at_zero = sum(!live),
    coordinate_prior_sd = 1 / sqrt(n_tr * pen_sel[[b]]),
    term_prior_sd_min = min(prior[live]), term_prior_sd_max = max(prior),
    exact_sd_min = min(exact[live]), exact_sd_median = median(exact[live]), exact_sd_max = max(exact),
    sample_sd_min = min(sample[live]), sample_sd_median = median(sample[live]), sample_sd_max = max(sample),
    terms_exact_above_own_prior = sum(exact[live] > prior[live] * (1 + 1e-8)),
    terms_sample_above_own_prior = sum(sample[live] > prior[live]),
    sample_over_exact_mean = mean(ratio), sample_over_exact_sd = sd(ratio),
    sample_over_exact_sd_expected = 1 / sqrt(2 * (ncol(e$coef_dev) - 1)),
    sample_over_exact_min = min(ratio), sample_over_exact_max = max(ratio))
}
save_csv(bind_rows(sd_rows), "exact_sd")

# a contrast's exact variance: l is on the features (coefficients); T is block diagonal, so T'l block by block
contrast_sd <- function(l) {
  g <- numeric(ncol(e$Tmat))
  for (bk in e$blocks) g[bk$cols] <- as.vector(crossprod(bk$H, l[bk$rows]))
  sqrt(sum(g * as.vector(Cinv %*% g)))
}

# ======================================================================================================
# 2. Decisions in the worked examples (pass 3.4 and pass 3.6)
# ======================================================================================================
examples <- list(list(key = "teammates", name = "third member for the pair, against the field", team = e$core, opp = character(0)),
                 list(key = "counter", name = "third member for the pair, against the common sheet", team = e$core, opp = e$rival),
                 list(key = "first", name = "first pick onto an empty team, against the field", team = character(0), opp = character(0)))
centre_w <- function(x, w) if (is.matrix(x)) sweep(x, 2, colSums(x * w)) else x - sum(x * w)
rows_of <- function(c, C, M) c + (seq_len(M) - 1L) * C          # rows of score_rosters' design for candidate c
prob_draws <- function(sc, c, C, M) {                               # mean win probability of candidate c, per posterior draw
  r <- rows_of(c, C, M)
  colMeans(plogis(sc$eta[r] + as.matrix(sc$D[r, , drop = FALSE] %*% e$coef_dev)))
}
scored <- list(); dec_rows <- list()
for (ex in examples) {
  known <- e$ids(ex$team); opp <- e$ids(ex$opp); cand <- e$candidates(known)
  sc <- e$score_rosters(known, cand, opp, 1)                         # seed 1, as suggest_picks uses
  C <- length(cand); M <- e$n_fill
  w <- e$usage[cand] / sum(e$usage[cand])
  V <- centre_w(as.vector(sc$L %*% e$coef), w)
  dev <- as.matrix(sc$L %*% e$coef_dev)
  draws <- V + centre_w(dev, w)
  o <- order(-V); i1 <- o[1]; i2 <- o[2]
  gap_draws <- draws[i1, ] - draws[i2, ]
  first_share <- tabulate(apply(draws, 2, which.max), C) / ncol(draws)
  eta <- matrix(sc$eta, C, M)
  p1 <- prob_draws(sc, i1, C, M); p2 <- prob_draws(sc, i2, C, M)
  gap_sd <- contrast_sd(as.vector(sc$L[i1, ] - sc$L[i2, ]))          # exact Laplace sd of the gap (it is linear)
  scored[[ex$key]] <- list(known = known, opp = opp, cand = cand, L = sc$L, w = w, V = V, sc = sc)
  dec_rows[[ex$key]] <- tibble(example = ex$name, candidates = C,
    first = e$species[cand[i1]], second = e$species[cand[i2]],
    value_first = V[i1], value_second = V[i2], gap = V[i1] - V[i2],
    gap_lower = V[i1] - V[i2] - qnorm(q_hi) * gap_sd, gap_upper = V[i1] - V[i2] + qnorm(q_hi) * gap_sd,   # closed form
    gap_sd_exact = gap_sd, gap_sd_draws = sd(gap_draws),
    gap_mc_se_completions = sd(eta[i1, ] - eta[i2, ]) / sqrt(M),
    prob_first_beats_second = pnorm((V[i1] - V[i2]) / gap_sd),
    gap_lower_draws = unname(quantile(gap_draws, q_lo)), gap_upper_draws = unname(quantile(gap_draws, q_hi)),
    prob_first_beats_second_draws = mean(gap_draws > 0),
    prob_first_ranks_first = first_share[i1], prob_second_ranks_first = first_share[i2],
    win_prob_first = sc$win_prob[i1], win_prob_second = sc$win_prob[i2],
    prob_first_higher_win_prob = mean(p1 > p2),
    even_game_points_first = 100 * (plogis(V[i1]) - 0.5))
}
save_csv(bind_rows(dec_rows), "example_decisions")

# the best single change to the common sheet, against the field, on both scales
note("single changes to the common sheet")
known6 <- e$ids(e$rival)
swap_list <- map(seq_len(6L), function(i) {
  cand <- c(known6[i], e$candidates(known6[-i]))                    # row 1 is the current member
  sc <- e$score_rosters(known6[-i], cand, integer(0), 1)
  list(i = i, cand = cand, sc = sc, est = as.vector(sc$L %*% e$coef))
})
sw <- map_dfr(swap_list, function(s) tibble(pos = s$i, row = seq_along(s$cand), out = e$species[known6[s$i]],
                                            `in` = e$species[s$cand], gain = s$est - s$est[1]) |> filter(row > 1)) |>
  arrange(desc(gain))
b1 <- sw[1, ]; b2 <- sw[2, ]
swap_draw <- function(r) { s <- swap_list[[r$pos]]; L <- s$sc$L
  as.vector((L[r$row, , drop = FALSE] - L[1, , drop = FALSE]) %*% e$coef_dev) + r$gain }
g1 <- swap_draw(b1); g2 <- swap_draw(b2)
s1 <- swap_list[[b1$pos]]; M <- e$n_fill; Cs <- length(s1$cand)
pb <- prob_draws(s1$sc, 1L, Cs, M); pa <- prob_draws(s1$sc, b1$row, Cs, M)
lgap <- as.vector(s1$sc$L[b1$row, ] - s1$sc$L[1, ])
s2 <- swap_list[[b2$pos]]
l12 <- lgap - as.vector(s2$sc$L[b2$row, ] - s2$sc$L[1, ])        # best gain minus second-best gain, also linear
sd1 <- contrast_sd(lgap); sd12 <- contrast_sd(l12)
save_csv(tibble(change = paste(b1$`in`, "for", b1$out), second_best = paste(b2$`in`, "for", b2$out),
                gain_log_odds = b1$gain, gain_lower = b1$gain - qnorm(q_hi) * sd1, gain_upper = b1$gain + qnorm(q_hi) * sd1,
                gain_sd_exact = sd1, gain_sd_draws = sd(g1),
                prob_gain_positive = pnorm(b1$gain / sd1), gain_second_best = b2$gain,
                prob_best_beats_second = pnorm((b1$gain - b2$gain) / sd12),
                gain_lower_draws = unname(quantile(g1, q_lo)), gain_upper_draws = unname(quantile(g1, q_hi)),
                prob_gain_positive_draws = mean(g1 > 0), prob_best_beats_second_draws = mean(g1 > g2),
                even_game_points = 100 * (plogis(b1$gain) - 0.5),
                win_prob_before = s1$sc$win_prob[1], win_prob_after = s1$sc$win_prob[b1$row],
                win_prob_change = s1$sc$win_prob[b1$row] - s1$sc$win_prob[1],
                win_prob_change_lower = unname(quantile(pa - pb, q_lo)), win_prob_change_upper = unname(quantile(pa - pb, q_hi)),
                prob_win_prob_change_positive = mean(pa > pb)), "example_swap")

# ======================================================================================================
# 3. Completion policy: usage against uniform, and completions without the pooled entry (pass 3.2 and 3.5)
# ======================================================================================================
note("the examples with uniform completions")
fill_usage <- e$fill_w
e$fill_w <- rep(1, e$S)                                             # as roster.qmd with fill = "uniform"
pol_rows <- list(); pool_rows <- list()
for (ex in examples) {
  s <- scored[[ex$key]]; C <- length(s$cand); M <- e$n_fill
  sc_u <- e$score_rosters(s$known, s$cand, s$opp, 1)
  Vu <- centre_w(as.vector(sc_u$L %*% e$coef), s$w)
  tg <- which.max(s$V); tu <- which.max(Vu)
  loss <- function(V, L, a, b) {                   # value lost, linear in the coefficients: closed-form interval
    sdl <- contrast_sd(as.vector(L[a, ] - L[b, ])); g <- V[a] - V[b]
    c(g, g - qnorm(q_hi) * sdl, g + qnorm(q_hi) * sdl, pnorm(g / sdl)) }
  lg <- loss(s$V, s$L, tg, tu); lu <- loss(Vu, sc_u$L, tu, tg)
  pol_rows[[ex$key]] <- tibble(example = ex$name, candidates = C,
    top_usage = e$species[s$cand[tg]], top_uniform = e$species[s$cand[tu]],
    rank_correlation = cor(s$V, Vu, method = "spearman"),
    top5_in_common = length(intersect(head(order(-s$V), 5), head(order(-Vu), 5))),
    usage_value_lost_by_uniform_top = lg[1], usage_loss_lower = lg[2], usage_loss_upper = lg[3], usage_prob_top_better = lg[4],
    uniform_value_lost_by_usage_top = lu[1], uniform_loss_lower = lu[2], uniform_loss_upper = lu[3], uniform_prob_top_better = lu[4])
  # completions on the candidate's side that use the pooled entry, under the usage policy
  e$fill_w <- fill_usage
  set.seed(1); own <- e$complete_rosters(s$known, s$cand, e$fill_orders(M))
  e$fill_w <- rep(1, e$S)
  open <- seq_len(6L) > length(s$known) + 1L
  has_pool <- any(open) && !is.na(e$other)              # a model without a pooled entry never fills a slot with it
  pooled <- if (has_pool) matrix(rowSums(matrix(own[, , open, drop = FALSE] == e$other, C * M)) > 0, C, M) else matrix(FALSE, C, M)
  eta <- matrix(s$sc$eta, C, M)
  Vn <- vapply(seq_len(C), function(c) if (all(pooled[c, ])) NA_real_ else mean(eta[c, !pooled[c, ]]), numeric(1))
  Vn <- Vn - sum(s$w * Vn, na.rm = TRUE) / sum(s$w[!is.na(Vn)])
  ok <- !is.na(Vn)
  pool_rows[[ex$key]] <- tibble(example = ex$name, candidates = C,
    open_slots_pooled = if (has_pool) mean(own[, , open] == e$other) else if (any(open)) 0 else NA_real_,
    completions_with_a_pooled_slot = mean(pooled), candidates_always_pooled = sum(!ok),
    top_all_completions = e$species[s$cand[which.max(s$V)]], top_without_pooled = e$species[s$cand[ok][which.max(Vn[ok])]],
    top5_in_common = length(intersect(head(order(-s$V), 5), head(which(ok)[order(-Vn[ok])], 5))),
    rank_correlation = cor(s$V[ok], Vn[ok], method = "spearman"))
}
e$fill_w <- fill_usage
save_csv(bind_rows(pol_rows), "completion_policy")
save_csv(bind_rows(pool_rows), "pooled_completions")

# ======================================================================================================
# 4. Test comparisons with games that share a player treated as dependent (pass 3.4)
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
if (!length(in_focus)) { in_focus <- formats; note("no format folder matches the regulation in focus; reading every format (only the modelled games are kept)") }
battles <- map_dfr(in_focus, function(f) read_cols(file.path(processed_dir, f, "battles.parquet"), c("battle_id", "series_id"))) |>
  filter(battle_id %in% md$battle_id) |> distinct(battle_id, .keep_all = TRUE)
players <- map_dfr(in_focus, function(f) read_cols(file.path(processed_dir, f, "players.parquet"), c("battle_id", "side", "name"))) |>
  filter(battle_id %in% md$battle_id)
g <- tibble(battle_id = md$battle_id) |>
  left_join(battles, by = "battle_id") |>
  left_join(players |> filter(side == "p1") |> distinct(battle_id, .keep_all = TRUE) |> select(battle_id, p1 = name), by = "battle_id") |>
  left_join(players |> filter(side == "p2") |> distinct(battle_id, .keep_all = TRUE) |> select(battle_id, p2 = name), by = "battle_id") |>
  mutate(cluster = if_else(is.na(series_id), paste0("game:", battle_id), paste0("set:", series_id)),
         p1 = if_else(is.na(p1), paste0("unknown1:", battle_id), p1), p2 = if_else(is.na(p2), paste0("unknown2:", battle_id), p2))
if (nrow(g) != nrow(md)) stop("could not match every modelled game to its battle record")

log_loss_game <- function(y, p) { p <- pmin(pmax(p, 1e-12), 1 - 1e-12); -(y * log(p) + (1 - y) * log(1 - p)) }
# Standard errors of a mean of per-game values d: games independent; whole sets independent; and dyadic, where any two
# games that share a player may be correlated (Aronow, Samii and Assenova 2015, Proposition 1, for a regression on a
# constant): V = sum over pairs of games sharing a player of e_g e_h / n^2, computed as the sum over players of the
# squared within-player sums minus the sum over pairs of players of the squared within-pair sums.
dep_se <- function(d, cl, p1, p2) {
  n <- length(d); r <- d - mean(d)
  s_cl <- as.vector(rowsum(r, cl)); G <- length(s_cl)
  s_pl <- as.vector(rowsum(c(r, r), c(p1, p2)))
  s_dy <- as.vector(rowsum(r, paste(pmin(p1, p2), pmax(p1, p2), sep = "\r")))
  v_dy <- (sum(s_pl^2) - sum(s_dy^2)) / n^2
  tibble(games = n, sets = G, players = length(s_pl), mean = mean(d), se_game = sd(d) / sqrt(n),
         se_set = sqrt(sum(s_cl^2) * G / (G - 1)) / n, se_shared_player = sqrt(max(v_dy, 0)), dyadic_variance_negative = v_dy < 0)
}
preds <- read_csv(pred_path, show_col_types = FALSE)
test <- g[match(preds$battle_id, g$battle_id), ]
if (anyNA(test$cluster)) stop("test_predictions.csv does not match the modelled games")
models <- intersect(c("side_rate", "species_win_rate", "bag_of_species", "strengths_only"), names(preds))
ll <- sapply(c(models, "full_model"), function(m) log_loss_game(preds$y, preds[[m]]))
save_csv(map_dfr(models, function(m) mutate(dep_se(ll[, m] - ll[, "full_model"], test$cluster, test$p1, test$p2),
                                            compared_with = m, .before = 1)) |>
           mutate(ratio_shared_player_to_game = se_shared_player / se_game, ratio_shared_player_to_set = se_shared_player / se_set),
         "test_differences_by_player")
tv <- g[c(tr, idx$valid), ]
save_csv(tibble(games = nrow(test), test_games_with_a_player_seen_in_training_or_validation =
                  mean(test$p1 %in% c(tv$p1, tv$p2) | test$p2 %in% c(tv$p1, tv$p2)),
                distinct_test_players = n_distinct(c(test$p1, test$p2)),
                test_games_per_player_median = median(table(c(test$p1, test$p2))),
                test_games_per_player_max = max(table(c(test$p1, test$p2)))), "test_players")

# ======================================================================================================
# 5. (--refits B) Training games resampled by whole sets, refitted at the selected penalties (pass 3.4)
# ======================================================================================================
if (n_refits > 0) {
  cache <- file.path(bt_dir, "output", "third_review_refits.rds")
  key <- list(seed = refit_seed, penalties = pen_sel, train_games = n_tr, coef = signif(sum(e$coef^2), 10))
  done <- if (file.exists(cache)) readRDS(cache) else NULL
  if (!is.null(done) && !identical(done$key, key)) { note("the saved refits come from another fit; starting again"); done <- NULL }
  res <- if (is.null(done)) list() else done$res
  cl_tr <- g$cluster[tr]; grp <- split(seq_along(tr), factor(cl_tr)); G <- length(grp)
  note("section 5: ", n_refits, " refits on whole training sets resampled (", G, " sets or single games; ", length(res), " already saved)")
  set.seed(refit_seed); plan <- lapply(seq_len(n_refits), function(b) sample.int(G, G, replace = TRUE))   # fixed in advance
  for (b in seq_len(n_refits)) {
    if (b <= length(res)) next
    t0 <- Sys.time()
    rows_b <- tr[unlist(grp[plan[[b]]], use.names = FALSE)]
    fit_b <- bt_fit(prepared, "ridge", penalties = pen_sel, rows = rows_b, start = tuning$fit$gamma, label = paste("refit", b))
    cb <- as.vector(fit_b$coefficients)
    res[[b]] <- list(values = lapply(scored, function(s) centre_w(as.vector(s$L %*% cb), s$w)),
                     swaps = unlist(lapply(swap_list, function(s) { v <- as.vector(s$sc$L %*% cb); v[-1] - v[1] })),
                     games = length(rows_b))
    saveRDS(list(key = key, res = res), cache)
    note("refit ", b, "/", n_refits, " (", length(rows_b), " games) in ", round(as.numeric(difftime(Sys.time(), t0, units = "mins")), 1), " min")
  }
  sw_key <- unlist(lapply(swap_list, function(s) paste(e$species[s$cand[-1]], "for", e$species[known6[s$i]])))
  rf_rows <- list(); firsts <- list()
  for (k in names(scored)) {
    s <- scored[[k]]; o <- order(-s$V); i1 <- o[1]; i2 <- o[2]
    Vb <- sapply(res, function(r) r$values[[k]])                     # candidates x refits
    gap_b <- Vb[i1, ] - Vb[i2, ]; top <- apply(Vb, 2, which.max)   # (not `gap`: tibble() below has a column of that name)
    rf_rows[[k]] <- tibble(example = dec_rows[[k]]$example, refits = length(res),
      first = e$species[s$cand[i1]], second = e$species[s$cand[i2]], gap = s$V[i1] - s$V[i2],
      share_first_on_top = mean(top == i1), share_second_on_top = mean(top == i2),
      gap_lower = unname(quantile(gap_b, q_lo)), gap_upper = unname(quantile(gap_b, q_hi)), share_gap_positive = mean(gap_b > 0),
      gap_sd_refits = sd(gap_b), first_value_lower = unname(quantile(Vb[i1, ], q_lo)), first_value_upper = unname(quantile(Vb[i1, ], q_hi)),
      first_in_top5 = mean(apply(Vb, 2, function(v) i1 %in% head(order(-v), 5))))
    tb <- table(e$species[s$cand[top]])
    firsts[[k]] <- tibble(example = dec_rows[[k]]$example, species = names(tb), share_of_refits_first = as.vector(tb) / length(res)) |>
      arrange(desc(share_of_refits_first))
  }
  Gb <- sapply(res, `[[`, "swaps")
  j1 <- match(paste(b1$`in`, "for", b1$out), sw_key); j2 <- match(paste(b2$`in`, "for", b2$out), sw_key)
  topj <- apply(Gb, 2, which.max)
  rf_rows[["swap"]] <- tibble(example = "single change to the common sheet, against the field", refits = length(res),
    first = sw_key[j1], second = sw_key[j2], gap = b1$gain - b2$gain,
    share_first_on_top = mean(topj == j1), share_second_on_top = mean(topj == j2),
    gap_lower = unname(quantile(Gb[j1, ] - Gb[j2, ], q_lo)), gap_upper = unname(quantile(Gb[j1, ] - Gb[j2, ], q_hi)),
    share_gap_positive = mean(Gb[j1, ] > Gb[j2, ]), gap_sd_refits = sd(Gb[j1, ] - Gb[j2, ]),
    first_value_lower = unname(quantile(Gb[j1, ], q_lo)), first_value_upper = unname(quantile(Gb[j1, ], q_hi)),
    first_in_top5 = mean(apply(Gb, 2, function(v) j1 %in% head(order(-v), 5))))
  tb <- table(sw_key[topj])
  firsts[["swap"]] <- tibble(example = "single change to the common sheet, against the field", species = names(tb),
                             share_of_refits_first = as.vector(tb) / length(res)) |> arrange(desc(share_of_refits_first))
  save_csv(bind_rows(rf_rows) |> mutate(training_games_per_refit_min = min(sapply(res, `[[`, "games")),
                                        training_games_per_refit_max = max(sapply(res, `[[`, "games"))), "refit_decisions")
  save_csv(bind_rows(firsts), "refit_firsts")
}

# ---- README and zip ----
writeLines(c(
  "Files written by third_review_checks.R (all counts and summaries; no names of players, no battle or set ids).",
  "",
  "exact_sd.csv                  per block: prior bound, exact Laplace SDs of single terms, sample SDs of the 1,000 draws",
  "example_decisions.csv         the three pick examples: top two, their gap with its closed-form interval, exact and draw SDs",
  "                              of the gap, posterior probability that the first beats the second, mean win probabilities;",
  "                              *_draws columns: the same interval and probability read from the 1,000 draws",
  "example_swap.csv              the best single change to the common sheet on the log-odds and the probability scales,",
  "                              with closed-form intervals (*_draws: read from the draws)",
  "completion_policy.csv         the three pick examples with usage and with uniform completions: top picks, overlap, value lost",
  "pooled_completions.csv        how often the pooled entry fills an open slot, and the picks without those completions",
  "test_differences_by_player.csv  test log-loss differences with standard errors for games, sets, and games sharing a player",
  "test_players.csv              distinct test players and how many test games each plays",
  "refit_decisions.csv           (--refits) how often each example's pick comes first when the training sets are resampled",
  "refit_firsts.csv              (--refits) every candidate that came first in a refit, with its share",
  "log.txt                       what the script did"), file.path(out, "README.txt"))
old_wd <- setwd(paper_dir)
zipped <- tryCatch({
  if (requireNamespace("zip", quietly = TRUE)) zip::zip(file.path("..", "paper_third.zip"), "third") else utils::zip(file.path("..", "paper_third.zip"), "third")
  file.exists(file.path("..", "paper_third.zip"))
}, error = function(e) FALSE, warning = function(w) FALSE)
setwd(old_wd)
unlink(tmp_roster, recursive = TRUE)
note(if (isTRUE(zipped)) paste("done: upload", rel(file.path(bt_dir, "output", "paper_third.zip"))) else paste("done: zip the folder", rel(out), "and upload it"))
