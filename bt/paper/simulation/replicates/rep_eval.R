# Evaluates one replicate fit against its planted truth; run from <replicate>/analysis after model_ridge_only.R.
# Writes two files next to the replicate folder: <tag>_situations.csv (60 situations, as truth_test_csv.R, plus the
# selected pick's optimism and coverage) and <tag>_fit.csv (one row: penalties, validation slopes, planted pairs with a
# term, how well the constrained design can represent the true logits, and the best teams found by the beam search).
args <- commandArgs(trailingOnly = TRUE); tag <- args[1]; res_dir <- args[2]
suppressMessages({library(tidyverse); library(Matrix)})
knitr::purl("roster.qmd", output = "roster_purl.R", quiet = TRUE)
sink(tempfile()); pdf(NULL); suppressMessages(source("roster_purl.R")); sink()
truth <- readRDS(file.path(root, "truth.rds"))
tb <- truth$beta[species]; tT <- truth$Theta[species, species]; tD <- truth$Delta[species, species]   # needs no OTHER
true_eta <- function(a, b) {
  val <- function(x) rowSums(matrix(tb[x], ncol = 6)) +
    rowSums(sapply(1:15, function(k) tT[cbind(x[, slot_pairs[1, k]], x[, slot_pairs[2, k]])]))
  val(a) - val(b) + rowSums(sapply(1:36, function(k) tD[cbind(a[, cross_a[k]], b[, cross_b[k]])]))
}
true_scores <- function(known, cand, opp, seed) {     # same completions as score_rosters
  set.seed(seed)
  own <- complete_rosters(known, cand, fill_orders(n_fill)); o <- opposing_rosters(opp, n_fill)
  C <- dim(own)[1]
  e <- true_eta(matrix(own, C * n_fill, 6), o[rep(seq_len(n_fill), each = C), , drop = FALSE])
  list(logit = rowMeans(matrix(e, C)), prob = rowMeans(matrix(plogis(e), C)))
}

# ---- the 60 situations (same design and seed as truth_test_csv.R) ----
set.seed(99)
sit <- map_dfr(1:60, function(s) {
  k <- sample(0:5, 1); m <- sample(c(0, 0, 3, 6), 1)
  repeat { known <- sample(S, k, prob = usage); if (k < 2 || all(legal_pair[known, known][upper.tri(diag(k))])) break }
  opp <- sample(S, m, prob = usage)
  picks <- suggest_picks(species[known], species[opp], n = Inf, seed = s)
  cand <- match(picks$species, species)
  tr_ <- true_scores(known, candidates(known), opp, s)
  w <- usage[candidates(known)] / sum(usage[candidates(known)])
  t_score <- (tr_$logit - sum(tr_$logit * w))[match(cand, candidates(known))]
  best_true <- max(t_score)
  tibble(situation = s, k = k, m = m, n_candidates = length(cand),
         spearman = cor(picks$score, t_score, method = "spearman"),
         spearman_strength_only = cor(beta[cand], t_score, method = "spearman"),
         coverage = mean(t_score >= picks$lower & t_score <= picks$upper),
         regret_tool = best_true - t_score[1],
         regret_strength_only = best_true - t_score[which.max(beta[cand])],
         top_is_true_best = as.numeric(t_score[1] == best_true),
         top_same_as_strength = as.numeric(which.max(beta[cand]) == 1L),
         optimism_top = picks$score[1] - t_score[1],          # estimated minus true value of the selected pick
         covered_top = as.numeric(t_score[1] >= picks$lower[1] & t_score[1] <= picks$upper[1]),
         top5_overlap = length(intersect(cand[1:5], cand[order(-t_score)][1:5])) / 5,
         rmse = sqrt(mean((picks$score - t_score)^2)))
})
write_csv(sit, file.path(res_dir, paste0(tag, "_situations.csv")))

# ---- planted pairs that received a term ----
key_of <- function(i, j) (pmin(i, j) - 1) * S + pmax(i, j)
planted <- function(M) { ij <- which(upper.tri(M) & M != 0, arr.ind = TRUE); key_of(ij[, 1], ij[, 2]) }
pt <- planted(tT); pd <- planted(tD)

# ---- can the fitted (screened, constrained) design represent the true logits? least squares on training games ----
eta_tr <- true_eta(a_tr, b_tr)
D_tr <- roster_design(a_tr, b_tr)
# (D T)'(D T) is formed as T'(D'D)T, so that the dense product D T, games x coordinates, is never built
ls_fit <- function(D, Tm = NULL) {
  DtD <- crossprod(D); Dty <- crossprod(D, eta_tr)
  if (is.null(Tm)) { XtX <- as.matrix(DtD); Xty <- as.vector(Dty) }
  else { XtX <- as.matrix(crossprod(Tm, DtD %*% Tm)); Xty <- as.vector(crossprod(Tm, Dty)) }
  g <- solve(XtX + diag(1e-8 * mean(diag(XtX)), ncol(XtX)), Xty)   # a tiny ridge, relative to the scale of XtX
  b <- if (is.null(Tm)) g else as.vector(Tm %*% g)
  r <- eta_tr - as.vector(D %*% b); sqrt(mean(r^2))
}
rms_constrained <- ls_fit(D_tr, Tmat)
rms_screened <- ls_fit(D_tr)

# ---- best teams found by the beam search, predicted against true win probability (as team_rating_test.R) ----
true_rate <- function(team, seed = 1) { set.seed(seed); invisible(fill_orders(n_fill)); o <- opposing_rosters(integer(0), n_fill)
  mean(plogis(true_eta(matrix(ids(team), n_fill, 6, byrow = TRUE), o))) }
bt <- build_team(n = 10)
bt$true_win_prob <- sapply(strsplit(bt$team, ", "), true_rate)

sl <- read_csv(file.path(out_dir, "block_slopes.csv"), show_col_types = FALSE)
slope <- function(t) sl$estimate[sl$term == t]
fit_row <- tibble(tag = tag, train_games = length(tr),
                  penalty_main = tuning$selected_penalties[["main"]], penalty_within = tuning$selected_penalties[["within"]],
                  penalty_cross = tuning$selected_penalties[["cross"]],
                  slope_strength = slope("species strength"), slope_teammates = slope("teammate synergy"), slope_matchups = slope("matchups"),
                  planted_teammate = length(pt), planted_teammate_with_term = sum(pt %in% basis$within_key),
                  planted_matchup = length(pd), planted_matchup_with_term = sum(pd %in% basis$cross_key),
                  sd_true_eta = sd(eta_tr), rms_resid_constrained = rms_constrained, rms_resid_screened = rms_screened,
                  built_pred = mean(bt$win_prob), built_true = mean(bt$true_win_prob),
                  coverage = mean(sit$coverage), regret_tool = mean(sit$regret_tool), regret_strength_only = mean(sit$regret_strength_only),
                  spearman = mean(sit$spearman), optimism_top = mean(sit$optimism_top), covered_top = mean(sit$covered_top),
                  top_is_true_best = mean(sit$top_is_true_best), top_same_as_strength = mean(sit$top_same_as_strength))
write_csv(fit_row, file.path(res_dir, paste0(tag, "_fit.csv")))
print(as.data.frame(fit_row))
