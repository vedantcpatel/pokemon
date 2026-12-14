# Text and tables for the follow-up analyses of scripts/third_review_checks.R.
# Two sources: data/paper/third/ (scripts/third_review_checks.R, run on the real games; until it has run, each function
# returns a red placeholder naming the missing file, as R/review.R does), and data/paper/followup/test_games.csv (the
# per-game test file, from which the format-by-period and weighting comparisons are computed here, at render time).
# Source after R/review.R, whose formatting helpers it uses.

th_dir <- "data/paper/third"
# Intervals and probabilities of linear quantities are closed form under the Laplace approximation (estimate +/- z sd,
# pnorm(estimate / sd)), as third_review_checks.R writes them; the same read from the 1,000 draws are in *_draws columns.
th <- function(f) { p <- file.path(th_dir, paste0(f, ".csv")); if (file.exists(p)) read.csv(p, check.names = FALSE) else NULL }
th_gap <- function(what, file) sprintf("[THIRD: %s, from `%s.csv` of `scripts/third_review_checks.R`]{.gap}", what, file)
f_p2 <- function(x) formatC(x, format = "f", digits = 2)

# ---- @sec-app-fit and Supplementary Section S5: exact Laplace standard deviations beside the sample SDs of the draws ----
# Every range, count and ratio covers the terms that the constraints do not hold at zero ("live" terms); the maxima
# are over all terms, which is the same thing, because a term held at zero has standard deviation zero.
th_rng <- function(lo, hi) { a <- f_num(lo); b <- f_num(hi); if (a == b) a else paste(a, "to", b) }
th_sd_main_text <- function() {    # @sec-app-fit: one sentence; the details are in the supplement
  s <- th("exact_sd")
  if (is.null(s)) return(th_gap("exact Laplace standard deviations of single terms", "exact_sd"))
  g <- function(b) s[s$block == b, ]; above <- sum(s$terms_exact_above_own_prior)
  sprintf("Because of the constraints, the prior standard deviations of single terms are at or below these bounds, and the constraints hold %s teammate and %s matchup terms at zero. The exact Laplace standard deviations of the other terms are at most %s, %s and %s in the three blocks, and %s (Supplementary Section S5 compares them with the sample standard deviations of the 1,000 draws).",
          f_word(g("within")$terms_held_at_zero), f_word(g("cross")$terms_held_at_zero),
          f_num(g("main")$exact_sd_max), f_num(g("within")$exact_sd_max), f_num(g("cross")$exact_sd_max),
          if (above == 0) "none exceeds its own prior standard deviation" else sprintf("%s exceed their own prior standard deviation, which the bound forbids and which needs checking", f_word(above)))
}
th_sd_supp_text <- function() {    # Supplementary Section S5, beside @tbl-s-exact-sd
  s <- th("exact_sd")
  if (is.null(s)) return(th_gap("exact Laplace standard deviations of single terms, and how closely the draws' sample SDs match them", "exact_sd"))
  g <- function(b) s[s$block == b, ]
  above <- sum(s$terms_exact_above_own_prior); live <- s$terms - s$terms_held_at_zero
  samp <- s$terms_sample_above_own_prior[s$block != "main"]
  paste(
    sprintf("The penalties of Section 7.1 bound the prior standard deviation of a single term by %s for the strengths and %s for the teammate and the matchup terms. The constraints hold %s teammate and %s matchup terms at zero, as they do, for example, when a term is the only one in a species' row; their prior, exact and sample standard deviations are zero. The ranges, counts and ratios below and in @tbl-s-exact-sd cover the other terms: all %s strengths, %s teammate terms and %s matchup terms.",
            f_num(g("main")$coordinate_prior_sd), f_num(g("within")$coordinate_prior_sd),
            f_word(g("within")$terms_held_at_zero), f_word(g("cross")$terms_held_at_zero),
            f_big(live[s$block == "main"]), f_big(live[s$block == "within"]), f_big(live[s$block == "cross"])),
    sprintf("Their prior standard deviations are %s for the strengths, %s for the teammate terms and %s for the matchup terms. The sample standard deviations of the 1,000 posterior draws range over %s, %s and %s. These are Monte Carlo estimates, each with a relative standard error of about 2%%, so the largest of thousands of them can exceed a bound that the exact Laplace standard deviations cannot exceed (Section 4.5)%s.",
            th_rng(g("main")$term_prior_sd_min, g("main")$term_prior_sd_max), th_rng(g("within")$term_prior_sd_min, g("within")$term_prior_sd_max),
            th_rng(g("cross")$term_prior_sd_min, g("cross")$term_prior_sd_max),
            th_rng(g("main")$sample_sd_min, g("main")$sample_sd_max), th_rng(g("within")$sample_sd_min, g("within")$sample_sd_max),
            th_rng(g("cross")$sample_sd_min, g("cross")$sample_sd_max),
            if (sum(samp) > 0) sprintf(": the sample standard deviations of %s teammate and %s matchup terms exceed their own prior standard deviations", f_big(samp[1]), f_big(samp[2])) else ""),
    sprintf("The exact Laplace standard deviations, computed from the inverse of the posterior precision rather than from the draws, range over %s, %s and %s, and %s. The ratio of the sample standard deviation to the exact one averages %s, and its standard deviation over the terms, %s, is close to the %s expected from 1,000 independent draws.",
            th_rng(g("main")$exact_sd_min, g("main")$exact_sd_max), th_rng(g("within")$exact_sd_min, g("within")$exact_sd_max),
            th_rng(g("cross")$exact_sd_min, g("cross")$exact_sd_max),
            if (above == 0) "none exceeds its own prior standard deviation" else sprintf("%s exceed their own prior standard deviation, which the bound forbids and which needs checking", f_word(above)),
            formatC(weighted.mean(s$sample_over_exact_mean, live), format = "f", digits = 3),
            formatC(max(s$sample_over_exact_sd), format = "f", digits = 3), formatC(s$sample_over_exact_sd_expected[1], format = "f", digits = 3)))
}

# ---- @sec-app-examples: the decision between the first two candidates, from the joint draws and from refits ----
th_decision_text <- function(key = "teammates") {
  d <- th("example_decisions")
  if (is.null(d)) return(th_gap("the posterior probability that the first candidate beats the second, with an interval for their gap", "example_decisions"))
  r <- d[grepl(if (key == "teammates") "against the field" else "common sheet", d$example) & grepl("^third member", d$example), ]
  out <- sprintf("The posterior probability that %s's value exceeds %s's is %s, and their gap, %s, has a 90%% interval from %s to %s%s.",
                 r$first, r$second, f_pct(r$prob_first_beats_second, 0), f_num(r$gap), f_num(r$gap_lower), f_num(r$gap_upper),
                 if (r$gap_lower > 0) "" else ", so the posterior does not separate the two")
  out <- paste(out, sprintf("Among all %s candidates, %s ranked first in %s of draws and %s in %s%s.",
                            f_big(r$candidates), r$first, f_pct(r$prob_first_ranks_first, 0), r$second, f_pct(r$prob_second_ranks_first, 0),
                            if (r$prob_first_ranks_first < r$prob_second_ranks_first)
                              sprintf("; which candidate comes first in a draw depends on all of them, and %s's wider interval can put it on top in more draws although it trails %s in most. Under the normal approximation %s, with the highest estimated value, still has the lowest posterior expected loss (@sec-pick-uncertainty)", r$second, r$first, r$first) else ""))
  rf <- th("refit_decisions")
  if (is.null(rf)) return(paste(out, th_gap("how often each pick comes first when the training sets are resampled (run with --refits)", "refit_decisions")))
  q <- rf[rf$example == r$example, ]
  paste(out, sprintf("When the training games were resampled by whole sets and the model refitted %s times with the same penalties, species list and completions, %s came first in %s of the refits and %s in %s, and the gap between them had a 90%% range of %s to %s.%s",
                     f_big(q$refits), q$first, f_pct(q$share_first_on_top, 0), q$second, f_pct(q$share_second_on_top, 0),
                     f_num(q$gap_lower), f_num(q$gap_upper),
                     if (key == "teammates") sprintf(" These shares are approximate: with %s refits, a share has a Monte Carlo standard error of up to %s.", f_big(q$refits), f_p2(0.5 / sqrt(q$refits))) else ""))
}

# ---- @sec-conclusion: what the worked examples say about a single recommended pick ----
th_conclusion_text <- function() {
  d <- th("example_decisions")
  if (is.null(d)) return(th_gap("whether the posterior separates the first two candidates in the worked examples", "example_decisions"))
  n_sep <- sum(d$gap_lower > 0)
  sprintf("In the two picks of @sec-app-examples and a first pick onto an empty team, %s, and the top pick ranked first in %s to %s of the posterior draws (Supplementary Section S5), so a recommended pick is best read with its interval and its probability of ranking in the top five.",
          if (n_sep == 0) "the 90% intervals of the gaps did not separate the first two candidates" else sprintf("the 90%% intervals of the gaps separated the first two candidates in %s of them", f_word(n_sep)),
          f_pct(min(d$prob_first_ranks_first), 0), f_pct(max(d$prob_first_ranks_first), 0))
}

# ---- @sec-app-examples: the best single change on both scales ----
th_swap_text <- function(change_main = NULL) {   # change_main: the rise reported just before, from roster_example_swaps.csv
  s <- th("example_swap")
  if (is.null(s)) return(th_gap("the sheet's mean win probability before and after the change, with an interval for the change", "example_swap"))
  same_p <- f_p2(s$prob_win_prob_change_positive) == f_p2(s$prob_gain_positive)
  out <- sprintf("The sheet's fitted mean win probability goes from %s to %s, with a 90%% interval for the rise of %s to %s percentage points computed within each posterior draw, and %s that the change raises it. Converting the gain in log-odds at an even game instead, as the tool's chart does, gives %s points (@sec-app-tool); the two answer different questions.",
          f_pct(s$win_prob_before), f_pct(s$win_prob_after),
          formatC(100 * s$win_prob_change_lower, format = "f", digits = 1), formatC(100 * s$win_prob_change_upper, format = "f", digits = 1),
          sprintf(if (same_p) "the same posterior probability, %s," else "posterior probability %s", f_p2(s$prob_win_prob_change_positive)),
          formatC(s$even_game_points, format = "f", digits = 1))
  if (!is.null(change_main) && abs(change_main - s$win_prob_change) >= 0.0005)
    out <- paste(out, sprintf("[THIRD: the rise in `example_swap.csv`, %s points, differs from the %s points of `roster_example_swaps.csv`; check that both come from the same fit]{.gap}",
                              formatC(100 * s$win_prob_change, format = "f", digits = 2), formatC(100 * change_main, format = "f", digits = 2)))
  out
}

# ---- @sec-pick-completion / @sec-app-examples: the pooled entry in the completions ----
th_pool_text <- function() {
  p <- th("pooled_completions")
  if (is.null(p)) return(th_gap("how many completions use the pooled entry, and the picks without them", "pooled_completions"))
  ex <- p[grepl("^third member", p$example), ]
  same <- all(ex$top_all_completions == ex$top_without_pooled)
  t5 <- if (all(ex$top5_in_common == 5)) "the same five best candidates in each" else
    if (length(unique(ex$top5_in_common)) == 1) sprintf("%s of the five best candidates in each", f_word(ex$top5_in_common[1])) else
    sprintf("%s of the five best candidates", and_list(f_word(ex$top5_in_common)))
  if (all(ex$completions_with_a_pooled_slot == 0)) return("In the two pick examples no completion of a candidate's team had a pooled member.")
  sh <- f_share(ex$completions_with_a_pooled_slot)
  sprintf("%s of the candidates' completions had a pooled member; averaging only over the completions without one %s, and kept %s.",
          if (length(unique(sh)) == 1) paste0("In each of the two pick examples, ", sh[1]) else paste0("In the two pick examples, ", and_list(sh)),
          if (same) sprintf("left the top picks, %s, unchanged", and_list(ex$top_all_completions)) else
            sprintf("changed the top picks from %s to %s", and_list(ex$top_all_completions), and_list(ex$top_without_pooled)),
          t5)
}

# ---- @sec-discussion: usage against uniform completions, as a decision ----
th_policy_text <- function() {
  p <- th("completion_policy")
  if (is.null(p)) return(th_gap("the value lost by taking the other policy's top pick, with an interval", "completion_policy"))
  fp <- p[grepl("^first pick", p$example), ]
  if (fp$top_usage == fp$top_uniform) return(sprintf("For a first pick both policies put %s first.", fp$top_usage))
  sprintf("Judged by the usage-weighted value, choosing the uniform policy's first pick, %s, instead of %s would give up %s in log-odds (90%% interval %s to %s; posterior probability %s that %s is better); judged by the uniform value, choosing %s would give up %s (%s to %s).",
          fp$top_uniform, fp$top_usage, f_num(fp$usage_value_lost_by_uniform_top), f_num(fp$usage_loss_lower), f_num(fp$usage_loss_upper),
          f_pct(fp$usage_prob_top_better, 0), fp$top_usage,
          fp$top_usage, f_num(fp$uniform_value_lost_by_usage_top), f_num(fp$uniform_loss_lower), f_num(fp$uniform_loss_upper)) |>
    paste(if (fp$usage_loss_lower < 0 && fp$uniform_loss_lower < 0) "Neither interval excludes zero, so the posterior does not settle which of the two is the better first pick under either policy." else "") |> trimws()
}

# ---- @sec-discussion: games that share a player ----
th_dep_text <- function() {
  d <- th("test_differences_by_player")
  if (is.null(d)) return(th_gap("standard errors that let any two games sharing a player be correlated", "test_differences_by_player"))
  r <- d[d$compared_with == "strengths_only", ]
  k <- d$se_shared_player / d$se_game
  sprintf("With their dyadic cluster-robust variance for a mean, which allows any two test games that share a player to be correlated, the standard error of the full model's advantage over the Firth strengths-only model was %s, against %s with games independent and %s with whole sets independent. Over the four baselines, the dyadic standard errors are %s larger than those with games independent, and the advantages lie %s dyadic standard errors from zero (Supplementary Section S5). These standard errors concern the fixed test predictions; they do not carry the dependence between games that share a player into the uncertainty of the fitted picks.",
          f_num(r$se_shared_player, 5), f_num(r$se_game, 5), f_num(r$se_set, 5),
          sprintf("%s to %s", f_pct(min(k) - 1, 0), f_pct(max(k) - 1, 0)),
          { z <- d$mean / d$se_shared_player; sprintf("%s to %s", formatC(min(z), format = "f", digits = 1), formatC(max(z), format = "f", digits = 1)) })
}

# ---- @sec-discussion: what the refits measure, beside the posterior ----
th_refit_text <- function() {
  rf <- th("refit_decisions"); d <- th("example_decisions")
  why <- "The refits and the posterior answer different questions: the refits show how the estimates and rankings vary when whole training sets are resampled with the species list, penalties and completions held fixed, and the posterior draws describe uncertainty about the coefficients given the likelihood, the prior and these games. With games independent and the model correctly specified, the sampling covariance of a ridge estimate is to first order $Q^{-1} A Q^{-1}$ [@marra2012, sec. 3.3], in the notation of @sec-model-uncertainty, and $Q^{-1} A Q^{-1} = Q^{-1} - Q^{-1} D Q^{-1}$ is smaller than the posterior covariance $Q^{-1}$. Under working independence, then, the sampling variation of a ridge estimate can be smaller than its Laplace posterior variance. Our set refits show this pattern for these contrasts; they do not estimate the bias of a particular pick or establish coverage. Neither spread allows for the choice of penalties, which the refits hold fixed."
  if (is.null(rf) || is.null(d)) return(paste(th_gap("how often the first choice stays first when the training games are resampled by whole sets and the model refitted, and how the spread of the refits compares with the posterior (run with --refits)", "refit_decisions"), why))
  m <- merge(rf, d[, c("example", "gap_sd_exact")], by = "example")
  ratio <- m$gap_sd_refits / m$gap_sd_exact
  sprintf("We also refitted the model %s times to training games resampled by whole sets, with the selected penalties, species list and completions held fixed. Across %s examples (the two picks and the single change of @sec-app-examples, and a first pick onto an empty team; Supplementary Section S5), the original training-fit first choice stayed first in about %s to %s of the refits, and for the three picks the spread of the gap between the first two choices was %s to %s of its posterior standard deviation. Consistent with that smaller spread, the refits put the original training-fit choice first more often than the posterior draws did, in which the three picks ranked first in %s to %s of draws. %s",
          f_big(rf$refits[1]), f_word(nrow(rf)), f_pct(min(rf$share_first_on_top), 0), f_pct(max(rf$share_first_on_top), 0),
          f_pct(min(ratio), 0), f_pct(max(ratio), 0), f_pct(min(d$prob_first_ranks_first), 0), f_pct(max(d$prob_first_ranks_first), 0), why)
}

# ---- data/paper/followup/test_games.csv: format by period, and how the test games are weighted (render time) ----
tg <- function() { p <- file.path(fu_dir, "test_games.csv"); if (file.exists(p)) read.csv(p) else NULL }
tg_ll <- function(y, p) { p <- pmin(pmax(p, 1e-12), 1 - 1e-12); -(y * log(p) + (1 - y) * log(1 - p)) }
# mean advantage of the full model over the strengths-only model, with a 90% interval from resampling whole sets
tg_adv <- function(d, w = rep(1, nrow(d)), boot = 2000, seed = 1) {
  a <- tg_ll(d$y, d$strengths_only) - tg_ll(d$y, d$full_model)
  num <- as.vector(rowsum(w * a, d$set)); den <- as.vector(rowsum(w, d$set)); G <- length(num)
  set.seed(seed); bm <- replicate(boot, { k <- sample.int(G, G, replace = TRUE); sum(num[k]) / sum(den[k]) })
  c(games = nrow(d), mean = sum(w * a) / sum(w), lower = unname(quantile(bm, 0.05)), upper = unname(quantile(bm, 0.95)))
}
tg_format_period <- function() {
  d <- tg(); if (is.null(d)) return(NULL)
  d$period <- ifelse(d$played_after_31_march_2026 %in% TRUE, "played from 1 April 2026", "played by 31 March 2026")
  cells <- split(d, list(d$period, d$format), drop = TRUE)
  out <- do.call(rbind, lapply(names(cells), function(k) { x <- cells[[k]]
    data.frame(period = x$period[1], format = x$format[1], t(tg_adv(x)), check.names = FALSE) }))
  out[order(out$period != "played by 31 March 2026", out$format), ]
}
tg_period_text <- function() {     # Supplementary Section S5, beside @tbl-s-period-format
  f <- tg_format_period()
  if (is.null(f)) return(fu_gap("the test games by format and period", "test_games"))
  g <- function(p, fm) f[grepl(p, f$period) & f$format == fm, ]
  a1 <- g("from 1 April", "best-of-one"); a3 <- g("from 1 April", "best-of-three"); b1 <- g("by 31 March", "best-of-one"); b3 <- g("by 31 March", "best-of-three")
  na <- a1$games + a3$games; nb <- b1$games + b3$games
  post <- (a1$games * a1$mean + a3$games * a3$mean) / na; pre <- (b1$games * b1$mean + b3$games * b3$mean) / nb
  mix <- (a1$games * b1$mean + a3$games * b3$mean) / na          # the later mix of formats with the earlier advantages
  dir <- sign(a1$mean - b1$mean) != sign(a3$mean - b3$mean)
  sprintf("The two periods differ in format: %s of the %s test games played from 1 April were best-of-one, against %s of the %s played before. The full model's advantage was %s after 31 March and %s before in best-of-one games, and %s (%s games) and %s in best-of-three games. If the earlier within-format advantages had held, the later mix of formats would have given an advantage of about %s, against %s before; the observed advantage was %s. Format composition thus accounts for some of the change under this standardization%s. Holding the later advantages fixed instead would apportion the change differently, so we do not attribute a share of it to format, and two selected periods do not show a general effect of the calendar.",
          f_big(a1$games), f_big(na), f_big(b1$games), f_big(nb),
          f_num(a1$mean, 4), f_num(b1$mean, 4), f_num(a3$mean, 4), f_big(a3$games), f_num(b3$mean, 4),
          f_num(mix, 4), f_num(pre, 4), f_num(post, 4),
          if (dir) sprintf("; the within-format changes differed in direction, up in best-of-one games and down in best-of-three games, where the later estimate rests on %s games", f_big(a3$games)) else "")
}
tg_weight_text <- function() {
  d <- tg(); if (is.null(d)) return(fu_gap("the advantage with each set weighted equally", "test_games"))
  n_set <- ave(rep(1, nrow(d)), d$set, FUN = length)
  eq <- tg_adv(d, w = 1 / n_set); first <- tg_adv(d[d$format == "best-of-one" | d$game_of_set %in% 1, ])
  sprintf("These comparisons weight every uploaded game equally, so a set of three games counts more than a set of two. Weighting each set equally instead, the full model's advantage over the Firth strengths-only model was %s (90%% interval from resampling whole sets, %s), and on best-of-one games and first games of sets alone, %s (%s); a prediction for one game is not a prediction for a set.",
          f_num(eq[["mean"]], 4), f_ci(eq[["lower"]], eq[["upper"]]), f_num(first[["mean"]], 4), f_ci(first[["lower"]], first[["upper"]]))
}

# ---- Supplementary Section S5: the follow-up checks as tables ----
# The examples are the columns, so that the numbers do not wrap at 12 pt; the captions name the short labels.
th_short <- function(x) {
  k <- c("third member for the pair, against the field" = "Pair + 1, field",
         "third member for the pair, against the common sheet" = "Pair + 1, sheet",
         "first pick onto an empty team, against the field" = "First pick, field",
         "single change to the common sheet, against the field" = "Best change, field")
  ifelse(x %in% names(k), k[x], cap1(x))
}
th_columns <- function(examples, rows) {        # rows: a named list of character vectors, one value per example
  out <- data.frame(Quantity = names(rows), do.call(rbind, rows), check.names = FALSE, row.names = NULL)
  names(out) <- c("", th_short(examples)); out
}
f_iv <- function(lo, hi, d = 3) paste(f_num(lo, d), "to", f_num(hi, d))
th_table_sd <- function() {
  s <- th("exact_sd"); if (is.null(s)) return(NULL)
  lab <- c(main = "Strengths", within = "Teammate", cross = "Matchup")
  data.frame(Block = lab[s$block], Terms = f_big(s$terms), `Held at 0` = f_big(s$terms_held_at_zero), Bound = f_num(s$coordinate_prior_sd),
             `Exact SD` = paste0(f_num(s$exact_sd_min), "–", f_num(s$exact_sd_max)),
             `Draw SD` = paste0(f_num(s$sample_sd_min), "–", f_num(s$sample_sd_max)),
             Above = f_big(s$terms_exact_above_own_prior),
             Ratio = sprintf("%s (%s)", formatC(s$sample_over_exact_mean, format = "f", digits = 3), formatC(s$sample_over_exact_sd, format = "f", digits = 3)),
             check.names = FALSE, row.names = NULL)
}
th_table_decisions <- function() {
  d <- th("example_decisions"); if (is.null(d)) return(NULL)
  rf <- th("refit_decisions")
  share <- vapply(d$example, function(ex) if (is.null(rf) || !any(rf$example == ex)) "not run" else f_p2(rf$share_first_on_top[rf$example == ex]), "")
  th_columns(d$example, list(
    "First candidate" = d$first, "Second candidate" = d$second, "Gap in log-odds" = f_num(d$gap),
    "90% interval" = f_iv(d$gap_lower, d$gap_upper), "Exact SD of the gap" = f_num(d$gap_sd_exact),
    "P(first beats second)" = f_p2(d$prob_first_beats_second), "Draws: first ranks first" = f_p2(d$prob_first_ranks_first),
    "Refits: first ranks first" = share))
}
th_table_policy <- function() {
  p <- th("completion_policy"); if (is.null(p)) return(NULL)
  same <- p$top_usage == p$top_uniform
  th_columns(p$example, list(
    "First pick, usage-weighted" = p$top_usage, "First pick, uniform" = p$top_uniform,
    "Rank correlation" = f_p2(p$rank_correlation), "Five best in common" = as.character(p$top5_in_common),
    "Usage value lost by uniform's pick" = ifelse(same, "none", f_num(p$usage_value_lost_by_uniform_top)),
    "90% interval" = ifelse(same, "same pick", f_iv(p$usage_loss_lower, p$usage_loss_upper)),
    "Uniform value lost by usage's pick" = ifelse(same, "none", f_num(p$uniform_value_lost_by_usage_top)),
    "90% interval " = ifelse(same, "same pick", f_iv(p$uniform_loss_lower, p$uniform_loss_upper))))
}
th_table_pool <- function() {
  p <- th("pooled_completions"); if (is.null(p)) return(NULL)
  th_columns(p$example, list(
    "With a pooled member" = f_share(p$completions_with_a_pooled_slot),
    "First pick, all completions" = p$top_all_completions, "First pick, without them" = p$top_without_pooled,
    "Five best in common" = as.character(p$top5_in_common), "Rank correlation" = f_p2(p$rank_correlation)))
}
th_table_dep <- function() {
  d <- th("test_differences_by_player"); if (is.null(d)) return(NULL)
  lab <- c(side_rate = "Side rate", species_win_rate = "Species win rate", bag_of_species = "Bag of species", strengths_only = "Firth strengths only")
  data.frame(Baseline = lab[d$compared_with], Advantage = f_num(d$mean, 4), Games = f_num(d$se_game, 5),
             Sets = f_num(d$se_set, 5), Players = f_num(d$se_shared_player, 5), check.names = FALSE, row.names = NULL)
}
th_mc_text <- function() {
  d <- th("example_decisions")
  if (is.null(d)) return(th_gap("the Monte Carlo standard error of each gap from the completions", "example_decisions"))
  sprintf("The Monte Carlo standard error that the sampled completions add to each gap was at most %s, against posterior standard deviations of the gaps of %s to %s.",
          f_num(max(d$gap_mc_se_completions), 4), f_num(min(d$gap_sd_exact)), f_num(max(d$gap_sd_exact)))
}
th_players_text <- function() {       # the share of test games with a player seen before is in the main text (rv_recurrence_text)
  p <- th("test_players")
  if (is.null(p)) return(th_gap("how many distinct players the test games have, and how many games each plays", "test_players"))
  sprintf("The %s test games had %s distinct players, with a median of %s test games each and at most %s.",
          f_big(p$games), f_big(p$distinct_test_players), f_num(p$test_games_per_player_median, 0), f_big(p$test_games_per_player_max))
}
th_swap_refit_text <- function() {
  rf <- th("refit_decisions")
  if (is.null(rf)) return(th_gap("how often the best single change comes first in the refits (run with --refits)", "refit_decisions"))
  q <- rf[grepl("^single change", rf$example), ]
  if (!nrow(q)) return("")
  sprintf("For the single change of Section 7.5, %s came first in %s of the %s refits and %s in %s.",
          q$first, f_pct(q$share_first_on_top, 0), f_big(q$refits), q$second, f_pct(q$share_second_on_top, 0))
}

# ---- Laplace approximation: the posterior draws against the closed form (added 2026-12-13) ----
# Every interval in the paper is for a quantity linear in the coefficients, which is exactly normal under the Laplace
# approximation, with the closed-form interval l'c ± z (l'Q^{-1}l)^{1/2}. These sentences compare the draws with it,
# from exact_sd.csv (single terms) and example_decisions.csv (the gaps between the two leading candidates).
th_cf <- function() {
  d <- th("example_decisions")
  if (is.null(d)) return(NULL)
  z <- qnorm(0.95); n_draws <- 1000
  lo <- d$gap_lower; hi <- d$gap_upper; p <- d$prob_first_beats_second           # closed form
  list(d = d, lo = lo, hi = hi, p = p,
       end_sd = max(abs(c(d$gap_lower_draws - lo, d$gap_upper_draws - hi)) / d$gap_sd_exact),
       p_diff = max(abs(d$prob_first_beats_second_draws - p)),
       p_mcse = max(abs(d$prob_first_beats_second_draws - p) / sqrt(p * (1 - p) / n_draws)),
       q_mcse = sqrt(0.05 * 0.95 / n_draws) / dnorm(qnorm(0.95)))   # MC SE of a 5% or 95% sample quantile, in SDs
}
# Main text, Section 3.3 of the short version (4.5 of medium and full): the draws against the closed form
th_laplace_text <- function() {
  s <- th("exact_sd"); cf <- th_cf()
  if (is.null(s) || is.null(cf)) return(th_gap("how closely the 1,000 draws reproduce the closed-form Laplace standard deviations and intervals", "exact_sd"))
  live <- s$terms - s$terms_held_at_zero
  sprintf("As a check, the draws agree with the closed form as closely as Monte Carlo error allows (Supplementary Section S5): their sample standard deviations of single terms average %s times the exact ones, and the ends of 90%% intervals read from them for the gaps between the two leading candidates of three examples lie within %s exact standard deviations of the closed-form ends, against a Monte Carlo standard error of about %s for such an end [@vandervaart1998, ch. 21].",
          formatC(weighted.mean(s$sample_over_exact_mean, live), format = "f", digits = 3), f_num(cf$end_sd, 2), f_num(cf$q_mcse, 2))
}
# Supplement, beside @tbl-s-decisions: the closed form of the table against intervals and shares read from the draws
th_cf_supp_text <- function() {
  cf <- th_cf()
  if (is.null(cf)) return(th_gap("the closed-form Laplace intervals of the gaps, against those from the draws", "example_decisions"))
  sprintf("Each gap is linear in the coefficients, so under the Laplace approximation it is exactly normal: the intervals in @tbl-s-decisions are the gap plus or minus %s exact standard deviations, and the probabilities that the first candidate beats the second are the normal probabilities of a positive gap. Read from the 1,000 draws instead, the intervals would be %s and the probabilities %s, against %s in closed form. The ends of the intervals differ by at most %s exact standard deviations, against a Monte Carlo standard error of about %s for the end of a 90%% interval read from 1,000 draws [@vandervaart1998, ch. 21], and the probabilities by at most %s, or %s Monte Carlo standard errors.",
          formatC(qnorm(0.95), format = "f", digits = 3),
          paste(sprintf("%s to %s", f_num(cf$d$gap_lower_draws), f_num(cf$d$gap_upper_draws)), collapse = ", "),
          paste(formatC(cf$d$prob_first_beats_second_draws, format = "f", digits = 3), collapse = ", "),
          paste(formatC(cf$p, format = "f", digits = 3), collapse = ", "),
          f_num(cf$end_sd, 2), f_num(cf$q_mcse, 2), f_num(cf$p_diff, 3), formatC(cf$p_mcse, format = "f", digits = 1))
}
