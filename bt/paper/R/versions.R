# Shorter sentences for the medium and short versions (medium/ and short/), from the same files as R/review.R and
# R/third.R. Source after both. Each function returns a finished sentence, or a red placeholder (class .gap) naming
# the missing file, as the functions it shortens do. The full version (full/) does not use this file.
#
# Every cross-reference below (@sec-app-prediction, @sec-app-examples, @sec-pick-uncertainty, @tbl-prediction) is a
# label that both shorter manuscripts keep, and "Supplementary Section S5" is the section of further checks on the
# real games in all three supplements.

# Replace cross-references in a sentence written by R/review.R or R/third.R, for text moved into a supplement (where the
# main text's labels do not exist) or into a version that numbers its sections differently. map: c(old = "new", ...).
xref <- function(x, map) { for (k in names(map)) x <- gsub(k, map[[k]], x, fixed = TRUE); x }

# @sec-data: the names that the official rules do not allow, and the refit without them (rv_elig_text, rv_sheet_text)
cv_elig_short <- function() {
  e <- rv_elig(); x <- fu("exclusion_refit_official")
  if (is.null(e) || is.null(x)) return(fu_gap("the names that the official rules do not allow, and the refit without them", "exclusion_refit_official"))
  ne <- e[e$status == "not eligible", ]; ns <- e[e$status == "not a species name", ]
  stopifnot(all(c(ne$training_slots, ns$training_slots) < 100))
  x <- fu_excl(x, fu_set1)
  base <- x[x$fit == "paper's refit" & x$test_games == "all", ]; ex <- x[x$fit != "paper's refit" & x$test_games == "all", ]
  change <- if (f_num(base$log_loss, 5) == f_num(ex$log_loss, 5)) "left the test log-loss unchanged to five decimals" else
    sprintf("changed the test log-loss from %s to %s", f_num(base$log_loss, 5), f_num(ex$log_loss, 5))
  sprintf("a check of every name in the logs against them found %s species that they do not allow and %s names that are not species names at all, each on fewer than 100 training sheets, so that all of them fall into the pooled entry described below; refitting without the games that hold them %s (Supplementary Section S5).",
          f_big(nrow(ne)), f_word(nrow(ns)), change)
}

# @sec-data: test games played after the official period of Regulation F (rv_period_text)
cv_period_short <- function() {
  p <- fu("games_by_period"); t <- fu("test_by_period")
  if (is.null(p) || is.null(t)) return(fu_gap("the number of test games played after 31 March 2026 and the comparison before and after that date", "test_by_period"))
  pt <- p[p$split == "test", ]; a <- t[grepl("by 31 March", t$period), ]; b <- t[grepl("from 1 April", t$period), ]
  if (pt$played_after_31_march_2026 == 0) return("none of the test games were played after that date.")
  both <- nrow(a) && nrow(b) && !is.na(a$lower) && !is.na(b$lower) && a$lower > 0 && b$lower > 0
  sprintf("%s of the test games (%s) were played after that date, by their recorded start time; %s (Supplementary Section S5).",
          f_big(pt$played_after_31_march_2026), f_pct(pt$share_after),
          if (both) "the full model's advantage over the Firth strengths-only model of @sec-app-prediction had a 90% interval above zero both before and after it"
          else "the full model's advantage over the Firth strengths-only model of @sec-app-prediction is compared before and after it")
}

# @sec-model-ident: the model with only the strengths' sum constrained (rv_free_text)
cv_free_short <- function() {
  f <- rv("free_vs_constrained"); e <- rv("free_vs_constrained_examples")
  if (is.null(f) || is.null(e)) return(rv_gap("the model with only the strengths' sum constrained (run with --constraints)", "free_vs_constrained"))
  con <- f[grepl("paper", f$model), ]; fr <- f[!grepl("paper", f$model), ]
  d <- -fr$worse_than_full_model_by
  rc <- c(e$value_rank_correlation[e$example == "teammates against the field"], e$value_rank_correlation[e$example == "counter-picks against the common sheet"])
  sprintf("A refit with only the strengths' sum constrained, its penalties tuned again, had a test log-loss %s by %s, %s, and its pick values had rank correlations of %s with ours in the two examples of @sec-app-examples (Supplementary Section S5).",
          if (d > 0) "lower" else "higher", f_num(abs(d), 5),
          if (d > 0) sprintf("about %s%% of the full model's advantage over the Firth strengths-only model of @sec-app-prediction", formatC(round(100 * d / adv_strengths()), format = "d")) else "so the constraints cost no accuracy",
          and_list(f_num(rc, 2)))
}

# @sec-app-prediction: whole sets resampled (rv_series_diff_text)
cv_series_short <- function() {
  d <- rv("test_differences_by_series")
  if (is.null(d)) return(rv_gap("the log-loss differences with whole sets resampled", "test_differences_by_series"))
  so <- d[d$compared_with == "strengths_only", ]; bs <- d[d$compared_with == "bag_of_species", ]
  sprintf("Games within a best-of-three set share both players and usually both sheets; resampling whole sets gave 90%% intervals of %s to %s and %s to %s for these two differences.",
          f_num(so$lower, 4), f_num(so$upper, 4), f_num(bs$lower, 4), f_num(bs$upper, 4))
}

# @sec-app-prediction: separately tuned models with fewer blocks (rv_nested_text)
cv_nested_short <- function() {
  n <- rv("nested_test")
  if (is.null(n)) return(rv_gap("test log-loss of the separately tuned ridge models with fewer blocks", "nested_test"))
  so <- n[n$model == "strengths only", ]; tm <- n[n$model == "strengths + teammate terms", ]; mt <- n[n$model == "strengths + matchup terms", ]
  all_pos <- all(c(so$lower, tm$lower, mt$lower) > 0)
  sprintf("A ridge strengths-only model, with its own tuned penalty so that the strengths could adapt to the missing pair blocks, had a test log-loss of %s. The full model's advantage over it, %s (90%% interval from resampling whole sets, %s to %s), is about %s%% of its advantage over the Firth model; %s (Supplementary Section S5).",
          f_num(so$log_loss, 4), f_num(so$worse_than_full_model_by, 4), f_num(so$lower, 4), f_num(so$upper, 4),
          formatC(round(100 * so$worse_than_full_model_by / adv_strengths()), format = "d"),
          sprintf("adding teammate terms alone recovered %s of it and matchup terms alone %s%s",
                  f_num(so$worse_than_full_model_by - tm$worse_than_full_model_by, 4), f_num(so$worse_than_full_model_by - mt$worse_than_full_model_by, 4),
                  if (all_pos) ", and the full model improved on each model with fewer blocks" else ""))
}

# @sec-app-prediction: subsets of the test games (rv_subset_text)
cv_subset_short <- function() {
  s <- rv("test_subsets")
  if (is.null(s)) return(rv_gap("test log-loss differences in subsets of the test games", "test_subsets"))
  s <- s[!is.na(s$full_lower_log_loss_by), ]
  if (all(s$lower > 0)) sprintf("The advantage over the Firth strengths-only model had a 90%% interval above zero in each of the %s subsets of the test games that we examined (Supplementary Section S5), among them best-of-one and best-of-three games, first and later games of a set, games with and without a forfeit, games between players not seen before the test period, and the two halves of the test period.", f_word(sum(s$subset != "all test games")))
  else "The advantage over the Firth strengths-only model varied across subsets of the test games (Supplementary Section S5)."
}

# @sec-app-examples: the decision between the first two candidates (th_decision_text), without the refits
cv_decision_short <- function(key = "teammates") {
  d <- th("example_decisions")
  if (is.null(d)) return(th_gap("the posterior probability that the first candidate beats the second, with an interval for their gap", "example_decisions"))
  r <- d[grepl(if (key == "teammates") "against the field" else "common sheet", d$example) & grepl("^third member", d$example), ]
  sprintf("The posterior probability that %s's value exceeds %s's is %s, and their gap, %s, has a 90%% interval from %s to %s%s. Among all %s candidates, %s ranked first in %s of the posterior draws and %s in %s%s.",
          r$first, r$second, f_pct(r$prob_first_beats_second, 0), f_num(r$gap), f_num(r$gap_lower), f_num(r$gap_upper),
          if (r$gap_lower > 0) "" else ", so the posterior does not separate the two",
          f_big(r$candidates), r$first, f_pct(r$prob_first_ranks_first, 0), r$second, f_pct(r$prob_second_ranks_first, 0),
          if (r$prob_first_ranks_first < r$prob_second_ranks_first)
            sprintf("; %s's wider interval puts it on top in more draws, although %s, with the higher estimated value, has the lower posterior expected loss (@sec-pick-uncertainty)", r$second, r$first) else "")
}

# @sec-app-examples: the best single change on the probability scale (th_swap_text)
cv_swap_short <- function() {
  s <- th("example_swap")
  if (is.null(s)) return(th_gap("the sheet's mean win probability before and after the change", "example_swap"))
  sprintf("Against the field, the sheet's fitted mean win probability goes from %s to %s (90%% interval for the rise, %s to %s percentage points); this is a prediction against the stated field, not a gain that a player can expect to realize.",
          f_pct(s$win_prob_before), f_pct(s$win_prob_after),
          formatC(100 * s$win_prob_change_lower, format = "f", digits = 1), formatC(100 * s$win_prob_change_upper, format = "f", digits = 1))
}

# @sec-discussion: the players' rating difference (rv_rating_text)
cv_rating_short <- function() {
  cv <- fu("rating_coverage"); tm <- fu("rating_test_metrics"); df <- fu("rating_differences")
  if (is.null(cv) || is.null(df) || is.null(tm)) return(fu_gap("the test comparison with the players' rating difference", "rating_differences"))
  te <- cv[cv$split == "test", ]
  dd <- function(a, b) df[df$worse == a & df$better_by_this_much == b, ]
  d1 <- dd("rating difference + strengths-only model", "rating difference + full model"); d0 <- dd("strengths-only model only", "full model only")
  d2 <- dd("full model only", "rating difference + full model")
  mm <- function(m) tm[tm$model == m, ]
  sprintf("On the %s test games with both players' ratings, the rating difference alone predicted %s the full model (log-loss %s against %s), and adding it lowered the full model's log-loss by %s. With the rating difference in both, the full model's advantage over the Firth strengths-only model %s, at %s against %s without it (Supplementary Section S5), so part of the advantage goes with the players' ratings, as it would if stronger players favored some pairs.",
          f_big(sum(te$with_both_ratings)),
          { r <- mm("rating difference only")$log_loss; f <- mm("full model only")$log_loss
            if (abs(r - f) < 0.0005) "about as well as" else if (r < f) "better than" else "less well than" },
          f_num(mm("rating difference only")$log_loss, 4), f_num(mm("full model only")$log_loss, 4),
          f_num(d2$mean, 4),
          if (d1$lower > 0) "remained" else "was no longer clear", f_num(d1$mean, 4), f_num(d0$mean, 4))
}

# @sec-discussion: games that share a player (th_dep_text)
cv_dep_short <- function() {
  d <- th("test_differences_by_player")
  if (is.null(d)) return(th_gap("standard errors that let any two games sharing a player be correlated", "test_differences_by_player"))
  k <- d$se_shared_player / d$se_game; z <- d$mean / d$se_shared_player
  sprintf("dyadic standard errors, which let any two test games that share a player be correlated [@aronow2015], were %s to %s larger than those that treat games as independent, and the full model's advantage over each baseline lay %s to %s of them from zero (Supplementary Section S5).",
          f_pct(min(k) - 1, 0), f_pct(max(k) - 1, 0), formatC(min(z), format = "f", digits = 1), formatC(max(z), format = "f", digits = 1))
}

# @sec-discussion: refits on training games resampled by whole sets (th_refit_text)
cv_refit_short <- function() {
  rf <- th("refit_decisions"); d <- th("example_decisions")
  if (is.null(rf) || is.null(d)) return(th_gap("how often the first choice stays first when the training games are resampled and the model refitted (run with --refits)", "refit_decisions"))
  sprintf("In %s refits to training games resampled by whole sets, with the penalties, species list and completions held fixed, the original first choice stayed first in about %s to %s of the refits across %s examples, more often than the top picks ranked first in the posterior draws (%s to %s; Supplementary Section S5), as can happen because, for a ridge estimate, the variation between samples can be smaller than the posterior variance [@marra2012].",
          f_big(rf$refits[1]), f_pct(min(rf$share_first_on_top), 0), f_pct(max(rf$share_first_on_top), 0), f_word(nrow(rf)),
          f_pct(min(d$prob_first_ranks_first), 0), f_pct(max(d$prob_first_ranks_first), 0))
}

# @sec-discussion: held-out completions (rv_completion_text)
cv_completion_short <- function() {
  x <- rv("completion_check")
  if (is.null(x)) return(rv_gap("how well the completion rule predicts hidden members of test sheets", "completion_check"))
  g <- function(h, r) x[x$hidden_members == h & x$rule == r, ]
  t1 <- g(1, "the tool's rule"); u1 <- g(1, "usage only"); p1 <- g(1, "pairwise co-occurrence")
  sprintf("Hiding one member of each of %s test sheets, our rule gave the hidden species probability zero on %s of them; where every rule gave it positive probability, its mean log probability was %s, against %s for usage alone and %s for a rule that averages the co-occurrence frequencies of the members already on the sheet (Supplementary Section S5).",
          f_big(t1$sheets), f_share(t1$share_with_zero_probability), f_num(t1$mean_log_score_there, 2), f_num(u1$mean_log_score_there, 2), f_num(p1$mean_log_score_there, 2))
}

# @sec-discussion: usage against uniform completions, as a decision (th_policy_text)
cv_policy_short <- function() {
  p <- th("completion_policy")
  if (is.null(p)) return(th_gap("the value lost by taking the other policy's top pick", "completion_policy"))
  fp <- p[grepl("^first pick", p$example), ]
  if (fp$top_usage == fp$top_uniform) return("")
  if (fp$usage_loss_lower < 0 && fp$uniform_loss_lower < 0) "but the posterior does not settle which of the two first picks is better under either policy (Supplementary Section S5)" else
    "and the posterior favors one of the two first picks (Supplementary Section S5)"
}

# @sec-blocks: block slopes with whole sets resampled (the first sentence of rv_slope_text), to follow a semicolon
cv_slope_short <- function() {
  b <- rv("test_block_slopes_by_series")
  if (is.null(b)) return(rv_gap("block-slope intervals with whole sets resampled", "test_block_slopes_by_series"))
  g <- function(t) b[b$term == t, ]; ci <- function(t) sprintf("%s to %s", f_num(g(t)$lower_series, 2), f_num(g(t)$upper_series, 2))
  sprintf("with whole sets resampled, they were %s for the strengths, %s for the teammate terms and %s for the matchup terms.",
          ci("species strength"), ci("teammate synergy"), ci("matchups"))
}

# Section 5 of the short version: the top pick's misses in the strong world, by side (rep_miss_text, first clause)
cv_miss_short <- function(rs) {
  m <- rep_miss(rs)$total; st <- m[m$scenario == "strong", ]
  sprintf("In the strong world its interval lay wholly below the true value in %d of the %d situations and wholly above it in %d (Supplementary Section S3).",
          st$below, st$inside + st$below + st$above, st$above)
}

# Section 5 of the short version: the sign of the top pick's optimism in the three scenarios (opt_text, in words), as a sentence
cv_opt_short <- function(rs) {
  sg <- sapply(c("strong", "weak", "null"), function(s) opt_sign(rs, s))
  if (identical(unname(sg), c(-1, 1, 1))) "On average the top pick's estimated value was below its true value with strong pair effects and slightly above it with weak or no pair effects."
  else opt_text(rs)
}

# @sec-app-prediction of the short version: subsets of the test games in one short sentence (rv_subset_text)
cv_subset_tiny <- function() {
  s <- rv("test_subsets")
  if (is.null(s)) return(rv_gap("test log-loss differences in subsets of the test games", "test_subsets"))
  s <- s[!is.na(s$full_lower_log_loss_by), ]
  if (all(s$lower > 0)) sprintf("The advantage over the Firth strengths-only model had a 90%% interval above zero in each of the %s subsets of the test games that we examined, among them the two formats and the two halves of the test period (Supplementary Section S5).", f_word(sum(s$subset != "all test games")))
  else "The advantage over the Firth strengths-only model varied across subsets of the test games (Supplementary Section S5)."
}

# @sec-data of the short version: the names that the official rules do not allow, in one clause (rv_elig_text)
cv_elig_tiny <- function() {
  e <- rv_elig(); x <- fu("exclusion_refit_official")
  if (is.null(e) || is.null(x)) return(fu_gap("the names that the official rules do not allow, and the refit without them", "exclusion_refit_official"))
  bad <- e[e$status %in% c("not eligible", "not a species name"), ]
  stopifnot(all(bad$training_slots < 100))
  x <- fu_excl(x, fu_set1)
  base <- x[x$fit == "paper's refit" & x$test_games == "all", ]; ex <- x[x$fit != "paper's refit" & x$test_games == "all", ]
  change <- if (f_num(base$log_loss, 5) == f_num(ex$log_loss, 5)) "left the test log-loss unchanged to five decimals" else
    sprintf("changed the test log-loss from %s to %s", f_num(base$log_loss, 5), f_num(ex$log_loss, 5))
  sprintf("a check against them found %s names that they do not allow or that are not species names, each on fewer than 100 training sheets, and refitting without the games that hold them %s (Supplementary Section S5).",
          f_big(nrow(bad)), change)
}

# @sec-app-prediction of the short version: the separately tuned ridge strengths-only model (rv_nested_text)
cv_nested_tiny <- function() {
  n <- rv("nested_test")
  if (is.null(n)) return(rv_gap("test log-loss of the separately tuned ridge models with fewer blocks", "nested_test"))
  so <- n[n$model == "strengths only", ]
  sprintf("A ridge strengths-only model with its own tuned penalty had a test log-loss of %s; the full model's advantage over it, %s (90%% interval from resampling whole sets, %s to %s), is about %s%% of its advantage over the Firth model (Supplementary Section S5).",
          f_num(so$log_loss, 4), f_num(so$worse_than_full_model_by, 4), f_num(so$lower, 4), f_num(so$upper, 4),
          formatC(round(100 * so$worse_than_full_model_by / adv_strengths()), format = "d"))
}

# @sec-discussion of the short version: the players' rating difference (rv_rating_text)
cv_rating_tiny <- function() {
  cv <- fu("rating_coverage"); tm <- fu("rating_test_metrics"); df <- fu("rating_differences")
  if (is.null(cv) || is.null(df) || is.null(tm)) return(fu_gap("the test comparison with the players' rating difference", "rating_differences"))
  te <- cv[cv$split == "test", ]
  dd <- function(a, b) df[df$worse == a & df$better_by_this_much == b, ]
  d1 <- dd("rating difference + strengths-only model", "rating difference + full model"); d0 <- dd("strengths-only model only", "full model only")
  mm <- function(m) tm[tm$model == m, ]
  r <- mm("rating difference only")$log_loss; f <- mm("full model only")$log_loss
  sprintf("On the %s test games with both players' ratings, the rating difference alone predicted %s the full model, and with it in both models the full model's advantage over the Firth strengths-only model went from %s to %s%s (Supplementary Section S5); part of the advantage goes with the players' ratings, as it would if stronger players favored some pairs.",
          f_big(sum(te$with_both_ratings)),
          if (abs(r - f) < 0.0005) "about as well as" else if (r < f) "better than" else "less well than",
          f_num(d0$mean, 4), f_num(d1$mean, 4), if (d1$lower > 0) " but its 90% interval from resampling whole sets stayed above zero" else " and was no longer clear")
}

# @sec-data of the short version: test games played after the official period of Regulation F (rv_period_text)
cv_period_tiny <- function() {
  p <- fu("games_by_period"); t <- fu("test_by_period")
  if (is.null(p) || is.null(t)) return(fu_gap("the number of test games played after 31 March 2026 and the comparison before and after that date", "test_by_period"))
  pt <- p[p$split == "test", ]; a <- t[grepl("by 31 March", t$period), ]; b <- t[grepl("from 1 April", t$period), ]
  if (pt$played_after_31_march_2026 == 0) return("None of the test games were played after 31 March 2026.")
  both <- nrow(a) && nrow(b) && !is.na(a$lower) && !is.na(b$lower) && a$lower > 0 && b$lower > 0
  sprintf("Of the test games, %s (%s) were played after 31 March 2026; %s (Supplementary Section S5).",
          f_big(pt$played_after_31_march_2026), f_pct(pt$share_after),
          if (both) "the full model's advantage over the Firth strengths-only model of @sec-app-prediction had a 90% interval above zero both before and after that date"
          else "the full model's advantage over the Firth strengths-only model of @sec-app-prediction is compared before and after that date")
}

# @sec-discussion of the short version: the held-out completion check as one clause, after "not a model of how players
# complete their teams" (the conclusion of rv_completion_text, under the same condition)
cv_completion_tiny <- function() {
  x <- rv("completion_check")
  if (is.null(x)) return(rv_gap("how well the completion rule predicts hidden members of test sheets", "completion_check"))
  g <- function(h, r) x[x$hidden_members == h & x$rule == r, ]
  t1 <- g(1, "the tool's rule"); u1 <- g(1, "usage only"); p1 <- g(1, "pairwise co-occurrence")
  t3 <- g(3, "the tool's rule"); p3 <- g(3, "pairwise co-occurrence")
  if (p1$mean_log_score_there > t1$mean_log_score_there && p3$mean_log_score_there > t3$mean_log_score_there &&
      abs(t1$mean_log_score_there - u1$mean_log_score_there) < abs(p1$mean_log_score_there - t1$mean_log_score_there))
    ", and as a predictor of hidden members of test sheets it is no better than usage alone (Supplementary Section S5)"
  else " (Supplementary Section S5 checks it on hidden members of test sheets)"
}
