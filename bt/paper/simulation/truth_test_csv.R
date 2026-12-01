# compares the tool's scores with the planted truth on the same completed rosters; run from <scenario>/analysis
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
set.seed(99)
res <- map_dfr(1:60, function(s) {
  k <- sample(0:5, 1); m <- sample(c(0, 0, 3, 6), 1)
  repeat { known <- sample(S, k, prob = usage); if (k < 2 || all(legal_pair[known, known][upper.tri(diag(k))])) break }
  opp <- sample(S, m, prob = usage)
  picks <- suggest_picks(species[known], species[opp], n = Inf, seed = s)
  cand <- match(picks$species, species)
  tr_ <- true_scores(known, candidates(known), opp, s)
  w <- usage[candidates(known)] / sum(usage[candidates(known)])
  t_score <- (tr_$logit - sum(tr_$logit * w))[match(cand, candidates(known))]
  best_true <- max(t_score)
  tibble(scenario = s, k = k, m = m,
         spearman = cor(picks$score, t_score, method = "spearman"),
         spearman_strength_only = cor(beta[cand], t_score, method = "spearman"),
         coverage = mean(t_score >= picks$lower & t_score <= picks$upper),
         regret_tool = best_true - t_score[1],
         regret_strength_only = best_true - t_score[which.max(beta[cand])],
         top5_overlap = length(intersect(cand[1:5], cand[order(-t_score)][1:5])) / 5,
         rmse = sqrt(mean((picks$score - t_score)^2)),
         prob_err = mean(abs(picks$win_prob - tr_$prob[match(cand, candidates(known))])))
})
write.csv(res, "truth_results.csv", row.names = FALSE)
options(width = 200, digits = 3)
print(as.data.frame(res |> group_by(k) |> summarise(across(spearman:prob_err, mean), n = n())))
print(as.data.frame(res |> summarise(across(spearman:prob_err, mean))))
