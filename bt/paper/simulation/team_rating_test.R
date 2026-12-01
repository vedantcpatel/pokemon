suppressMessages({library(tidyverse); library(Matrix)})
knitr::purl("roster.qmd", output = "roster_purl.R", quiet = TRUE)
sink(tempfile()); pdf(NULL); suppressMessages(source("roster_purl.R")); sink()
truth <- readRDS(file.path(root, "truth.rds"))
tb <- truth$beta[species]; tT <- truth$Theta[species, species]; tD <- truth$Delta[species, species]
true_eta <- function(a, b) {
  val <- function(x) rowSums(matrix(tb[x], ncol = 6)) +
    rowSums(sapply(1:15, function(k) tT[cbind(x[, slot_pairs[1, k]], x[, slot_pairs[2, k]])]))
  val(a) - val(b) + rowSums(sapply(1:36, function(k) tD[cbind(a[, cross_a[k]], b[, cross_b[k]])]))
}
true_rate <- function(team, seed = 1) { set.seed(seed); invisible(fill_orders(n_fill)); o <- opposing_rosters(integer(0), n_fill)
  mean(plogis(true_eta(matrix(ids(team), n_fill, 6, byrow = TRUE), o))) }
options(width = 200, digits = 3)
b <- build_team(n = 10)
b$true_win_prob <- sapply(strsplit(b$team, ", "), true_rate)
cat("built teams (no start), predicted vs true win probability against the field\n")
print(as.data.frame(b[c("win_prob", "lower", "upper", "true_win_prob", "least_seen_pair")]))
set.seed(5); rows <- sample(nrow(sheets_tr), 150)
real <- map_dfr(rows, function(r) { t <- species[sheets_tr[r, ]]; bind_cols(rate_team(t), true = true_rate(t)) })
cat("150 real training sheets: mean predicted", mean(real$win_prob), " mean true", mean(real$true),
    " correlation", cor(real$win_prob, real$true), " interval coverage", mean(real$true >= real$lower & real$true <= real$upper), "\n")
