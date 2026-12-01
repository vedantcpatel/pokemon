# Do the Build page's pick scores find what was planted in the simulated games?
#   Rscript truth_check.R        (from <repo>/analysis, after app_bt/build_data.R; needs ../truth.rds from the simulator)
# For many partial teams (the first k members of a popular team), the true value of each candidate is computed
# from the planted effects, over the engine's own way of filling the open slots and real opposing sheets.
suppressPackageStartupMessages({library(tidyverse); library(Matrix)})
source("../app_bt/R/engine.R", encoding = "UTF-8")
reg <- list.dirs("../app_bt/data", full.names = FALSE, recursive = FALSE)[1]
m <- readRDS(file.path("../app_bt/data", reg, "engine.rds")); E <- make_engine(m)
prep <- readRDS("../output/bt_model/prepared.rds")$value
tr <- readRDS("../truth.rds")
teams <- read_csv(file.path("../app_bt/data", reg, "teams.csv"), show_col_types = FALSE)
to_true <- match(m$species, tr$species)                       # model index -> simulator index (NA for OTHER)
rare <- setdiff(seq_along(tr$species), to_true)
pairs <- combn(6L, 2L); ca <- rep(1:6, each = 6L); cb <- rep(1:6, times = 6L)
true_eta <- function(A, B) {
  rowSums(matrix(tr$beta[A], ncol = 6)) - rowSums(matrix(tr$beta[B], ncol = 6)) +
    rowSums(matrix(tr$Theta[cbind(as.vector(A[, pairs[1, ]]), as.vector(A[, pairs[2, ]]))], ncol = 15)) -
    rowSums(matrix(tr$Theta[cbind(as.vector(B[, pairs[1, ]]), as.vector(B[, pairs[2, ]]))], ncol = 15)) +
    rowSums(matrix(tr$Delta[cbind(as.vector(A[, ca]), as.vector(B[, cb]))], ncol = 36))
}
M <- 400
set.seed(17)
one <- function(known_names) {
  e <- E$picks(paste(known_names, collapse = "\n"))$picks
  known <- match(known_names, m$species); cand <- match(e$species, m$species)
  own <- E$complete_rosters(known, cand, E$fill_orders(M))              # candidates x M x 6, model indices
  A <- matrix(to_true[own], ncol = 6)
  if (anyNA(A)) A[is.na(A)] <- sample(rare, sum(is.na(A)), replace = TRUE, prob = tr$pop[rare])     # OTHER: some rare species
  field <- matrix(match(as.matrix(prep$data[sample(prep$indices$train, M), paste0("B", 1:6)]), tr$species), ncol = 6)
  B <- field[rep(seq_len(M), each = length(cand)), ]
  truth <- rowMeans(matrix(true_eta(A, B), nrow = length(cand)))
  truth <- truth - sum(truth * e$usage / sum(e$usage))
  strength <- E$beta[cand]
  tibble(k = length(known_names), n = nrow(e), cor_engine = cor(e$score, truth, method = "spearman"), cor_strength = cor(strength, truth, method = "spearman"),
         cover = mean(truth >= e$lower & truth <= e$upper), halfwidth = mean(e$upper - e$lower) / 2, sd_truth = sd(truth),
         regret_engine = max(truth) - truth[1], regret_strength = max(truth) - truth[which.max(strength)],
         top_sure = e$prob_top[1], bias_top = e$score[1] - truth[1])
}
cases <- expand_grid(k = c(0, 1, 3, 5), i = 1:40) |> filter(k > 0 | i == 1)
cases$known <- map(cases$k, function(k) sample(strsplit(teams$paste[sample(nrow(teams), 1, prob = teams$games)], "\n")[[1]])[seq_len(k)])
res <- map_dfr(cases$known, one)
out <- res |> group_by(`known teammates` = k) |>
  summarise(teams = n(), `rank corr., engine` = mean(cor_engine), `rank corr., strength only` = mean(cor_strength),
            `interval coverage` = mean(cover), `interval half-width` = mean(halfwidth), `sd of true values` = mean(sd_truth),
            `regret, engine's top pick` = mean(regret_engine), `regret, strongest candidate` = mean(regret_strength),
            `top pick's score minus its true value` = mean(bias_top), .groups = "drop")
print(as.data.frame(t(round(out, 3))))
write_csv(out, "truth_check.csv")
