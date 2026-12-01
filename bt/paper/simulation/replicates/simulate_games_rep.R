# replicate version of simulate_games.R: a 6th argument re-seeds before the games are drawn, so the planted world
# (strengths, pair terms, favoured cores) stays the published one and only the games change.
# synthetic 6v6 games with planted synergies / counters, saved as model.qmd's model_data checkpoint
args <- commandArgs(trailingOnly = TRUE); root <- args[1]; n <- as.integer(args[2]); seed <- as.integer(args[3])
main_sd <- as.numeric(args[4]); pair_sd <- as.numeric(args[5])
games_seed <- if (length(args) >= 6) as.integer(args[6]) else NA   # replicate: same world, new games
set.seed(seed)
S <- 70; sp <- sprintf("Mon%02d", 1:S)
pop <- exp(-(1:S) / 18); pop <- pop / sum(pop)
restricted <- sp[c(3, 9, 15, 22)]                       # at most one per team
beta <- rnorm(S, 0, main_sd); names(beta) <- sp
Theta <- matrix(0, S, S, dimnames = list(sp, sp)); Delta <- Theta
pairs <- t(combn(40, 2)); pk <- pairs[sample(nrow(pairs), 60), ]
Theta[pk] <- rnorm(60, 0, pair_sd); Theta <- Theta + t(Theta)
ck <- pairs[sample(nrow(pairs), 60), ]
Delta[ck] <- rnorm(60, 0, pair_sd); Delta <- Delta - t(Delta)
cores <- pk[sample(nrow(pk), 25), ]             # trainers favour some planted cores (good and bad)
team <- function() {
  repeat {
    t <- if (runif(1) < 0.45) cores[sample(nrow(cores), 1), ] else integer(0)
    rest <- sample(setdiff(1:S, t), 6 - length(t), prob = pop[setdiff(1:S, t)])
    t <- c(t, rest)
    if (sum(sp[t] %in% restricted) <= 1) return(sample(t))
  }
}
if (!is.na(games_seed)) set.seed(games_seed)
A <- t(replicate(n, team())); B <- t(replicate(n, team()))
val <- function(M) vapply(seq_len(nrow(M)), function(r) { t <- M[r, ]; sum(beta[t]) + sum(Theta[t, t]) / 2 }, 0)
eta <- val(A) - val(B) + vapply(seq_len(n), function(r) sum(Delta[A[r, ], B[r, ]]), 0)
y <- as.numeric(runif(n) < plogis(eta))
split <- as.character(cut(seq_len(n) / n, c(0, 0.70, 0.85, 1), labels = c("train", "valid", "test")))
md <- data.frame(battle_id = sprintf("g%06d", 1:n), split = split, y = y)
md[paste0("A", 1:6)] <- matrix(sp[A], n); md[paste0("B", 1:6)] <- matrix(sp[B], n)
out_dir <- file.path(root, "output", "bt_model"); dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
processed_dir <- file.path(root, "data", "processed")
formats <- list.dirs(processed_dir, full.names = FALSE, recursive = FALSE)
formats <- formats[file.exists(file.path(processed_dir, formats, "battles.parquet"))]
parquet_files <- file.path(processed_dir, rep(formats, each = 2), c("battles.parquet", "pokemon.parquet"))
data_key <- list(files = parquet_files, mtimes = file.info(parquet_files)$mtime,
                 drop_forfeits = FALSE, split_fractions = c(train = 0.70, valid = 0.15))
saveRDS(list(key = data_key, value = list(model_data = md, focus = "synthetic", n_focus_games = n)),
        file.path(out_dir, "model_data.rds"), compress = FALSE)
saveRDS(list(beta = beta, Theta = Theta, Delta = Delta, restricted = restricted, species = sp, pop = pop),
        file.path(root, "truth.rds"))
cat("games", n, " p1 win rate", mean(y), " sd(eta)", sd(eta), "\n")
