# Bradley-Terry with informative priors, fully Bayesian (nn/docs/bt-priors.md, nn/scripts/bt_bayes.stan).
#
#   Rscript nn/scripts/bt_bayes.R <regulation> [method] [min_meetings] [n_train]
#   e.g.  Rscript nn/scripts/bt_bayes.R 2026regf pathfinder          # quick: about a minute
#         Rscript nn/scripts/bt_bayes.R 2026regf sample 30 50000     # NUTS on 50,000 training games
#
# Inputs (python -m vgcnn btprior --export, nn/scripts/bt_export.py), all under nn/outputs/<regulation>/:
#   bt_games.csv             battle_id, split, y, group, A1..A6, B1..B6 (species display names)
#   bt_bayes/species.csv     species_id, train_slots, standardised base stats, bst, type dummies, log_usage
#   bt_bayes/cross_pairs.csv a, b, train_meetings, calc_damage, calc_1v1, speed_edge, smogon_counter, text_beats
#                            (m(a, b) for a on one sheet against b on the other; m(b, a) = -m(a, b))
#   bt_bayes/within_pairs.csv a, b, train_sheets, smogon_log_lift, partner_statements (symmetric)
# Writes nn/outputs/<regulation>/bt_bayes/fit_<method>.rds and posterior summaries as CSV.

suppressPackageStartupMessages({ library(tidyverse); library(Matrix); library(cmdstanr) })
args <- commandArgs(trailingOnly = TRUE)
reg <- if (length(args) >= 1) args[1] else "2026regf"
method <- if (length(args) >= 2) args[2] else "pathfinder"
min_meetings <- if (length(args) >= 3) as.integer(args[3]) else 30L
n_train <- if (length(args) >= 4) as.integer(args[4]) else NA_integer_
out_dir <- file.path("nn", "outputs", reg)
bb <- file.path(out_dir, "bt_bayes")

# ---- data ---------------------------------------------------------------------------------------------
games <- read_csv(file.path(out_dir, "bt_games.csv"), show_col_types = FALSE)
to_id <- function(x) tolower(gsub("[^A-Za-z0-9]", "", x))     # Showdown ids, as in the bt_bayes tables
species <- read_csv(file.path(bb, "species.csv"), show_col_types = FALSE)
cross <- read_csv(file.path(bb, "cross_pairs.csv"), show_col_types = FALSE)
within <- read_csv(file.path(bb, "within_pairs.csv"), show_col_types = FALSE)

slots <- paste0(rep(c("A", "B"), each = 6), 1:6)
ids <- games |> mutate(across(all_of(slots), to_id))
train <- ids |> filter(split == "train")
if (!is.na(n_train)) train <- slice_head(train, n = n_train)
test <- ids |> filter(split == "test")

vocab <- species$species_id                             # species with covariates; others get no own term
vidx <- setNames(seq_along(vocab), vocab)
cross_keep <- cross |> filter(train_meetings >= min_meetings) |> mutate(pair = paste(a, b, sep = "|"), q = row_number())
within_keep <- within |> filter(train_sheets >= min_meetings) |> mutate(pair = paste(a, b, sep = "|"), p = row_number())
cross_all <- cross |> mutate(pair = paste(a, b, sep = "|"))
within_all <- within |> mutate(pair = paste(a, b, sep = "|"))
xcols <- setdiff(names(species), c("species_id", "train_slots"))
mcols <- c("calc_damage", "calc_1v1", "speed_edge", "smogon_counter", "text_beats")
scols <- c("smogon_log_lift", "partner_statements")

# per game: the dense sums of prior features, and the sparse indicator blocks
build <- function(g) {
  n <- nrow(g)
  A <- as.matrix(g[paste0("A", 1:6)]); B <- as.matrix(g[paste0("B", 1:6)])
  Xsp <- as.matrix(species[xcols]); rownames(Xsp) <- vocab
  sumX <- function(S) { out <- matrix(0, n, length(xcols)); for (k in 1:6) { ok <- S[, k] %in% vocab; out[ok, ] <- out[ok, ] + Xsp[S[ok, k], ] }; out }
  XS <- sumX(A) - sumX(B)
  # species indicators
  rows <- rep(seq_len(n), 12); sp <- c(A, B); sgn <- rep(c(1, -1), each = 6 * n)
  ok <- sp %in% vocab
  U <- sparseMatrix(i = rows[ok], j = vidx[sp[ok]], x = sgn[ok], dims = c(n, length(vocab)))
  # teammate pairs (sorted ids) and cross pairs (a < b, sign by which side holds a)
  pairs15 <- combn(6, 2)
  pr <- function(S, sign) {
    key <- c(); r <- c()
    for (k in seq_len(ncol(pairs15))) {
      x <- S[, pairs15[1, k]]; y <- S[, pairs15[2, k]]
      key <- c(key, paste(pmin(x, y), pmax(x, y), sep = "|")); r <- c(r, seq_len(n))
    }
    tibble(r = r, key = key, s = sign)
  }
  tw <- bind_rows(pr(A, 1), pr(B, -1))
  SS <- tw |> inner_join(within_all |> select(pair, all_of(scols)), by = c("key" = "pair")) |>
    group_by(r) |> summarise(across(all_of(scols), ~ sum(.x * s)), .groups = "drop")
  SSm <- matrix(0, n, length(scols)); SSm[SS$r, ] <- as.matrix(SS[scols])
  tk <- tw |> inner_join(within_keep |> select(pair, p), by = c("key" = "pair"))
  W <- sparseMatrix(i = tk$r, j = tk$p, x = tk$s, dims = c(n, nrow(within_keep)))
  cr <- expand_grid(i = 1:6, j = 1:6) |> pmap_dfr(function(i, j) {
    a <- A[, i]; b <- B[, j]
    tibble(r = seq_len(n), key = paste(pmin(a, b), pmax(a, b), sep = "|"), s = ifelse(a < b, 1, ifelse(a > b, -1, 0)))
  }) |> filter(s != 0)
  MS <- cr |> inner_join(cross_all |> select(pair, all_of(mcols)), by = c("key" = "pair")) |>
    group_by(r) |> summarise(across(all_of(mcols), ~ sum(.x * s)), .groups = "drop")
  MSm <- matrix(0, n, length(mcols)); MSm[MS$r, ] <- as.matrix(MS[mcols])
  ck <- cr |> inner_join(cross_keep |> select(pair, q), by = c("key" = "pair"))
  C <- sparseMatrix(i = ck$r, j = ck$q, x = ck$s, dims = c(n, nrow(cross_keep)))
  list(XS = XS, SS = SSm, MS = MSm, U = U, W = W, C = C)
}
cat("building design matrices...\n")
tr <- build(train); te <- build(test)
# standardise the dense blocks on the training games (no centring: antisymmetry needs 0 -> 0)
sdv <- function(M) { s <- apply(M, 2, sd); s[s == 0] <- 1; s }
sx <- sdv(tr$XS); ss <- sdv(tr$SS); sm <- sdv(tr$MS)
scale_cols <- function(M, s) sweep(M, 2, s, "/")
fmt_levels <- sort(unique(str_remove(games$battle_id, "-.*$")))      # gen9vgc2026regf, gen9vgc2026regfbo3
fmt_of <- function(g) as.integer(factor(str_remove(g$battle_id, "-.*$"), levels = fmt_levels))

csr <- function(M) { p <- rstan_parts(M); list(n = length(p$w), w = p$w, v = p$v, u = p$u) }
rstan_parts <- function(M) {                             # CSR parts without rstan
  M <- as(M, "RsparseMatrix")
  list(w = M@x, v = M@j + 1L, u = M@p + 1L)
}
stan_data <- function(d, g) {
  u <- csr(d$U); w <- csr(d$W); cc <- csr(d$C)
  list(N = nrow(g), V = length(vocab), Pw = nrow(within_keep), Pc = nrow(cross_keep), K = length(fmt_levels),
       Kx = length(xcols), Ks = length(scols), Km = length(mcols),
       y = as.integer(g$y), fmt = fmt_of(g),
       XS = scale_cols(d$XS, sx), SS = scale_cols(d$SS, ss), MS = scale_cols(d$MS, sm),
       nU = u$n, Uw = u$w, Uv = u$v, Uu = u$u, nW = w$n, Ww = w$w, Wv = w$v, Wu = w$u,
       nC = cc$n, Cw = cc$w, Cv = cc$v, Cu = cc$u, tau_scale = 0.2)
}
sd_train <- stan_data(tr, train)
cat(sprintf("%d training games, %d species, %d teammate pairs, %d cross pairs with %d+ meetings\n",
            sd_train$N, sd_train$V, sd_train$Pw, sd_train$Pc, min_meetings))

# ---- fit ----------------------------------------------------------------------------------------------
mod <- cmdstan_model("nn/scripts/bt_bayes.stan")
fit <- switch(method,
  pathfinder = mod$pathfinder(sd_train, seed = 1, num_paths = 4, draws = 1000),
  variational = mod$variational(sd_train, seed = 1, output_samples = 1000),
  sample = mod$sample(sd_train, seed = 1, chains = 4, parallel_chains = 4, iter_warmup = 500, iter_sampling = 500),
  stop("method must be pathfinder, variational or sample"))
dir.create(bb, showWarnings = FALSE)
fit$save_object(file.path(bb, paste0("fit_", method, ".rds")))

# ---- summaries ----------------------------------------------------------------------------------------
draws <- posterior::as_draws_matrix(fit$draws(c("gamma", "kappa", "lambda", "side", "tau_b", "tau_t", "tau_d")))
top <- posterior::summarise_draws(draws, mean, sd, ~ quantile(.x, c(0.05, 0.95)))
top$variable <- c(paste0("gamma: ", xcols), paste0("kappa: ", scols), paste0("lambda: ", mcols),
                  paste0("side: ", fmt_levels), "tau_beta", "tau_theta", "tau_delta")[seq_len(nrow(top))]
write_csv(top, file.path(bb, paste0("posterior_", method, ".csv")))
print(top |> filter(str_starts(variable, "lambda|kappa|tau")), n = 20)

# species strengths and pair terms: prior mean + departure
gam <- colMeans(posterior::as_draws_matrix(fit$draws("gamma")))
u <- colMeans(posterior::as_draws_matrix(fit$draws("u"))); u_sd <- apply(posterior::as_draws_matrix(fit$draws("u")), 2, sd)
beta <- as.matrix(species[xcols]) %*% (gam / sx)
write_csv(tibble(species_id = vocab, train_slots = species$train_slots, prior_mean = as.numeric(beta),
                 departure = u, departure_sd = u_sd, beta = as.numeric(beta) + u) |> arrange(desc(beta)),
          file.path(bb, paste0("species_", method, ".csv")))
if (nrow(cross_keep)) {
  lam <- colMeans(posterior::as_draws_matrix(fit$draws("lambda")))
  wd <- posterior::as_draws_matrix(fit$draws("w"))
  write_csv(cross_keep |> mutate(prior_mean = as.numeric(as.matrix(cross_keep[mcols]) %*% (lam / sm)),
                                 departure = colMeans(wd), departure_sd = apply(wd, 2, sd),
                                 delta = prior_mean + departure) |>
              select(a, b, train_meetings, prior_mean, departure, departure_sd, delta) |> arrange(desc(abs(departure))),
            file.path(bb, paste0("cross_pairs_", method, ".csv")))
}

# ---- test log-loss (posterior mean of the probability) -----------------------------------------------
sd_test <- stan_data(te, test)
eta_of <- function(d, par) {
  d$XS %*% par$gamma + d$SS %*% par$kappa + d$MS %*% par$lambda + par$side[sd_test$fmt] +
    as.numeric(tr_U %*% par$u) + as.numeric(tr_W %*% par$v) + as.numeric(tr_C %*% par$w)
}
tr_U <- te$U; tr_W <- te$W; tr_C <- te$C
dm <- function(name) posterior::as_draws_matrix(fit$draws(name))
G <- dm("gamma"); Kp <- dm("kappa"); L <- dm("lambda"); Sd <- dm("side"); Ud <- dm("u"); Vd <- dm("v"); Wd <- dm("w")
Xs <- scale_cols(te$XS, sx); Ss <- scale_cols(te$SS, ss); Ms <- scale_cols(te$MS, sm)
p <- rep(0, nrow(test)); nd <- nrow(G)
for (k in seq_len(nd)) {
  eta <- Xs %*% G[k, ] + Ss %*% Kp[k, ] + Ms %*% L[k, ] + Sd[k, sd_test$fmt] +
    as.numeric(tr_U %*% Ud[k, ]) + (if (ncol(Vd)) as.numeric(tr_W %*% Vd[k, ]) else 0) + (if (ncol(Wd)) as.numeric(tr_C %*% Wd[k, ]) else 0)
  p <- p + plogis(as.numeric(eta)) / nd
}
ll <- -mean(test$y * log(p) + (1 - test$y) * log(1 - p))
cat(sprintf("test log-loss %.4f, accuracy %.3f on %d games (posterior-mode version in btprior.csv for comparison)\n",
            ll, mean((p > 0.5) == (test$y == 1)), nrow(test)))
write_csv(tibble(battle_id = test$battle_id, y = test$y, p = p), file.path(bb, paste0("test_predictions_", method, ".csv")))
