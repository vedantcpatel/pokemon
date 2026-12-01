# Checks for two results used in Sections 4 and 5 of the manuscript, by exact enumeration.
#
# 1. Uniform-completion proposition. With 1'beta = 0, Theta 1 = 0 and Delta 1 = 0 (row sums over the pairs
#    that have terms; pairs without a term are 0), uniform completions of both sides give
#      mu(c) = const + k_beta * beta_c + k_theta * sum_{j in P} theta_cj + k_delta * sum_{k in B} delta_ck,
#      k_beta  = (S-6)/(S-p-1),
#      k_theta = (S-6)(S-7)/((S-p-1)(S-p-2)),
#      k_delta = (S-6)^2/((S-p-1)(S-m)),
#    where the own team is P + c filled uniformly from the species not in P + c, and the opponent is B
#    filled uniformly from the species not in B (all six-member sets if B is empty).
# 2. The uniform swap proposition (beta_a - beta_b = average swap effect) when only some pairs have terms.
set.seed(20261125)
proj_rows <- function(M, E, sign) {         # least-squares projection onto zero row sums over the edges E
  S <- nrow(M); idx <- which(E & upper.tri(E), arr.ind = TRUE)
  C <- matrix(0, S, nrow(idx)); C[cbind(idx[, 1], seq_len(nrow(idx)))] <- 1; C[cbind(idx[, 2], seq_len(nrow(idx)))] <- sign
  x <- M[idx]; x <- x - as.vector(t(C) %*% MASS::ginv(C %*% t(C)) %*% (C %*% x))
  out <- matrix(0, S, S); out[idx] <- x
  if (sign == 1) out + t(out) else out - t(out)
}
make_params <- function(S, frac) {
  E <- matrix(runif(S * S) < frac, S); E <- E | t(E); diag(E) <- FALSE
  F <- matrix(runif(S * S) < frac, S); F <- F | t(F); diag(F) <- FALSE
  beta <- rnorm(S); beta <- beta - mean(beta)
  Th <- matrix(rnorm(S * S), S); Th <- proj_rows(Th, E, 1)
  De <- matrix(rnorm(S * S), S); De <- proj_rows(De, F, -1)
  list(beta = beta, Th = Th, De = De, E = E, F = F)
}
eta <- function(q, A, B) sum(q$beta[A]) - sum(q$beta[B]) + (sum(q$Th[A, A]) - sum(q$Th[B, B])) / 2 + sum(q$De[A, B])
mu_exact <- function(q, S, P, B, c) {
  own <- combn(setdiff(1:S, c(P, c)), 5 - length(P), simplify = FALSE)
  opp <- if (length(B) == 6) list(integer(0)) else combn(setdiff(1:S, B), 6 - length(B), simplify = FALSE)
  if (length(P) == 5) own <- list(integer(0))
  mean(sapply(own, function(f) mean(sapply(opp, function(g) eta(q, c(P, c, f), c(B, g))))))
}
cat("1. Uniform-completion proposition (S = 10, exact enumeration)\n")
S <- 10; worst <- 0; rows <- list()
for (frac in c(1, 0.6)) for (p in c(0, 2, 4, 5)) for (m in c(0, 3, 6)) {
  q <- make_params(S, frac)
  P <- seq_len(p); B <- if (m) sample(S, m) else integer(0)
  cand <- setdiff(1:S, P)
  mu <- sapply(cand, function(c) mu_exact(q, S, P, B, c))
  kb <- (S - 6) / (S - p - 1); kt <- (S - 6) * (S - 7) / ((S - p - 1) * (S - p - 2)); kd <- (S - 6)^2 / ((S - p - 1) * (S - m))
  if (p == 5) kt <- 1
  lin <- sapply(cand, function(c) kb * q$beta[c] + kt * sum(q$Th[c, P]) + kd * sum(q$De[c, B]))
  err <- max(abs((mu - mean(mu)) - (lin - mean(lin))))
  worst <- max(worst, err)
  rows[[length(rows) + 1]] <- data.frame(share_of_pairs_with_terms = frac, p = p, m = m, max_error = err)
  cat(sprintf("  pairs with terms %3.0f%%  p = %d  m = %d  max error %.1e\n", 100 * frac, p, m, err))
}
cat("  largest error", format(worst, digits = 2), "\n")
out <- if (length(commandArgs(TRUE))) commandArgs(TRUE)[1] else file.path("..", "data", "checks", "uniform_completion.csv")
write.csv(do.call(rbind, rows), out, row.names = FALSE)

cat("2. Uniform swap proposition with only some pairs having terms (S = 9, exact enumeration)\n")
S <- 9; q <- make_params(S, 0.6)
a <- 1; b <- 2
others <- combn(3:S, 5, simplify = FALSE); opps <- combn(1:S, 6, simplify = FALSE)
swap <- unlist(lapply(others, function(o) sapply(opps, function(B) eta(q, c(a, o), B) - eta(q, c(b, o), B))))
cat(sprintf("  average swap effect %.6f   beta_a - beta_b %.6f   (%d combinations)  difference %.1e\n", mean(swap), q$beta[a] - q$beta[b], length(swap), mean(swap) - (q$beta[a] - q$beta[b])))
write.csv(data.frame(S = S, share_of_pairs_with_terms = 0.6, combinations = length(swap),
                     average_swap = mean(swap), beta_difference = q$beta[a] - q$beta[b],
                     difference = mean(swap) - (q$beta[a] - q$beta[b])),
          file.path(dirname(out), "swap_threshold.csv"), row.names = FALSE)
