# Is "the value of adding species c to a partial team" identified by six-against-six outcomes?
# Two parameter sets that give identical predictions for every 6v6 game are compared.
set.seed(1); S <- 12
beta <- rnorm(S); Theta <- matrix(rnorm(S * S), S); Theta <- (Theta + t(Theta)) / 2; diag(Theta) <- 0
Delta <- matrix(rnorm(S * S), S); Delta <- Delta - t(Delta)
u <- rnorm(S); v <- rnorm(S)                              # the shift: theta_ij + u_i + u_j, delta_ij + v_i - v_j
Theta2 <- Theta + outer(u, u, "+"); diag(Theta2) <- 0
Delta2 <- Delta + outer(v, v, "-")
beta2 <- beta - 5 * u - 6 * v
eta <- function(b, Th, De, A, B) sum(b[A]) - sum(b[B]) + (sum(Th[A, A]) - sum(Th[B, B])) / 2 + sum(De[A, B])
games <- replicate(2000, list(sample(S, 6), sample(S, 6)), simplify = FALSE)
cat("max |difference in eta| over 2000 random 6v6 games:",
    max(sapply(games, function(g) abs(eta(beta, Theta, Delta, g[[1]], g[[2]]) - eta(beta2, Theta2, Delta2, g[[1]], g[[2]])))), "\n")

# naive marginal value of candidate c for partial team P against known opposing species B
naive <- function(b, Th, De, c, P, B) b[c] + sum(Th[c, P]) + sum(De[c, B])
# completion average: finish both rosters at random, average the full 6v6 log-odds
completed <- function(b, Th, De, c, P, B, fills) mean(sapply(fills, function(f) {
  own <- c(P, c, head(setdiff(f$own, c(P, c)), 5 - length(P)))
  opp <- c(B, head(setdiff(f$opp, B), 6 - length(B)))
  eta(b, Th, De, own, opp)
}))
fills <- replicate(300, list(own = sample(S), opp = sample(S)), simplify = FALSE)
for (k in c(2, 5)) for (m in c(3, 6)) {
  P <- 1:k; B <- sample(S, m); cand <- setdiff(1:S, P)
  n1 <- sapply(cand, naive, b = beta, Th = Theta, De = Delta, P = P, B = B)
  n2 <- sapply(cand, naive, b = beta2, Th = Theta2, De = Delta2, P = P, B = B)
  c1 <- sapply(cand, completed, b = beta, Th = Theta, De = Delta, P = P, B = B, fills = fills)
  c2 <- sapply(cand, completed, b = beta2, Th = Theta2, De = Delta2, P = P, B = B, fills = fills)
  ctr <- function(x) x - mean(x)
  cat(sprintf("team of %d, %d known opponents: naive ranking correlation between the two parameter sets %.2f (max change %.2f); completion average %.2f (max change %.1e)\n",
              k, m, cor(n1, n2, method = "spearman"), max(abs(ctr(n1) - ctr(n2))), cor(c1, c2, method = "spearman"), max(abs(ctr(c1) - ctr(c2)))))
}
