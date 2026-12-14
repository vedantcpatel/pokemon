# Numerical checks of the paper's contributions (seed 11), first written on 2026-11-24 (R 4.3.3) for an explainer of the
# paper. appendix_checks.R sources this file and writes the values that the supplement quotes to
# ../data/checks/appendix_values.csv.
set.seed(11)
eta <- function(b, Th, De, A, B) sum(b[A]) - sum(b[B]) + (sum(Th[A, A]) - sum(Th[B, B])) / 2 + sum(De[A, B])
rand_params <- function(S) {
  b <- rnorm(S); Th <- matrix(rnorm(S * S), S); Th <- (Th + t(Th)) / 2; diag(Th) <- 0
  De <- matrix(rnorm(S * S), S); De <- (De - t(De)) / 2
  list(b = b, Th = Th, De = De)
}
S <- 12; p <- rand_params(S); one <- rep(1, S)
up <- upper.tri(diag(S))

# 1. aliased directions are orthogonal to zero-row-sum matrices: <Theta, U> = u' Theta 1, <Delta, V> = v' Delta 1
u <- rnorm(S); v <- rnorm(S)
U <- outer(u, u, "+"); V <- outer(v, v, "-")
cat("1. <Theta,U> - u'Theta1:", sum(p$Th[up] * U[up]) - sum(u * (p$Th %*% one)),
    "  <Delta,V> - v'Delta1:", sum(p$De[up] * V[up]) - sum(v * (p$De %*% one)), "\n")

# 2. moving any parameter set to the zero-row-sum representative: explicit u, v and the beta it implies
t_ <- as.vector(p$Th %*% one); Tt <- sum(t_); r <- as.vector(p$De %*% one)
u0 <- (-t_ + Tt / (2 * S - 2)) / (S - 2); v0 <- -r / S
Th2 <- p$Th + outer(u0, u0, "+"); diag(Th2) <- 0
De2 <- p$De + outer(v0, v0, "-")
b2 <- p$b - 5 * u0 - 6 * v0; b2 <- b2 - mean(b2)
games <- replicate(3000, list(sample(S, 6), sample(S, 6)), simplify = FALSE)
d <- sapply(games, function(g) eta(p$b, p$Th, p$De, g[[1]], g[[2]]) - eta(b2, Th2, De2, g[[1]], g[[2]]))
cat("2. row sums after the move: Theta", max(abs(Th2 %*% one)), " Delta", max(abs(De2 %*% one)),
    "  max change in 3000 six-v-six predictions", max(abs(d)), "\n")
cat("   beta moved by 5(t_i - T/(2S-2))/(S-2) + 6 r_i/S (before centring): max error",
    max(abs((p$b - 5 * u0 - 6 * v0) - (p$b + 5 * (t_ - Tt / (2 * S - 2)) / (S - 2) + 6 * r / S))), "\n")

# 3. Hodge split of a skew-symmetric Delta on the complete graph: gradient (r_i - r_j)/S plus a zero-row-sum part
G <- outer(r, r, "-") / S; C <- p$De - G
cat("3. cyclic part row sums", max(abs(C %*% one)), "  <gradient, cyclic> over ordered pairs", sum(G * C), "\n")
cyc3 <- matrix(0, 3, 3); cyc3[1, 2] <- cyc3[2, 3] <- cyc3[3, 1] <- 1; cyc3 <- cyc3 - t(cyc3)
cat("   rock-paper-scissors A>B>C>A has row sums", as.vector(cyc3 %*% rep(1, 3)), "\n")

# 4. uniform swap effect = beta_a - beta_b under zero row sums (exact enumeration, S = 9)
S9 <- 9; q <- rand_params(S9); o9 <- rep(1, S9)
tq <- as.vector(q$Th %*% o9); rq <- as.vector(q$De %*% o9)
uq <- (-tq + sum(tq) / (2 * S9 - 2)) / (S9 - 2); vq <- -rq / S9
q$Th <- q$Th + outer(uq, uq, "+"); diag(q$Th) <- 0; q$De <- q$De + outer(vq, vq, "-"); q$b <- q$b - 5 * uq - 6 * vq
a <- 1; bb <- 2
mates <- combn(setdiff(1:S9, c(a, bb)), 5, simplify = FALSE); opps <- combn(S9, 6, simplify = FALSE)
diffs <- unlist(lapply(mates, function(R) sapply(opps, function(B) eta(q$b, q$Th, q$De, c(a, R), B) - eta(q$b, q$Th, q$De, c(bb, R), B))))
cat("4. average swap effect", mean(diffs), " beta_a - beta_b", q$b[a] - q$b[bb], "  sd of individual swap effects", sd(diffs),
    " (", length(diffs), "team-opponent pairs )\n")

# 5. identified dimension: rank of the design over all six-v-six games for S = 8 is S(S-2)
S8 <- 8; teams <- combn(S8, 6, simplify = FALSE)
pairs_w <- which(upper.tri(diag(S8)), arr.ind = TRUE)
feat <- function(A, B) {
  x <- numeric(S8); x[A] <- 1; y <- numeric(S8); y[B] <- 1
  w <- apply(pairs_w, 1, function(ij) (x[ij[1]] * x[ij[2]]) - (y[ij[1]] * y[ij[2]]))
  cr <- apply(pairs_w, 1, function(ij) x[ij[1]] * y[ij[2]] - x[ij[2]] * y[ij[1]])
  c(x - y, w, cr)
}
X <- do.call(rbind, unlist(lapply(teams, function(A) lapply(teams, function(B) feat(A, B))), recursive = FALSE))
cat("5. raw parameters", ncol(X), " rank", qr(X)$rank, " S(S-2) =", S8 * (S8 - 2), "\n")

# 6. Gumbel keys: the first legal species in a random order is a draw proportional to usage among the legal ones
w <- c(5, 3, 2, 1, 1); w <- w / sum(w); legal <- matrix(TRUE, 5, 5); diag(legal) <- FALSE
legal[2, 3] <- legal[3, 2] <- FALSE                          # species 2 and 3 never share a team
known <- 2; M <- 200000
picks <- t(replicate(M, {
  ord <- order(-(log(w) - log(-log(runif(5)))))
  ok <- legal[known, ]; out <- integer(2)
  for (k in 1:2) { first <- ord[ok[ord]][1]; out[k] <- first; ok <- ok & legal[first, ] }
  out
}))
legal1 <- which(legal[known, ]); exact1 <- w[legal1] / sum(w[legal1])
cat("6. first open slot, team {2}: simulated", round(as.vector(table(factor(picks[, 1], legal1))) / M, 4),
    " exact w/sum(w) over legal", round(exact1, 4), "\n")
# second slot given first = 1: legal set shrinks to those legal with 2 and 1
sel <- picks[, 1] == 1; legal2 <- which(legal[known, ] & legal[1, ])
cat("   second slot given first = 1: simulated", round(as.vector(table(factor(picks[sel, 2], legal2))) / sum(sel), 4),
    " exact", round(w[legal2] / sum(w[legal2]), 4), "\n")

# 7. the strength / synergy / matchup split moves under the shift, the total does not
A <- 1:6; B <- 4:9                    # two overlapping sheets (complementary sheets make both pair parts vanish under zero row sums)
parts <- function(b, Th, De) c(strength = sum(b[A]) - sum(b[B]), synergy = (sum(Th[A, A]) - sum(Th[B, B])) / 2, matchup = sum(De[A, B]))
before <- parts(p$b, p$Th, p$De); after <- parts(b2 + mean(p$b - 5 * u0 - 6 * v0), Th2, De2)
cat("7. parts before", round(before, 3), " after", round(after, 3), " totals", round(sum(before), 6), round(sum(after), 6), "\n")
