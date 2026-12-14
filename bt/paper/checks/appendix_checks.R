# Numbers quoted in the supplement (proofs and numerical checks). Run from this folder:  Rscript appendix_checks.R
# Writes ../data/checks/rank_check.csv and ../data/checks/appendix_values.csv.
#
# 1. Rank of the design over all games between six-member sheets, for S = 7 to 10: the raw design
#    (S strengths, S(S-1)/2 teammate pairs, S(S-1)/2 matchup pairs) and the design restricted to the
#    constrained space (1'beta = 0, Theta 1 = 0, Delta 1 = 0), which has dimension S(S-2).
# 2. Values from contributions_checks.R (seed 11): the uniform swap effect and the spread of individual
#    swap effects (S = 9), the Gumbel-key draws, and the strength/synergy/matchup split under the shift.
out_dir <- file.path("..", "data", "checks")
null_basis <- function(Ct) { q <- qr(Ct); qr.Q(q, complete = TRUE)[, seq_len(nrow(Ct)) > q$rank, drop = FALSE] }
rank_rows <- list()
for (S in 7:10) {
  teams <- combn(S, 6, simplify = FALSE)
  pw <- which(upper.tri(diag(S)), arr.ind = TRUE)
  X1 <- t(sapply(teams, function(A) { x <- numeric(S); x[A] <- 1; x }))           # sheets as 0/1 rows
  W1 <- X1[, pw[, 1]] * X1[, pw[, 2]]                                              # teammate-pair indicators
  idx <- expand.grid(a = seq_along(teams), b = seq_along(teams))
  Xa <- X1[idx$a, ]; Xb <- X1[idx$b, ]
  D <- cbind(Xa - Xb, W1[idx$a, ] - W1[idx$b, ],
             Xa[, pw[, 1]] * Xb[, pw[, 2]] - Xa[, pw[, 2]] * Xb[, pw[, 1]])
  # constrained space: each block's null space of its constraint matrix
  Cw <- matrix(0, nrow(pw), S); Cw[cbind(seq_len(nrow(pw)), pw[, 1])] <- 1; Cw[cbind(seq_len(nrow(pw)), pw[, 2])] <- 1
  Cc <- matrix(0, nrow(pw), S); Cc[cbind(seq_len(nrow(pw)), pw[, 1])] <- 1; Cc[cbind(seq_len(nrow(pw)), pw[, 2])] <- -1
  H <- list(null_basis(matrix(1, S, 1)), null_basis(Cw), null_basis(Cc))
  T <- matrix(0, ncol(D), sum(sapply(H, ncol)))
  r0 <- c(0, S, S + nrow(pw)); c0 <- c(0, cumsum(sapply(H, ncol)))
  for (k in 1:3) T[r0[k] + seq_len(nrow(H[[k]])), c0[k] + seq_len(ncol(H[[k]]))] <- H[[k]]
  rank_rows[[length(rank_rows) + 1]] <- data.frame(
    S = S, games = nrow(D), raw_parameters = ncol(D), raw_rank = qr(D)$rank, S_times_S_minus_2 = S * (S - 2),
    constrained_dimension = ncol(T), constrained_rank = qr(D %*% T)$rank)
  print(rank_rows[[length(rank_rows)]])
}
write.csv(do.call(rbind, rank_rows), file.path(out_dir, "rank_check.csv"), row.names = FALSE)

source("contributions_checks.R")                     # sets diffs, q, a, bb, picks, exact1, legal2, sel, before, after
vals <- c(swap_mean = mean(diffs), swap_beta_diff = q$b[a] - q$b[bb], swap_sd = sd(diffs), swap_n = length(diffs),
          gumbel_M = M,
          slot1_sim_1 = mean(picks[, 1] == 1), slot1_sim_4 = mean(picks[, 1] == 4), slot1_sim_5 = mean(picks[, 1] == 5),
          slot1_exact_1 = exact1[1], slot1_exact_4 = exact1[2], slot1_exact_5 = exact1[3],
          slot2_sim_4 = mean(picks[sel, 2] == 4), slot2_sim_5 = mean(picks[sel, 2] == 5),
          parts_before_strength = before[["strength"]], parts_before_synergy = before[["synergy"]], parts_before_matchup = before[["matchup"]],
          parts_after_strength = after[["strength"]], parts_after_synergy = after[["synergy"]], parts_after_matchup = after[["matchup"]],
          total_before = sum(before), total_after = sum(after))
write.csv(data.frame(name = names(vals), value = unname(vals)), file.path(out_dir, "appendix_values.csv"), row.names = FALSE)
print(vals)
