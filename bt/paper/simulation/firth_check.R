# DEC-3 evidence: on simulated games, compare the Firth (bias-reduced, otherwise unpenalized) full fit with the
# selected ridge fit and with the Firth strengths-only fit, on the validation games. Run from <scenario>/analysis.
source("model_ridge_only.R")
vi <- prepared$indices$valid
Dv <- bt_rows(prepared, vi); yv <- model_data$y[vi]
blocks <- bt_blocks(prepared$basis)
t0 <- Sys.time()
firth_full <- bt_fit(prepared, "firth", label = "Firth (full model)")
mins_full <- as.numeric(difftime(Sys.time(), t0, units = "mins"))
mb <- blocks["main"]; mb$main$cols <- seq_along(mb$main$cols)
so <- bt_firth(D_train[, mb$main$rows], mb, model_data$y[prepared$indices$train],
               rep(0, length(mb$main$cols)), label = "Firth (strengths only)")
eta <- list(
  `Firth, strengths only` = as.vector(Dv[, mb$main$rows] %*% (mb$main$H %*% so$gamma)),
  `Firth, all three blocks` = bt_eta(Dv, Tmat, firth_full$gamma),
  `Ridge, all three blocks (selected penalties)` = bt_eta(Dv, Tmat, tuning$fit$gamma))
slope <- function(e) unname(coef(glm(yv ~ e, family = binomial))[2])
# block calibration slopes as in roster.qmd: y ~ main + within + cross on the validation games
part <- function(gamma, b) { g_b <- gamma * 0; g_b[blocks[[b]]$cols] <- gamma[blocks[[b]]$cols]; bt_eta(Dv, Tmat, g_b) }
block_slopes <- function(gamma) {
  d <- data.frame(y = yv, main = part(gamma, "main"), within = part(gamma, "within"), cross = part(gamma, "cross"))
  coef(glm(y ~ main + within + cross, family = binomial, data = d))[c("within", "cross")]
}
bs_firth <- block_slopes(firth_full$gamma); bs_ridge <- block_slopes(tuning$fit$gamma)
res <- data.frame(model = names(eta),
                  valid_log_loss = sapply(eta, function(e) bt_log_loss(yv, e)),
                  calibration_slope = sapply(eta, slope),
                  slope_teammates = c(NA, bs_firth[1], bs_ridge[1]),
                  slope_matchups = c(NA, bs_firth[2], bs_ridge[2]),
                  row.names = NULL)
res$minutes_full_firth <- c(NA, mins_full, NA)
print(res, digits = 4)
write.csv(res, "firth_check.csv", row.names = FALSE)
