bt_nullspace <- function(C, tolerance = 1e-10) {
  e <- eigen(crossprod(C), symmetric = TRUE)
  e$vectors[, e$values <= tolerance * max(e$values), drop = FALSE]
}

bt_basis <- function(species) {
  S <- length(species)
  ij <- utils::combn(seq_len(S), 2L)
  P <- ncol(ij)
  within_C <- cross_C <- matrix(0, S, P)
  within_C[cbind(ij[1L, ], seq_len(P))] <- 1
  within_C[cbind(ij[2L, ], seq_len(P))] <- 1
  cross_C[cbind(ij[1L, ], seq_len(P))] <- 1
  cross_C[cbind(ij[2L, ], seq_len(P))] <- -1
  H <- list(main = bt_nullspace(matrix(1, 1L, S)),
            within = bt_nullspace(within_C), cross = bt_nullspace(cross_C))
  si <- species[ij[1L, ]]; sj <- species[ij[2L, ]]
  features <- rbind(
    data.frame(feature = paste0("beta[", species, "]"), block = "main",
               species_i = species, species_j = NA_character_),
    data.frame(feature = paste0("theta[", si, ",", sj, "]"), block = "within",
               species_i = si, species_j = sj),
    data.frame(feature = paste0("delta[", si, ",", sj, "]"), block = "cross",
               species_i = si, species_j = sj))
  coord_block <- rep(names(H), vapply(H, ncol, 1L))
  T <- matrix(0, nrow(features), length(coord_block), dimnames = list(features$feature, NULL))
  for (block in names(H)) T[features$block == block, coord_block == block] <- H[[block]]
  list(species = species, pairs = ij, features = features, T = T, coord_block = coord_block)
}

bt_design <- function(data, basis) {
  side <- function(s) {
    roster <- as.matrix(data[, paste0(s, 1:6)])
    M <- matrix(0, nrow(roster), length(basis$species))
    M[cbind(rep(seq_len(nrow(roster)), 6L), match(roster, basis$species))] <- 1
    M
  }
  A <- side("A"); B <- side("B")
  i <- basis$pairs[1L, ]; j <- basis$pairs[2L, ]
  D <- cbind(A - B,
             A[, i, drop = FALSE] * A[, j, drop = FALSE] - B[, i, drop = FALSE] * B[, j, drop = FALSE],
             A[, i, drop = FALSE] * B[, j, drop = FALSE] - A[, j, drop = FALSE] * B[, i, drop = FALSE])
  D %*% basis$T
}

bt_prepare <- function(data) {
  idx <- lapply(c(train = "train", valid = "valid", test = "test"), function(s) which(data$split == s))
  species <- sort(unique(as.character(unlist(
    data[idx$train, c(paste0("A", 1:6), paste0("B", 1:6))], use.names = FALSE))))
  basis <- bt_basis(species)
  X <- matrix(NA_real_, nrow(data), ncol(basis$T))
  X[idx$train, ] <- bt_design(data[idx$train, ], basis)
  X[idx$valid, ] <- bt_design(data[idx$valid, ], basis)
  list(data = data, indices = idx, basis = basis, X = X)
}

bt_log_loss <- function(y, eta) mean(pmax(eta, 0) - y * eta + log1p(exp(-abs(eta))))

bt_metrics <- function(y, eta) {
  p <- plogis(eta)
  c(log_loss = bt_log_loss(y, eta), brier = mean((p - y)^2), accuracy = mean((p >= 0.5) == y))
}

bt_fit <- function(prepared, method = c("firth", "ridge"),
                   penalties = c(main = 0, within = 0, cross = 0),
                   rows = prepared$indices$train, start = NULL, maxit = 2000L) {
  method <- match.arg(method)
  X <- prepared$X[rows, , drop = FALSE]; y <- prepared$data$y[rows]
  if (is.null(start)) start <- rep(0, ncol(X))
  if (method == "firth") {
    g <- unname(brglm2::brglmFit(x = X, y = y, start = start,
                                 family = binomial("logit"), intercept = FALSE,
                                 control = brglm2::brglmControl(type = "AS_mean", epsilon = 1e-10, maxit = maxit))$coefficients)
    eta <- drop(X %*% g)
    covariance <- chol2inv(chol(crossprod(X, X * plogis(eta) * plogis(-eta))))
  } else {
    rho <- unname(penalties[prepared$basis$coord_block])
    g <- optim(start,
               function(g) bt_log_loss(y, drop(X %*% g)) + sum(rho * g^2) / 2,
               function(g) drop(crossprod(X, plogis(drop(X %*% g)) - y)) / length(y) + rho * g,
               method = "BFGS", control = list(maxit = maxit, reltol = 1e-12))$par
    eta <- drop(X %*% g)
    covariance <- NULL
  }
  list(basis = prepared$basis, gamma = g, coefficients = drop(prepared$basis$T %*% g),
       method = method, covariance = covariance, metrics = bt_metrics(y, eta))
}

bt_predict <- function(fit, newdata, type = c("response", "link")) {
  eta <- drop(bt_design(newdata, fit$basis) %*% fit$gamma)
  if (match.arg(type) == "link") eta else plogis(eta)
}

bt_ci <- function(estimate, se) data.frame(estimate = estimate, std_error = se,
                                           lower_95 = estimate - qnorm(0.975) * se, upper_95 = estimate + qnorm(0.975) * se)

bt_se <- function(fit, L) if (fit$method == "firth") sqrt(drop(L %*% fit$covariance %*% L)) else NA_real_

bt_coefficients <- function(fit) {
  T <- fit$basis$T
  se <- if (fit$method == "firth") sqrt(rowSums((T %*% fit$covariance) * T)) else NA_real_
  cbind(fit$basis$features, bt_ci(fit$coefficients, se))
}

bt_contrast <- function(fit, rosters, weights) {
  L <- drop(crossprod(weights, bt_design(rosters, fit$basis)))
  bt_ci(sum(L * fit$gamma), bt_se(fit, L))
}

bt_score_difference <- function(fit, species_a, species_b) {
  T <- fit$basis$T
  L <- T[paste0("beta[", species_a, "]"), ] - T[paste0("beta[", species_b, "]"), ]
  cbind(species_a = species_a, species_b = species_b, bt_ci(sum(L * fit$gamma), bt_se(fit, L)))
}

bt_tune <- function(prepared, grid = expand.grid(main = 0.0001,
                                                 within = c(0.0001, 0.001, 0.01, 0.1),
                                                 cross = c(0.0001, 0.001, 0.01, 0.1))) {
  vi <- prepared$indices$valid
  fits <- vector("list", nrow(grid))
  results <- grid
  results$train_log_loss <- results$valid_log_loss <- results$valid_brier <- NA_real_
  start <- NULL
  for (k in seq_len(nrow(grid))) {
    fits[[k]] <- bt_fit(prepared, "ridge", penalties = unlist(grid[k, ]), start = start)
    start <- fits[[k]]$gamma
    m <- bt_metrics(prepared$data$y[vi], drop(prepared$X[vi, , drop = FALSE] %*% start))
    results$train_log_loss[k] <- fits[[k]]$metrics[["log_loss"]]
    results$valid_log_loss[k] <- m[["log_loss"]]
    results$valid_brier[k] <- m[["brier"]]
  }
  selected <- which.min(results$valid_log_loss)
  list(table = results, fit = fits[[selected]], selected_penalties = unlist(grid[selected, ]))
}

bt_run <- function(data, evaluate_test = FALSE, tune_prediction = TRUE,
                   grid = expand.grid(main = 0.0001,
                                      within = c(0.0001, 0.001, 0.01, 0.1),
                                      cross = c(0.0001, 0.001, 0.01, 0.1))) {
  prepared <- bt_prepare(data)
  effect_fit <- bt_fit(prepared, "firth")
  tuning <- if (tune_prediction) bt_tune(prepared, grid)
  vi <- prepared$indices$valid
  Xv <- prepared$X[vi, , drop = FALSE]
  out <- list(prepared = prepared, effect_fit = effect_fit, prediction = tuning,
              validation_predictions = data.frame(battle_id = data$battle_id[vi], y = data$y[vi],
                                                  firth_probability = plogis(drop(Xv %*% effect_fit$gamma))))
  if (tune_prediction)
    out$validation_predictions$ridge_probability <- plogis(drop(Xv %*% tuning$fit$gamma))
  if (!evaluate_test) return(out)
  ti <- prepared$indices$test
  rows <- c(prepared$indices$train, vi)
  out$final_effect_fit <- bt_fit(prepared, "firth", rows = rows, start = effect_fit$gamma)
  if (tune_prediction) out$final_prediction_fit <- bt_fit(prepared, "ridge",
                                                          penalties = tuning$selected_penalties, rows = rows, start = tuning$fit$gamma)
  eta <- bt_predict(out$final_effect_fit, data[ti, ], type = "link")
  out$test_predictions <- data.frame(battle_id = data$battle_id[ti], y = data$y[ti],
                                     firth_probability = plogis(eta))
  out$test_metrics <- rbind(firth = bt_metrics(data$y[ti], eta))
  if (tune_prediction) {
    ridge_eta <- bt_predict(out$final_prediction_fit, data[ti, ], type = "link")
    out$test_predictions$ridge_probability <- plogis(ridge_eta)
    out$test_metrics <- rbind(out$test_metrics, ridge = bt_metrics(data$y[ti], ridge_eta))
  }
  out
}