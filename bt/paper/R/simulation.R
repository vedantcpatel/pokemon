# Summaries of the simulation study (Section 6) and of the numerical checks, read from data/.
# The main scenarios (strong_tuned, weak_tuned, null_tuned) use the 5 x 7 x 7 penalty grid of Section 4.4;
# "strong_coarse_tuned" refits the strong scenario's games with the earlier 4 x 4 grid for the pair blocks (and the same
# five strength penalties), to show what a pair grid that is too coarse does.
# data/simulation/<scenario>/ is written by checks/simulation/collect.R from the outputs of
# code/roster/checks (run_scenario.sh, truth_test_csv.R, team_rating_test.R, seed_test.R).

suppressPackageStartupMessages({ library(ggplot2) })
# small numbers in words; also defined in R/application.R, which the supplement does not source
if (!exists("english")) english <- function(k) c("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")[k + 1]

# `main_scen` and `extra` can name the earlier runs with the strength penalty fixed at 1e-4 (strong_fine, weak_fine,
# null_fine and strong), which Section 6 compares with the paper's runs.
simulation_summary <- function(dir, main_scen = c("strong_tuned", "weak_tuned", "null_tuned"), extra = "strong_coarse_tuned") {
  scen <- c(main_scen, extra)
  rd <- function(s, f) read.csv(file.path(dir, s, f))
  truth <- lapply(setNames(scen, scen), rd, f = "truth_results.csv")
  loss <- lapply(setNames(scen, scen), rd, f = "block_log_loss.csv")
  slopes <- lapply(setNames(scen, scen), rd, f = "block_slopes.csv")
  msum <- lapply(setNames(scen, scen), rd, f = "model_summary.csv")
  built <- lapply(setNames(scen, scen), rd, f = "built_teams.csv")
  random <- lapply(setNames(scen, scen), rd, f = "random_sheets.csv")
  seed <- rd(main_scen[2], "seed.csv")
  table <- do.call(rbind, lapply(scen, function(s) {
    t <- truth[[s]]; l <- loss[[s]]; b <- built[[s]]
    data.frame(scenario = s,
               loss_strength = l$valid_log_loss[l$model == "species strength"],
               loss_all = l$valid_log_loss[l$model == "all three"],
               rho_tool = mean(t$spearman), rho_strength = mean(t$spearman_strength_only),
               coverage = mean(t$coverage),
               regret_tool = mean(t$regret_tool), regret_strength = mean(t$regret_strength_only),
               top5 = mean(t$top5_overlap),
               built_pred = mean(b$win_prob), built_true = mean(b$true_win_prob),
               built_cover = mean(b$true_win_prob >= b$lower & b$true_win_prob <= b$upper),
               random_pred = random[[s]]$mean_predicted, random_true = random[[s]]$mean_true,
               random_cor = random[[s]]$correlation, random_cover = random[[s]]$coverage,
               pen_main = msum[[s]]$penalty_main, pen_within = msum[[s]]$penalty_within, pen_cross = msum[[s]]$penalty_cross)
  }))
  by_k <- do.call(rbind, lapply(scen, function(s) {
    t <- truth[[s]]
    do.call(rbind, lapply(split(t, t$k), function(x)
      data.frame(scenario = s, k = x$k[1], n = nrow(x), coverage = mean(x$coverage),
                 regret_tool = mean(x$regret_tool), regret_strength = mean(x$regret_strength_only))))
  }))
  slope_tab <- do.call(rbind, lapply(scen, function(s) cbind(scenario = s, slopes[[s]])))
  uc <- read.csv(file.path(dirname(dir), "checks", "uniform_completion.csv"))
  S <- 70; p <- 2; m <- 3
  kappa <- c(beta = (S - 6) / (S - p - 1), theta = (S - 6) * (S - 7) / ((S - p - 1) * (S - p - 2)),
             delta = (S - 6)^2 / ((S - p - 1) * (S - m)))
  main <- table[table$scenario %in% main_scen, ]
  pct <- function(x) paste0(round(100 * x), "%")
  list(table = table, by_k = by_k, slopes = slope_tab, seed = seed, S = S, kappa_example = kappa,
       uniform_check_err = max(uc$max_error), uniform_check = uc,
       cov_range = paste0(pct(min(main$coverage)), " to ", pct(max(main$coverage))),
       n_situations = nrow(truth[[main_scen[1]]]))
}

simulation_figure <- function(sim) {
  d <- sim$by_k[sim$by_k$scenario %in% c("strong_tuned", "weak_tuned", "null_tuned"), ]
  d$scenario <- factor(d$scenario, c("strong_tuned", "weak_tuned", "null_tuned"),
                       c("Strong pair effects", "Weak pair effects", "No pair effects"))
  a <- data.frame(panel = "A  Coverage of 90% intervals", k = d$k, y = d$coverage, what = "Tool", scenario = d$scenario)
  b <- rbind(data.frame(panel = "B  Log-odds lost by the top pick", k = d$k, y = d$regret_tool, what = "Tool", scenario = d$scenario),
             data.frame(panel = "B  Log-odds lost by the top pick", k = d$k, y = d$regret_strength, what = "Ranking by strength", scenario = d$scenario))
  long <- rbind(a, b)
  ref <- data.frame(panel = "A  Coverage of 90% intervals", y = 0.9)
  ggplot(long, aes(k, y, colour = scenario, linetype = what)) +
    geom_hline(data = ref, aes(yintercept = y), colour = "grey60", linetype = "dotted") +
    geom_line() + geom_point(size = 1.2) +
    facet_wrap(~panel, scales = "free_y") +
    scale_colour_manual(values = c("#1b6ca8", "#d1495b", "#66a182"), name = NULL) +
    scale_linetype_manual(values = c(Tool = "solid", `Ranking by strength` = "dashed"), name = NULL) +
    scale_x_continuous(breaks = 0:5) +
    labs(x = "Known teammates", y = NULL) +
    theme_paper() + theme(legend.position = "bottom", legend.box = "vertical")
}

# ---- replicated simulation (Section 6): every set of games screened, tuned, fitted and evaluated from scratch ----
# data/simulation/replicates/ is written by simulation/replicates/collect_replicates.R. Scenarios: strong, weak, null
# (paper's grid) and strongcoarse (the strong scenario's games refitted with the coarser pair grid).
replicate_summary <- function(dir = "data/simulation/replicates") {
  fits <- read.csv(file.path(dir, "fits.csv")); sits <- read.csv(file.path(dir, "situations.csv"))
  rho_s <- aggregate(spearman_strength_only ~ scenario + replicate, sits, mean)
  fits <- merge(fits, rho_s, by = c("scenario", "replicate"))
  cols <- c("coverage", "covered_top", "optimism_top", "regret_tool", "regret_strength_only", "spearman", "spearman_strength_only",
            "top_is_true_best", "top_same_as_strength", "built_pred", "built_true", "slope_strength", "slope_teammates",
            "slope_matchups", "rms_resid_constrained", "sd_true_eta", "loss_strength", "loss_all")
  stat <- do.call(rbind, lapply(split(fits, fits$scenario), function(f) {
    m <- sapply(cols, function(k) mean(f[[k]])); se <- sapply(cols, function(k) sd(f[[k]]) / sqrt(nrow(f)))
    data.frame(scenario = f$scenario[1], R = nrow(f), t(m), t(setNames(se, paste0(cols, "_se"))),
               planted_with_term = { n <- c(f$planted_teammate, f$planted_matchup); k <- c(f$planted_teammate_with_term, f$planted_matchup_with_term)
                                     if (any(n > 0)) min(k[n > 0] / n[n > 0]) else NA_real_ },
               planted_matchup = max(f$planted_matchup),
               pen_within = paste(sort(unique(f$penalty_within)), collapse = ", "), pen_cross = paste(sort(unique(f$penalty_cross)), collapse = ", "),
               pen_main = paste(sort(unique(f$penalty_main)), collapse = ", "),
               pen_within_mode = as.numeric(names(which.max(table(f$penalty_within)))),
               pen_cross_mode = as.numeric(names(which.max(table(f$penalty_cross)))),
               pen_within_n_mode = max(table(f$penalty_within)), pen_cross_n_mode = max(table(f$penalty_cross)),
               coverage_min = min(f$coverage), coverage_max = max(f$coverage),
               slope_pairs_min = min(f$slope_teammates, f$slope_matchups), slope_pairs_max = max(f$slope_teammates, f$slope_matchups),
               situations = nrow(sits[sits$scenario == f$scenario[1], ]), check.names = FALSE)
  }))
  by_k <- do.call(rbind, lapply(split(sits, list(sits$scenario, sits$k), drop = TRUE), function(x)
    data.frame(scenario = x$scenario[1], k = x$k[1], n = nrow(x), coverage = mean(x$coverage), covered_top = mean(x$covered_top),
               regret_tool = mean(x$regret_tool), regret_strength = mean(x$regret_strength_only))))
  list(fits = fits, table = stat, by_k = by_k[order(by_k$scenario, by_k$k), ], sits = sits)
}
# "0.93 (0.01)": mean over the sets of games and its Monte Carlo standard error, SD / sqrt(R); a standard error that
# rounds to zero at d decimals is shown as "<0.005" (d = 2) or "<0.0005" (d = 3)
rep_val <- function(rs, scen, col, d = 2) {
  r <- rs$table[rs$table$scenario == scen, ]
  m <- r[[col]]; se <- r[[paste0(col, "_se")]]
  f <- function(x) { s <- formatC(x, format = "f", digits = d); ifelse(x < 0, paste0("$", s, "$"), s) }
  se_txt <- if (round(se, d) == 0) paste0("<", formatC(0.5 * 10^-d, format = "f", digits = d + 1)) else formatC(se, format = "f", digits = d)
  sprintf("%s (%s)", f(m), se_txt)
}
# the selected penalty most often chosen in scenario s, listing every value tied for most often: "0.001 (3 of 6)" or
# "1e-04, 3e-04 and 0.001 (2 of 6 each)"
rep_pen_cell <- function(rs, s, col) {
  f <- rs$fits[rs$fits$scenario == s, col]; tab <- table(f); top <- tab[tab == max(tab)]
  vals <- formatC(sort(as.numeric(names(top))), format = "fg")
  if (length(top) == 1) sprintf("%s (%d of %d)", vals, max(tab), length(f))
  else sprintf("%s (%d of %d each)", paste(paste(head(vals, -1), collapse = ", "), "and", tail(vals, 1)), max(tab), length(f))
}
# the top pick's interval: inside, wholly below the true value (truth above the upper end) or wholly above it.
# The interval is the estimate plus quantiles of zero-mean normal draws, so the estimate lies inside it and the sign of
# the error (optimism) gives the side of a miss.
rep_miss <- function(rs) {
  x <- rs$sits; x$side <- ifelse(x$covered_top == 1, "inside", ifelse(x$optimism_top < 0, "below", "above"))
  per <- as.data.frame.matrix(table(paste(x$scenario, x$replicate), factor(x$side, c("inside", "below", "above"))))
  per$scenario <- sub(" .*$", "", rownames(per)); per$replicate <- as.integer(sub("^.* ", "", rownames(per)))
  tot <- aggregate(cbind(inside, below, above) ~ scenario, per, sum)
  list(per_fit = per[order(per$scenario, per$replicate), ], total = tot)
}
rep_miss_text <- function(rs) {
  m <- rep_miss(rs); t <- function(s) m$total[m$total$scenario == s, ]; p <- m$per_fit[m$per_fit$scenario == "strong", ]
  st <- t("strong"); n <- st$inside + st$below + st$above
  sprintf("In the strong world the top pick's interval lay wholly below its true value in %d of the %d situations and wholly above it in %d, and misses below outnumbered misses above in %s of the six sets of games (Supplementary Section S3); with weak pair effects the counts were %d and %d, and with none %d and %d.",
          st$below, n, st$above, english(sum(p$below > p$above)), t("weak")$below, t("weak")$above, t("null")$below, t("null")$above)
}
rep_num <- function(rs, scen, col, d = 2) { x <- rs$table[rs$table$scenario == scen, col]
  s <- formatC(x, format = "f", digits = d); ifelse(x < 0, paste0("$", s, "$"), s) }

replicate_figure <- function(rs) {
  d <- rs$by_k[rs$by_k$scenario %in% c("strong", "weak", "null"), ]
  d$scenario <- factor(d$scenario, c("strong", "weak", "null"), c("Strong pair effects", "Weak pair effects", "No pair effects"))
  a <- rbind(data.frame(panel = "A  Coverage of 90% intervals", k = d$k, y = d$coverage, what = "A: all candidates; B: tool", scenario = d$scenario),
             data.frame(panel = "A  Coverage of 90% intervals", k = d$k, y = d$covered_top, what = "A: top pick; B: ranking by strength", scenario = d$scenario))
  b <- rbind(data.frame(panel = "B  Log-odds lost by the top pick", k = d$k, y = d$regret_tool, what = "A: all candidates; B: tool", scenario = d$scenario),
             data.frame(panel = "B  Log-odds lost by the top pick", k = d$k, y = d$regret_strength, what = "A: top pick; B: ranking by strength", scenario = d$scenario))
  ref <- data.frame(panel = "A  Coverage of 90% intervals", y = 0.9)
  ggplot(rbind(a, b), aes(k, y, colour = scenario, linetype = what, shape = what)) +
    geom_hline(data = ref, aes(yintercept = y), colour = "grey60", linetype = "dotted") +
    geom_line() + geom_point(size = 1.3) +
    facet_wrap(~panel, scales = "free_y") +
    scale_colour_manual(values = c("#1b6ca8", "#d1495b", "#66a182"), name = NULL) +
    scale_linetype_manual(values = c(`A: all candidates; B: tool` = "solid", `A: top pick; B: ranking by strength` = "dashed"), name = NULL) +
    scale_shape_manual(values = c(`A: all candidates; B: tool` = 16, `A: top pick; B: ranking by strength` = 1), name = NULL) +
    scale_x_continuous(breaks = 0:5) +
    labs(x = "Known teammates", y = NULL) +
    theme_paper() + theme(legend.position = "bottom", legend.box = "vertical")
}

# ---- text helpers for Section 6 ----
tex_pen1 <- function(x) { e <- floor(log10(x) + 1e-9); m <- round(x / 10^e, 2)
  if (m == 1) sprintf("$10^{%d}$", e) else sprintf("$%g \\times 10^{%d}$", m, e) }
# the penalty selected most often for scenario s, and in how many of its sets of games
rep_pen_text <- function(rs, s, col) {
  f <- rs$fits[rs$fits$scenario == s, col]; tab <- sort(table(f), decreasing = TRUE)
  v <- as.numeric(names(tab)[1]); n <- tab[[1]]
  if (n == length(f)) sprintf("%s in every set of games", tex_pen1(v))
  else sprintf("%s in %s of the %s sets of games", tex_pen1(v), english(n), english(length(f)))
}
# TRUE when every selected penalty of scenario s lies on the coarser grid (whose points the finer grid also contains)
rep_on_coarse_grid <- function(rs, s) {
  coarse <- c(1e-4, 1e-3, 1e-2, 1e-1); f <- rs$fits[rs$fits$scenario == s, ]
  all(sapply(c(f$penalty_within, f$penalty_cross), function(x) any(abs(x - coarse) < 1e-12)))
}
# Section 6: what the coarser pair grid selected on the strong scenario's sets of games, one clause per selection
coarse_text <- function(rs) {
  f <- rs$fits[rs$fits$scenario == "strongcoarse", ]; R <- nrow(f)
  n2 <- function(x) formatC(x, format = "f", digits = 2)
  rng <- function(x) if (n2(min(x)) == n2(max(x))) n2(min(x)) else paste(n2(min(x)), "to", n2(max(x)))
  grp <- split(f, paste(f$penalty_within, f$penalty_cross)); grp <- grp[order(-sapply(grp, nrow))]
  seen <- 0
  parts <- vapply(seq_along(grp), function(i) {
    x <- grp[[i]]; n <- nrow(x)
    who <- if (i == 1) sprintf("In %s of the %s sets of games", english(n), english(R))
           else if (seen + n == R && length(grp) == 2) sprintf("In the other %s", english(n))
           else sprintf("In %s", english(n))
    seen <<- seen + n
    pens <- if (x$penalty_within[1] == x$penalty_cross[1]) paste(tex_pen1(x$penalty_within[1]), "for both pair blocks")
            else paste(tex_pen1(x$penalty_within[1]), "for the teammate block and", tex_pen1(x$penalty_cross[1]), "for the matchup block")
    sprintf("%s it selected %s; there the intervals covered %s of the true values over all candidates and %s for the top pick, and the validation slopes were %s for the teammate terms and %s for the matchup terms.",
            who, pens, n2(mean(x$coverage)), n2(mean(x$covered_top)), rng(x$slope_teammates), rng(x$slope_matchups))
  }, character(1))
  paste(parts, collapse = " ")
}
# TRUE when, in every coarse fit, each pair block's validation slope is above 1.1 exactly when its penalty is above the
# finer grid's choice on the same games, and below 1 exactly when its penalty is below it
coarse_slopes_track_penalty <- function(rs) {
  f <- rs$fits[rs$fits$scenario == "strongcoarse", ]; g <- rs$fits[rs$fits$scenario == "strong", ]
  m <- merge(f, g, by = "replicate", suffixes = c("", "_fine"))
  ok <- function(pen, pen_fine, slope) all((slope > 1.1) == (pen > pen_fine + 1e-12) & (slope < 1) == (pen < pen_fine - 1e-12))
  nrow(m) > 0 && ok(m$penalty_within, m$penalty_within_fine, m$slope_teammates) && ok(m$penalty_cross, m$penalty_cross_fine, m$slope_matchups)
}
# Section 6: the top pick's optimism (estimated minus true value) in the three scenarios, as one sentence
opt_text <- function(rs) {
  sc <- c(strong = "with strong pair effects", weak = "with weak ones", null = "with none")
  cl <- vapply(names(sc), function(s) {
    m <- rs$table$optimism_top[rs$table$scenario == s]; se <- rs$table$optimism_top_se[rs$table$scenario == s]
    sprintf("%s %s by %s (%s) %s", if (m < 0) "below" else "above", if (s == "strong") "its true value" else "it", formatC(abs(m), format = "f", digits = 3),
            formatC(se, format = "f", digits = 3), sc[[s]])
  }, character(1))
  paste0("On average the top pick's estimated value was ", cl[1], ", ", cl[2], " and ", cl[3], ".")
}
opt_sign <- function(rs, s) sign(rs$table$optimism_top[rs$table$scenario == s])
# Section 6: every penalty value selected for scenario s, most frequent first ("3e-4 in four sets of games and 1e-4 in two")
rep_pen_list <- function(rs, s, col) {
  f <- rs$fits[rs$fits$scenario == s, col]; tab <- sort(table(f), decreasing = TRUE)
  if (length(tab) == 1) return(sprintf("%s in every set of games", tex_pen1(as.numeric(names(tab)))))
  parts <- sprintf("%s in %s", sapply(as.numeric(names(tab)), tex_pen1), sapply(as.integer(tab), english))
  parts[1] <- paste(parts[1], if (tab[[1]] == 1) "set of games" else "sets of games")
  if (length(parts) == 2) paste(parts, collapse = " and ") else paste0(paste(head(parts, -1), collapse = ", "), " and ", tail(parts, 1))
}
# Section 6: how many planted pairs received a term, with strong and with weak pair effects
planted_text <- function(rs) {
  f <- rs$fits
  one <- function(s, label) {
    x <- f[f$scenario == s, ]
    miss <- c(teammate = max(x$planted_teammate - x$planted_teammate_with_term), matchup = max(x$planted_matchup - x$planted_matchup_with_term))
    tot <- c(teammate = max(x$planted_teammate), matchup = max(x$planted_matchup))
    if (all(miss == 0)) return(paste("Every planted pair received a term in every set of games", label))
    k <- names(miss)[miss > 0]
    paste0("all but ", paste(sprintf("%s of the %s planted %s pairs", sapply(miss[k], english), tot[k], k), collapse = " and "), " did ", label)
  }
  paste0(one("strong", "with strong pair effects"), ", and ", one("weak", "with weak ones"))
}
# stops the render if a qualitative claim in the Section 6 prose no longer holds for the replicate results
check_replicates <- function(rs) {
  t <- function(s, col) rs$table[[col]][rs$table$scenario == s]
  claims <- c(
    "six sets of games per scenario" = all(rs$table$R == 6),
    "the tool's regret is below the strength ranking's with strong and with weak pair effects" =
      t("strong", "regret_tool") < t("strong", "regret_strength_only") && t("weak", "regret_tool") < t("weak", "regret_strength_only"),
    "the top pick is understated with strong pair effects and overstated with weak ones and with none" =
      t("strong", "optimism_top") < 0 && t("weak", "optimism_top") > 0 && t("null", "optimism_top") > 0,
    "with strong pair effects the top pick's interval covers less often than a typical candidate's" =
      t("strong", "covered_top") < t("strong", "coverage") - 0.1,
    "the coarser grid has lower coverage and higher regret than the finer grid" =
      t("strongcoarse", "coverage") < t("strong", "coverage") && t("strongcoarse", "regret_tool") > t("strong", "regret_tool"),
    "searched-for teams: underrated with strong effects and the coarser grid, overrated with weak and none" =
      t("strong", "built_pred") < t("strong", "built_true") && t("strongcoarse", "built_pred") < t("strongcoarse", "built_true") &&
      t("weak", "built_pred") > t("weak", "built_true") && t("null", "built_pred") > t("null", "built_true"),
    "the abstract's numbers: typical coverage 93% to 95%, top pick 74% with strong pair effects" =
      identical(round(100 * range(rs$table$coverage[rs$table$scenario %in% c("strong", "weak", "null")])), c(93, 95)) &&
      round(100 * t("strong", "covered_top")) == 74,
    "typical-candidate coverage above 0.90 in every set of games of the three main scenarios" =
      min(rs$fits$coverage[rs$fits$scenario %in% c("strong", "weak", "null")]) > 0.90,
    "the finer grid chose 3e-3 for both pair blocks in every strong set of games" =
      all(abs(rs$fits$penalty_within[rs$fits$scenario == "strong"] - 3e-3) < 1e-12 & abs(rs$fits$penalty_cross[rs$fits$scenario == "strong"] - 3e-3) < 1e-12))
  if (!all(claims)) stop("Section 6 claims that no longer hold: ", paste(names(claims)[!claims], collapse = "; "))
  invisible(TRUE)
}
# Section 6: in how many weak and null sets of games the selected pair penalties lie on the coarser grid
coarse_wn_text <- function(rs) {
  coarse <- c(1e-4, 1e-3, 1e-2, 1e-1); on <- function(x) any(abs(x - coarse) < 1e-12)
  k <- function(s) { f <- rs$fits[rs$fits$scenario == s, ]; c(sum(mapply(function(a, b) on(a) && on(b), f$penalty_within, f$penalty_cross)), nrow(f)) }
  w <- k("weak"); z <- k("null")
  say <- function(v) if (v[1] == v[2]) "every set of games" else sprintf("%s of the %s sets of games", english(v[1]), english(v[2]))
  sprintf("With weak pair effects %s and with none %s selected pair penalties that the coarser grid also contains; for those sets the coarser grid, whose points the finer grid includes, would have selected the same penalties.",
          say(w), say(z))
}
