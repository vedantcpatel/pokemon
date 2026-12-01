# Section 7 helpers: the pair-term table, the heatmap, the picks figure and the numbers quoted in the text.
# Everything is read from data/paper/, which scripts/paper_outputs.R writes from the training fit
# (output/roster/*.csv of roster.qmd, copied with a "roster_" prefix, and top_pair_terms.csv).
# check_application() stops the render if a claim made in the prose no longer holds for the data.

suppressPackageStartupMessages({ library(ggplot2) })

# The most common training sheet made only of species with their own strength (roster.qmd, chunk "example").
# roster.qmd prints it but does not save it to a CSV; it is the subtitle of roster_example_counter_picks.png.
rival_sheet <- c("Flutter Mane", "Incineroar", "Ogerpon-Hearthflame", "Raging Bolt", "Rillaboom", "Urshifu-Rapid-Strike")

app_read <- function(dir = "data/paper") {
  rd <- function(f) read.csv(file.path(dir, paste0(f, ".csv")), check.names = FALSE)
  a <- list(pen = rd("selected_penalties"), terms = rd("top_pair_terms"), partners = rd("roster_partners"),
            counters = rd("roster_counters"), usage = rd("species_usage"), field = rd("roster_example_teammates"),
            rival = rd("roster_example_counter_picks"), swaps = rd("roster_example_swaps"),
            sens = rd("completion_sensitivity"), summary = rd("roster_model_summary"), first = rd("roster_first_picks"))
  a$field$rank <- seq_len(nrow(a$field)); a$rival$rank <- seq_len(nrow(a$rival))
  a$core <- unlist(a$partners[which.max(a$partners$times_seen), c("species_i", "species_j")], use.names = FALSE)
  a$core_n <- max(a$partners$times_seen)
  a$rival_sheet <- rival_sheet
  a
}

# ---- formatting for the text ----
num <- function(x, d = 3) { s <- formatC(x, format = "f", digits = d); ifelse(x < 0, paste0("$", s, "$"), s) }
ci <- function(lo, hi, d = 3) paste(num(lo, d), "to", num(hi, d))
big <- function(x) formatC(x, format = "d", big.mark = ",")
pct <- function(x, d = 1) paste0(formatC(100 * x, format = "f", digits = d), "%")
tex_pen <- function(x) {                     # 0.003 -> $3 \times 10^{-3}$, 0.001 -> $10^{-3}$
  e <- floor(log10(x) + 1e-9); m <- round(x / 10^e, 2)
  if (m == 1) sprintf("$10^{%d}$", e) else sprintf("$%g \\times 10^{%d}$", m, e)
}
pen <- function(a, block) a$pen$penalty[a$pen$block == block]
prior_sd <- function(a, block) 1 / sqrt(a$summary$train_games * pen(a, block))   # c_k ~ N(0, 1/(n rho_k)), @sec-model-uncertainty
ordinal <- function(k) c("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth",
                         "tenth", "eleventh", "twelfth", "thirteenth", "fourteenth", "fifteenth")[k]
and_list <- function(x) if (length(x) < 3) paste(x, collapse = " and ") else
  paste0(paste(head(x, -1), collapse = ", "), " and ", tail(x, 1))

# A pick in words: "Ursaluna (0.141, 90% interval 0.092 to 0.190; probability 0.53 of being among the best five)"
pick_text <- function(d, k, first = FALSE) {
  r <- d[k, ]
  if (first) sprintf("%s (%s, 90%% interval %s; probability %s of being among the best five)", r$species, num(r$score),
                     ci(r$lower, r$upper), formatC(r$prob_top, format = "f", digits = 2))
  else sprintf("%s (%s, %s; %s)", r$species, num(r$score), ci(r$lower, r$upper), formatC(r$prob_top, format = "f", digits = 2))
}

# A pair term oriented as `a` with or against `b` (matchup terms are stored once, with delta_ji = -delta_ij).
teammate_term <- function(a_tab, a, b) {
  p <- a_tab$partners
  r <- p[(p$species_i == a & p$species_j == b) | (p$species_i == b & p$species_j == a), ]
  if (nrow(r)) r else NULL
}
matchup_term <- function(a_tab, a, b) {
  r <- a_tab$counters[a_tab$counters$species_i == a & a_tab$counters$species_j == b, ]
  if (nrow(r)) return(r[, c("species_i", "species_j", "estimate", "lower", "upper", "times_seen")])
  r <- a_tab$counters[a_tab$counters$species_i == b & a_tab$counters$species_j == a, ]
  if (!nrow(r)) return(NULL)
  data.frame(species_i = a, species_j = b, estimate = -r$estimate, lower = -r$upper, upper = -r$lower, times_seen = r$times_seen)
}

# "Okidogi was sixth against the field" / "Glimmora was not among the fifteen best"
moved <- function(a, k) {
  s <- a$rival$species[k]; r <- a$field$rank[a$field$species == s]
  if (length(r)) paste(s, "was", ordinal(r)) else paste(s, "was not among the", nrow(a$field), "best")
}
# The completion check of @sec-discussion: uniform against usage-weighted completions.
sens_text <- function(a) {
  ex <- a$sens[a$sens$example != "first_picks", ]; fp <- a$sens[a$sens$example == "first_picks", ]
  same_top <- ex$top_pick_usage == ex$top_pick_uniform
  t5 <- unique(ex$top5_in_common)
  s1 <- paste0(if (all(same_top)) paste0("left the top pick unchanged, ", and_list(ex$top_pick_usage), ", and kept ")
               else "kept ", if (length(t5) == 1) paste(english(t5), "of the five best candidates in each")
               else paste(and_list(sapply(t5, english)), "of the five best candidates"))
  s2 <- sprintf("For a first pick onto an empty team, the two orders of all %s candidates had a rank correlation of %s, but only %s of the five best were the same%s",
                big(fp$candidates), formatC(fp$rank_correlation, format = "f", digits = 2), english(fp$top5_in_common),
                if (fp$top_pick_usage != fp$top_pick_uniform) ", and the best first pick changed" else "")
  paste0(s1, ". ", s2)
}
english <- function(k) c("none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")[k + 1]
# rank agreement of the log-odds value and the mean win probability of the finished games (@def-value)
scale_rho <- function(d) if ("gain" %in% names(d)) cor(d$gain, d$win_prob_change, method = "spearman") else cor(d$score, d$win_prob, method = "spearman")

# ---- the claims the prose of @sec-app-learned and @sec-app-examples makes about these numbers ----
check_application <- function(a) {
  parts <- c("strength", "synergy", "matchup")
  lead <- function(r) parts[which.max(unlist(r[parts]))]
  both <- merge(a$field, a$rival, by = "species")
  rival_terms <- do.call(rbind, lapply(a$rival_sheet, function(b) matchup_term(a, a$rival$species[1], b)))
  claims <- c(
    "the top pick against the field leads on its synergy part" = lead(a$field[1, ]) == "synergy",
    "the second pick against the field leads on its strength part" = lead(a$field[2, ]) == "strength",
    "the second pick's interval is more than twice as wide as the first's" =
      diff(unlist(a$field[2, c("lower", "upper")])) > 2 * diff(unlist(a$field[1, c("lower", "upper")])),
    "strength and synergy parts agree across the two contexts" =
      isTRUE(all.equal(both$strength.x, both$strength.y)) && isTRUE(all.equal(both$synergy.x, both$synergy.y)),
    "the top counter pick has a term against all six opposing species" = nrow(rival_terms) == 6,
    "those six terms are all positive" = all(rival_terms$estimate > 0),
    "none of their intervals excludes zero" = all(rival_terms$lower < 0 & rival_terms$upper > 0),
    "no selected penalty lies at an edge of its grid (grids of @sec-model-estimation)" =
      pen(a, "main") > 1e-4 && pen(a, "main") < 1e-2 && all(c(pen(a, "within"), pen(a, "cross")) > 1e-4 & c(pen(a, "within"), pen(a, "cross")) < 1e-1),
    "the two pair penalties are equal" = pen(a, "within") == pen(a, "cross"),
    "the largest teammate term is negative" = with(a$partners, estimate[which.max(abs(estimate))] < 0),
    "both of its species are among the six most used" =
      all(unlist(a$partners[which.max(abs(a$partners$estimate)), c("species_i", "species_j")]) %in% head(a$usage$species[order(-a$usage$training_slots)], 6)),
    "a matchup term in the table disagrees in sign with its raw win rate" =
      any(with(a$terms[a$terms$kind == "matchup", ][1:5, ], sign(estimate) != sign(raw_win_rate - 0.5))),
    "the common sheet contains the common pair" = all(a$core %in% a$rival_sheet),
    "the top pick's strength part is small (within 0.02 of a typical pick)" = abs(a$field$strength[1]) < 0.02,
    "the best change helps with probability above 0.99" = a$swaps$prob_better[1] > 0.99,
    "the top pick is the same under uniform completions in both examples" =
      all(with(a$sens[a$sens$example != "first_picks", ], top_pick_usage == top_pick_uniform)),
    "log-odds and probability orders are identical in both pick examples" =
      identical(order(-a$field$score), order(-a$field$win_prob)) && identical(order(-a$rival$score), order(-a$rival$win_prob)),
    "they agree to 1.00 over the first picks and to at least 0.95 over the swaps, with the same best swap" =
      round(scale_rho(a$first), 2) == 1 && scale_rho(a$swaps) >= 0.95 && which.max(a$swaps$gain) == which.max(a$swaps$win_prob_change),
    "the top counter pick's six terms sum to more than its matchup part" = sum(rival_terms$estimate) > a$rival$matchup[1])
  if (!all(claims)) stop("Section 7 text no longer matches data/paper: ", paste(names(claims)[!claims], collapse = "; "))
  invisible(TRUE)
}

# ---- @tbl-terms ----
terms_table <- function(a, n = 5) {
  row <- function(r) {
    pair <- if (r$kind == "teammate") paste(r$species_i, "+", r$species_j) else paste(r$species_i, "against", r$species_j)
    data.frame(Pair = pair, Term = num(r$estimate), `90% interval` = ci(r$lower, r$upper),
               `Training sheets` = big(r$sheets), `Raw win rate` = pct(r$raw_win_rate), check.names = FALSE)
  }
  block <- function(kind, label) {
    d <- a$terms[a$terms$kind == kind, ]; d <- head(d[order(-abs(d$estimate)), ], n)
    rbind(data.frame(Pair = label, Term = "", `90% interval` = "", `Training sheets` = "", `Raw win rate` = "", check.names = FALSE),
          do.call(rbind, lapply(seq_len(nrow(d)), function(i) row(d[i, ]))))
  }
  out <- rbind(block("teammate", "*Teammates*"), block("matchup", "*Matchups*"))
  knitr::kable(out, format = "pipe", row.names = FALSE, align = "lrcrr")
}

# ---- @fig-heatmap: teammate (A) and matchup (B) terms among the n most used species ----
heatmap_figure <- function(a, n = 20) {
  top <- head(a$usage$species[order(-a$usage$training_slots)], n)
  grid_of <- function(tab, antisym) {
    t2 <- tab[tab$species_i %in% top & tab$species_j %in% top, c("species_i", "species_j", "estimate")]
    flip <- data.frame(species_i = t2$species_j, species_j = t2$species_i, estimate = if (antisym) -t2$estimate else t2$estimate)
    full <- merge(expand.grid(species_i = top, species_j = top, stringsAsFactors = FALSE), rbind(t2, flip), all.x = TRUE)
    full
  }
  d <- rbind(cbind(panel = "A  Teammate terms", grid_of(a$partners, FALSE)),
             cbind(panel = "B  Matchup terms (row against column)", grid_of(a$counters, TRUE)))
  d$species_i <- factor(d$species_i, rev(top)); d$species_j <- factor(d$species_j, top)
  lim <- max(abs(d$estimate), na.rm = TRUE)
  ggplot(d, aes(species_j, species_i, fill = estimate)) +
    geom_tile(colour = "white", linewidth = 0.25) +
    scale_fill_gradient2(low = "#ec4647", mid = "#efefef", high = "#257de0", midpoint = 0, limits = c(-lim, lim),
                         na.value = "white", name = "Log-odds") +
    facet_wrap(~panel) +
    coord_fixed() +
    labs(x = NULL, y = NULL) +
    theme_paper(base_size = 8) +
    theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5), panel.grid = element_blank(),
          legend.position = "bottom", legend.key.height = grid::unit(0.12, "in"), legend.key.width = grid::unit(0.5, "in"))
}

# ---- @fig-picks: the best picks for the third slot, against the field (A) and against the rival sheet (B) ----
picks_figure <- function(a, n = 8) {
  prep <- function(d, label) {
    d <- head(d, n)
    d$y <- factor(paste(label, d$species, sep = "___"), rev(paste(label, d$species, sep = "___")))
    parts <- do.call(rbind, lapply(c("strength", "synergy", "matchup"), function(p)
      data.frame(panel = label, y = d$y, part = p, value = d[[p]])))
    list(parts = parts, total = data.frame(panel = label, y = d$y, score = d$score, lower = d$lower, upper = d$upper))
  }
  A <- prep(a$field, "A  Against the field"); B <- prep(a$rival, "B  Against the most common sheet")
  parts <- rbind(A$parts, B$parts); total <- rbind(A$total, B$total)
  parts$part <- factor(parts$part, c("strength", "synergy", "matchup"))
  ggplot() +
    geom_vline(xintercept = 0, colour = "grey60", linewidth = 0.3) +
    geom_col(data = parts, aes(value, y, fill = part), width = 0.62, colour = "white", linewidth = 0.3,
             position = position_stack(reverse = TRUE)) +
    geom_errorbarh(data = total, aes(xmin = lower, xmax = upper, y = y), height = 0, linewidth = 0.4, colour = "grey15") +
    geom_point(data = total, aes(score, y), size = 1.6, colour = "grey15") +
    scale_fill_manual(values = c(strength = "#257de0", synergy = "#f47230", matchup = "#00b894"), name = NULL) +
    scale_y_discrete(labels = function(x) sub("^.*___", "", x)) +
    facet_wrap(~panel, scales = "free_y") +
    labs(x = "Value relative to a typical pick (log-odds)", y = NULL) +
    theme_paper() +
    theme(legend.position = "bottom", panel.grid.major.y = element_blank())
}

# ---- the test games (paper_outputs.R --test): @tbl-prediction, @fig-calibration, @fig-blocks ----
test_read <- function(dir = "data/paper") {
  rd <- function(f) read.csv(file.path(dir, paste0(f, ".csv")), check.names = FALSE)
  list(metrics = rd("test_metrics"), diffs = rd("test_log_loss_differences"), bins = rd("test_calibration_bins"),
       slopes = rd("block_slopes"), loss = rd("block_log_loss"), seat = rd("first_player_rates"),
       players = rd("other_table_player_columns"))
}
tm <- function(t, model, col) t$metrics[[col]][t$metrics$model == model]
td <- function(t, model) t$diffs[t$diffs$compared_with == model, ]
tsl <- function(t, term, games = "test") t$slopes[t$slopes$games == games & t$slopes$term == term, ]
tll <- function(t, model, games = "test") t$loss$log_loss[t$loss$games == games & t$loss$model == model]
slope_text <- function(r, d = 2, label = TRUE) sprintf(if (label) "%s (90%% interval %s)" else "%s (%s)", num(r$estimate, d), ci(r$lower, r$upper, d))
players_in <- function(t, fmt) t$players$distinct_values[t$players$file == paste0(fmt, "/players.parquet") & t$players$column == "name"]
baselines <- c("side_rate", "species_win_rate", "bag_of_species", "strengths_only")

check_test <- function(t) {
  m <- t$metrics; b <- m[m$model %in% baselines, ]
  claims <- c(
    "the full model has the lowest test log-loss" = tm(t, "full_model", "log_loss") < min(b$log_loss),
    "the full model has the highest test accuracy" = tm(t, "full_model", "accuracy") > max(b$accuracy),
    "the full model's calibration slope is the closest to 1" =
      all(abs(tm(t, "full_model", "calibration_slope") - 1) < abs(b$calibration_slope - 1), na.rm = TRUE),
    "all three test block slopes are below 1 and above 0.5" =
      all(sapply(c("species strength", "teammate synergy", "matchups"), function(k) tsl(t, k)$estimate > 0.5 & tsl(t, k)$estimate < 1)),
    "the strength and matchup intervals exclude 1, the teammate interval does not" =
      tsl(t, "species strength")$upper < 1 && tsl(t, "matchups")$upper < 1 && tsl(t, "teammate synergy")$upper > 1,
    "each test slope is at least its validation slope" =
      all(sapply(c("species strength", "teammate synergy", "matchups"), function(k) tsl(t, k)$estimate >= tsl(t, k, "validation")$estimate)),
    "the teammate part lowers the test log-loss more than the matchup part" =
      tll(t, "strength + teammate parts") < tll(t, "strength + matchup parts"),
    "the first-player intercept's interval includes 0" =
      tsl(t, "first-player advantage")$lower < 0 && tsl(t, "first-player advantage")$upper > 0)
  if (!all(claims)) stop("Section 7 test-game text no longer matches data/paper: ", paste(names(claims)[!claims], collapse = "; "))
  invisible(TRUE)
}

prediction_table <- function(t) {
  lab <- c(side_rate = "Side rate", species_win_rate = "Species win rate", bag_of_species = "Bag of species",
           strengths_only = "Firth strengths only", full_model = "Strengths, teammates and matchups (this paper)")
  m <- t$metrics[match(names(lab), t$metrics$model), ]
  f <- function(x, d) formatC(x, format = "f", digits = d)
  out <- data.frame(Model = c("Coin flip", lab), `Log-loss` = c(f(log(2), 4), f(m$log_loss, 4)),
                    `Brier score` = c(f(0.25, 4), f(m$brier, 4)), Accuracy = c("--", pct(m$accuracy)),
                    `Calibration slope` = c("--", ifelse(is.na(m$calibration_slope), "--", f(m$calibration_slope, 2))),
                    check.names = FALSE)
  knitr::kable(out, format = "pipe", row.names = FALSE, align = "lrrrr")
}

calibration_figure <- function(t) {
  d <- t$bins[t$bins$model %in% c("strengths_only", "full_model"), ]
  d$model <- factor(ifelse(d$model == "full_model", "Strengths, teammates and matchups", "Firth strengths only"),
                    c("Firth strengths only", "Strengths, teammates and matchups"))
  r <- range(c(d$mean_predicted, d$observed)); r <- c(floor(20 * r[1]) / 20, ceiling(20 * r[2]) / 20)
  ggplot(d, aes(mean_predicted, observed, colour = model)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey55", linewidth = 0.3) +
    geom_line(linewidth = 0.5) + geom_point(size = 1.6) +
    scale_colour_manual(values = c(`Firth strengths only` = "#f47230", `Strengths, teammates and matchups` = "#257de0"), name = NULL) +
    scale_x_continuous(labels = function(x) paste0(round(100 * x), "%")) +
    scale_y_continuous(labels = function(x) paste0(round(100 * x), "%")) +
    coord_equal(xlim = r, ylim = r) +
    labs(x = "Predicted probability that the first player wins (mean of bin)", y = "Share of games won by the first player") +
    theme_paper() + theme(legend.position = c(0.33, 0.9))
}

blocks_figure <- function(t) {
  terms <- c(`species strength` = "Strengths", `teammate synergy` = "Teammate terms", matchups = "Matchup terms")
  s <- t$slopes[t$slopes$games == "test" & t$slopes$term %in% names(terms), ]
  s <- data.frame(panel = "A  Calibration slope of each block", y = factor(terms[s$term], rev(terms)),
                  x = s$estimate, lo = s$lower, hi = s$upper)
  models <- c(`strength part` = "Strength part", `strength + teammate parts` = "+ teammate part",
              `strength + matchup parts` = "+ matchup part", `all three parts` = "All three parts")
  l <- t$loss[t$loss$games == "test" & t$loss$model %in% names(models), ]
  l <- data.frame(panel = "B  Test log-loss", y = factor(models[l$model], rev(models)), x = l$log_loss, lo = NA, hi = NA)
  ggplot(rbind(s, l), aes(x, y)) +
    geom_vline(data = data.frame(panel = "A  Calibration slope of each block", x = 1), aes(xintercept = x),
               linetype = "dashed", colour = "grey55", linewidth = 0.3) +
    geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0, linewidth = 0.4, colour = "#257de0", na.rm = TRUE) +
    geom_point(size = 1.8, colour = "#257de0") +
    facet_wrap(~panel, scales = "free") +
    labs(x = NULL, y = NULL) +
    theme_paper()
}
