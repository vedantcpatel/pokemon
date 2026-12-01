# Figures.  Blue favours "you" (team A, or the Pokémon on the page); orange favours the other side.
# "Points" are log-odds converted to win probability near an even game (lo_to_pts): 0.1 log-odds is about 2.5 points.

div_fill <- function(limit, name) scale_fill_gradient2(low = ORANGE, mid = "white", high = BLUE, midpoint = 0,
                                                       limits = c(-limit, limit), oob = scales::squish, name = name, na.value = "grey95")
sign_fill <- function() scale_fill_manual(values = c(`TRUE` = BLUE, `FALSE` = ORANGE), guide = "none")
sign_colour <- function() scale_colour_manual(values = c(`TRUE` = BLUE, `FALSE` = ORANGE), guide = "none")
empty_plot <- function(msg) ggplot() + annotate("text", x = 0, y = 0, label = msg, colour = "grey40", size = 5) + theme_void()
pts <- function(x) 100 * lo_to_pts(x)

# ---- matchup

# The 36 species-against-species terms of the pairing. A grey cell has no term: the two met too rarely, or the
# cell is a mirror (the same Pokémon on both sides), which the skew-symmetric matchup terms give no term.
# The opponent's names are slanted, so that long names in narrow columns do not run into each other.
plot_pairings <- function(pr, team_a, team_b) {
  pr <- pr |> mutate(mirror = a == b,
                     a = factor(a, levels = rev(unique(team_a))), b = factor(b, levels = unique(team_b)),
                     edge = ifelse(in_model, pts(value), NA_real_),
                     label = ifelse(mirror, "=", ifelse(in_model, sprintf("%+.1f", edge), "·")))
  ggplot(pr, aes(b, a)) +
    geom_tile(aes(fill = edge), colour = "white", linewidth = 1.2) +
    geom_text(aes(label = label, colour = mirror), size = 3.6) +
    scale_colour_manual(values = c(`FALSE` = "black", `TRUE` = "grey45"), guide = "none") +
    div_fill(max(4, ceiling(max(abs(pr$edge), na.rm = TRUE))), "points for you") +
    scale_x_discrete(position = "top") + labs(x = NULL, y = NULL) +
    theme(panel.grid = element_blank(), legend.position = "bottom", legend.key.width = unit(1.6, "cm"), plot.margin = margin(5.5, 60, 5.5, 5.5),
          axis.text.y = element_text(size = 11, colour = "grey15"), axis.text.x = element_text(size = 10, colour = "grey15", angle = 45, hjust = 0, vjust = 0))
}

plot_contrib <- function(df, label_col, title = NULL, top = 12, sub = NULL, wrap = 40) {
  df <- df |> mutate(pts = pts(contribution)) |> filter(abs(contribution) > 1e-6) |>
    slice_max(abs(contribution), n = top, with_ties = FALSE) |>
    mutate(label = str_wrap(.data[[label_col]], wrap), label = forcats::fct_reorder(label, contribution))
  if (nrow(df) == 0) return(empty_plot("nothing to show"))
  ggplot(df, aes(pts, label, fill = pts > 0)) + geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") +
    sign_fill() + labs(x = "points for you", y = NULL, title = title, subtitle = sub) +
    theme(axis.text.y = element_text(lineheight = 0.85), plot.title = element_text(size = 12))
}

plot_ratings <- function(r) {
  r <- r |> mutate(side = ifelse(side == "A", "your team", "opponent"), pts = pts(rating),
                   pokemon = tidytext_reorder(pokemon, pts, side))
  ggplot(r, aes(pts, pokemon, fill = side)) + geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") +
    facet_wrap(~ factor(side, levels = c("your team", "opponent")), scales = "free_y") + scale_y_discrete(labels = function(x) sub("___.*$", "", x)) +
    scale_fill_manual(values = c(`your team` = BLUE, opponent = ORANGE), guide = "none") +
    labs(x = "points (0 = the average Pokémon in the model)", y = NULL)
}
tidytext_reorder <- function(x, by, within) forcats::fct_reorder(paste(x, within, sep = "___"), by)

# ---- build

# The best next picks: the total with its interval, then the three parts it is the sum of.
plot_picks <- function(p, n = 12) {
  parts <- c(score = "total, with its interval", strength = "its own strength", synergy = "with your teammates", matchup = "against their Pokémon")
  p <- p |> slice_max(score, n = n, with_ties = FALSE) |> mutate(species = forcats::fct_reorder(species, score))
  if (nrow(p) == 0) return(empty_plot("no Pokémon can legally join this team"))
  long <- p |> select(species, score, strength, synergy, matchup) |> pivot_longer(-species, names_to = "part") |>
    mutate(part = factor(parts[part], levels = parts), v = pts(value))
  rng <- p |> transmute(species, part = factor(parts[["score"]], levels = parts), lo = pts(lower), hi = pts(upper))
  ggplot(long, aes(v, species)) + geom_col(aes(fill = v > 0), width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") +
    geom_errorbarh(data = rng, aes(xmin = lo, xmax = hi, y = species), inherit.aes = FALSE, height = 0.25, colour = "grey20") +
    facet_wrap(~ part, nrow = 1) + sign_fill() +
    labs(x = "points of win probability at an even game (50%), relative to a typical pick", y = NULL) + theme(panel.spacing.x = unit(1, "lines"))
}

plot_built <- function(t) {
  t <- t |> mutate(lab = forcats::fct_reorder(str_wrap(added, 34), p))
  ggplot(t, aes(p, lab, colour = p > 0.5)) + geom_vline(xintercept = 0.5, colour = "grey40") +
    geom_errorbarh(aes(xmin = lo, xmax = hi), height = 0.25) + geom_point(size = 3.2) + sign_colour() +
    scale_x_continuous(labels = scales::percent) + labs(x = "win probability, with its interval", y = "Pokémon added") +
    theme(axis.text.y = element_text(lineheight = 0.85))
}

# ---- my team against the field

plot_threat_hist <- function(t, overall) {
  ggplot(t, aes(p, weight = games / sum(games))) + geom_histogram(binwidth = 0.02, boundary = 0.5, fill = BLUE, colour = "white") +
    geom_vline(xintercept = 0.5, colour = "grey40") + geom_vline(xintercept = overall, colour = ORANGE, linewidth = 1.1) +
    scale_x_continuous(labels = scales::percent) + scale_y_continuous(labels = scales::percent) +
    labs(x = "your win probability against a field team", y = "share of the field",
         subtitle = paste0("Orange line: your average against the field, ", pct(overall)))
}

plot_threat_mons <- function(m, overall, n = 10) {
  m <- bind_rows(slice_min(m, p, n = n, with_ties = FALSE), slice_max(m, p, n = n, with_ties = FALSE)) |> distinct() |>
    mutate(pokemon = forcats::fct_reorder(pokemon, p), d = 100 * (p - overall))
  ggplot(m, aes(d, pokemon, fill = d > 0)) + geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") + sign_fill() +
    labs(x = "points against teams with it, vs. your average", y = NULL)
}

plot_improve <- function(v, n = 15) {
  v <- v |> slice_max(gain, n = n, with_ties = FALSE) |>
    mutate(change = forcats::fct_reorder(str_trunc(paste0(out, " → ", `in`), 60), gain))
  if (nrow(v) == 0) return(empty_plot("no legal change to try"))
  ggplot(v, aes(100 * gain, change)) + geom_col(aes(fill = kind), width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") +
    geom_point(aes(x = 100 * worst_gain, shape = "in your worst tenth of matchups"), colour = "grey20", size = 2.5) +
    scale_fill_manual(values = c(swap = BLUE), guide = "none") +
    scale_shape_manual(values = 18, name = NULL) +
    labs(x = "change against the field (points)", y = NULL) + theme(legend.position = "bottom")
}

# ---- Pokémon page

# One Pokémon's largest pair terms in either direction, with their intervals. `label` is drawn beside each bar.
plot_pair_terms <- function(d, n, xlab, none) {
  d <- d |> filter(!is.na(pair_term))
  if (nrow(d) == 0) return(empty_plot(none))
  d <- bind_rows(slice_max(d, pair_term, n = n, with_ties = FALSE), slice_min(d, pair_term, n = n, with_ties = FALSE)) |> distinct() |>
    mutate(b = forcats::fct_reorder(b, pair_term), v = pts(pair_term), v_lo = pts(lo), v_hi = pts(hi))
  ggplot(d, aes(v, b, fill = v > 0)) + geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") + sign_fill() +
    geom_errorbarh(aes(xmin = v_lo, xmax = v_hi), height = 0.22, colour = "grey25") +
    geom_text(aes(x = ifelse(v > 0, pmin(v_lo, 0), pmax(v_hi, 0)), hjust = ifelse(v > 0, 1.08, -0.08), label = label), size = 3.2, colour = "grey30") +
    scale_x_continuous(expand = expansion(mult = 0.35)) + labs(x = xlab, y = NULL)
}

plot_teammates <- function(p, n = 8)
  plot_pair_terms(p |> mutate(label = paste0(pct(win_together, 0), " in ", scales::comma(together))), n,
                  "points beyond the two strengths", "no teammate terms: it shares too few teams with any one partner")

plot_matchups <- function(m, n = 8)
  plot_pair_terms(m |> mutate(label = paste0(pct(win_a, 0), " in ", scales::comma(meetings))), n,
                  "points beyond what the two teams' strengths predict", "not enough meetings")

plot_partners <- function(p, n = 15) {
  p <- p |> slice_max(together, n = 40, with_ties = FALSE) |> slice_max(lift, n = n, with_ties = FALSE) |>
    mutate(b = forcats::fct_reorder(b, lift))
  if (nrow(p) == 0) return(empty_plot("not enough data"))
  ggplot(p, aes(lift, b)) + geom_segment(aes(x = 1, xend = lift, yend = b), colour = "grey75", linewidth = 1) +
    geom_point(aes(size = share_of_a, colour = win_delta > 0)) + geom_vline(xintercept = 1, colour = "grey40") +
    scale_colour_manual(values = c(`TRUE` = BLUE, `FALSE` = ORANGE), labels = c(`TRUE` = "wins more with it", `FALSE` = "wins less with it"), name = NULL) +
    scale_size_continuous(labels = scales::percent, name = "share of its teams", range = c(2, 7)) +
    labs(x = "times more often together than chance (lift)", y = NULL)
}

# ---- meta

# Pair terms among the most used Pokémon. Teammate terms are symmetric; a matchup cell is the row's side.
plot_pair_heat <- function(d, order, kind) {
  d <- d |> filter(a %in% order, b %in% order) |> mutate(v = pts(pair_term)) |>
    complete(a = order, b = order) |> filter(a != b) |>
    mutate(a = factor(a, levels = rev(order)), b = factor(b, levels = order), lab = ifelse(is.na(v), "", ifelse(abs(v) < 0.5, "0", sprintf("%+.0f", v))))
  ggplot(d, aes(b, a, fill = v)) + geom_tile(colour = "white", linewidth = 0.6) + geom_text(aes(label = lab), size = 2.9) +
    div_fill(8, "points") + scale_x_discrete(position = "top") +
    labs(x = if (kind == "matchups") "against" else "with", y = NULL) +
    theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 90, hjust = 0, vjust = 0.5, size = 9))
}

# Which of many point labels to draw on a crowded chart: in order of priority, a label is kept if its box (its
# text, centred above the point, at an assumed plot size in pixels) overlaps no label already kept. The rest are
# left to the hover text. x and y are in the plot's own units (log10 for a log axis).
keep_labels <- function(x, y, label, priority, width_px = 700, height_px = 400, char_px = 6.6, line_px = 13) {
  px <- (x - min(x)) / max(diff(range(x)), 1e-9) * width_px
  py <- (y - min(y)) / max(diff(range(y)), 1e-9) * height_px
  half <- nchar(label) * char_px / 2
  kept <- logical(length(x)); box <- matrix(numeric(0), 0, 4)
  for (i in order(priority)) {
    b <- c(px[i] - half[i], px[i] + half[i], py[i] + 4, py[i] + 4 + line_px)
    if (!any(b[1] < box[, 2] & b[2] > box[, 1] & b[3] < box[, 4] & b[4] > box[, 3])) { kept[i] <- TRUE; box <- rbind(box, b) }
  }
  kept
}

# ---- about

# Ten equal-sized groups of games, so every point carries the same weight and is drawn the same size.
plot_calibration <- function(cal) {
  ggplot(cal, aes(predicted, observed)) + geom_abline(colour = "grey60") + geom_line(colour = BLUE) + geom_point(size = 2.8, colour = BLUE) +
    scale_x_continuous(labels = scales::percent) + scale_y_continuous(labels = scales::percent) +
    coord_equal() + labs(x = "predicted chance of winning", y = "share of those games won")
}

plot_slopes <- function(s, games = "validation") {
  s <- s |> filter(term != "first-player advantage") |> mutate(term = factor(term, levels = rev(term)))
  ggplot(s, aes(estimate, term)) + geom_vline(xintercept = c(0, 1), colour = c("grey40", BLUE), linetype = c("solid", "dashed")) +
    geom_errorbarh(aes(xmin = lower_95, xmax = upper_95), height = 0.2, colour = "grey25") + geom_point(size = 3.5, colour = BLUE) +
    labs(x = paste("slope on the", games, "games"), y = NULL)
}
