# Figures.  Blue favours "you" (team A, or the Pokémon on the page); orange favours the other side.

div_fill <- function(limit, name) scale_fill_gradient2(low = ORANGE, mid = "white", high = BLUE, midpoint = 0,
                                                       limits = c(-limit, limit), oob = scales::squish, name = name)
sign_fill <- function() scale_fill_manual(values = c(`TRUE` = BLUE, `FALSE` = ORANGE), guide = "none")
empty_plot <- function(msg) ggplot() + annotate("text", x = 0, y = 0, label = msg, colour = "grey40", size = 5) + theme_void()

# ---- matchup

plot_pairings <- function(pr, team_a, team_b) {
  wrap <- function(x) str_replace_all(x, "-", "-\n")
  pr <- pr |> mutate(a = factor(a, levels = rev(unique(team_a))), b = factor(wrap(b), levels = wrap(unique(team_b))),
                     edge = dealt - taken, label = sprintf("%d / %d", round(100 * dealt), round(100 * taken)))
  ggplot(pr, aes(b, a)) +
    geom_tile(aes(fill = edge), colour = "white", linewidth = 1.2) +
    geom_text(aes(label = label), size = 3.6) +
    geom_point(data = filter(pr, faster > 0), aes(x = as.numeric(b) + 0.38, y = as.numeric(a) + 0.32), shape = 24,
               fill = "grey20", colour = "grey20", size = 1.8) +
    geom_point(data = filter(pr, faster < 0), aes(x = as.numeric(b) + 0.38, y = as.numeric(a) + 0.32), shape = 25,
               fill = "white", colour = "grey20", size = 1.8) +
    div_fill(1.5, "dealt \u2212 taken (HP bars)") +
    scale_x_discrete(position = "top") + labs(x = NULL, y = NULL) +
    theme(panel.grid = element_blank(), legend.position = "bottom", legend.key.width = unit(1.6, "cm"),
          axis.text.y = element_text(size = 11, colour = "grey15"), axis.text.x = element_text(size = 9.5, colour = "grey15", lineheight = 0.9))
}

plot_contrib <- function(df, label_col, title = NULL, top = 12, sub = NULL) {
  df <- df |> mutate(pts = 100 * lo_to_pts(contribution)) |> filter(abs(contribution) > 1e-6) |>
    slice_max(abs(contribution), n = top, with_ties = FALSE) |>
    mutate(label = str_wrap(.data[[label_col]], 40), label = forcats::fct_reorder(label, contribution))
  if (nrow(df) == 0) return(empty_plot("nothing to show"))
  ggplot(df, aes(pts, label, fill = pts > 0)) + geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") +
    sign_fill() + labs(x = "points for you", y = NULL, title = title, subtitle = sub) +
    theme(axis.text.y = element_text(lineheight = 0.85), plot.title = element_text(size = 12))
}

plot_ratings <- function(r) {
  r <- r |> mutate(side = ifelse(side == "A", "your team", "opponent"), pts = 100 * lo_to_pts(rating),
                   pokemon = tidytext_reorder(pokemon, pts, side))
  ggplot(r, aes(pts, pokemon, fill = side)) + geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") +
    facet_wrap(~ factor(side, levels = c("your team", "opponent")), scales = "free_y") + scale_y_discrete(labels = function(x) sub("___.*$", "", x)) +
    scale_fill_manual(values = c(`your team` = BLUE, opponent = ORANGE), guide = "none") +
    labs(x = "points (0 = an average team slot)", y = NULL)
}
tidytext_reorder <- function(x, by, within) forcats::fct_reorder(paste(x, within, sep = "___"), by)

# ---- team preview

plot_bring <- function(m, side_code, title) {
  m <- m |> filter(side == side_code) |> mutate(pokemon = forcats::fct_reorder(pokemon, p_bring)) |>
    pivot_longer(c(p_bring, p_lead), names_to = "what", values_to = "p") |>
    mutate(what = ifelse(what == "p_bring", "brought", "leads"))
  ggplot(m, aes(p, pokemon, colour = what)) +
    geom_line(aes(group = pokemon), colour = "grey75", linewidth = 1) + geom_point(size = 3.5) +
    scale_x_continuous(labels = scales::percent, limits = c(0, 1)) +
    scale_colour_manual(values = c(brought = BLUE, leads = ORANGE), name = NULL) +
    labs(x = "predicted probability", y = NULL, title = title) + theme(legend.position = "bottom")
}

plot_lead_pairs_pred <- function(l, side_code, title, top = 8) {
  l <- l |> filter(side == side_code) |> slice_max(p, n = top, with_ties = FALSE) |> mutate(pair = forcats::fct_reorder(pair, p))
  ggplot(l, aes(p, pair)) + geom_col(fill = if (side_code == "A") BLUE else ORANGE, width = 0.65) +
    scale_x_continuous(labels = scales::percent) + labs(x = "predicted probability", y = NULL, title = title)
}

plot_lead_advice <- function(a) {
  a <- a |> mutate(pair = forcats::fct_reorder(pair, expected), ex = 100 * lo_to_pts(expected), wc = 100 * lo_to_pts(worst_case))
  ggplot(a, aes(y = pair)) +
    geom_segment(aes(x = wc, xend = ex, yend = pair), colour = "grey75", linewidth = 1) +
    geom_point(aes(x = wc), shape = 17, colour = ORANGE, size = 3) +
    geom_point(aes(x = ex), shape = 16, colour = BLUE, size = 3.5) +
    geom_vline(xintercept = 0, colour = "grey40") +
    labs(x = "points", y = NULL)
}

plot_lead_table <- function(t, top_b = 8) {
  keep_b <- t |> distinct(b, p_b) |> slice_max(p_b, n = top_b, with_ties = FALSE)
  ord_a <- t |> group_by(a) |> summarise(v = sum(value * p_b), .groups = "drop") |> arrange(v)
  t <- t |> filter(b %in% keep_b$b) |>
    mutate(a = factor(a, levels = ord_a$a), b_lab = paste0(str_replace(b, " \\+ ", " +\n"), " (", pct(p_b, 0), ")"),
           b_lab = forcats::fct_reorder(b_lab, -p_b), pts = 100 * lo_to_pts(value))
  ggplot(t, aes(b_lab, a, fill = pts)) + geom_tile(colour = "white", linewidth = 0.8) +
    geom_text(aes(label = sprintf("%+.0f", pts)), size = 3.3) + div_fill(8, "points") + scale_x_discrete(position = "top") +
    labs(x = NULL, y = NULL) +
    theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 90, hjust = 0, vjust = 0.5, size = 9, lineheight = 0.85), legend.position = "bottom",
          legend.key.width = unit(1.4, "cm"))
}

plot_backline <- function(b) {
  b <- b |> mutate(pts = 100 * lo_to_pts(pairing_value),
                   lab = sprintf("%s\n%+.0f%% HP \u00b7 outspeeds %.0f%%", pokemon, 100 * damage_edge, 100 * outspeeds),
                   lab = forcats::fct_reorder(lab, pairing_value))
  ggplot(b, aes(pts, lab, fill = pts > 0)) + geom_col(width = 0.6) + geom_vline(xintercept = 0, colour = "grey40") + sign_fill() +
    labs(x = "matchup into their likely four (points)", y = NULL) + theme(axis.text.y = element_text(lineheight = 0.9))
}

plot_lead_check <- function(ch) {
  ch <- ch |> mutate(group = factor(group, levels = rev(group)), pts = 100 * over, lo = 100 * (over - 1.645 * se), hi = 100 * (over + 1.645 * se))
  ggplot(ch, aes(pts, group, colour = pts > 0)) + geom_vline(xintercept = 0, colour = "grey40") +
    geom_errorbar(aes(xmin = lo, xmax = hi), width = 0.2, orientation = "y") + geom_point(size = 3.5) +
    geom_text(aes(x = hi, label = paste0("  ", pct(share, 0), " of players")), hjust = 0, size = 3.3, colour = "grey35") +
    scale_colour_manual(values = c(`TRUE` = BLUE, `FALSE` = ORANGE), guide = "none") + scale_x_continuous(expand = expansion(mult = c(0.05, 0.3))) +
    labs(x = "win rate minus what the sheets predicted (points, 90% interval)", y = "where the advisor ranked\nthe lead they chose")
}

# ---- my team against the field

plot_threat_hist <- function(t, overall) {
  ggplot(t, aes(p, weight = share)) + geom_histogram(binwidth = 0.02, boundary = 0.5, fill = BLUE, colour = "white") +
    geom_vline(xintercept = 0.5, colour = "grey40") + geom_vline(xintercept = overall, colour = ORANGE, linewidth = 1.1) +
    scale_x_continuous(labels = scales::percent) + scale_y_continuous(labels = scales::percent) +
    labs(x = "your win probability against a field team", y = "share of the field",
         subtitle = paste0("Orange line: your average against the field, ", pct(overall)))
}

plot_threat_mons <- function(m, overall, n = 10) {
  m <- bind_rows(slice_min(m, p, n = n, with_ties = FALSE), slice_max(m, p, n = n, with_ties = FALSE)) |> distinct() |>
    mutate(pokemon = forcats::fct_reorder(pokemon, p), d = 100 * (p - overall))
  ggplot(m, aes(d, pokemon, fill = d > 0)) + geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") + sign_fill() +
    labs(x = "points against teams with it, relative to your average", y = NULL)
}

plot_improve <- function(v, n = 15) {
  v <- v |> slice_max(gain, n = n, with_ties = FALSE) |>
    mutate(change = ifelse(kind == "swap", paste0(out, " → ", `in`), paste0(out, ": ", detail)),
           change = forcats::fct_reorder(str_trunc(change, 60), gain))
  ggplot(v, aes(100 * gain, change)) + geom_col(aes(fill = kind), width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") +
    geom_point(aes(x = 100 * worst_gain, shape = "in your worst tenth of matchups"), colour = "grey20", size = 2.5) +
    scale_fill_manual(values = c(swap = BLUE, set = ORANGE), labels = c(swap = "another Pokémon", set = "another set"), name = NULL) +
    scale_shape_manual(values = 18, name = NULL) +
    labs(x = "change against the field (points)", y = NULL) + theme(legend.position = "bottom")
}

# ---- Pokémon page

plot_options <- function(o, fld) {
  o <- o |> filter(field == fld) |> slice_max(slots, n = 14, with_ties = FALSE) |>
    mutate(label = forcats::fct_reorder(paste0(label, "  (", pct(share, 0), ")"), value_logodds), pts = 100 * lo_to_pts(value_logodds))
  if (nrow(o) == 0) return(empty_plot("not enough data"))
  ggplot(o, aes(pts, label, fill = pts > 0)) + geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") + sign_fill() +
    labs(x = "win probability points relative to its usual choice", y = NULL)
}

plot_partners <- function(p, n = 15) {
  p <- p |> filter(sides >= 300) |> slice_max(sides, n = 40, with_ties = FALSE) |> slice_max(lift, n = n, with_ties = FALSE) |>
    mutate(b_name = forcats::fct_reorder(b_name, lift))
  if (nrow(p) == 0) return(empty_plot("not enough data"))
  ggplot(p, aes(lift, b_name)) + geom_segment(aes(x = 1, xend = lift, yend = b_name), colour = "grey75", linewidth = 1) +
    geom_point(aes(size = share_of_a, colour = win_delta > 0)) + geom_vline(xintercept = 1, colour = "grey40") +
    scale_colour_manual(values = c(`TRUE` = BLUE, `FALSE` = ORANGE), labels = c(`TRUE` = "wins more with it", `FALSE` = "wins less with it"), name = NULL) +
    scale_size_continuous(labels = scales::percent, name = "share of its teams", range = c(2, 7)) +
    labs(x = "times more often together than chance (lift)", y = NULL)
}

plot_matchups <- function(m, n = 8) {
  m <- m |> filter(!is.na(pair_term))
  if (nrow(m) == 0) return(empty_plot("not enough meetings"))
  m <- bind_rows(slice_max(m, pair_term, n = n, with_ties = FALSE), slice_min(m, pair_term, n = n, with_ties = FALSE)) |> distinct() |>
    mutate(b_name = forcats::fct_reorder(b_name, pair_term), pts = 100 * lo_to_pts(pair_term))
  ggplot(m, aes(pts, b_name, fill = pts > 0)) + geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") + sign_fill() +
    geom_text(aes(x = ifelse(pts > 0, -0.05, 0.05), hjust = ifelse(pts > 0, 1, 0), label = paste0(pct(win_a, 0), " in ", scales::comma(meetings))),
              size = 3.3, colour = "grey30") +
    labs(x = "points beyond what the two teams' strengths predict", y = NULL)
}

plot_usage_one <- function(u, name) {
  if (is.null(u) || nrow(u) == 0) return(empty_plot("not among the 60 most used"))
  u |> mutate(week = as.Date(week)) |> pivot_longer(c(usage, win), names_to = "what", values_to = "v") |>
    mutate(what = ifelse(what == "usage", "share of teams", "win rate")) |>
    ggplot(aes(week, v)) + geom_line(colour = BLUE, linewidth = 1) + geom_point(colour = BLUE, size = 1.3) +
    facet_wrap(~ what, scales = "free_y", ncol = 1) + scale_y_continuous(labels = scales::percent) + labs(x = NULL, y = NULL, title = name)
}

# ---- meta

plot_archetypes <- function(a, col = "win") {
  ord <- a |> group_by(a) |> summarise(n = sum(games), .groups = "drop") |> arrange(desc(n)) |> pull(a)
  a <- a |> mutate(v = .data[[col]], a = factor(a, levels = rev(ord)), b = factor(b, levels = ord), lab = ifelse(games >= 200, sprintf("%.0f", 100 * v), ""))
  ggplot(a, aes(b, a, fill = 100 * (v - 0.5))) + geom_tile(colour = "white", linewidth = 0.8) + geom_text(aes(label = lab), size = 3.5) +
    div_fill(8, "points\nfrom 50%") + scale_x_discrete(position = "top") +
    scale_y_discrete(labels = function(x) str_wrap(x, 24)) +
    labs(x = "against", y = NULL) + theme(panel.grid = element_blank(), axis.text.x = element_text(angle = 90, hjust = 0, vjust = 0.5, size = 9))
}

plot_movers <- function(u, n = 6) {
  u <- u |> mutate(week = as.Date(week))
  ends <- u |> group_by(species_name) |> arrange(week) |>
    summarise(first = mean(head(usage, 3)), last = mean(tail(usage, 3)), .groups = "drop") |> mutate(d = last - first)
  pick <- bind_rows(slice_max(ends, d, n = n), slice_min(ends, d, n = n))
  u |> filter(species_name %in% pick$species_name) |>
    mutate(dir = ifelse(species_name %in% slice_max(ends, d, n = n)$species_name, "rising", "falling")) |>
    ggplot(aes(week, usage, group = species_name, colour = dir)) + geom_line(linewidth = 0.9) +
    ggrepel::geom_text_repel(data = function(d) d |> group_by(species_name) |> slice_max(week, n = 1), aes(label = species_name),
                             hjust = 0, nudge_x = 6, size = 3.4, direction = "y", segment.colour = "grey70") +
    facet_wrap(~ factor(dir, levels = c("rising", "falling")), scales = "free_y") + scale_colour_manual(values = c(rising = BLUE, falling = ORANGE), guide = "none") +
    scale_y_continuous(labels = scales::percent) + scale_x_date(expand = expansion(mult = c(0.02, 0.35))) +
    labs(x = NULL, y = "share of teams")
}

plot_lead_pairs <- function(l, n = 12) {
  l <- l |> filter(n >= 500)
  l <- bind_rows(slice_max(l, over, n = n, with_ties = FALSE), slice_min(l, over, n = n, with_ties = FALSE)) |>
    mutate(pair = forcats::fct_reorder(paste(a_name, "+", b_name), over))
  ggplot(l, aes(100 * over, pair, fill = over > 0)) + geom_col(width = 0.65) + geom_vline(xintercept = 0, colour = "grey40") + sign_fill() +
    labs(x = "win rate when led together minus predicted (points)", y = NULL)
}

# ---- replay and about

plot_replay <- function(t, p1, p2) {
  last <- max(t$turn)
  big <- t |> filter(turn > 1, turn < last | !(p %in% c(0, 1))) |> slice_max(abs(swing), n = 4, with_ties = FALSE) |>
    filter(abs(swing) >= 0.08, what != "")
  ggplot(t, aes(turn, p)) + geom_hline(yintercept = 0.5, colour = "grey60") +
    geom_area(fill = BLUE, alpha = 0.12) + geom_line(colour = BLUE, linewidth = 1.1) + geom_point(colour = BLUE, size = 2) +
    ggrepel::geom_label_repel(data = big, aes(label = str_wrap(paste0("turn ", turn - 1, ": ", what), 34)), size = 3.2, colour = "grey20",
                              min.segment.length = 0, box.padding = 0.6, fill = "white") +
    scale_y_continuous(labels = scales::percent, limits = c(0, 1)) + scale_x_continuous(breaks = scales::breaks_width(1)) +
    labs(x = "start of turn (0 = team sheets only; the last point is the result)", y = paste0("chance that ", p1, " wins"),
         subtitle = paste0(p1, " (player 1) against ", p2))
}

plot_calibration <- function(cal) {
  cal |> filter(grepl("with additive, teams only", model)) |>
    ggplot(aes(predicted, observed)) + geom_abline(colour = "grey60") + geom_line(colour = BLUE) + geom_point(aes(size = n), colour = BLUE) +
    scale_x_continuous(labels = scales::percent) + scale_y_continuous(labels = scales::percent) + scale_size_continuous(guide = "none") +
    coord_equal() + labs(x = "predicted chance that player 1 wins", y = "share of those games player 1 won")
}
