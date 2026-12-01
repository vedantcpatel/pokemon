# Figure helpers for manuscript.qmd.
#
# JQAS figure rules (Instructions for Authors, 2025-03-03): at least 300 dpi, no frames, text not below
# 6 pt and preferably Arial or Helvetica, multi-part figures labelled with capital letters, and colour
# or patterns rather than grey scales in bar graphs. The chunk options in manuscript.qmd save every
# figure as a 300-dpi PNG; theme_paper() keeps text at 7 pt or more at the printed size (base 9 pt; axis text is 0.8 of that).

suppressPackageStartupMessages({ library(ggplot2) })

theme_paper <- function(base_size = 9) {
  theme_minimal(base_size = base_size, base_family = "sans") +   # "sans" is Helvetica or Arial where installed
    theme(panel.grid.minor = element_blank(),
          plot.background = element_blank(),                   # no frame
          strip.text = element_text(face = "bold", hjust = 0),
          plot.title.position = "plot")
}

# A box that stands in for a figure that cannot be drawn yet, so that cross-references, numbering
# and layout already work. `what` says what the figure will show; `needs` what it is waiting for.
placeholder_figure <- function(what, needs = "real data") {
  ggplot() +
    annotate("rect", xmin = 0, xmax = 1, ymin = 0, ymax = 1, fill = NA, colour = "grey55", linetype = "dashed") +
    annotate("text", x = 0.5, y = 0.62, label = "Placeholder", size = 4, fontface = "bold", colour = "grey35") +
    annotate("text", x = 0.5, y = 0.45, label = what, size = 3.2, colour = "grey35") +
    annotate("text", x = 0.5, y = 0.30, label = paste0("Waiting for: ", needs), size = 2.8, colour = "grey45") +
    coord_cartesian(xlim = c(0, 1), ylim = c(0, 1), expand = FALSE) +
    theme_void()
}

# Figure 2: the 12-species identification check (code/roster/checks/partial_roster_identification.R,
# reproduced here with the same seed and the same order of random draws). Two parameter sets that
# give identical six-against-six predictions are compared on (A) the naive pick score and (B) the
# completion-averaged pick value, for one partial team and partial opposing team.
identification_check <- function(k = 2, m = 3) {
  set.seed(1); S <- 12
  beta <- rnorm(S); Theta <- matrix(rnorm(S * S), S); Theta <- (Theta + t(Theta)) / 2; diag(Theta) <- 0
  Delta <- matrix(rnorm(S * S), S); Delta <- Delta - t(Delta)
  u <- rnorm(S); v <- rnorm(S)
  Theta2 <- Theta + outer(u, u, "+"); diag(Theta2) <- 0
  Delta2 <- Delta + outer(v, v, "-")
  beta2 <- beta - 5 * u - 6 * v
  eta <- function(b, Th, De, A, B) sum(b[A]) - sum(b[B]) + (sum(Th[A, A]) - sum(Th[B, B])) / 2 + sum(De[A, B])
  games <- replicate(2000, list(sample(S, 6), sample(S, 6)), simplify = FALSE)
  max_6v6 <- max(sapply(games, function(g)
    abs(eta(beta, Theta, Delta, g[[1]], g[[2]]) - eta(beta2, Theta2, Delta2, g[[1]], g[[2]]))))
  naive <- function(b, Th, De, c, P, B) b[c] + sum(Th[c, P]) + sum(De[c, B])
  completed <- function(b, Th, De, c, P, B, fills) mean(sapply(fills, function(f) {
    own <- c(P, c, head(setdiff(f$own, c(P, c)), 5 - length(P)))
    opp <- c(B, head(setdiff(f$opp, B), 6 - length(B)))
    eta(b, Th, De, own, opp)
  }))
  fills <- replicate(300, list(own = sample(S), opp = sample(S)), simplify = FALSE)
  out <- NULL
  for (kk in c(2, 5)) for (mm in c(3, 6)) {            # same loop order as the original script
    P <- 1:kk; B <- sample(S, mm); cand <- setdiff(1:S, P)
    if (kk != k || mm != m) next
    ctr <- function(x) x - mean(x)
    out <- data.frame(
      candidate = cand,
      naive_1 = ctr(sapply(cand, naive, b = beta, Th = Theta, De = Delta, P = P, B = B)),
      naive_2 = ctr(sapply(cand, naive, b = beta2, Th = Theta2, De = Delta2, P = P, B = B)),
      completed_1 = ctr(sapply(cand, completed, b = beta, Th = Theta, De = Delta, P = P, B = B, fills = fills)),
      completed_2 = ctr(sapply(cand, completed, b = beta2, Th = Theta2, De = Delta2, P = P, B = B, fills = fills)))
  }
  attr(out, "max_6v6") <- max_6v6
  out
}

identification_figure <- function(d) {
  long <- rbind(
    data.frame(panel = "A  Naive pick score", x = d$naive_1, y = d$naive_2),
    data.frame(panel = "B  Completion-averaged value", x = d$completed_1, y = d$completed_2))
  ggplot(long, aes(x, y)) +
    geom_abline(slope = 1, intercept = 0, colour = "grey60", linetype = "dashed") +
    geom_point(colour = "steelblue", size = 1.8) +
    facet_wrap(~panel, scales = "free") +
    labs(x = "Parameter set 1 (log-odds, centered over candidates)",
         y = "Parameter set 2 (log-odds, centered)") +
    theme_paper()
}

# Figure 1: (A) the share of training sheets that include each species, in decreasing order, and (B) how many training
# games support each teammate and matchup term. Read from data/paper/ (species_usage.csv, pair_support.csv), which
# scripts/paper_outputs.R writes. The two panels have different x scales, so they are drawn side by side with grid.
data_figure <- function(dir = "data/paper") {
  su <- read.csv(file.path(dir, "species_usage.csv"))
  ps <- read.csv(file.path(dir, "pair_support.csv"))
  su <- su[order(-su$training_slots), ]; su$rank <- seq_len(nrow(su))
  su$entry <- ifelse(su$own_term, "own strength", "pooled")
  floor_share <- min(su$share_of_sheets[su$own_term])
  a <- ggplot(su, aes(rank, share_of_sheets, colour = entry)) +
    geom_point(size = 0.5) +
    geom_hline(yintercept = floor_share, linetype = "dashed", colour = "grey50", linewidth = 0.3) +
    scale_y_log10(labels = function(x) paste0(signif(100 * x, 2), "%")) +
    scale_colour_manual(values = c(`own strength` = "steelblue", pooled = "darkorange"), name = NULL) +
    labs(x = "Species, in order of usage", y = "Share of training sheets", title = "A") +
    theme_paper() + theme(legend.position = c(0.72, 0.85))
  ps$block <- factor(ifelse(ps$block == "teammate", "teammate terms", "matchup terms"), c("teammate terms", "matchup terms"))
  b <- ggplot(ps, aes(support, colour = block)) +
    geom_step(stat = "bin", bins = 40, direction = "mid", linewidth = 0.5) +
    scale_x_log10(breaks = c(100, 1000, 10000), labels = c("100", "1,000", "10,000")) +
    scale_colour_manual(values = c(`teammate terms` = "steelblue", `matchup terms` = "darkorange"), name = NULL) +
    labs(x = "Training games with the pair", y = "Pair terms", title = "B") +
    theme_paper() + theme(legend.position = c(0.72, 0.85))
  grid::grid.newpage()
  grid::pushViewport(grid::viewport(layout = grid::grid.layout(1, 2)))
  print(a, vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 1))
  print(b, vp = grid::viewport(layout.pos.row = 1, layout.pos.col = 2))
  invisible(NULL)
}
