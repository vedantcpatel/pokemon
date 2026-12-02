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

# Column widths for the tables. Every table is a pipe table from knitr::kable(). When a line of a pipe table is wider
# than 72 characters, Pandoc makes the table as wide as the text and gives each column a share of that width in
# proportion to the dashes of its separator line, which kable sets to the column's width in characters; a column
# can then be narrower than a number or an interval, which breaks over two lines. kable_fit() keeps kable's output
# and sets the dashes from an estimate of each column's printed width instead, so that short cells (numbers,
# intervals, counts) stay on one line and only longer text wraps. The estimate uses the widths of Computer Modern
# at the tables' \small size (10.95 pt) and the 6.5-inch text width of the 1-inch margins.
tex_width <- function(s, em = 10.95) {
  w_lower <- c(a = .5, b = .556, c = .444, d = .556, e = .444, f = .306, g = .5, h = .556, i = .278, j = .306,
               k = .528, l = .278, m = .833, n = .556, o = .5, p = .556, q = .528, r = .392, s = .394, t = .389,
               u = .556, v = .528, w = .722, x = .528, y = .528, z = .444)
  w_upper <- c(A = .75, B = .708, C = .722, D = .764, E = .681, F = .653, G = .785, H = .75, I = .361, J = .514,
               K = .778, L = .625, M = .917, N = .75, O = .778, P = .681, Q = .778, R = .736, S = .556, T = .722,
               U = .75, V = .75, W = 1.028, X = .75, Y = .75, Z = .611)
  w_other <- c(" " = .333, "." = .278, "," = .278, ":" = .278, ";" = .278, "'" = .278, "\u2019" = .278, "!" = .278,
               "(" = .389, ")" = .389, "[" = .278, "]" = .278, "-" = .333, "\u2013" = .5, "/" = .5, "%" = .833,
               "+" = .778, "=" = .778, "<" = .778, ">" = .778, "\u2212" = .778, "\u00d7" = .778)
  w_all <- c(w_lower, w_upper, w_other)
  vapply(s, function(x) {
    ch <- strsplit(x, "")[[1]]
    w <- unname(w_all[ch]); w[is.na(w)] <- 0.5                       # digits and anything else: half an em
    sum(w) * em
  }, numeric(1), USE.NAMES = FALSE)
}

pipe_widths <- function(x, text_width = 468, tabcolsep = 6, short = 100) {
  lines <- as.character(x)
  if (length(lines) < 3 || max(nchar(lines)) <= 72) return(x)        # Pandoc keeps natural widths
  cells_of <- function(l) trimws(strsplit(sub("^\\|", "", sub("\\|\\s*$", "", l)), "|", fixed = TRUE)[[1]])
  head <- cells_of(lines[1]); sep <- cells_of(lines[2])
  body <- do.call(rbind, lapply(lines[-(1:2)], cells_of))
  k <- length(sep)
  if (length(head) != k || ncol(body) != k) return(x)
  tab <- rbind(head, body)
  words <- lapply(tab, function(v) strsplit(v, " +")[[1]])
  ww <- lapply(words, tex_width)
  space <- tex_width(" ")
  n_lines <- function(i, w) {                                          # greedy word wrap of cell i at width w
    v <- ww[[i]]; if (!length(v)) return(1)
    n <- 1; cur <- v[1]
    for (a in v[-1]) if (cur + space + a <= 0.97 * w) cur <- cur + space + a else { n <- n + 1; cur <- a }
    n
  }
  idx <- matrix(seq_along(tab), nrow = nrow(tab))
  height <- function(w) sum(apply(idx, 1, function(r) max(mapply(n_lines, r, w))))
  w_cell <- matrix(tex_width(tab), nrow = nrow(tab))
  min_w <- sapply(seq_len(k), function(j) {
    b <- w_cell[-1, j]; numeric_cell <- grepl("[0-9]", tab[-1, j])
    max(c(b[b <= short & numeric_cell], unlist(ww[idx[, j]]), 0)) / 0.97   # numbers, intervals and words unbroken
  })
  cands <- lapply(seq_len(k), function(j) sort(unique(unlist(lapply(idx[, j], function(i) {
    v <- ww[[i]]; if (!length(v)) return(numeric(0))
    unlist(lapply(seq_along(v), function(a) cumsum(v[a:length(v)]) + space * (seq_along(v[a:length(v)]) - 1)))
  }))) / 0.97))
  avail <- text_width - 2 * k * tabcolsep
  w <- min_w
  h <- height(w)
  repeat {                                                             # widen the column that saves most lines per point
    extra <- avail - sum(w); best <- NULL
    for (j in seq_len(k)) for (cw in cands[[j]][cands[[j]] > w[j] & cands[[j]] - w[j] <= extra]) {
      w2 <- w; w2[j] <- cw; h2 <- height(w2)
      if (h2 < h && (is.null(best) || (h - h2) / (cw - w[j]) > best$gain)) best <- list(w = w2, h = h2, gain = (h - h2) / (cw - w[j]))
    }
    if (is.null(best)) break
    w <- best$w; h <- best$h
  }
  w <- w * avail / sum(w)                                              # fill the text width
  d <- pmax(3, round(400 * w / sum(w)))
  sep_new <- mapply(function(s, n) {
    l <- startsWith(s, ":"); r <- endsWith(s, ":")
    paste0(if (l) ":" else "", strrep("-", n - l - r), if (r) ":" else "")
  }, sep, d)
  x[2] <- paste0("|", paste(sep_new, collapse = "|"), "|")
  x
}

kable_fit <- function(...) pipe_widths(knitr::kable(...))
