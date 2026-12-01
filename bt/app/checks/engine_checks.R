# Checks of app_bt/R/engine.R on a fit of simulated games. Run from <repo>/analysis after app_bt/build_data.R:
#   Rscript engine_checks.R <path to the purled roster.qmd>
# 1. the engine's features equal model.qmd's own design matrix on real games (so it predicts what the fit predicts)
# 2. swapping the two sides gives 1 - p; the three parts add up to the prediction
# 3. its pick scores agree with roster.qmd's suggest_picks (tested against planted truth in roster/checks); with the
#    all-games refit they differ slightly by design, because roster.qmd uses the training fit (correlation about 0.99
#    on simulated games)
# 4. every suggested pick and built team obeys the legality rule
# (truth_check.R compares the pick scores with the simulation's planted truth)
suppressPackageStartupMessages({library(tidyverse); library(Matrix)})
args <- commandArgs(trailingOnly = TRUE)
source("../app_bt/R/engine.R", encoding = "UTF-8")
reg <- list.dirs("../app_bt/data", full.names = FALSE, recursive = FALSE)[1]
m <- readRDS(file.path("../app_bt/data", reg, "engine.rds")); E <- make_engine(m)
meta <- jsonlite::read_json(file.path("../app_bt/data", reg, "meta.json"))
fit_dir <- if (identical(meta$fit_source, "all_games")) "../output/bt_model_all" else "../output/bt_model"   # the fit the app was built from
prep <- readRDS(file.path(fit_dir, "prepared.rds"))$value
ridge <- readRDS(file.path(fit_dir, "ridge_tuning.rds"))$value
coef <- as.vector(ridge$fit$coefficients)

# 1
vi <- if (length(prep$indices$valid)) prep$indices$valid[1:500] else prep$indices$train[1:500]   # the all-games refit has no validation games
eta_fit <- as.vector(prep$D[match(vi, prep$design_rows), ] %*% coef)
p_engine <- vapply(vi, function(r) {
  x <- prep$data[r, ]
  E$matchup(paste(unlist(x[paste0("A", 1:6)]), collapse = "\n"), paste(unlist(x[paste0("B", 1:6)]), collapse = "\n"))$p
}, 0)
cat("1. engine vs the fit's own design on 500 games: max |difference in log-odds| =", max(abs(qlogis(p_engine) - eta_fit)), "\n")

# 2
teams <- read_csv(file.path("../app_bt/data", reg, "teams.csv"), show_col_types = FALSE)
d <- vapply(1:50, function(i) { a <- teams$paste[i]; b <- teams$paste[i + 50]; x <- E$matchup(a, b); y <- E$matchup(b, a)
  c(x$p + y$p - 1, qlogis(x$p) - sum(x$blocks$contribution), qlogis(x$p) - (sum(x$terms$contribution) + sum(x$ratings$rating[1:6]) - sum(x$ratings$rating[7:12]))) }, c(0, 0, 0))
cat("2. p(a,b) + p(b,a) - 1, parts minus total, single terms minus total: max abs =", apply(abs(d), 1, max), "\n")

# 3 (roster.qmd defines its own objects; keep the engine's under other names)
if (length(args)) {
  env <- new.env(); sys.source(args[1], envir = env)
  cases <- list(list(character(0), character(0)), list(c("Mon04", "Mon05", "Mon06"), character(0)),
                list(c("Mon04", "Mon05"), c("Mon01", "Mon02", "Mon10")), list(c("Mon01", "Mon02", "Mon07", "Mon16", "Mon19"), teams$paste[2]))
  for (cs in cases) {
    opp <- if (length(cs[[2]]) == 1) strsplit(cs[[2]], "\n")[[1]] else cs[[2]]
    r <- env$suggest_picks(cs[[1]], opp, n = Inf)
    e <- E$picks(paste(cs[[1]], collapse = "\n"), paste(opp, collapse = "\n"))$picks
    j <- inner_join(r, e, by = "species", suffix = c("_r", "_e"))
    cat(sprintf("3. team of %d vs %d known: %d candidates in both (%d / %d); score correlation %.4f, max |diff| %.3f, mean interval half-width %.3f; top five agree on %d\n",
                length(cs[[1]]), length(opp), nrow(j), nrow(r), nrow(e), cor(j$score_r, j$score_e), max(abs(j$score_r - j$score_e)),
                mean(j$upper_e - j$lower_e) / 2, length(intersect(head(r$species, 5), head(e$species, 5)))))
  }
}

# 4
legal <- m$together_n >= m$min_together; other <- match("OTHER", m$species)
bad <- 0; n <- 0
set.seed(3)
for (i in 1:40) {
  known <- strsplit(teams$paste[sample(60, 1)], "\n")[[1]][seq_len(sample(1:5, 1))]
  k <- match(known, m$species)
  p <- E$picks(paste(known, collapse = "\n"))$picks
  n <- n + nrow(p); bad <- bad + sum(!apply(legal[match(p$species, m$species), k, drop = FALSE], 1, all))
  b <- E$build(paste(known, collapse = "\n"))$teams
  for (t in strsplit(b$paste, "\n")) { ti <- match(t, m$species); pr <- combn(ti, 2); n <- n + 1
    bad <- bad + any(!legal[cbind(pr[1, ], pr[2, ])]) + (length(unique(ti)) != 6) + any(t == "OTHER") }
}
cat("4. picks and built teams checked:", n, " breaking the shared-team-sheet rule:", bad, "\n")
