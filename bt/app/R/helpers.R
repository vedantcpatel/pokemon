# Data, labels and the connection to the prediction engine (R/engine.R).

suppressPackageStartupMessages({
  library(shiny); library(bslib); library(dplyr); library(tidyr); library(ggplot2); library(readr)
  library(stringr); library(purrr); library(DT)
})

APP_DIR <- normalizePath(".")
REPO <- normalizePath(file.path(APP_DIR, ".."), mustWork = FALSE)
DATA_DIR <- file.path(APP_DIR, "data")
BLUE <- "steelblue"; ORANGE <- "darkorange"; RES <- 96
theme_set(theme_minimal(base_size = 13) + theme(panel.grid.minor = element_blank(), plot.title.position = "plot"))

regulations <- function() {
  d <- list.dirs(DATA_DIR, full.names = FALSE, recursive = FALSE)
  d[file.exists(file.path(DATA_DIR, d, "species.csv")) & file.exists(file.path(DATA_DIR, d, "engine.rds"))]
}

reg_label <- function(r) {
  m <- str_match(r, "^(?:gen\\d)?(?:vgc)?(\\d{4})reg([a-z])")
  ifelse(is.na(m[, 1]), r, paste0("VGC ", m[, 2], " Regulation ", toupper(m[, 3])))
}

# One regulation: the tables of bt/app/build_data.R and the engine around the fitted model. Kept after the
# first read, so every session shares one copy.
LOADED <- new.env()
load_reg <- function(reg) {
  if (!is.null(LOADED[[reg]])) return(LOADED[[reg]])
  d <- file.path(DATA_DIR, reg)
  rd <- function(f) if (file.exists(file.path(d, f))) read_csv(file.path(d, f), show_col_types = FALSE, progress = FALSE) else NULL
  x <- list(reg = reg, meta = jsonlite::fromJSON(file.path(d, "meta.json")))
  for (f in c("species", "partners", "matchups", "teams", "map_species", "calibration", "block_slopes", "block_log_loss"))
    x[[f]] <- rd(paste0(f, ".csv"))
  x$engine <- make_engine(readRDS(file.path(d, "engine.rds")))
  LOADED[[reg]] <- x
  x
}

# A question for the engine. An R error becomes the same kind of answer as a team the engine cannot read.
engine_ask <- function(expr) tryCatch(expr, error = function(e) list(error = paste0("The engine could not score this: ", conditionMessage(e))))

# which games the About page checks the model on: "validation" (training fit) or "held-out test" (all-games refit)
check_label <- function(m) if (is.null(m$check_games)) "validation" else m$check_games
all_games_fit <- function(m) identical(m$fit_source, "all_games")
cap1 <- function(x) paste0(toupper(substr(x, 1, 1)), substring(x, 2))
pct <- function(x, digits = 1) ifelse(is.na(x), "", paste0(formatC(100 * x, format = "f", digits = digits), "%"))
pp <- function(x, digits = 1) ifelse(is.na(x), "", paste0(ifelse(x >= 0, "+", "-"), formatC(100 * abs(x), format = "f", digits = digits), " pts"))
# a change in log-odds as a change in win probability around an even game
lo_to_pts <- function(x) plogis(x) - 0.5

verdict <- function(p, lo, hi) {
  d <- abs(p - 0.5)
  side <- if (p >= 0.5) "you" else "your opponent"
  if (lo < 0.5 && hi > 0.5) {
    if (d < 0.03) "Roughly even: the sheets do not separate these two teams."
    else paste0("Leans towards ", side, ", but the interval includes an even game.")
  }
  else if (d < 0.07) paste0("A slight edge for ", side, ".")
  else if (d < 0.12) paste0("A clear edge for ", side, " on paper.")
  else paste0("A large edge for ", side, " on paper.")
}

BLOCK_LABEL <- c(strength = "The Pokémon themselves (strengths)",
                 teammates = "Pairs of teammates (synergy)",
                 matchups = "Species against species (matchups)")
