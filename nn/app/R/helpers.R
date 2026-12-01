# Data, labels and the connection to the prediction engine.

suppressPackageStartupMessages({
  library(shiny); library(bslib); library(dplyr); library(tidyr); library(ggplot2); library(readr)
  library(stringr); library(purrr); library(DT)
})

APP_DIR <- normalizePath(".")
REPO <- normalizePath(file.path(APP_DIR, "..", ".."), mustWork = FALSE)   # the app lives in nn/app
DATA_DIR <- file.path(APP_DIR, "data")
BLUE <- "steelblue"; ORANGE <- "darkorange"; RES <- 96
theme_set(theme_minimal(base_size = 13) + theme(panel.grid.minor = element_blank(), plot.title.position = "plot"))

TYPE_COL <- c(Normal = "#9FA19F", Fire = "#E62829", Water = "#2980EF", Electric = "#E0AC00", Grass = "#3FA129",
              Ice = "#3DBFE0", Fighting = "#E57200", Poison = "#9141CB", Ground = "#915121", Flying = "#6FA8DC",
              Psychic = "#EF4179", Bug = "#91A119", Rock = "#AFA981", Ghost = "#704170", Dragon = "#5060E1",
              Dark = "#624D4E", Steel = "#60A1B8", Fairy = "#D960D9", Stellar = "#40B5A5")

regulations <- function() {
  d <- list.dirs(DATA_DIR, full.names = FALSE, recursive = FALSE)
  d[file.exists(file.path(DATA_DIR, d, "species.csv"))]
}

reg_label <- function(r) {
  m <- str_match(r, "^(\\d{4})reg([a-z])$")
  ifelse(is.na(m[, 1]), r, paste0("VGC ", m[, 2], " Regulation ", toupper(m[, 3])))
}

load_reg <- function(reg) {
  d <- file.path(DATA_DIR, reg)
  rd <- function(f) if (file.exists(file.path(d, f))) read_csv(file.path(d, f), show_col_types = FALSE, progress = FALSE) else NULL
  x <- list(reg = reg, meta = jsonlite::fromJSON(file.path(d, "meta.json")))
  for (f in c("species", "sets", "options", "partners", "matchups", "teams", "archetypes", "archetype_matrix",
              "usage_time", "lead_pairs", "map_species", "map_teams", "calibration", "models", "turn_by_turn",
              "pairings", "lead_check"))
    x[[f]] <- rd(paste0(f, ".csv"))
  x
}

pct <- function(x, digits = 1) ifelse(is.na(x), "", paste0(formatC(100 * x, format = "f", digits = digits), "%"))
pp <- function(x, digits = 1) ifelse(is.na(x), "", paste0(ifelse(x >= 0, "+", "-"), formatC(100 * abs(x), format = "f", digits = digits), " pts"))
# a change in log-odds as a change in win probability around an even game
lo_to_pts <- function(x) plogis(x) - 0.5

verdict <- function(p) {
  d <- abs(p - 0.5)
  side <- if (p >= 0.5) "you" else "your opponent"
  if (d < 0.03) "Roughly even: the sheets do not separate these two teams."
  else if (d < 0.07) paste0("A slight edge for ", side, ".")
  else if (d < 0.12) paste0("A clear edge for ", side, " on paper.")
  else paste0("A large edge for ", side, " on paper (among the most one-sided pairings the model sees).")
}

type_chip <- function(t) {
  t <- t[!is.na(t) & t != ""]
  tagList(lapply(t, function(x) span(x, style = paste0(
    "display:inline-block;padding:1px 9px;margin-right:4px;border-radius:10px;color:white;font-size:0.8em;background:",
    ifelse(x %in% names(TYPE_COL), TYPE_COL[[x]], "#888")))))
}

SUMMARY_LABEL <- c(
  calc_damage = "Damage trade", calc_1v1 = "One-on-one wins",
  calc_1v1_trickroom = "One-on-one wins under Trick Room", calc_ohko = "One-hit knock-outs", speed_edge = "Who moves first",
  smogon_counter = "Smogon checks and counters", smogon_teammates = "Teammates that are used together (Smogon)",
  smogon_usage = "Popularity of the Pokémon (Smogon usage)", text_beats = "Smogon analyses: who beats whom",
  text_beats_count = "Smogon analyses: count of favourable pairings", text_partner = "Smogon analyses: recommended partners",
  x_intimidate = "Intimidate against physical attackers", x_fakeout_blocked = "Fake Out blocked",
  x_sleep_blocked = "Spore / Sleep Powder blocked", x_redirect_bypassed = "Redirection bypassed",
  x_wideguard = "Wide Guard against spread moves", x_prankster_blocked = "Prankster blocked by Dark types",
  x_trickroom_taunted = "Trick Room against Taunt", x_trickroom_speed = "Trick Room against a faster team",
  x_tailwind_speed = "Tailwind against a faster team", x_weather_war = "Whose weather stays up",
  x_terrain_war = "Whose terrain stays up", w_trickroom_slow = "Trick Room with slow attackers",
  w_tailwind_mid = "Tailwind with mid-speed attackers", w_redirect_setup = "Redirection with set-up",
  w_weather = "Weather with its abusers", w_terrain = "Terrain with its abusers", w_shared_weakness = "Shared weaknesses")

summary_label <- function(s) {
  vapply(s, function(x) {
    suf <- ""
    if (startsWith(x, "field_")) { x <- sub("^field_", "", x); suf <- ", in the weather / terrain in play" }
    if (startsWith(x, "bring4_")) { x <- sub("^bring4_", "", x); suf <- ", likely four vs likely four" }
    if (startsWith(x, "lead2_")) { x <- sub("^lead2_", "", x); suf <- ", likely leads vs likely leads" }
    kind <- ""
    if (grepl("_mean$", x)) { x <- sub("_mean$", "", x); kind <- " (all 36 pairings)" }
    else if (grepl("_answer$", x)) { x <- sub("_answer$", "", x); kind <- " (best answer to each)" }
    else if (grepl("_holes$", x)) { x <- sub("_holes$", "", x); kind <- " (Pok\u00e9mon with no answer)" }
    base <- if (x %in% names(SUMMARY_LABEL)) SUMMARY_LABEL[[x]] else x
    paste0(base, kind, suf)
  }, character(1), USE.NAMES = FALSE)
}

BLOCK_LABEL <- c(tokens = "The Pokémon, items, abilities, moves and tera types themselves",
                 format = "Format", `set combinations` = "Specific set choices (species with item / move / tera)",
                 `same-team pairs` = "Pairs of teammates", `cross-team pairs` = "Species-against-species terms",
                 `matchup summaries` = "Matchup summaries (damage, speed, counters, rules)")

# ------------------------------------------------------------------ the engine

ENGINE <- new.env()
engine_url <- function() Sys.getenv("VGC_ENGINE_URL", "http://127.0.0.1:8765")

engine_health <- function() {
  if (!requireNamespace("httr2", quietly = TRUE)) return(NULL)
  tryCatch(httr2::request(paste0(engine_url(), "/health")) |> httr2::req_timeout(2) |> httr2::req_perform() |>
             httr2::resp_body_json(simplifyVector = TRUE), error = function(e) NULL)
}

# Is the engine process this app started still alive, and what did it last print?
engine_alive <- function() !is.null(ENGINE$proc) && ENGINE$proc$is_alive()
engine_log_tail <- function(n = 3) {
  if (is.null(ENGINE$log) || !file.exists(ENGINE$log)) return("")
  x <- tryCatch(readLines(ENGINE$log, warn = FALSE), error = function(e) character(0))
  x <- trimws(x[nzchar(trimws(x))])
  if (length(x) == 0) "" else paste(utils::tail(x, n), collapse = " | ")
}

# The first start after a reboot can take a minute or two (python has to load torch from a cold disk):
# a request made in that time waits for the engine instead of failing.
engine_wait <- function(max_seconds = 240) {
  t0 <- Sys.time()
  while (is.null(engine_health()) && engine_alive() && as.numeric(difftime(Sys.time(), t0, units = "secs")) < max_seconds) {
    try(shiny::setProgress(detail = "waiting for the prediction engine to start (up to a minute or two the first time)"), silent = TRUE)
    Sys.sleep(1)
  }
  try(shiny::setProgress(detail = ""), silent = TRUE)
  !is.null(engine_health())
}

engine_down_message <- function() {
  tail <- if (!engine_alive()) engine_log_tail() else ""
  paste0("The prediction engine is not running (see the About tab for how to start it).",
         if (nzchar(tail)) paste0(" Its last output: ", tail) else "")
}

engine_post <- function(path, body, timeout = 600) {
  if (!requireNamespace("httr2", quietly = TRUE)) return(list(error = "The httr2 package is needed for the live features: install.packages('httr2')."))
  if (is.null(engine_health()) && engine_alive()) engine_wait()
  body <- body[!vapply(body, function(v) is.null(v) || (length(v) == 1 && is.na(v)), logical(1))]
  r <- tryCatch(httr2::request(paste0(engine_url(), path)) |> httr2::req_body_json(body, auto_unbox = TRUE) |>
                  httr2::req_timeout(timeout) |> httr2::req_error(is_error = function(resp) FALSE) |> httr2::req_perform(),
                error = function(e) e)
  if (inherits(r, "error")) return(list(error = engine_down_message()))
  httr2::resp_body_json(r, simplifyVector = TRUE)
}

# Start `python -m vgcnn serve` for this regulation if nothing answers on the port and the saved models are there.
engine_start <- function(reg) {
  h <- engine_health()
  if (!is.null(h) && identical(h$regulation, reg)) return("running")
  if (!is.null(h)) return(paste0("an engine for ", h$regulation, " is already on ", engine_url()))
  if (Sys.getenv("VGC_ENGINE_AUTOSTART", "1") != "1") return("not started (VGC_ENGINE_AUTOSTART=0)")
  out <- file.path(REPO, "nn", "outputs", reg)
  if (!file.exists(file.path(out, "engine", "engine.json"))) return("no saved engine for this regulation")
  if (!requireNamespace("processx", quietly = TRUE)) return("the processx package is needed to start the engine")
  py <- Sys.getenv("VGC_PYTHON", ""); if (py == "") py <- Sys.which("python"); if (py == "") py <- Sys.which("python3")
  if (py == "") return("python not found (set VGC_PYTHON)")
  if (engine_alive()) return("starting")
  port <- sub(".*:(\\d+)/?$", "\\1", engine_url())
  ENGINE$log <- file.path(tempdir(), "vgc_engine.log")
  ENGINE$proc <- tryCatch(processx::process$new(py, c("-m", "vgcnn", "serve", "--regulation", reg, "--out", out, "--port", port),
                                                wd = REPO, stdout = ENGINE$log, stderr = "2>&1", cleanup = TRUE),
                          error = function(e) NULL)
  if (is.null(ENGINE$proc)) "could not start python" else "starting"
}

engine_stop <- function() if (engine_alive()) ENGINE$proc$kill()
