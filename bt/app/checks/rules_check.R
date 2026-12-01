# The restricted-Pokémon rule and awkward pastes. Run from <repo>/analysis after app_bt/build_data.R.
#   Rscript rules_check.R
suppressPackageStartupMessages({library(tidyverse); library(Matrix)})
source("../app_bt/R/engine.R", encoding = "UTF-8")
reg <- list.dirs("../app_bt/data", full.names = FALSE, recursive = FALSE)[1]
m <- readRDS(file.path("../app_bt/data", reg, "engine.rds"))
real <- setdiff(m$species, "OTHER")
m$restricted <- real[order(-m$usage[match(real, m$species)])][c(1, 3, 5, 8)]; m$max_restricted <- 1     # pretend four popular species are restricted
E <- make_engine(m); r <- match(m$restricted, m$species)
cat("restricted for this check:", m$restricted, "\n")
n_res <- function(x) sum(x %in% r)
set.seed(2); bad <- 0; n <- 0
for (i in 1:25) {
  known <- sample(setdiff(real, m$restricted), sample(0:4, 1)); if (runif(1) < 0.5) known <- c(known, sample(m$restricted, 1))
  kk <- match(known, m$species)
  if (any(!(m$together_n[kk, kk] >= m$min_together)[upper.tri(diag(length(kk)))])) next       # the start itself must be a team someone has played
  cand <- E$candidates(kk)
  if (n_res(kk) >= 1 && any(cand %in% r)) bad <- bad + 1
  if (length(cand)) { own <- E$complete_rosters(kk, cand, E$fill_orders(50)); cnt <- apply(own, c(1, 2), n_res); n <- n + length(cnt); bad <- bad + sum(cnt > 1) + sum(apply(own, c(1, 2), function(t) anyDuplicated(t[m$species[t] != "OTHER"]) > 0)) }
  b <- E$build(paste(known, collapse = "\n"))
  if (is.null(b$error)) for (t in strsplit(b$teams$paste, "\n")) { n <- n + 1; bad <- bad + (n_res(match(t, m$species)) > 1) }
}
t6 <- c(m$restricted[1], sample(setdiff(real, m$restricted), 5))
im <- E$improve(paste(t6, collapse = "\n"))
if (is.null(im$error)) { n <- n + nrow(im$variants); bad <- bad + sum(im$variants$`in` %in% m$restricted & im$variants$out != m$restricted[1]) }
cat("rosters, built teams and swaps checked:", n, " with two restricted or a repeated species:", bad, "\n")

E <- make_engine(readRDS(file.path("../app_bt/data", reg, "engine.rds")))
show <- function(label, x) cat(sprintf("%-34s -> %s\n", label, if (!is.null(x$error)) paste("message:", x$error) else paste0("ok", if (length(x$notes)) paste0(" (note: ", paste(x$notes, collapse = " "), ")") else "")))
six <- paste(real[1:6], collapse = "\n"); other6 <- paste(real[7:12], collapse = "\n")
show("empty against empty", E$matchup("", ""))
show("five against six", E$matchup(paste(real[1:5], collapse = "\n"), other6))
show("seven against six", E$matchup(paste(real[1:7], collapse = "\n"), other6))
show("a repeated species", E$matchup(paste(real[c(1, 1:5)], collapse = "\n"), other6))
show("comma separated, odd case", E$matchup(paste(toupper(real[1:6]), collapse = " ,  "), other6))
show("Windows line ends", E$matchup(gsub("\n", "\r\n", six), other6))
show("full export with nickname", E$matchup(paste0("Bob (", real[1], ") (F) @ Sitrus Berry\nAbility: Intimidate\nLevel: 50\nTera Type: Water\nEVs: 252 HP / 4 Atk\nAdamant Nature\nIVs: 0 Spe\n- Fake Out\n- Protect\n\n", paste(real[2:6], "@ Leftovers\nAbility: X\n- Protect\n", collapse = "\n")), other6))
show("two unknown names", E$matchup(paste(c("Notamon", "Alsonotamon-Forme", real[1:4]), collapse = "\n"), other6))
show("mirror match", E$matchup(six, six))
show("threats, unknown name", E$threats(paste(c("Notamon", real[1:5]), collapse = "\n")))
show("picks, full team", E$picks(six))
show("picks, only unknown names", E$picks("Notamon\nOthermon"))
show("build from nothing", E$build(""))
show("build against a full opponent", E$build(paste(real[1:2], collapse = "\n"), other6))
show("improve, five", E$improve(paste(real[1:5], collapse = "\n")))
x <- E$matchup(six, six); cat("mirror match probability:", x$p, "\n")
