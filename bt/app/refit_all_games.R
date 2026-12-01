# refit_all_games.R: refits the paper's model on ALL games (training + validation + test) for the public app.
#
# Decision of 2026-11-26: the paper scores the test games once with the fit on training + validation games;
# the public app is then refitted on every game, with the penalties that the validation games selected and
# 1,000 posterior draws, so that its advice reflects the newest games.
#
# Run it from anywhere inside the repository, in this order:
#   1. render bt/model/model.qmd with the paper's 5 x 7 x 7 penalty grid (its ridge stage is enough), and roster.qmd
#   2. Rscript bt/paper/scripts/paper_outputs.R --test            (scores the test games once; they must be scored before they are fitted)
#   3. Rscript bt/app/refit_all_games.R          (this script)
#   4. Rscript bt/app/build_data.R               (with fit_source <- "all_games", the default)
#
# It writes bt/output/bt_model_all/model_data.rds, prepared.rds and ridge_tuning.rds in the same layout as
# model.qmd's checkpoints, so build_data.R reads them as it reads model.qmd's. The species with their own
# strength, the pairs that receive terms and the usage weights are rebuilt from all games, with the paper's
# thresholds. The penalties are not re-chosen: there are no held-out games left to choose them on. The objective
# is the one model.qmd uses (mean log-loss plus the penalties), as in the paper's refit on training + validation.
#
#   Rscript bt/app/refit_all_games.R                 refuses to run until bt/output/paper/test_metrics.csv exists
#   Rscript bt/app/refit_all_games.R --no-test-check skips that check (only for trying the script on simulated games)

suppressPackageStartupMessages({ library(tidyverse); library(Matrix) })

find_root <- function(start = getwd()) {
  d <- normalizePath(start, winslash = "/", mustWork = FALSE)
  repeat {
    if (file.exists(file.path(d, "pokemon.Rproj"))) return(d)
    parent <- dirname(d)
    if (parent == d) stop("Could not find the repo root (pokemon.Rproj) above ", start)
    d <- parent
  }
}
root <- find_root()
# The Bradley-Terry files live in bt/ (bt/model, bt/output, bt/paper, bt/app). A scratch copy of the old layout
# without a bt/ folder (the simulations and the app checks build those) keeps everything at its root, as before.
bt_dir <- if (dir.exists(file.path(root, "bt"))) file.path(root, "bt") else root
model_qmd <- c(file.path(bt_dir, "model", "model.qmd"), file.path(root, "analysis", "model.qmd"),
               file.path(root, "code", "roster", "model.qmd"))
model_qmd <- model_qmd[file.exists(model_qmd)][1]
if (is.na(model_qmd)) stop("model.qmd not found under bt/model/, analysis/ or code/roster/.")
model_dir <- file.path(bt_dir, "output", "bt_model")
out_dir <- file.path(bt_dir, "output", "bt_model_all")
say <- function(...) cat(format(Sys.time(), "%H:%M:%S"), " ", ..., "\n", sep = "")

# ---- the test games must already have been scored (paper_outputs.R --test) ----
if (!"--no-test-check" %in% commandArgs(TRUE) && !file.exists(file.path(bt_dir, "output", "paper", "test_metrics.csv")))
  stop("bt/output/paper/test_metrics.csv not found. Score the test games first (Rscript bt/paper/scripts/paper_outputs.R --test): ",
       "after this refit every game, the test games included, is part of the fit.")

# ---- the model's own functions, read from model.qmd without running its chunks (as paper_outputs.R does) ----
code_file <- tempfile(fileext = ".R")
invisible(knitr::purl(model_qmd, output = code_file, quiet = TRUE, documentation = 0))
exprs <- parse(code_file)
is_fun_def <- function(e) is.call(e) && identical(e[[1]], as.name("<-")) && is.name(e[[2]]) &&
  is.call(e[[3]]) && identical(e[[3]][[1]], as.name("function"))
is_setting <- function(e) is.call(e) && identical(e[[1]], as.name("<-")) && is.name(e[[2]]) &&
  as.character(e[[2]]) %in% c("species_cols", "slot_pairs", "cross_a", "cross_b", "int_cols")
for (e in exprs[vapply(exprs, function(e) is_fun_def(e) || is_setting(e), logical(1))]) eval(e, globalenv())
log_msg <- function(...) say(...)

# ---- the paper's fit: its data, thresholds and selected penalties ----
data_ck <- readRDS(file.path(model_dir, "model_data.rds"))
prep_ck <- readRDS(file.path(model_dir, "prepared.rds"))
ridge_ck <- readRDS(file.path(model_dir, "ridge_tuning.rds"))
if (!identical(ridge_ck$key[names(prep_ck$key)], prep_ck$key))
  stop("prepared.rds and ridge_tuning.rds come from different settings; re-render model.qmd.")
tuning <- ridge_ck$value
fine <- c(1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1); main_grid <- c(1e-4, 3e-4, 1e-3, 3e-3, 1e-2)
same_set <- function(x, target) isTRUE(all.equal(sort(unique(x)), target))
if (!same_set(tuning$table$main, main_grid) || !same_set(tuning$table$within, fine) || !same_set(tuning$table$cross, fine))
  stop("ridge_tuning.rds was not fitted with the paper's 5 x 7 x 7 penalty grid; set ridge_grid in model.qmd and re-render it.")
penalties <- tuning$selected_penalties
usage_floor <- prep_ck$key$usage_floor; pair_cutoff <- prep_ck$key$pair_cutoff
paper <- prep_ck$value
say("paper's fit: ", length(paper$indices$train), " training games, ", length(paper$basis$species), " species entries, ",
    length(paper$basis$within_key), " teammate and ", length(paper$basis$cross_key), " matchup terms; penalties ",
    paste(names(penalties), penalties, sep = " ", collapse = ", "))

# ---- every game becomes a training game; the basis and the fit are rebuilt on all of them ----
data_all <- paper$data
data_all$split_paper <- data_all$split
data_all$split <- "train"
prepared <- bt_prepare(data_all, usage_floor, pair_cutoff)
fit <- bt_fit(prepared, "ridge", penalties = penalties, rows = prepared$indices$train, label = "ridge, all games")
fit$basis <- NULL                     # the basis is saved with `prepared`, as in model.qmd

# ---- save in model.qmd's checkpoint layout ----
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
prep_key <- c(prep_ck$key, list(all_games = TRUE))
ridge_key <- c(prep_key, list(stage = "ridge, all games", penalties = penalties))
invisible(file.copy(file.path(model_dir, "model_data.rds"), file.path(out_dir, "model_data.rds"), overwrite = TRUE))
saveRDS(list(key = prep_key, value = prepared), file.path(out_dir, "prepared.rds"), compress = FALSE)
saveRDS(list(key = ridge_key, value = list(table = tuning$table, fit = fit, selected_penalties = penalties)),
        file.path(out_dir, "ridge_tuning.rds"), compress = FALSE)

# ---- how far the refit moved from the paper's fit ----
b_new <- prepared$basis; b_old <- paper$basis
strength <- function(basis, coef) { r <- which(basis$features$block == "main"); setNames(coef[r], basis$species) }
s_new <- strength(b_new, fit$coefficients); s_old <- strength(b_old, tuning$fit$coefficients)
common <- setdiff(intersect(names(s_new), names(s_old)), "OTHER")
summary_lines <- c(
  paste0("refit_all_games.R  ", format(Sys.time())),
  paste0("games: ", nrow(data_all), " (paper's fit: ", length(paper$indices$train), " training games)"),
  paste0("species with their own strength: ", sum(b_new$species != "OTHER"), " (paper's fit: ", sum(b_old$species != "OTHER"), ")"),
  paste0("teammate terms: ", length(b_new$within_key), " (paper's fit: ", length(b_old$within_key), ")"),
  paste0("matchup terms: ", length(b_new$cross_key), " (paper's fit: ", length(b_old$cross_key), ")"),
  paste0("penalties: ", paste(names(penalties), penalties, sep = " ", collapse = ", "), " (chosen on the paper's validation games)"),
  paste0("species new to the refit: ", paste(setdiff(b_new$species, b_old$species), collapse = ", ")),
  paste0("species that lost their own strength: ", paste(setdiff(b_old$species, b_new$species), collapse = ", ")),
  paste0("strengths of the ", length(common), " species in both fits: correlation ",
         sprintf("%.3f", cor(s_new[common], s_old[common])), ", largest change ",
         sprintf("%.3f", max(abs(s_new[common] - s_old[common]))), " log-odds"))
writeLines(summary_lines, file.path(out_dir, "summary.txt"))
cat(summary_lines, sep = "\n")
say("saved to ", out_dir, "; now run Rscript bt/app/build_data.R")
