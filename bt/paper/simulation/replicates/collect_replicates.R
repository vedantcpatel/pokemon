# Collects the replicate fits of the simulation study into data/simulation/replicates/ of the manuscript.
# Usage: Rscript collect_replicates.R <folder with run_one.sh, results/ and work/> <manuscript data/simulation folder>
# Replicate 0 is the original set of games of each world (run_r0.sh); replicates 1 to R are new sets of games drawn
# with seed 1000 * world seed + r (run_one.sh). Each was screened, tuned, fitted and evaluated from scratch.
args <- commandArgs(TRUE); rep_dir <- args[1]; out <- file.path(args[2], "replicates")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
res <- file.path(rep_dir, "results")
tags <- sub("_fit\\.csv$", "", list.files(res, pattern = "_fit\\.csv$"))
split_tag <- function(t) data.frame(scenario = sub("_r[0-9]+$", "", t), replicate = as.integer(sub("^.*_r", "", t)))
fits <- do.call(rbind, lapply(tags, function(t) cbind(split_tag(t), read.csv(file.path(res, paste0(t, "_fit.csv"))))))
sits <- do.call(rbind, lapply(tags, function(t) cbind(split_tag(t), read.csv(file.path(res, paste0(t, "_situations.csv"))))))
loss <- do.call(rbind, lapply(tags, function(t) {
  p <- file.path(rep_dir, "work", t, "output", "roster", "block_log_loss.csv")
  if (!file.exists(p)) return(NULL)
  l <- read.csv(p); m <- read.csv(file.path(dirname(p), "model_summary.csv"))
  cbind(split_tag(t), loss_strength = l$valid_log_loss[l$model == "species strength"],
        loss_all = l$valid_log_loss[l$model == "all three"], species_with_terms = m$species,
        teammate_terms = m$teammate_terms, matchup_terms = m$matchup_terms)
}))
fits <- merge(fits, loss, by = c("scenario", "replicate"), all.x = TRUE)
fits <- fits[order(fits$scenario, fits$replicate), ]
write.csv(fits, file.path(out, "fits.csv"), row.names = FALSE)
write.csv(sits, file.path(out, "situations.csv"), row.names = FALSE)
cat("collected", nrow(fits), "fits:", paste(names(table(fits$scenario)), table(fits$scenario), collapse = ", "), "\n")
