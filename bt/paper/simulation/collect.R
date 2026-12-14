# Collects the simulation outputs into tidy CSV files for the manuscript (data/simulation/<scenario>/ and other/).
# Usage, from the scratch folder that holds the scenario folders (run_all.sh does this):
#   Rscript collect.R <manuscript data/simulation folder>
# The *_tuned scenarios are the paper's, fitted over the 5 x 7 x 7 grid with the strength penalty chosen on the
# validation games too; strong_coarse_tuned refits the strong games with the 4 x 4 pair grid and the same five strength
# penalties. The *_fine scenarios refit the same games with the 7 x 7 pair grid and the strength penalty fixed at
# 1e-4, for the comparisons of Section 6. other/ is the pooled-species and restricted-species check
# (run_other.sh).
args <- commandArgs(trailingOnly = TRUE); out <- args[1]
scen <- c(strong_fine = "sim_strong_fine", weak_fine = "sim_weak_fine", null_fine = "sim_null_fine",
          strong_tuned = "sim_strong_tuned", weak_tuned = "sim_weak_tuned", null_tuned = "sim_null_tuned",
          strong_coarse_tuned = "sim_strong_coarse_tuned")
for (s in names(scen)) {
  d <- file.path(out, s); dir.create(d, recursive = TRUE, showWarnings = FALSE)
  src <- scen[[s]]
  file.copy(file.path(src, "analysis", "truth_results.csv"), d, overwrite = TRUE)
  for (f in c("block_log_loss.csv", "block_slopes.csv", "model_summary.csv"))
    file.copy(file.path(src, "output", "roster", f), d, overwrite = TRUE)
  tr <- readLines(file.path(src, "analysis", "team_rating.txt"))
  hdr <- grep("win_prob", tr)[1]; rows <- tr[(hdr + 1):(hdr + 10)]
  built <- read.table(text = rows, header = FALSE)[, -1]
  names(built) <- c("win_prob", "lower", "upper", "true_win_prob", "least_seen_pair")
  write.csv(built, file.path(d, "built_teams.csv"), row.names = FALSE)
  rl <- grep("150 real training sheets", tr, value = TRUE)
  num <- as.numeric(regmatches(rl, gregexpr("-?[0-9]+\\.?[0-9]*", rl))[[1]])
  write.csv(data.frame(n = num[1], mean_predicted = num[2], mean_true = num[3], correlation = num[4], coverage = num[5]),
            file.path(d, "random_sheets.csv"), row.names = FALSE)
  sd_file <- file.path(src, "analysis", "seed.txt")
  if (file.exists(sd_file)) {
    sl <- grep("^team", readLines(sd_file), value = TRUE)
    seed <- do.call(rbind, lapply(sl, function(l) {
      v <- as.numeric(regmatches(l, gregexpr("-?[0-9]+\\.?[0-9]*", l))[[1]])
      # team, opp, seconds, [seeds 1 vs 2 -> "1", "2"], max diff, half-width, spearman, top-5 overlap
      data.frame(team = v[1], opp = v[2], seconds = v[3], max_diff = v[6], half_width = v[7], spearman = v[8], top5 = v[length(v)])
    }))
    write.csv(seed, file.path(d, "seed.csv"), row.names = FALSE)
  }
}
# the pooled-species and restricted-species check: the three summary lines of rules_test.R, and its whole output
rl <- readLines(file.path("sim_other", "analysis", "rules.txt"))
val <- function(label) {
  l <- grep(label, rl, value = TRUE, fixed = TRUE)[1]
  as.numeric(sub("^\\s*(-?[0-9.]+).*$", "\\1", substring(l, regexpr(label, l, fixed = TRUE) + nchar(label))))
}
d <- file.path(out, "other"); dir.create(d, recursive = TRUE, showWarnings = FALSE)
write.csv(data.frame(species_with_terms = val("species in model:"), pooled_members_per_sheet = val("OTHER usage:"),
                     completed_rosters = val("completed rosters:"), rule_violations = val("rule violations:"),
                     duplicate_species = val("duplicate species:"), pooled_slots_per_roster = val("OTHER slots per roster:"),
                     built_teams_breaking_cap = val("built teams with more than one restricted species:")),
          file.path(d, "rules.csv"), row.names = FALSE, quote = FALSE)
invisible(file.copy(file.path("sim_other", "analysis", "rules.txt"), file.path(d, "rules_output.txt"), overwrite = TRUE))
