# Collects the simulation outputs into tidy CSV files for the manuscript (data/simulation/<scenario>/).
# Run from the sim folder after run_scenario.sh, truth_test_csv.R, team_rating_test.R and seed_test.R.
# The *_tuned scenarios are the paper's: the same games refitted with the strength penalty chosen on the validation games
# too, over the 5 x 7 x 7 grid (run_tuned.sh); strong_coarse_tuned uses the 4 x 4 pair grid with the same five strength
# penalties (run_coarse_tuned.sh). The *_fine scenarios (7 x 7 pair grid, strength penalty fixed at 1e-4; run_fine.sh)
# and the plain ones (4 x 4 grid, fixed strength penalty) are earlier versions, kept for comparison.
args <- commandArgs(trailingOnly = TRUE); out <- args[1]
scen <- c(strong = "sim_strong", weak = "sim_weak", null = "sim_null",
          strong_fine = "sim_strong_fine", weak_fine = "sim_weak_fine", null_fine = "sim_null_fine",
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
