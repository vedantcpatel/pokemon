suppressMessages({library(tidyverse); library(Matrix)})
knitr::purl("roster.qmd", output = "roster_purl.R", quiet = TRUE)
sink(tempfile()); pdf(NULL); suppressMessages(source("roster_purl.R")); sink()
options(width = 200, digits = 3)
for (team in list(character(0), core, c(core, species[5]))) for (opp in list(character(0), rival[1:3])) {
  t0 <- Sys.time(); a <- suggest_picks(team, opp, n = Inf, seed = 1); el <- as.numeric(Sys.time() - t0)
  b <- suggest_picks(team, opp, n = Inf, seed = 2); b <- b[match(a$species, b$species), ]
  a2 <- suggest_picks(team, opp, n = Inf, seed = 1)
  cat(sprintf("team %d, opp %d: %.1fs  same seed identical %s | seeds 1 vs 2: max |score diff| %.4f, mean interval half-width %.3f, spearman %.4f, top-5 overlap %d\n",
              length(team), length(opp), el, isTRUE(all.equal(a, a2)), max(abs(a$score - b$score)), mean(a$upper - a$lower) / 2,
              cor(a$score, b$score, method = "spearman"), length(intersect(a$species[1:5], b$species[order(-b$score)][1:5]))))
}
