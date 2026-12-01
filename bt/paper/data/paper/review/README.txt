Files written by review_checks.R (all counts and summaries; no names or ids).

series_by_split.csv            games, best-of-three games, set ids, sets, forfeits and games listing a kept rule clause, per split
sets_by_parts.csv              sets by the parts of the split their games fall in (training+validation etc. = crossing a boundary)
recurrence.csv                 share of later games whose players, sheets or exact matchup were seen in earlier parts
players_by_split.csv           distinct players and games per player in each split
test_differences_by_series.csv test log-loss differences against the full model with series-level standard errors and bootstrap intervals
test_subsets.csv               test metrics of the strengths-only and full models by format, game of set, forfeit, period, player novelty
test_block_slopes_by_series.csv  block slopes and full-model calibration on the test games, model-based and series-bootstrap intervals
block_correlations.csv         correlations and SDs of the strength, teammate and matchup parts
nested_tuning.csv, nested_test.csv  separately tuned ridge models with strengths only, + teammate terms, + matchup terms
sheet_checks.csv, pooled_names.csv, forms_of_one_species.csv  the pooled entry, ineligible species and two forms of one species
exclusion_refit.csv            refit without games with an ineligible species, two forms of one species or a kept rule clause
examples_mc_and_scale.csv      Monte Carlo error of the worked examples; log-odds vs probability ranking; pooled-entry fills
prior_posterior_sd.csv         prior and posterior standard deviations of single terms
completion_check.csv           held-out test sheets with 1 or 3 members hidden: how well three completion rules predict them
free_*.csv                     (--constraints only) the model with only the strengths' sum constrained
log.txt                        what the script did
