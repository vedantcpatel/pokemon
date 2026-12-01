Files written by followup_checks.R (counts, summaries and per-game rows without names, ids or times).

games_by_month.csv             games in each part of the split by month played (battle start time, else upload time, UTC)
games_by_period.csv            games played after 31 March 2026, when Regulation F stopped being the official VGC ruleset
sheet_checks_official.csv      sheets with a pooled member, a species the official Regulation F rules do not allow, a name that
                               is not a species name, or two forms of one species
ineligible_by_species.csv      sheet slots of each species the official rules do not allow, by part of the split
exclusion_refit_official.csv   the evaluated model refitted without the games that hold such a sheet or list a kept rule clause,
                               and again without the games that also list a regional form the rules do not name
test_by_period.csv             test log-loss of the strengths-only and full models before and after 31 March 2026
rating_coverage.csv            how often both players' ratings before the game are recorded, and their spread
rating_coefficients.csv        logistic models with the rating difference (per 100 points), fitted on the validation games
rating_test_metrics.csv        their test metrics on the test games with both ratings
rating_differences.csv         paired test log-loss differences between them, with set-resampled intervals
test_games.csv                 one row per test game, in random order: outcome (1 = first player won), the five models'
                               predictions, the three parts of the full model, format, game of set, forfeit, half of the
                               test period, played after 31 March 2026, rating difference (first minus second player,
                               NA if either is missing) and a random set number for resampling whole sets
log.txt                        what the script did
