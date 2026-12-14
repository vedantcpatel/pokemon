Files written by third_review_checks.R (all counts and summaries; no names of players, no battle or set ids).

exact_sd.csv                  per block: prior bound, exact Laplace SDs of single terms, sample SDs of the 1,000 draws
example_decisions.csv         the three pick examples: top two, their gap with its closed-form interval, exact and draw SDs
                              of the gap, posterior probability that the first beats the second, mean win probabilities;
                              *_draws columns: the same interval and probability read from the 1,000 draws
example_swap.csv              the best single change to the common sheet on the log-odds and the probability scales,
                              with closed-form intervals (*_draws: read from the draws)
completion_policy.csv         the three pick examples with usage and with uniform completions: top picks, overlap, value lost
pooled_completions.csv        how often the pooled entry fills an open slot, and the picks without those completions
test_differences_by_player.csv  test log-loss differences with standard errors for games, sets, and games sharing a player
test_players.csv              distinct test players and how many test games each plays
refit_decisions.csv           (--refits) how often each example's pick comes first when the training sets are resampled
refit_firsts.csv              (--refits) every candidate that came first in a refit, with its share
log.txt                       what the script did
