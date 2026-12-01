# Informative priors for the Bradley–Terry model (brainstorm)

The Bradley–Terry model in `bt/model/model.qmd`:

$$
\operatorname{logit} P(A \text{ wins}) = \sum_{i \in A} \beta_i - \sum_{j \in B} \beta_j
  + \sum_{i<i' \in A} \theta_{ii'} - \sum_{j<j' \in B} \theta_{jj'}
  + \sum_{i \in A,\, j \in B} \delta_{ij}, \qquad \delta_{ji} = -\delta_{ij}.
$$

Today every β, θ and δ has a flat (Firth) or zero-centred (ridge) prior, so a pair term can only be
learned from games in which that pair met. That is why the model is restricted to the 15 most-used
species and still predicts at coin-flip level. The neural side found that most of what those terms
should hold is predictable from outside knowledge: 38 summaries from the damage calculator, Smogon's
counter and teammate statistics, strategy rules and the written analyses predict games almost as well
as knowing which Pokémon are on the sheets (`knowledge_ridge.csv`). The idea is to put that knowledge
into the priors, so the data only have to estimate departures from it.

## 1. Priors for the interactions

Centre each pair term on what the outside sources say about that pair:

$$
\delta_{ij} \sim N\big(m_{ij}^\top \lambda,\ \tau_\delta^2\big), \qquad
\theta_{ii'} \sim N\big(s_{ii'}^\top \kappa,\ \tau_\theta^2\big)
$$

- $m_{ij}$, antisymmetric in (i, j), one row per pairing, all already computed per pair in
  `nn/src/vgcnn/knowledge.py` (`build()["mats"]`, species level via the modal set):
  damage i deals to j minus damage j deals to i (share of HP, best move, `nn/calc/damage_table.mjs`);
  +1 / −1 for who moves first; +1 / −1 for who wins a one-on-one; Smogon's counter score
  (logit of how often i removes j minus the reverse, shrunk); the written analyses' "i beats j" count
  minus the reverse.
- $s_{ii'}$, symmetric: Smogon teammate log-lift, the analyses' partner count, same-weather setter and
  user, Trick Room setter and slow attacker, both weak to the same type.
- Because $m_{ji} = -m_{ij}$, the prior respects the antisymmetry of δ automatically.

What λ should be. The neural fits give a starting point: in the ridge model, one full HP bar of damage
advantage in a pairing is worth about 0.033 log-odds and moving first about 0.008 (2026 F, 2025 G and I).
Three ways to set it, from most to least "prior":

1. **Fixed from outside the data**: λ from an earlier regulation (or the 2026 F fit when modelling
   2025 G), τ chosen on validation. Cleanest story: the prior really is prior.
2. **Hierarchical (estimated jointly)**: λ, κ ~ N(0, 1), τ ~ half-normal(0, 0.1). The data decide how
   much to trust each source; with τ → 0 the model becomes the 38-summary model, with τ → ∞ it becomes
   today's model. The posterior of τ answers "how much matchup structure is there beyond what the
   mechanics explain?"
3. **Empirical Bayes**: estimate λ, κ by a first logistic regression on the summaries only (training
   games), then fit the BT model with those prior means fixed.

## 2. Priors for the base strengths

$$
\beta_i \sim N\big(x_i^\top \gamma,\ \tau_\beta^2\big)
$$

with $x_i$: base stats (or base-stat total), types, Smogon usage (log) from the months before the
validation games, and the species' strength in the previous regulation (the model-1 rating or the BT
score), when it was legal. Rare species then shrink toward what their profile predicts, not toward the
average Pokémon. Forms (Urshifu, Ogerpon, Ursaluna) can share a parent effect: $\beta_{\text{form}} =
\beta_{\text{parent}} + \epsilon$.

Avoid putting the neural model's own rating from the same training games in $x_i$: that uses the data
twice and makes the intervals too narrow.

## 3. What this buys

- **All species, not just the top 15.** With informative priors, every β, θ and δ is identified
  (a pair never seen falls back to its prior mean), so the model can be fitted on all games instead of
  the 2 % subset. That alone should move it from coin flip to around the token model.
- **Interpretable departures.** The posterior of $\delta_{ij} - m_{ij}^\top\lambda$ shows which matchups
  play out differently from what the mechanics predict (an item, a common tera, a strategy the
  calculator does not see).
- **A test of the sources.** The posterior of λ and κ, and of τ, says which outside source carries
  information. The neural side found the damage calculator dominant and within-team synergy negligible;
  the BT version would show it with intervals.
- **Sum-to-zero constraints become optional.** The prior identifies the parameters. If you keep them,
  centre the prior means too (subtract each species' mean prior δ).

## 4. How to fit it

From easiest to most complete:

1. **MAP via a penalised logistic regression with prior means.** Reparameterise
   $\delta_{ij} = m_{ij}^\top\lambda + \epsilon_{ij}$: the design gets the summed features
   $\sum_{ij} m_{ij}$ as ordinary columns (coefficients λ, lightly penalised) plus the pair indicators
   (coefficients ε, ridge-penalised with $1/\tau^2$). `glmnet(..., alpha = 0, penalty.factor = ...)`
   gives a separate penalty per block. This is exactly the neural side's "ridge with pairs + summaries"
   member, so the two analyses meet here.
2. **`arm::bayesglm`** takes a prior mean and scale per coefficient (`prior.mean`, `prior.scale`,
   `prior.df = Inf` for normal), a drop-in replacement for the Firth fit with option 1 (λ fixed).
3. **`brms` / Stan** for the full hierarchical model: write the ±1 design columns as before, give δ a
   non-centred prior `delta = M %*% lambda + tau * z`, `z ~ std_normal()`. With hundreds of species and
   thousands of pairs, use `cmdstanr` with sparse matrices, or Pathfinder / variational inference to start.

## 5. How to check it

- Same split and test games as the neural comparison (`nn/scripts/bt_export.py`, `nn/scripts/bt_comparison.R`),
  scored on all games and on the top-15 subset.
- Prior predictive check: simulate outcomes from the prior alone; it should already beat 50 %.
- Sensitivity to τ (0.01, 0.05, 0.1, ∞), and LOO (`loo`) to compare prior choices.
- Shrinkage plot: prior mean against posterior mean for every δ with 30+ meetings.

## 6. First results (posterior mode; `python -m vgcnn btprior`)

Fitted on all games (not only the top-15 species), with the τs chosen on the validation games; test
log-loss:

| model | 2026 F | 2025 G | 2025 H | 2025 I |
|---|---|---|---|---|
| ridge Bradley–Terry, species only | 0.6859 | 0.6835 | 0.6891 | 0.6781 |
| ridge Bradley–Terry with pair terms (zero-centred) | 0.6826 | 0.6795 | 0.6864 | 0.6749 |
| prior on species only | 0.6857 | 0.6831 | 0.6893 | 0.6784 |
| priors on species and pairs (full) | 0.6820 | 0.6805 | 0.6862 | 0.6738 |
| prior means only (all τ = 0) | 0.6860 | 0.6855 | 0.6893 | 0.6823 |

On the 366 2026 F test games the `model.qmd` fit covers, the full prior model is better than it by 0.0096
[0.0004, 0.019], mostly because it uses all games. On all games the priors do not reliably help (from
0.0011 better to 0.0011 worse than zero-centred pair terms): with this much data the common pairs are
estimated well without them. The pair-prior weights are largest for the damage exchange, speed order and
Smogon counter rate. The species prior extrapolates oddly for rare species, so better species covariates
(or the previous regulation's strengths) are the first thing to improve. Species-level models stay behind
model 1 (0.669–0.684): items, moves and tera matter. The priors should matter most for a full Bayesian fit
(intervals) and for small samples, such as early in a new regulation.
