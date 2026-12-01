# Bradley–Terry side — data, baseline numbers, and avenues

## 1. The input (`python -m vgcdata bt`)

Per regulation (Bo1 and Bo3 files pooled — same legal Pokémon, the Bo3 flag stays in
`matches.format_id`), the builder writes:

| file | contents |
|---|---|
| `matches.parquet` | one row per game: `winner_p1` (y), `elo_p1/elo_p2/elo_diff` (ladder games only), `rated_kind`, `result_type` (ko / forfeit), `series_id`, `game_number`, `date`, `split` (train/valid/test, time-ordered, series-aware), player names |
| `design_long.parquet` | `(battle_id, unit, x)` with `x = (#unit on p1) − (#unit on p2) ∈ {−1, +1}`; mirrors (0) omitted |
| `design.npz` | the same as a SciPy CSR matrix, rows aligned with `matches`, columns = `columns.json` |
| `units.parquet` | every unit with `n_games`, `n_wins`, `raw_winrate`, `kept` (≥ `--min-games`), `col`; rare units pooled into `OTHER` |
| `pairs.parquet` | co-occurrence counts of kept unit pairs on the same team, with wins — the support table for interaction terms |
| `_manifest.json` | options + cleaning report (how many games were dropped and why) |

Three variants are built by default and live side by side under `data/bt/`:

* `species_sheet` — unit = species/form as written on the sheet, team = the 6 shown (fully observed)
* `species_role_sheet` — unit = `species:role`, role ∈ {physical, special, mixed, support} from the move categories (`vgcdata.roles`)
* `species_brought` — unit = species, team = the ≤4 that actually appeared (85 % of sides fully revealed)

Cleaning (shared with the NN side, `vgcdata.clean`): drop games with game-changing extra rules
(Inverse Mod, Scalemons, Terastal Clause, …; benign ones like "Tera Type Preview" are kept),
drop ties and timeouts, keep forfeits but flag them. On Reg G 2024 that keeps 22,759 of 22,918.

## 2. What the sample looks like (Reg G 2024, species, sheet)

* 670 distinct species/forms; 212 have ≥100 games and cover 95.5 % of team slots; 209 species have <10 games.
* 13,398 species pairs ever share a team (of 224k possible); 944 pairs have ≥100 co-occurrences.
* A ridge logistic fit of the additive model on the time-ordered train split scores **0.683 log-loss /
  55.1 % accuracy** on the held-out later games (chance: 0.693 / 50 %). That is the number every
  richer model has to beat. The strongest / weakest species by log-strength are plausible
  (Zacian, Enamorus-T, Terapagos up; Toxapex, Ludicolo, Jumpluff down), and the raw win rates of the
  most-used species all sit at 49–52 % — usage and strength are nearly uncorrelated at the top.
* p1 wins 51.7 % of games in this sample. Side is assigned by Showdown, but check whether an intercept
  is warranted (it may reflect who challenged whom in tournament rooms).

## 3. Avenues

**Shrinkage instead of thresholds.** The ridge penalty already pulls a 1-game species to ~0; make that
explicit as a Gaussian prior on `w` and report posterior intervals (Hessian at the optimum, or a
bootstrap over games). Then the `OTHER` bucket and the 100-game cutoff become reporting conveniences
rather than modelling decisions. Caron & Doucet (2012, Bayesian BT via latent variables) and the
Pólya-Gamma logistic augmentation give exact Gibbs samplers for this.

**Species × role as a hierarchy.** `species_role_sheet` gives ~240 units for Reg G. Most species are
one role (Incineroar 99.6 % physical, Whimsicott 95 % support) but some split meaningfully (Farigiraf
42/57 special/support, Ting-Lu 79/17 physical/support, Flutter Mane 80/20 special/support).
Fixed-damage, stat-drop and pivot attacks (Ruination, Snarl, Icy Wind, U-turn…) do not count as
attacks when assigning the role. Fit
`w_species + δ_species:role` with a second ridge on δ so a rare role variant inherits the species
strength. Compare held-out log-loss against the flat species model — that is the test of whether
"set" matters beyond species.

**Pairwise interactions.** Two cheap routes: explicit terms for pairs with ≥100 co-occurrences
(~950 parameters, from `pairs.parquet`), or the low-rank form `α_ij = u_i·u_j` in `shared/docs/model-notes-bradley-terry.tex`
(d = 8–16 → ~3k parameters covering every pair). Fit the low-rank model by alternating ridge steps
initialised from the additive fit. The `u` vectors are a by-product worth plotting (Pokémon that
interact alike end up close).

**Player skill as a covariate.** Elo is present for ladder games (all of the big 2025/2026 Bo3 files).
Add `elo_diff` (scaled) as a fixed effect; compare species strengths with and without it. Without it,
species used by stronger players look stronger than they are. For tournament games (no Elo), a
player random effect keyed on `p1_name`/`p2_name` does the same job.

**Brought-4 versus sheet-6.** The sheet is the pre-matchup decision; the brought-4 is conditional on
the opponent. Fit both; the difference in a species' strength between them measures how much of its
value is "being brought in the right matchups".

**Time.** Metagames drift within a regulation (new sets, bans of nothing but fashion). Fit by month
or add a random walk on `w` over months and see which species rise and fall.

**Dependence in Bo3.** Games 2–3 of a series reuse the same teams and players. Either treat the
series as the unit (first game only, or series winner), or cluster standard errors by `series_id`.

**Evaluation.** Always on the `test` split (later games), never on games of the same series as the
training data. Report log-loss, Brier and calibration, not only accuracy; compare against the
Elo-only model and against "always predict the higher-usage team".

**Identifiability.** With `OTHER` in the design and no intercept the model is identified up to the
usual BT constant; sum-to-zero or fix `OTHER = 0` for reporting.

## 4. R snippet

```r
library(arrow); library(Matrix)
d <- "data/bt/species_sheet/2024regg"
m <- read_parquet(file.path(d, "matches.parquet"))
l <- read_parquet(file.path(d, "design_long.parquet"))
u <- read_parquet(file.path(d, "units.parquet")); ku <- u$unit[u$kept]
X <- sparseMatrix(i = match(l$battle_id, m$battle_id), j = match(l$unit, ku), x = l$x,
                  dims = c(nrow(m), length(ku)), dimnames = list(NULL, ku))
y <- m$winner_p1; tr <- m$split == "train"; te <- m$split == "test"
# glmnet ridge logistic = penalised BT
library(glmnet)
fit <- glmnet(X[tr, ], y[tr], family = "binomial", alpha = 0, lambda = 1e-3, intercept = FALSE)
p <- predict(fit, X[te, ], type = "response")
-mean(y[te] * log(p) + (1 - y[te]) * log(1 - p))        # test log-loss
```
