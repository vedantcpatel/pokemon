"""Command line interface.

    python -m vgcnn fit       --regulation 2026regf --out nn/outputs/2026regf [--seeds 5] [--no-elo]
    python -m vgcnn synergy   --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn bootstrap --regulation 2026regf --out nn/outputs/2026regf [--reps 20]
    python -m vgcnn bringlead --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn preview   --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn sets      --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn matchup   --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn turns     --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn checks    --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn forfeits  --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn seeds     --regulation 2026regf --out nn/outputs/2026regf [--seeds 3]
    python -m vgcnn blackbox  --regulation 2026regf --out nn/outputs/2026regf --search   (once)
    python -m vgcnn blackbox  --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn benchmark --regulation 2026regf --out nn/outputs/2026regf [--simulate]
    python -m vgcnn knowledge --regulation 2026regf --out nn/outputs/2026regf --smogon <folder>
    python -m vgcnn best      --regulation 2026regf --out nn/outputs/2026regf --smogon <folder>
    python -m vgcnn example   --regulation 2026regf --out nn/outputs/2026regf --smogon <folder> [--battle <id>]
    python -m vgcnn ridgeparts --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn calibration --regulation 2026regf --out nn/outputs/2026regf
    python -m vgcnn rankings  --regulation 2026regf --out nn/outputs/2026regf --smogon <folder>
    python -m vgcnn leak      --regulation 2026regf --out nn/outputs/2026regf --smogon <folder>

fit        model 1 (additive ratings): baselines, several seeds, species-only ablation, Elo + team
           variant on the rated games; writes metrics.json, species_ratings.csv, config_ratings.csv,
           team_ratings.csv, species_ratings_elo.csv, model_seed<k>.pt
synergy    model 2 on top of model_seed0.pt: DeepSets and set-transformer synergy terms, plus the
           low-rank matchup term; writes synergy_metrics.json, team_ratings_synergy.csv, pair_synergy.csv
bootstrap  refits model 1 on training sets resampled by Bo3 series; writes species_ratings_bootstrap.csv
           with 90 % intervals for each species' rating and rank
bringlead  model 3; writes bringlead_metrics.json, species_bring.csv
preview    model 4 (needs model_seed0.pt, and bringlead.pt for the decision analysis); writes
           preview_metrics.json, preview_species.csv, preview_decisions.csv
sets       best-rated configuration per species under model_seed0.pt; writes set_recommendations.csv
matchup    model 5, the unconstrained team-vs-team network, and the transitivity checks (observed
           head-to-head results among the most-played sheets, and the model's predicted matrix);
           writes matchup_metrics.json
turns      model 6, win probability from the game state at the start of each turn, against the
           sheets-only model and the "more Pokemon left" rule turn by turn; writes turn_metrics.json,
           turn_by_turn.csv, win_probability_examples.csv
checks     calibration of model 1, model 1 + Elo and the turn model (calibration.csv), and which state
           features the turn model relies on (turn_features.csv); writes checks_metrics.json
forfeits   model 1 refitted on games that ended by knock-out, compared on all and on knock-out test
           games, with the change in species ratings; writes forfeit_metrics.json, species_ratings_ko.csv
seeds      the synergy, team-vs-team and leads-only models refitted with further seeds, each against
           model 1 with the same seed, to see whether their small gains exceed seed-to-seed noise;
           writes seed_metrics.json
blackbox   model 7, a black-box predictor with no per-Pokemon rating.  With --search, a staged search
           over inputs and network size on this regulation's validation games, saved to
           nn/outputs/blackbox_configs.json; without, the chosen configurations fitted with several
           seeds and compared with model 1 on the test games; writes blackbox_search.csv,
           blackbox_metrics.json
benchmark  standard alternatives on the same sheets and split (ridge logistic with and without pairwise
           interactions, factorization machines, gradient-boosted trees) against model 1; writes
           benchmark.csv.  With --simulate, outcomes drawn from a known additive / synergy / counter
           truth on the real sheets; writes benchmark_simulation.csv
knowledge  the matchup study: per-game summaries of who beats and who suits whom from Smogon's usage
           statistics, the damage calculator (needs node and `npm install` in nn/calc/), strategy rules
           and Smogon's written analyses, added to the token ridge model (knowledge_ridge.csv,
           knowledge_coefficients.csv, knowledge_species_pairs.csv), within-team synergy against cross-team
           matchups (knowledge_synergy.csv); the lead-vs-lead matchup given the
           leads (knowledge_leads.csv); player terms for piloting (knowledge_piloting.csv,
           knowledge_players.csv); and model 8, model 1 plus learned pairing terms (knowledge_model8.csv,
           knowledge_pair_surface.csv)
best       the best pre-game models: with additive Pokémon strengths (ridge with pair terms, boosted
           trees, model 1 + summaries) and without (the same kinds on the matchup summaries only), each
           stacked on validation, with and without player information; saved under best/ with every
           game's predictions; best_models.csv, and best_vs_bradley_terry.csv on the games the
           Bradley-Terry model covers (needs bt_comparison_predictions.csv)
example    one game taken apart under the saved best sheets-only model (needs best/ and nn/calc/): the 36
           pairings, each member's share of the stack, the ridge by block and by summary, the network's
           four parts and twelve ratings, and the predicted brings; writes example/example_<table>.csv
ridgeparts each block of the saved ridge member (tokens, format, set combinations, same-team pairs,
           cross-team pairs, summaries): how much it moves the predictions, and the test log-loss when the
           ridge is refitted without it; writes ridge_blocks.csv (needs best/)
rankings   from the saved best sheets-only model: every set's and species' rating by the network member,
           the best and worst opponents of the most used species by the regression's cross-team terms,
           and the most played team sheets' average win probability against a field of test-period
           opponents (new pairings, every summary computed afresh); writes rankings_sets.csv,
           rankings_species.csv, rankings_counters.csv, rankings_teams.csv
leak       win rate by how many of a side's Pokémon were revealed (why the brought Pokémon are not inputs),
           and, on the games where both fours were revealed, what restricting the matchups to the actual
           leads or the actual four would add; writes leak_reveal.csv, leak_actual_four.csv
calibration predicted against observed win rates on the test games for each saved stacked model, with
           the calibration slope; writes best_calibration.csv (needs best/)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def _clean(d):
    """Drop the private prediction arrays before writing JSON."""
    if isinstance(d, dict):
        return {(k if isinstance(k, str) else str(k)): _clean(v) for k, v in d.items()
                if not (isinstance(k, str) and k.startswith("_"))}
    if isinstance(d, list):
        return [_clean(v) for v in d]
    return d


def _logger(out: Path):
    out.mkdir(parents=True, exist_ok=True)
    f = open(out / "log.txt", "a")
    def log(msg=""):
        print(msg, flush=True); f.write(msg + "\n"); f.flush()
    return log


def _dataset(a, log):
    from .data import build_dataset
    t0 = time.time()
    ds = build_dataset(a.regulation, processed=a.processed, min_count=a.min_count)
    counts = pd.Series(ds.split).value_counts().to_dict()
    log(f"{a.regulation}: {ds.n():,} games {counts}; vocab " +
        ", ".join(f"{k} {len(v) - 1}" for k, v in ds.vocab.items()) + f"  ({time.time() - t0:.0f}s)")
    return ds


def _load_base(a, ds):
    from .model import AdditiveRatingNet
    path = a.out / "model_seed0.pt"
    if not path.exists():
        raise SystemExit(f"{path} not found: run `python -m vgcnn fit` for this regulation first")
    base = AdditiveRatingNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups))
    base.load_state_dict(torch.load(path))
    base.eval()
    return base


def cmd_fit(a, log):
    from .train import (fit, evaluate, baselines, pokemon_ratings, species_ratings, team_ratings,
                        paired_difference)
    ds = _dataset(a, log)
    ds.save_vocab(a.out / "vocab.json")
    results = {"regulation": a.regulation, "n_games": ds.n(),
               "splits": pd.Series(ds.split).value_counts().to_dict(),
               "vocab_sizes": {k: len(v) - 1 for k, v in ds.vocab.items()}}
    base = baselines(ds)
    results["baselines"] = base
    for k, v in base.items():
        log(f"baseline {k:<18} logloss {v['logloss']:.4f}  acc {v['accuracy']:.3f}  n {v['n']:,}")

    results["model"] = []
    runs = []
    te = ds.idx("test")
    for seed in range(a.seeds):
        log(f"\nmodel 1, seed {seed}")
        model = fit(ds, seed=seed, epochs=a.epochs, log=log)
        res = evaluate(model, ds)
        res["seed"] = seed
        results["model"].append(res)
        log(f"test logloss {res['logloss']:.4f} [{res['logloss_ci'][0]:.4f}, {res['logloss_ci'][1]:.4f}]  "
            f"acc {res['accuracy']:.3f}")
        torch.save(model.state_dict(), a.out / f"model_seed{seed}.pt")
        cfg = pokemon_ratings(model, ds); cfg["seed"] = seed
        runs.append(cfg)
        if seed == 0:
            team_ratings(model, ds).to_csv(a.out / "team_ratings.csv", index=False)
            p_team = res["_p"]

    ridge_vs = None
    if not a.no_ablation:
        log("\nspecies-only ablation, seed 0")
        m0 = fit(ds, seed=0, epochs=a.epochs, species_only=True, log=log)
        results["species_only"] = evaluate(m0, ds)
        results["full_minus_species_only"] = paired_difference(p_team, results["species_only"]["_p"], ds.y[te],
                                                               ds.group[te])
        log(f"species-only test logloss {results['species_only']['logloss']:.4f}; full minus species-only "
            f"{results['full_minus_species_only']['diff']:+.4f} {results['full_minus_species_only']['ci']}")

    cfg_all = pd.concat(runs)
    cfg = (cfg_all.groupby(["species_id", "config"])
                  .agg(rating=("rating", "mean"), rating_sd=("rating", "std"), games=("games", "first"),
                       in_vocab=("in_vocab", "first"))
                  .reset_index().sort_values("rating", ascending=False))
    cfg.to_csv(a.out / "config_ratings.csv", index=False)
    per_seed = pd.concat([species_ratings(r)["rating"].rename(f"seed{r['seed'].iloc[0]}") for r in runs], axis=1)
    sp = species_ratings(cfg.drop(columns="rating_sd"))
    sp["rating_sd_seeds"] = per_seed.reindex(sp.index).std(axis=1)
    sp.to_csv(a.out / "species_ratings.csv")

    has_elo = ~np.isnan(ds.elo_diff)
    if not a.no_elo and "elo_only" in base:
        log("\nmodel 1 + Elo, seed 0")
        me = fit(ds, seed=0, epochs=a.epochs, use_elo=True, log=log)
        torch.save(me.state_dict(), a.out / "model_elo.pt")
        rated = te[has_elo[te]]
        res_e = evaluate(me, ds, rows=rated)
        res_team_rated = evaluate(_reload(a, ds, 0), ds, rows=rated)
        results["elo_team"] = {
            "rated_test": res_e,
            "team_only_on_rated_test": res_team_rated,
            "elo_coef_per_400": float(me.elo_coef.item()),
            "elo_team_minus_elo_only": paired_difference(res_e["_p"], base["elo_only"]["_p"], ds.y[rated],
                                                         ds.group[rated]),
            "elo_team_minus_team_only": paired_difference(res_e["_p"], res_team_rated["_p"], ds.y[rated],
                                                          ds.group[rated]),
        }
        sp_e = species_ratings(pokemon_ratings(me, ds))
        sp_e.to_csv(a.out / "species_ratings_elo.csv")
        common = sp.index[sp["games"] >= 500].intersection(sp_e.index)
        results["elo_team"]["rating_spearman_vs_team_only"] = float(
            sp.loc[common, "rating"].rank().corr(sp_e.loc[common, "rating"].rank()))
        e = results["elo_team"]
        log(f"rated test games {len(rated):,}: elo-only {base['elo_only']['logloss']:.4f}  "
            f"team-only {res_team_rated['logloss']:.4f}  elo+team {res_e['logloss']:.4f}")
        log(f"elo+team minus elo-only {e['elo_team_minus_elo_only']['diff']:+.4f} {e['elo_team_minus_elo_only']['ci']}; "
            f"coef {e['elo_coef_per_400']:.3f} per 400 Elo; rating rank correlation with team-only "
            f"{e['rating_spearman_vs_team_only']:.3f} (species with 500+ slots)")

    lls = [r["logloss"] for r in results["model"]]
    results["model_summary"] = {"logloss_mean": float(np.mean(lls)), "logloss_sd": float(np.std(lls)),
                                "accuracy_mean": float(np.mean([r["accuracy"] for r in results["model"]]))}
    (a.out / "metrics.json").write_text(json.dumps(_clean(results), indent=1, default=float))
    log(f"\ntop 15 species with 100+ slots (rating = log-odds per team slot, 0 = average slot):")
    log(sp[sp.games >= 100].head(15).round(3).to_string())


def _reload(a, ds, seed):
    from .model import AdditiveRatingNet
    m = AdditiveRatingNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups))
    m.load_state_dict(torch.load(a.out / f"model_seed{seed}.pt")); m.eval()
    return m


def cmd_synergy(a, log):
    from .train import fit_synergy, evaluate, paired_difference, team_ratings, pair_synergy, synergy_all, _rate_all
    ds = _dataset(a, log)
    base = _load_base(a, ds)
    te = ds.idx("test")
    res_base = evaluate(base, ds)
    prev = a.out / "synergy_metrics.json"
    out = json.loads(prev.read_text()) if prev.exists() else {}
    out["model1"] = res_base
    log(f"model 1 (seed 0) test logloss {res_base['logloss']:.4f}")
    best = None
    variants = (("deepsets", "deepsets", 0), ("transformer", "transformer", 0),
                ("transformer_matchup4", "transformer", 4), ("joint_transformer", "transformer", 0))
    wanted = set(a.variants.split(",")) if a.variants else {v[0] for v in variants}
    for name, kind, k in variants:
        if name not in wanted:
            continue
        log(f"\nmodel 2: {name}")
        joint = name.startswith("joint")
        m = fit_synergy(ds, None if joint else base, kind=kind, matchup_k=k, epochs=a.epochs, log=log,
                        tag=f"{name} ")
        r = evaluate(m, ds)
        r["minus_model1"] = paired_difference(r["_p"], res_base["_p"], ds.y[te], ds.group[te])
        _, f_sum = _rate_all(m.base, ds); g = synergy_all(m, ds)
        rows = ds.idx("test")
        s = f_sum[rows] + g[rows]
        r["var_additive_over_var_total"] = float(np.var(f_sum[rows]) / np.var(s))
        r["var_synergy_over_var_total"] = float(np.var(g[rows]) / np.var(s))
        out[name] = r
        log(f"{name}: test logloss {r['logloss']:.4f}; minus model 1 {r['minus_model1']['diff']:+.4f} "
            f"{[round(x, 4) for x in r['minus_model1']['ci']]}; Var(sum f)/Var(s) {r['var_additive_over_var_total']:.3f}")
        torch.save(m.state_dict(), a.out / f"synergy_{name}.pt")
        if k == 0 and not joint and (best is None or r["logloss"] < best[0]):
            best = (r["logloss"], name, m)
    if best is None:                       # only non-rating variants were run: keep the earlier tables
        (a.out / "synergy_metrics.json").write_text(json.dumps(_clean(out), indent=1, default=float))
        return
    name, m = best[1], best[2]
    teams = team_ratings(m, ds)
    teams.to_csv(a.out / "team_ratings_synergy.csv", index=False)
    pairs = pair_synergy(teams)
    pairs.to_csv(a.out / "pair_synergy.csv", index=False)
    out["ratings_from"] = name
    (a.out / "synergy_metrics.json").write_text(json.dumps(_clean(out), indent=1, default=float))
    log(f"\nstrongest synergy pairs ({name}, pairs on 30+ distinct sheets):")
    log(pairs.head(12)[["a", "b", "teams", "games", "pair_mean", "interaction"]].round(3).to_string(index=False))
    log(f"\nstrongest teams with 50+ games:")
    log(teams[teams.games >= 50].head(10).round(3).to_string(index=False))


def cmd_bootstrap(a, log):
    from .train import fit, pokemon_ratings, species_ratings
    ds = _dataset(a, log)
    tr = ds.idx("train")
    codes, inv = np.unique(ds.group[tr], return_inverse=True)
    members = pd.Series(np.arange(len(tr))).groupby(inv).apply(lambda s: s.to_numpy()).to_list()
    rng = np.random.default_rng(a.seed)
    reps = []
    for r in range(a.reps):
        pick = rng.integers(0, len(codes), len(codes))
        rows = tr[np.concatenate([members[i] for i in pick])]
        t0 = time.time()
        m = fit(ds, seed=1000 + r, epochs=a.epochs, train_rows=rows, log=lambda *_: None)
        sp = species_ratings(pokemon_ratings(m, ds))["rating"].rename(f"rep{r}")
        reps.append(sp)
        log(f"bootstrap {r + 1}/{a.reps} ({time.time() - t0:.0f}s)")
        pd.concat(reps, axis=1).to_csv(a.out / "species_ratings_bootstrap_reps.csv")
    R = pd.concat(reps, axis=1)
    slots = species_ratings(pokemon_ratings(_reload(a, ds, 0), ds))["games"] if (a.out / "model_seed0.pt").exists() else None
    ranks = R.rank(ascending=False)
    out = pd.DataFrame({"rating_mean": R.mean(1), "rating_lo90": R.quantile(0.05, axis=1),
                        "rating_hi90": R.quantile(0.95, axis=1), "rank_median": ranks.median(1),
                        "rank_lo90": ranks.quantile(0.05, axis=1), "rank_hi90": ranks.quantile(0.95, axis=1)})
    if slots is not None:
        out["slots"] = slots
    out = out.sort_values("rating_mean", ascending=False)
    out.to_csv(a.out / "species_ratings_bootstrap.csv")
    top = out[out.get("slots", pd.Series(1000, index=out.index)) >= 500].head(15)
    log("\ntop 15 species with 500+ slots, 90 % bootstrap intervals:")
    log(top.round(3).to_string())


def cmd_bringlead(a, log):
    from .bringlead import fit_bringlead, evaluate_sets, naive_baseline, species_bring_table
    ds = _dataset(a, log)
    te = ds.idx("test")
    g1 = te[ds.game_number[te] == 1]
    out = {"baseline_test": naive_baseline(ds, te), "baseline_test_game1": naive_baseline(ds, g1)}
    log(f"naive baseline test: bring exact {out['baseline_test']['bring']['exact']:.3f} "
        f"overlap {out['baseline_test']['bring']['overlap']:.2f}; lead exact {out['baseline_test']['lead']['exact']:.3f}")
    m = fit_bringlead(ds, epochs=a.epochs, log=log)
    torch.save(m.state_dict(), a.out / "bringlead.pt")
    out["model_test"] = evaluate_sets(m, ds, te)
    out["model_test_game1"] = evaluate_sets(m, ds, g1)
    for split in ("test", "test_game1"):
        mm, bb = out[f"model_{split}"], out[f"baseline_{split}"]
        log(f"{split}: bring exact {mm['bring']['exact']:.3f} (baseline {bb['bring']['exact']:.3f}), overlap "
            f"{mm['bring']['overlap']:.2f} ({bb['bring']['overlap']:.2f}), logloss {mm['bring']['logloss']:.3f} "
            f"(uniform {np.log(15):.3f}); lead exact {mm['lead']['exact']:.3f} ({bb['lead']['exact']:.3f}), "
            f"logloss {mm['lead']['logloss']:.3f}")
    tab = species_bring_table(m, ds, te)
    tab.to_csv(a.out / "species_bring.csv")
    (a.out / "bringlead_metrics.json").write_text(json.dumps(out, indent=1, default=float))
    log("\nmost matchup-dependent species (sd of predicted bring probability across test games, 300+ slots):")
    log(tab[tab.slots >= 300].sort_values("p_bring_sd", ascending=False).head(12).round(3).to_string())


def cmd_preview(a, log):
    from .preview import fit_preview, full_rows, decision_analysis, species_status_table
    from .train import evaluate, paired_difference, predict
    from .model import BringLeadNet
    ds = _dataset(a, log)
    base = _load_base(a, ds)
    out = {}
    te = ds.idx("test")
    p_base = predict(base, ds, te)

    log("\nmodel 4, leads only (all games)")
    ml = fit_preview(ds, leads_only=True, epochs=a.epochs, log=log)
    r = evaluate(ml, ds)
    r["minus_model1"] = paired_difference(r["_p"], p_base, ds.y[te], ds.group[te])
    out["leads_all_games"] = r
    log(f"leads: test logloss {r['logloss']:.4f} (model 1 {evaluate(base, ds)['logloss']:.4f}); "
        f"minus model 1 {r['minus_model1']['diff']:+.4f} {[round(x, 4) for x in r['minus_model1']['ci']]}")

    fr = full_rows(ds)
    dsf = ds.subset(fr)
    tf = dsf.idx("test")
    log(f"\nmodel 4 on the {len(fr):,} of {ds.n():,} games where both players' four were revealed; "
        f"sheet-only, leads and full models all refitted on this subset so they compare like for like")
    from .train import fit, metrics
    m1f = fit(dsf, seed=0, epochs=a.epochs, log=log)
    mlf = fit_preview(dsf, leads_only=True, epochs=a.epochs, log=log)
    mf = fit_preview(dsf, leads_only=False, epochs=a.epochs, log=log)
    p_b, p_l, p_f = predict(m1f, dsf, tf), predict(mlf, dsf, tf), predict(mf, dsf, tf)
    y, grp = dsf.y[tf], dsf.group[tf]
    out["full_subset"] = {
        "n_games": int(len(fr)), "n_test": int(len(tf)),
        "model1": metrics(p_b, y), "leads": metrics(p_l, y), "full": metrics(p_f, y),
        "model1_trained_on_all_games": metrics(predict(base, dsf, tf), y),
        "leads_minus_model1": paired_difference(p_l, p_b, y, grp),
        "full_minus_leads": paired_difference(p_f, p_l, y, grp),
        "full_minus_model1": paired_difference(p_f, p_b, y, grp)}
    f = out["full_subset"]
    log(f"same {len(tf):,} test games: model 1 {f['model1']['logloss']:.4f} (acc {f['model1']['accuracy']:.3f}) -> "
        f"+ leads {f['leads']['logloss']:.4f} ({f['leads']['accuracy']:.3f}) -> + full brings "
        f"{f['full']['logloss']:.4f} ({f['full']['accuracy']:.3f}); full minus model 1 "
        f"{f['full_minus_model1']['diff']:+.4f} {[round(x, 4) for x in f['full_minus_model1']['ci']]}")
    torch.save(mf.state_dict(), a.out / "preview_full.pt")

    bl_path = a.out / "bringlead.pt"
    if bl_path.exists():
        bl = BringLeadNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups))
        bl.load_state_dict(torch.load(bl_path)); bl.eval()
        d = decision_analysis(mf, bl, dsf, tf)
        d.to_csv(a.out / "preview_decisions.csv", index=False)
        summ = {"sides": int(len(d)), "p_actual": float(d.p_actual.mean()), "p_model3": float(d.p_model3.mean()),
                "p_best": float(d.p_best.mean()), "share_same_as_model3": float(d.same_as_model3.mean()),
                "actual_minus_model3": float((d.p_actual - d.p_model3).mean()),
                "best_minus_actual": float((d.p_best - d.p_actual).mean())}
        rated = d.dropna(subset=["elo"]).copy()
        if len(rated) > 500:
            rated["elo_band"] = pd.qcut(rated["elo"], 4, labels=["Q1 (lowest)", "Q2", "Q3", "Q4 (highest)"])
            summ["by_elo"] = (rated.groupby("elo_band", observed=True)
                              .apply(lambda g: pd.Series({"sides": len(g), "elo_median": g.elo.median(),
                                                          "actual_minus_model3": (g.p_actual - g.p_model3).mean(),
                                                          "best_minus_actual": (g.p_best - g.p_actual).mean(),
                                                          "same_as_model3": g.same_as_model3.mean()}))
                              .reset_index().to_dict(orient="records"))
        out["decisions"] = summ
        log(f"\nteam-preview decisions on {len(d):,} test sides: P(win) actual {summ['p_actual']:.3f}, with model 3's "
            f"likeliest choice {summ['p_model3']:.3f}, best under model 4 {summ['p_best']:.3f}; "
            f"same choice as model 3 {summ['share_same_as_model3']:.1%}")
        for rec in summ.get("by_elo", []):
            log(f"  {rec['elo_band']:<13} median Elo {rec['elo_median']:.0f}: actual - model 3 {rec['actual_minus_model3']:+.4f}, "
                f"best - actual {rec['best_minus_actual']:+.4f}")
    else:
        log("bringlead.pt not found: run `vgcnn bringlead` first for the decision analysis")

    tab = species_status_table(mf, dsf, tf)
    tab.to_csv(a.out / "preview_species.csv")
    (a.out / "preview_metrics.json").write_text(json.dumps(_clean(out), indent=1, default=float))
    log("\nspecies whose value depends most on leading (300+ test slots; log-odds relative to the average "
        "Pokemon in the same status):")
    log(tab[tab.slots >= 300].sort_values("lead_minus_bench", ascending=False).head(10).round(3).to_string())


def cmd_sets(a, log):
    from .sets import recommend_sets, _Scorer
    from .train import fit
    from .model import AdditiveRatingNet
    ds = _dataset(a, log)
    base = _load_base(a, ds)
    model, label = base, "model 1"
    if not a.no_elo and (~np.isnan(ds.elo_diff)).sum() > 1000:
        # a set played by few people partly carries its players' skill: rank sets with the Elo-controlled model
        path = a.out / "model_elo.pt"
        me = AdditiveRatingNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups), use_elo=True)
        if path.exists():
            me.load_state_dict(torch.load(path)); me.eval()
        else:
            log("fitting model 1 + Elo for the set ratings")
            me = fit(ds, seed=0, epochs=a.epochs, use_elo=True, log=log)
            torch.save(me.state_dict(), path)
        model, label = me, "model 1 + Elo"
    t = recommend_sets(model, ds, min_species_slots=a.min_slots)
    other = _Scorer(base, ds) if model is not base else None
    if other is not None:
        for col in ("most_used", "best_played", "searched"):
            t[f"{col}_rating_no_elo"] = other(t[col].tolist())
    t["rated_with"] = label
    t.to_csv(a.out / "set_recommendations.csv", index=False)
    log(f"{len(t)} species with {a.min_slots}+ slots, rated with {label}; median gain over the most-used set: "
        f"best played {t.gain_best_played.median():+.3f}, searched {t.gain_searched.median():+.3f} (log-odds per slot)")
    show = t.sort_values("slots", ascending=False).head(10)
    for _, r in show.iterrows():
        log(f"\n{r.species_id} ({r.slots:,} slots)\n  most used   {r.most_used_rating:+.3f}  {r.most_used}  ({r.most_used_slots})"
            f"\n  best played {r.best_played_rating:+.3f}  {r.best_played}  ({r.best_played_slots})"
            f"\n  searched    {r.searched_rating:+.3f}  {r.searched}  ({r.searched_slots} played)")


def cmd_matchup(a, log):
    from .model import MatchupNet
    from .train import train_binary, evaluate, paired_difference, predict
    from .transitivity import empirical, empirical_elo, model_matrix
    ds = _dataset(a, log)
    base = _load_base(a, ds)
    te = ds.idx("test")
    r_base = evaluate(base, ds)
    out = {"model1": r_base}
    log(f"model 1 (seed 0) test logloss {r_base['logloss']:.4f}")

    torch.manual_seed(0)
    m = MatchupNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups))
    prev = a.out / "matchup_metrics.json"
    if a.transitivity_only and (a.out / "matchup.pt").exists() and prev.exists():
        m.load_state_dict(torch.load(a.out / "matchup.pt")); m.eval()
        out.update({k: v for k, v in json.loads(prev.read_text()).items() if k == "team_vs_team"})
        r = out["team_vs_team"]
    else:
        m = train_binary(m, ds, epochs=a.epochs, patience=4, log=log, tag="team-vs-team ")
        torch.save(m.state_dict(), a.out / "matchup.pt")
        r = evaluate(m, ds)
        r["minus_model1"] = paired_difference(r["_p"], r_base["_p"], ds.y[te], ds.group[te])
        out["team_vs_team"] = r
    log(f"team-vs-team: test logloss {r['logloss']:.4f} (acc {r['accuracy']:.3f}); minus model 1 "
        f"{r['minus_model1']['diff']:+.4f} {[round(x, 4) for x in r['minus_model1']['ci']]}")

    out["transitivity_empirical"] = {}
    for k, first in ((60, True), (150, True), (60, False)):
        e = empirical(ds, k=k, first_game_only=first)
        out["transitivity_empirical"][f"top{k}" + ("" if first else "_all_games")] = e
        if "p_value" in e:
            log(f"observed matchups among the {e['sheets']} most-played sheets ({e['edges']} pairs, {e['games']:,} "
                f"{'first games of series' if first else 'games incl. Bo3 games 2-3'}): "
                f"transitive share {e['transitive_share']:.3f}; weighted RSS {e['rss_weighted']:.1f} vs "
                f"{e['rss_expected_if_transitive']:.1f} expected from noise alone (p = {e['p_value']:.3f})")
        else:
            log(f"top {k}: {e.get('note')}")
    e = empirical_elo(ds, k=60)
    out["transitivity_elo_adjusted"] = e
    if "p_value" in e:
        log(f"skill-adjusted (rated first games, {e['sheets']} sheets, {e['pairs']} pairs, {e['games']:,} games): "
            f"a separate effect per pair improves the deviance by {e['deviance_pairs_vs_transitive']:.1f} vs "
            f"{e['deviance_expected_if_transitive']:.1f} expected if matchups were transitive (p = {e['p_value']:.3f})")
    else:
        log(f"skill-adjusted check: {e.get('note')}")
    out["transitivity_model"] = {"team_vs_team": model_matrix(m, ds, k=60), "model1": model_matrix(base, ds, k=60)}
    t = out["transitivity_model"]["team_vs_team"]
    log(f"team-vs-team predictions among the top {t['k']} sheets: transitive share {t['transitive_share']:.3f}; "
        f"mean |log-odds| {t['mean_abs_logodds']:.3f}, of which non-transitive {t['mean_abs_nontransitive']:.3f}")
    (a.out / "matchup_metrics.json").write_text(json.dumps(_clean(out), indent=1, default=float))


def cmd_turns(a, log):
    from .turns import build_turns, fit_turns, predict_turns, heuristic, _game_weighted_logloss
    from .train import predict, metrics, paired_difference
    ds = _dataset(a, log)
    t0 = time.time()
    td = build_turns(ds, processed=a.processed)
    log(f"{len(td.game):,} turn snapshots from {len(np.unique(td.game)):,} games ({time.time() - t0:.0f}s)")
    base = _load_base(a, ds)
    m = fit_turns(ds, td, epochs=a.epochs, log=log)
    torch.save(m.state_dict(), a.out / "turns.pt")

    rows = td.rows(ds, "test")
    y = ds.y[td.game[rows]]
    p_turn = predict_turns(m, ds, td, rows)
    p_sheet = predict(base, ds, td.game[rows])
    p_heur = heuristic(td, rows)
    w = 1.0 / td.n_turns[rows]
    out = {"test_turns": int(len(rows)), "test_games": int(len(np.unique(td.game[rows]))),
           "game_weighted_logloss": {"turn_model": _game_weighted_logloss(p_turn, y, w),
                                     "model1_sheets_only": _game_weighted_logloss(p_sheet, y, w)}}
    table = []
    for t in range(1, 16):
        sel = td.turn[rows] == t
        if sel.sum() < 200:
            break
        mt, ms = metrics(p_turn[sel], y[sel]), metrics(p_sheet[sel], y[sel])
        acc_h = float(np.mean(np.where(p_heur[sel] == 0.5, 0.5, (p_heur[sel] > 0.5) == (y[sel] > 0.5))))
        table.append({"turn": t, "games": int(sel.sum()), "share_of_games": float(sel.sum() / out["test_games"]),
                      "turn_model_logloss": mt["logloss"], "turn_model_acc": mt["accuracy"],
                      "sheets_only_logloss": ms["logloss"], "sheets_only_acc": ms["accuracy"], "heuristic_acc": acc_h})
    out["by_turn"] = table
    first = td.turn[rows] == 1
    out["turn1_minus_sheets_only"] = paired_difference(p_turn[first], p_sheet[first], y[first],
                                                      ds.group[td.game[rows][first]])
    pd.DataFrame(table).to_csv(a.out / "turn_by_turn.csv", index=False)

    # win-probability swings: how much P(p1 wins) moves between consecutive turn snapshots
    df = pd.DataFrame({"game": td.game[rows], "turn": td.turn[rows], "p": p_turn})
    df["swing"] = df.groupby("game")["p"].diff().abs()
    out["mean_swing_by_turn"] = df.groupby("turn")["swing"].mean().dropna().head(15).to_dict()
    biggest = df.dropna(subset=["swing"]).loc[lambda d: d.groupby("game")["swing"].idxmax()]
    out["turn_of_biggest_swing"] = biggest["turn"].value_counts(normalize=True).sort_index().head(15).to_dict()
    ex = np.random.default_rng(0).choice(np.unique(td.game[rows]), size=min(12, out["test_games"]), replace=False)
    df[df.game.isin(ex)].assign(battle_id=lambda d: ds.battle_id[d.game], p1_won=lambda d: ds.y[d.game]) \
        .to_csv(a.out / "win_probability_examples.csv", index=False)
    (a.out / "turn_metrics.json").write_text(json.dumps(_clean(out), indent=1, default=float))

    g = out["game_weighted_logloss"]
    log(f"\ntest games {out['test_games']:,}: game-weighted log-loss over all turns — turn model "
        f"{g['turn_model']:.4f}, sheets only {g['model1_sheets_only']:.4f}")
    d = out["turn1_minus_sheets_only"]
    log(f"at turn 1 (leads on the field, nothing has happened): turn model minus sheets only {d['diff']:+.4f} "
        f"{[round(x, 4) for x in d['ci']]}")
    log(pd.DataFrame(table).round(3).to_string(index=False))


def cmd_checks(a, log):
    from .checks import calibration_table, calibration_summary, turn_feature_importance
    from .turns import build_turns, TurnNet, predict_turns
    from .train import predict
    from .model import AdditiveRatingNet
    ds = _dataset(a, log)
    te = ds.idx("test")
    out, tables = {}, []

    def add(name, p, y, pv=None, yv=None):
        out[name] = calibration_summary(p, y, p_valid=pv, y_valid=yv)
        tables.append(calibration_table(p, y).assign(model=name))
        c = out[name]
        log(f"{name:<22} n {c['n']:>7,}  ECE {c['ece']:.4f}  largest bin gap {c['max_bin_gap']:.4f}  "
            f"calibration intercept {c['calibration_intercept']:+.3f}, slope {c['calibration_slope']:.3f}" +
            (f"  (validation slope {c['valid_calibration_slope']:.3f}; test log-loss {c['logloss']:.4f} -> "
             f"{c['logloss_recalibrated_on_valid']:.4f} recalibrated on validation)" if pv is not None else ""))

    base = _load_base(a, ds)
    va = ds.idx("valid")
    add("model 1", predict(base, ds, te), ds.y[te], predict(base, ds, va), ds.y[va])
    path = a.out / "model_elo.pt"
    if path.exists():
        me = AdditiveRatingNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups), use_elo=True)
        me.load_state_dict(torch.load(path)); me.eval()
        rated = te[~np.isnan(ds.elo_diff[te])]
        add("model 1 + Elo (rated)", predict(me, ds, rated), ds.y[rated])

    if (a.out / "turns.pt").exists():
        td = build_turns(ds, processed=a.processed)
        tm = TurnNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups))
        tm.load_state_dict(torch.load(a.out / "turns.pt")); tm.eval()
        rows = td.rows(ds, "test"); vrows = td.rows(ds, "valid")
        p = predict_turns(tm, ds, td, rows); y = ds.y[td.game[rows]]; t = td.turn[rows]
        add("turn model, all turns", p, y, predict_turns(tm, ds, td, vrows), ds.y[td.game[vrows]])
        add("turn model, turns 1-3", p[t <= 3], y[t <= 3])
        add("turn model, turns 6+", p[t >= 6], y[t >= 6])
        log("\nturn model: permutation importance (test, shuffled within turn number, 3 shuffles)")
        imp = turn_feature_importance(tm, ds, td, rows, reps=a.reps)
        out["turn_feature_importance"] = {"base_logloss": imp.attrs["base_logloss"],
                                          "table": imp.to_dict(orient="records")}
        imp.to_csv(a.out / "turn_features.csv", index=False)
        log(f"base game-weighted log-loss {imp.attrs['base_logloss']:.4f}")
        log(imp.round(4).to_string(index=False))
    else:
        log("turns.pt not found: run `vgcnn turns` first for the turn-model checks")
    pd.concat(tables).to_csv(a.out / "calibration.csv", index=False)
    (a.out / "checks_metrics.json").write_text(json.dumps(_clean(out), indent=1, default=float))


def cmd_forfeits(a, log):
    from .train import fit, evaluate, paired_difference, predict, metrics, pokemon_ratings, species_ratings
    ds = _dataset(a, log)
    ko = ds.result == "ko"
    tr, te = ds.idx("train"), ds.idx("test")
    out = {"forfeit_share": {s: float(1 - ko[ds.idx(s)].mean()) for s in ("train", "valid", "test")}}
    log(f"forfeits: {out['forfeit_share']['train']:.1%} of training games, {out['forfeit_share']['test']:.1%} of test games")
    base = _reload(a, ds, 0)
    p_all = predict(base, ds, te)
    out["model1_by_result"] = {r: metrics(p_all[ds.result[te] == r], ds.y[te][ds.result[te] == r])
                               for r in ("ko", "forfeit")}
    log("\nmodel 1 refitted on knock-out games only (train and validation)")
    m = fit(ds.subset(np.flatnonzero(ko)), seed=0, epochs=a.epochs, log=log)
    torch.save(m.state_dict(), a.out / "model_ko_only.pt")
    p_ko = predict(m, ds, te)
    kt = ko[te]
    out["all_test"] = {"model1": metrics(p_all, ds.y[te]), "ko_only_fit": metrics(p_ko, ds.y[te]),
                       "ko_only_minus_model1": paired_difference(p_ko, p_all, ds.y[te], ds.group[te])}
    out["ko_test"] = {"model1": metrics(p_all[kt], ds.y[te][kt]), "ko_only_fit": metrics(p_ko[kt], ds.y[te][kt]),
                      "ko_only_minus_model1": paired_difference(p_ko[kt], p_all[kt], ds.y[te][kt], ds.group[te][kt])}
    for k in ("all_test", "ko_test"):
        d = out[k]
        log(f"{k}: model 1 {d['model1']['logloss']:.4f}, KO-only fit {d['ko_only_fit']['logloss']:.4f}; "
            f"difference {d['ko_only_minus_model1']['diff']:+.4f} {[round(x, 4) for x in d['ko_only_minus_model1']['ci']]}")
    sp0 = species_ratings(pokemon_ratings(base, ds))
    sp1 = species_ratings(pokemon_ratings(_reload(a, ds, 1), ds)) if (a.out / "model_seed1.pt").exists() else None
    spk = species_ratings(pokemon_ratings(m, ds))
    tab = pd.DataFrame({"slots": sp0["games"], "rating_all_games": sp0["rating"], "rating_ko_only": spk["rating"]})
    tab["difference"] = tab["rating_ko_only"] - tab["rating_all_games"]
    tab = tab.sort_values("slots", ascending=False)
    tab.to_csv(a.out / "species_ratings_ko.csv")
    common = tab.index[tab["slots"] >= 500]
    rho = lambda u, v: float(u.loc[common].rank().corr(v.loc[common].rank()))
    top = lambda r: set(r.loc[common].sort_values(ascending=False).index[:20])
    out["ratings"] = {"species_500plus": int(len(common)),
                      "spearman_ko_vs_all": rho(spk["rating"], sp0["rating"]),
                      "top20_overlap_ko_vs_all": len(top(spk["rating"]) & top(sp0["rating"]))}
    if sp1 is not None:
        out["ratings"]["spearman_seed1_vs_seed0"] = rho(sp1["rating"], sp0["rating"])
        out["ratings"]["top20_overlap_seed1_vs_seed0"] = len(top(sp1["rating"]) & top(sp0["rating"]))
    r = out["ratings"]
    log(f"species ratings ({r['species_500plus']} species with 500+ slots): rank correlation KO-only vs all games "
        f"{r['spearman_ko_vs_all']:.3f} (two seeds of the same fit: {r.get('spearman_seed1_vs_seed0', float('nan')):.3f}); "
        f"top-20 overlap {r['top20_overlap_ko_vs_all']} ({r.get('top20_overlap_seed1_vs_seed0', '-')})")
    log("\nlargest rating changes, species with 500+ slots:")
    log(tab.loc[common].reindex(tab.loc[common, "difference"].abs().sort_values(ascending=False).index).head(10)
        .round(3).to_string())
    (a.out / "forfeit_metrics.json").write_text(json.dumps(_clean(out), indent=1, default=float))


def cmd_seeds(a, log):
    """Refit the small add-ons with more seeds, each against model 1 with the same seed."""
    from .train import fit_synergy, train_binary, paired_difference, predict
    from .preview import fit_preview
    from .model import MatchupNet
    ds = _dataset(a, log)
    te = ds.idx("test"); y, grp = ds.y[te], ds.group[te]
    path = a.out / "seed_metrics.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out.setdefault("runs", [])
    done = {(r["model"], r["seed"]) for r in out["runs"]}
    prev = {"synergy (transformer)": ("synergy_metrics.json", ["transformer", "minus_model1"]),
            "team vs team": ("matchup_metrics.json", ["team_vs_team", "minus_model1"]),
            "preview (leads)": ("preview_metrics.json", ["leads_all_games", "minus_model1"])}
    for name, (fn, keys) in prev.items():
        if (name, 0) not in done and (a.out / fn).exists():
            d = json.loads((a.out / fn).read_text())
            for k in keys:
                d = d[k]
            out["runs"].append({"model": name, "seed": 0, **d}); done.add((name, 0))
    vs = {k: len(v) for k, v in ds.vocab.items()}

    def matchup(seed):
        torch.manual_seed(seed)
        return train_binary(MatchupNet(vs, len(ds.side_groups)), ds, epochs=a.epochs, patience=4, seed=seed,
                            log=log, tag=f"team-vs-team seed {seed} ")

    for seed in range(a.seeds):
        base = _reload(a, ds, seed)
        p_base = predict(base, ds, te)
        builders = {"synergy (transformer)": lambda: fit_synergy(ds, base, kind="transformer", seed=seed, epochs=a.epochs,
                                                                 log=log, tag=f"synergy seed {seed} "),
                    "team vs team": lambda: matchup(seed),
                    "preview (leads)": lambda: fit_preview(ds, leads_only=True, seed=seed, epochs=a.epochs, log=log)}
        for name, build in builders.items():
            if (name, seed) in done:
                continue
            d = paired_difference(predict(build(), ds, te), p_base, y, grp)
            out["runs"].append({"model": name, "seed": seed, **d}); done.add((name, seed))
            log(f"{name}, seed {seed}: minus model 1 (seed {seed}) {d['diff']:+.4f} {[round(x, 4) for x in d['ci']]}")
            path.write_text(json.dumps(out, indent=1, default=float))
    runs = pd.DataFrame(out["runs"])
    runs["ci_excludes_0"] = runs["ci"].map(lambda c: c[1] < 0 or c[0] > 0)
    out["summary"] = (runs.groupby("model").agg(seeds=("seed", "size"), mean_diff=("diff", "mean"),
                                                sd_diff=("diff", "std"), min_diff=("diff", "min"),
                                                max_diff=("diff", "max"), ci_excludes_0=("ci_excludes_0", "sum"))
                      .reset_index().to_dict(orient="records"))
    m1 = json.loads((a.out / "metrics.json").read_text()).get("model_summary", {})
    out["model1_logloss_sd_over_seeds"] = m1.get("logloss_sd")
    path.write_text(json.dumps(out, indent=1, default=float))
    log(f"\nmodel 1 test log-loss sd over its seeds: {out['model1_logloss_sd_over_seeds']}")
    log(pd.DataFrame(out["summary"]).round(4).to_string(index=False))


def cmd_blackbox(a, log):
    """Model 7: staged search on the validation games (once, on --regulation), or test evaluation of the
    chosen configurations with several seeds against model 1 with the same seed."""
    from .blackbox import Config, context_features, search, fit_blackbox, bb_predict, n_params
    from .train import predict, metrics, paired_difference
    from .model import AdditiveRatingNet
    from dataclasses import asdict
    torch.set_num_threads(2)
    ds = _dataset(a, log)
    ctx = context_features(ds, processed=a.processed)
    chosen = a.out.parent / "blackbox_configs.json"
    if a.search:
        table, team, full = search(ds, ctx, a.out / "blackbox_search.csv", epochs=a.epochs, log=log)
        context_only = Config(fields=[], stats=False, context=["elo", "history", "series"], layers=2, width=64)
        chosen.write_text(json.dumps({"tuned_on": a.regulation, "team_only": asdict(team), "with_context": asdict(full),
                                      "context_only": asdict(context_only)}, indent=1))
        log(f"\nbest team-only: {team.name()}\nbest with context: {full.name()}")
        return
    if not chosen.exists():
        raise SystemExit(f"{chosen} not found: run `vgcnn blackbox --search` on one regulation first")
    cfgs = {k: Config(**v) for k, v in json.loads(chosen.read_text()).items() if k != "tuned_on"}
    te = ds.idx("test"); y, grp = ds.y[te], ds.group[te]
    rated = ~np.isnan(ds.elo_diff[te])
    out = {"configs": {k: c.name() for k, c in cfgs.items()}, "runs": []}
    preds = {k: [] for k in cfgs}
    base_preds = []
    for seed in range(a.seeds):
        base = _reload(a, ds, seed)
        p1 = predict(base, ds, te); base_preds.append(p1)
        va = ds.idx("valid")
        out.setdefault("model1_valid_logloss", []).append(metrics(predict(base, ds, va), ds.y[va])["logloss"])
        for k, cfg in cfgs.items():
            m = fit_blackbox(cfg, ds, ctx, seed=seed, epochs=a.epochs, log=log, tag=f"{k} seed {seed} ")
            p = bb_predict(m, ds, ctx, te); preds[k].append(p)
            rec = {"model": k, "seed": seed, "params": n_params(m), "valid_logloss": m.best_valid, **metrics(p, y),
                   "minus_model1": paired_difference(p, p1, y, grp)}
            out["runs"].append(rec)
            log(f"{k}, seed {seed}: test log-loss {rec['logloss']:.4f}, acc {rec['accuracy']:.3f}; minus model 1 "
                f"{rec['minus_model1']['diff']:+.4f} {[round(x, 4) for x in rec['minus_model1']['ci']]}")
    p_base = np.mean(base_preds, 0)
    out["model1_ensemble"] = metrics(p_base, y)
    out["ensembles"] = {}
    for k in cfgs:
        p = np.mean(preds[k], 0)
        out["ensembles"][k] = {**metrics(p, y), "minus_model1_ensemble": paired_difference(p, p_base, y, grp),
                               "rated": metrics(p[rated], y[rated]), "unrated": metrics(p[~rated], y[~rated])
                               if (~rated).sum() > 100 else None}
    if (a.out / "model_elo.pt").exists():
        me = AdditiveRatingNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups), use_elo=True)
        me.load_state_dict(torch.load(a.out / "model_elo.pt")); me.eval()
        pe = predict(me, ds, te[rated])
        out["model1_elo_rated"] = metrics(pe, y[rated])
        for k in cfgs:
            p = np.mean(preds[k], 0)[rated]
            out["ensembles"][k]["rated_minus_model1_elo"] = paired_difference(p, pe, y[rated], grp[rated])
    if (a.out / "matchup.pt").exists():
        from .model import MatchupNet
        mm = MatchupNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups))
        mm.load_state_dict(torch.load(a.out / "matchup.pt")); mm.eval()
        out["model5_seed0"] = metrics(predict(mm, ds, te), y)
    pd.DataFrame({"battle_id": ds.battle_id[te], "game_number": ds.game_number[te], "rated": rated, "y": y,
                  "model1": p_base, **{k: np.mean(v, 0) for k, v in preds.items()}}) \
        .to_csv(a.out / "blackbox_test_predictions.csv", index=False)
    from .blackbox import series_summary
    series_summary(ds, processed=a.processed).to_csv(a.out / "series_effect.csv", index=False)
    (a.out / "blackbox_metrics.json").write_text(json.dumps(_clean(out), indent=1, default=float))
    log(f"\nmodel 1, average of {a.seeds} seeds: test log-loss {out['model1_ensemble']['logloss']:.4f}")
    for k, e in out["ensembles"].items():
        d = e["minus_model1_ensemble"]
        log(f"{k}, average of {a.seeds} seeds: test log-loss {e['logloss']:.4f}, acc {e['accuracy']:.3f}; minus model 1 "
            f"{d['diff']:+.4f} {[round(x, 4) for x in d['ci']]}")


def cmd_benchmark(a, log):
    """Common model families on the same sheets and split; with --simulate, the simulation study."""
    from .benchmark import run_benchmark, simulate
    from .blackbox import context_features
    torch.set_num_threads(2)
    ds = _dataset(a, log)
    if a.simulate:
        sim = simulate(ds, log=log, structures=tuple(a.sim_structure.split(",")))
        sim.to_csv(a.out / "benchmark_simulation.csv", index=False)
        return
    ctx = context_features(ds, processed=a.processed)
    ref_path = a.out / "blackbox_test_predictions.csv"
    ref = pd.read_csv(ref_path) if ref_path.exists() else None
    if ref is not None:
        assert (ref["battle_id"].to_numpy() == ds.battle_id[ds.idx("test")]).all()
    if a.gbdt_parts:
        from .benchmark import gbdt_parts
        gbdt_parts(ds, ref, log=log).to_csv(a.out / "benchmark_gbdt_parts.csv", index=False)
        return
    tab, counters = run_benchmark(ds, ctx, ref, log=log, out_dir=a.out)
    tab.to_csv(a.out / "benchmark.csv", index=False)
    counters.to_csv(a.out / "benchmark_counters.csv", index=False)
    log(tab[["model", "logloss", "accuracy", "minus_reference", "lo", "hi"]].round(4).to_string(index=False))


def cmd_knowledge(a, log):
    """The matchup study: outside knowledge about pairings (Smogon statistics, the damage calculator,
    strategy rules, Smogon's written analyses) as features; leads; piloting; model 8."""
    from . import knowledge
    from .pairnet import fit_knowledge, knowledge_predict, pair_surface
    from .train import paired_difference
    torch.set_num_threads(2)
    ds = _dataset(a, log)
    b = knowledge.build(ds, a.smogon, a.out / "calc", log=log)
    F = b["summary"]
    F.to_parquet(a.out / "knowledge_features.parquet")
    knowledge.synergy_table(ds, F, log=log).to_csv(a.out / "knowledge_synergy.csv", index=False)
    if a.synergy_only:
        return
    if not a.model8_only:
        tab, coef, pred = knowledge.ridge_table(ds, F, log=log)
        tab.to_csv(a.out / "knowledge_ridge.csv", index=False)
        coef.to_csv(a.out / "knowledge_coefficients.csv", index=False)
        pred.to_csv(a.out / "knowledge_test_predictions.csv", index=False)
        all4 = coef[coef["model"] == "tokens + all four"]
        knowledge.species_counter_table(b, ds, all4).to_csv(a.out / "knowledge_species_pairs.csv", index=False)
        lt, lcoef = knowledge.lead_table(ds, b["mats"], log=log)
        lt.to_csv(a.out / "knowledge_leads.csv", index=False)
        lcoef.to_csv(a.out / "knowledge_leads_coefficients.csv", index=False)
        pt, players = knowledge.piloting_table(ds, processed=a.processed, log=log)
        pt.to_csv(a.out / "knowledge_piloting.csv", index=False)
        players.to_csv(a.out / "knowledge_players.csv", index=False)
    # model 8: model 1 + the summaries + learned pairing functions, against model 1 fitted the same way
    tr, te = ds.idx("train"), ds.idx("test")
    Z = ((F - F.iloc[tr].mean()) / F.iloc[tr].std().replace(0, 1)).fillna(0.0).to_numpy(np.float32)
    extra = {"summary": Z, "psi": b["psi"], "chi": b["chi"]}
    variants = {"model 1": dict(use_pairs=False, use_summary=False),
                "model 1 + summaries": dict(use_pairs=False, use_summary=True),
                "model 8: model 1 + summaries + learned pairing terms": dict(use_pairs=True, use_summary=True)}
    preds = {k: [] for k in variants}
    surface = []
    for seed in range(a.seeds):
        for name, kw in variants.items():
            log(f"\n{name}, seed {seed}")
            m = fit_knowledge(ds, extra, seed=seed, epochs=a.epochs, log=log, **kw)
            preds[name].append(knowledge_predict(m, ds, extra, te))
            if kw["use_pairs"]:
                surface += [dict(seed=seed, faster=f, dealt=d, taken=t, value=v) for f, d, t, v in pair_surface(m)]
    y, grp = ds.y[te], ds.group[te]
    avg = {k: 1 / (1 + np.exp(-np.mean([np.log(p / (1 - p)) for p in v], 0))) for k, v in preds.items()}
    rows = []
    for k, p in avg.items():
        d = paired_difference(p, avg["model 1"], y, grp)
        rows.append({"model": k, **metrics_of(p, y), "minus_model1": d["diff"], "lo": d["ci"][0], "hi": d["ci"][1],
                     "single_seed_logloss": [float(metrics_of(q, y)["logloss"]) for q in preds[k]]})
        log(f"{k} ({a.seeds} seeds): test {rows[-1]['logloss']:.4f}, minus model 1 {d['diff']:+.4f} "
            f"[{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]")
    pd.DataFrame(rows).to_csv(a.out / "knowledge_model8.csv", index=False)
    pd.DataFrame(surface).to_csv(a.out / "knowledge_pair_surface.csv", index=False)
    pd.DataFrame({"battle_id": ds.battle_id[te], "y": y, **avg}).to_csv(a.out / "knowledge_model8_predictions.csv", index=False)


def cmd_best(a, log):
    """The best pre-game models with and without additive Pokémon strengths, saved under <out>/best/."""
    from . import knowledge
    from .best import fit_all, save, evaluate, compare_bt, player_design
    from .blackbox import context_features
    torch.set_num_threads(2)
    ds = _dataset(a, log)
    b = knowledge.build(ds, a.smogon, a.out / "calc", log=log, bring=True)
    F = b["summary"]
    tr = ds.idx("train")
    Z = ((F - F.iloc[tr].mean()) / F.iloc[tr].std().replace(0, 1)).fillna(0.0).to_numpy(np.float32)
    extra = {"summary": Z, "psi": b["psi"], "chi": b["chi"]}
    del b
    ctx = context_features(ds, processed=a.processed)
    P, names = player_design(ds, processed=a.processed)
    if a.check_saved:
        from .best import load_and_predict
        new = load_and_predict(ds, F, extra, ctx, P, a.out / "best")
        old = pd.read_parquet(a.out / "best" / "best_predictions.parquet")
        for k, v in new.items():
            log(f"{k}: largest difference from the saved predictions {np.abs(v - old[k].to_numpy()).max():.2e}")
        return
    preds, saved = fit_all(ds, F, extra, ctx, P, a.out, seeds=a.seeds, epochs=a.epochs, log=log)
    save(saved, preds, ds, a.out, names)
    import shutil
    shutil.rmtree(a.out / "best_partial", ignore_errors=True)
    F.astype(np.float32).assign(battle_id=ds.battle_id).to_parquet(a.out / "best" / "best_summaries.parquet")
    ref_path = a.out / "knowledge_model8_predictions.csv"
    ref = pd.read_csv(ref_path) if ref_path.exists() else None
    tab = evaluate(preds, ds, ref)
    tab.to_csv(a.out / "best_models.csv", index=False)
    log(tab.round(4).to_string(index=False))
    bt_path = a.out / "bt_comparison_predictions.csv"
    if bt_path.exists():
        bt = compare_bt(preds, ds, pd.read_csv(bt_path))
        bt.to_csv(a.out / "best_vs_bradley_terry.csv", index=False)
        log(bt.round(4).to_string(index=False))


def cmd_example(a, log):
    """One test game taken apart under the saved best sheets-only model; writes <out>/example/."""
    from .example import explain_game
    ds = _dataset(a, log)
    tabs = explain_game(ds, a.battle, a.out, a.smogon)
    d = a.out / "example"; d.mkdir(parents=True, exist_ok=True)
    for k, v in tabs.items():
        v.to_csv(d / f"example_{k}.csv", index=False)
        log(f"\n{k}\n{v.round(3).to_string(index=False)}")


def cmd_ridgeparts(a, log):
    """What each block of the saved ridge member does; writes ridge_blocks.csv."""
    from .ridgeparts import ridge_blocks
    ds = _dataset(a, log)
    tab = ridge_blocks(ds, a.out, log=log)
    tab.to_csv(a.out / "ridge_blocks.csv", index=False)
    log(tab.round(4).to_string(index=False))


def cmd_calibration(a, log):
    """Calibration of the saved best models on the test games; writes best_calibration.csv."""
    from .best import calibration
    tab = calibration(a.out / "best")
    tab.to_csv(a.out / "best_calibration.csv", index=False)
    log(tab.round(3).to_string(index=False))


def cmd_rankings(a, log):
    """Set, species, counter and team rankings from the saved best sheets-only model."""
    import json
    from .rankings import set_ratings, species_ratings, counters, team_rankings
    ds = _dataset(a, log)
    folder = a.out / "best"
    n_summary = len(json.loads((folder / "best_meta.json").read_text())["summaries"])
    sets = set_ratings(ds, folder, n_summary)
    sets[sets["slots"] >= 20].to_csv(a.out / "rankings_sets.csv", index=False)
    species_ratings(sets).to_csv(a.out / "rankings_species.csv", index=False)
    counters(ds, folder).to_csv(a.out / "rankings_counters.csv", index=False)
    log("sets, species and counters written")
    if not a.no_teams:
        teams, check = team_rankings(ds, a.out, a.smogon, top_sheets=a.top, field=a.field, log=log)
        teams.to_csv(a.out / "rankings_teams.csv", index=False)
        log(teams.head(15).round(3).drop(columns="sheet").to_string(index=False))


def cmd_leak(a, log):
    """Why the brought Pokémon are not inputs, and what knowing them would add; writes leak_reveal.csv
    and leak_actual_four.csv."""
    from . import knowledge
    from .bringfeat import bring_probabilities
    from .leak import reveal_table, actual_four
    ds = _dataset(a, log)
    reveal_table(ds).to_csv(a.out / "leak_reveal.csv", index=False)
    b = knowledge.build(ds, a.smogon, a.out / "calc", log=log)
    pb, pl = bring_probabilities(ds, a.out / "calc" / f"bring_probs_{ds.regulation}.npz", log=log)
    tab = actual_four(ds, b["mats"], pb, pl, log=log)
    tab.to_csv(a.out / "leak_actual_four.csv", index=False)
    log(tab.round(4).to_string(index=False))


def cmd_btprior(a, log):
    """The Bradley-Terry model with informative priors from the matchup sources (nn/docs/bt-priors.md)."""
    from . import knowledge
    from .btprior import run
    ds = _dataset(a, log)
    b = knowledge.build(ds, a.smogon, a.out / "calc", log=log)
    ref = Path(__file__).resolve().parents[3] / "data" / "reference" / "species.csv"
    if a.export:
        from .btprior import export_prior_tables
        d = a.out / "bt_bayes"; d.mkdir(parents=True, exist_ok=True)
        for k, v in export_prior_tables(ds, b, ref).items():
            v.to_csv(d / f"{k}.csv", index=False)
            log(f"{k}: {len(v):,} rows")
        return
    bt_path = a.out / "bt_comparison_predictions.csv"
    bt = pd.read_csv(bt_path) if bt_path.exists() else None
    table, sub, sp_tab, pair_tab, prior_tab, preds = run(ds, b, ref, log=log, bt=bt)
    table.to_csv(a.out / "btprior.csv", index=False)
    if sub is not None:
        sub.to_csv(a.out / "btprior_bt_games.csv", index=False)
    sp_tab.to_csv(a.out / "btprior_species.csv", index=False)
    pair_tab.to_csv(a.out / "btprior_pairs.csv", index=False)
    prior_tab.to_csv(a.out / "btprior_prior_terms.csv", index=False)
    te = ds.idx("test")
    pd.DataFrame({"battle_id": ds.battle_id[te], "y": ds.y[te], **{k: v[te] for k, v in preds.items()}}) \
        .to_csv(a.out / "btprior_test_predictions.csv", index=False)
    log(table.round(4).to_string(index=False))
    if sub is not None:
        log(sub.round(4).to_string(index=False))


def cmd_engine(a, log):
    """Freeze what the live engine needs into <out>/engine/ (--build) and/or check it against the saved predictions."""
    from . import engine
    torch.set_num_threads(2)
    ds = _dataset(a, log)
    if a.build or not (a.out / "engine" / "engine.json").exists():
        if a.smogon is None:
            raise SystemExit("--smogon <folder> is needed to build the engine bundle")
        engine.build(ds, a.out, a.smogon, log=log)
    res = engine.check(ds, a.out, n=a.n, log=log)
    (a.out / "engine" / "check.json").write_text(json.dumps(res, indent=1))


def cmd_appdata(a, log):
    """The tables behind the app, written to <app>/data/<regulation>/; with the engine, also the field of teams."""
    from . import appdata
    torch.set_num_threads(2)
    ds = _dataset(a, log)
    app = a.app / "data" / a.regulation
    if not a.engine_only:
        appdata.build_static(ds, a.out, app, processed=a.processed, log=log)
    if (a.out / "engine" / "engine.json").exists():
        appdata.build_engine_tables(ds, a.out, app, processed=a.processed, log=log)
    else:
        log("no engine bundle in <out>/engine: skipped the field, the lead model and the team-against-field numbers "
            "(run `python -m vgcnn engine --build` and then this command again)")


def cmd_serve(a, log):
    """The local prediction service the app talks to."""
    from .serve import serve
    torch.set_num_threads(2)
    serve(a.out, port=a.port, host=a.host, log=log)


def metrics_of(p, y):
    from .train import metrics
    return metrics(p, y)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vgcnn", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, helptext in (("fit", "model 1: additive ratings, baselines, ablation, Elo variant"),
                           ("synergy", "model 2: synergy and matchup terms on top of model 1"),
                           ("bootstrap", "series-bootstrap intervals for the species ratings"),
                           ("bringlead", "model 3: bring / lead prediction"),
                           ("preview", "model 4: outcome given team-preview choices; decision analysis"),
                           ("sets", "best-rated set per species under model 1"),
                           ("matchup", "model 5: unconstrained team-vs-team network; transitivity checks"),
                           ("turns", "model 6: win probability from the state at the start of each turn"),
                           ("checks", "calibration of models 1 and 6; turn-model feature importance"),
                           ("forfeits", "model 1 refitted on knock-out games only"),
                           ("seeds", "synergy, team-vs-team and leads models refitted with more seeds"),
                           ("blackbox", "model 7: black-box predictor; --search tunes inputs and size"),
                           ("benchmark", "common model families on the same split; --simulate for the simulation"),
                           ("knowledge", "matchup study: Smogon statistics, damage calc, rules, written analyses; model 8"),
                           ("best", "best models with and without additive Pokémon strengths, saved; vs Bradley-Terry"),
                           ("btprior", "Bradley-Terry model with informative priors on species and pair terms"),
                           ("example", "one game taken apart under the saved best sheets-only model"),
                           ("ridgeparts", "what each block of the saved ridge member adds"),
                           ("calibration", "calibration of the saved best models on the test games"),
                           ("rankings", "set, species, counter and team rankings from the saved best model"),
                           ("leak", "why the brought Pokémon are not inputs, and what knowing them would add"),
                           ("engine", "freeze the saved best model for live scoring of any two sheets; check it"),
                           ("appdata", "the tables behind the Shiny app in nn/app/"),
                           ("serve", "local prediction service for the Shiny app")):
        s = sub.add_parser(name, help=helptext)
        s.add_argument("--regulation", required=True, help="e.g. 2026regf (Bo1 and Bo3 files are pooled)")
        s.add_argument("--out", type=Path, required=True)
        s.add_argument("--processed", type=Path, default=None, help="default: <repo>/data/processed")
        s.add_argument("--epochs", type=int, default=30)
        s.add_argument("--min-count", type=int, default=20)
        if name == "fit":
            s.add_argument("--seeds", type=int, default=5)
            s.add_argument("--no-ablation", action="store_true")
            s.add_argument("--no-elo", action="store_true")
        if name == "synergy":
            s.add_argument("--variants", default=None,
                           help="comma list from deepsets,transformer,transformer_matchup4,joint_transformer (default all)")
        if name == "sets":
            s.add_argument("--min-slots", type=int, default=2000)
            s.add_argument("--no-elo", action="store_true", help="rate sets with model 1 instead of model 1 + Elo")
        if name == "matchup":
            s.add_argument("--transitivity-only", action="store_true",
                           help="reuse matchup.pt and only recompute the transitivity checks")
        if name == "bootstrap":
            s.add_argument("--reps", type=int, default=20)
        if name == "checks":
            s.add_argument("--reps", type=int, default=3, help="shuffles per feature group")
        if name == "seeds":
            s.add_argument("--seeds", type=int, default=3, help="seeds 0..n-1 (needs model_seed<k>.pt)")
        if name == "blackbox":
            s.add_argument("--search", action="store_true",
                           help="run the staged search on this regulation's validation games and save the winners")
            s.add_argument("--seeds", type=int, default=3)
        if name == "benchmark":
            s.add_argument("--simulate", action="store_true",
                           help="outcomes simulated from a known truth on the real sheets, every model scored against it")
            s.add_argument("--sim-structure", default="dense,sparse", help="dense, sparse or both (comma list)")
            s.add_argument("--gbdt-parts", action="store_true",
                           help="boosted trees restricted to additive / within-team / unrestricted, to locate their gain")
            s.add_argument("--seed", type=int, default=0)
        if name == "leak":
            s.add_argument("--smogon", type=Path, required=True, help="as for knowledge")
        if name == "engine":
            s.add_argument("--smogon", type=Path, default=None, help="as for knowledge (needed with --build)")
            s.add_argument("--build", action="store_true", help="rebuild <out>/engine/ even if it exists")
            s.add_argument("--n", type=int, default=2000, help="real test games to rescore for the check")
        if name == "appdata":
            s.add_argument("--app", type=Path, default=Path(__file__).resolve().parents[2] / "app")
            s.add_argument("--engine-only", action="store_true", help="only the tables that need the engine")
        if name == "serve":
            s.add_argument("--port", type=int, default=8765)
            s.add_argument("--host", default="127.0.0.1")
        if name == "rankings":
            s.add_argument("--smogon", type=Path, required=True, help="as for knowledge")
            s.add_argument("--top", type=int, default=50, help="most played sheets to rank")
            s.add_argument("--field", type=int, default=200, help="opponent sides drawn from the test games")
            s.add_argument("--no-teams", action="store_true", help="skip the team rankings (the slow part)")
        if name == "example":
            s.add_argument("--smogon", type=Path, required=True, help="as for knowledge")
            s.add_argument("--battle", default="gen9vgc2026regf-2562349462", help="battle id of a game in this regulation")
        if name == "btprior":
            s.add_argument("--smogon", type=Path, required=True, help="as for knowledge")
            s.add_argument("--export", action="store_true",
                           help="only write the prior inputs for a Bayesian fit to bt_bayes/ (species, cross_pairs, within_pairs)")
        if name == "best":
            s.add_argument("--smogon", type=Path, required=True, help="as for knowledge")
            s.add_argument("--seeds", type=int, default=3)
            s.add_argument("--check-saved", action="store_true",
                           help="reload the saved models, rescore every game and compare with the saved predictions")
        if name == "knowledge":
            s.add_argument("--smogon", type=Path, required=True,
                           help="folder from nn/scripts/smogon_download.R (reads its chaos/ subfolder)")
            s.add_argument("--seeds", type=int, default=3)
            s.add_argument("--model8-only", action="store_true", help="skip the ridge, lead and piloting tables")
            s.add_argument("--synergy-only", action="store_true", help="only the synergy / matchup split")
    a = p.parse_args(argv)
    log = _logger(a.out)
    t0 = time.time()
    log(f"\n=== vgcnn {a.cmd} {a.regulation} ===")
    {"fit": cmd_fit, "synergy": cmd_synergy, "bootstrap": cmd_bootstrap, "bringlead": cmd_bringlead,
     "preview": cmd_preview, "sets": cmd_sets, "matchup": cmd_matchup, "turns": cmd_turns,
     "checks": cmd_checks, "forfeits": cmd_forfeits, "seeds": cmd_seeds, "blackbox": cmd_blackbox,
     "benchmark": cmd_benchmark, "knowledge": cmd_knowledge, "best": cmd_best, "btprior": cmd_btprior,
     "example": cmd_example, "ridgeparts": cmd_ridgeparts,
     "calibration": cmd_calibration, "rankings": cmd_rankings, "leak": cmd_leak, "engine": cmd_engine,
     "appdata": cmd_appdata, "serve": cmd_serve}[a.cmd](a, log)
    log(f"\ndone in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
