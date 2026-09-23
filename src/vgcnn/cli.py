"""Command line interface.

    python -m vgcnn fit       --regulation 2026regf --out outputs/nn/2026regf [--seeds 5] [--no-elo]
    python -m vgcnn synergy   --regulation 2026regf --out outputs/nn/2026regf
    python -m vgcnn bootstrap --regulation 2026regf --out outputs/nn/2026regf [--reps 20]
    python -m vgcnn bringlead --regulation 2026regf --out outputs/nn/2026regf

fit        model 1 (additive ratings): baselines, several seeds, species-only ablation, Elo + team
           variant on the rated games; writes metrics.json, species_ratings.csv, config_ratings.csv,
           team_ratings.csv, species_ratings_elo.csv, model_seed<k>.pt
synergy    model 2 on top of model_seed0.pt: DeepSets and set-transformer synergy terms, plus the
           low-rank matchup term; writes synergy_metrics.json, team_ratings_synergy.csv, pair_synergy.csv
bootstrap  refits model 1 on training sets resampled by Bo3 series; writes species_ratings_bootstrap.csv
           with 90 % intervals for each species' rating and rank
bringlead  model 3; writes bringlead_metrics.json, species_bring.csv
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
        return {k: _clean(v) for k, v in d.items() if not k.startswith("_")}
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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vgcnn", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    for name, helptext in (("fit", "model 1: additive ratings, baselines, ablation, Elo variant"),
                           ("synergy", "model 2: synergy and matchup terms on top of model 1"),
                           ("bootstrap", "series-bootstrap intervals for the species ratings"),
                           ("bringlead", "model 3: bring / lead prediction")):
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
        if name == "bootstrap":
            s.add_argument("--reps", type=int, default=20)
            s.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    log = _logger(a.out)
    t0 = time.time()
    log(f"\n=== vgcnn {a.cmd} {a.regulation} ===")
    {"fit": cmd_fit, "synergy": cmd_synergy, "bootstrap": cmd_bootstrap, "bringlead": cmd_bringlead}[a.cmd](a, log)
    log(f"\ndone in {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
