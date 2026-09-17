"""Command line interface.

    python -m vgcnn fit --regulation 2026regf --out outputs/nn/2026regf [--seeds 5] [--epochs 30]

Writes to the output folder: metrics.json (baselines, full model, species-only ablation, per seed),
species_ratings.csv, config_ratings.csv, team_ratings.csv, vocab.json, model_seed<k>.pt.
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


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vgcnn", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    pf = sub.add_parser("fit", help="fit model 1 on one regulation and write ratings")
    pf.add_argument("--regulation", required=True, help="e.g. 2026regf (Bo1 and Bo3 files are pooled)")
    pf.add_argument("--out", type=Path, required=True)
    pf.add_argument("--processed", type=Path, default=None, help="default: <repo>/data/processed")
    pf.add_argument("--seeds", type=int, default=5)
    pf.add_argument("--epochs", type=int, default=30)
    pf.add_argument("--min-count", type=int, default=20)
    pf.add_argument("--no-baselines", action="store_true")
    pf.add_argument("--no-ablation", action="store_true")
    a = p.parse_args(argv)

    from .data import build_dataset
    from .train import fit, evaluate, baselines, pokemon_ratings, species_ratings, team_ratings

    a.out.mkdir(parents=True, exist_ok=True)
    logf = open(a.out / "log.txt", "a")
    def log(msg=""):
        print(msg); logf.write(msg + "\n"); logf.flush()

    t0 = time.time()
    ds = build_dataset(a.regulation, processed=a.processed, min_count=a.min_count)
    ds.save_vocab(a.out / "vocab.json")
    counts = pd.Series(ds.split).value_counts().to_dict()
    log(f"{a.regulation}: {ds.n():,} games {counts}; vocab " +
        ", ".join(f"{k} {len(v) - 1}" for k, v in ds.vocab.items()) + f"  ({time.time() - t0:.0f}s)")

    results = {"regulation": a.regulation, "n_games": ds.n(), "splits": counts,
               "vocab_sizes": {k: len(v) - 1 for k, v in ds.vocab.items()}}

    if not a.no_baselines:
        t0 = time.time()
        results["baselines"] = baselines(ds)
        for k, v in results["baselines"].items():
            log(f"baseline {k:<18} logloss {v['logloss']:.4f}  acc {v['accuracy']:.3f}  n {v['n']:,}")
        log(f"  ({time.time() - t0:.0f}s)")

    results["model"] = []
    rating_runs = []
    for seed in range(a.seeds):
        log(f"\nfull model, seed {seed}")
        model = fit(ds, seed=seed, epochs=a.epochs, log=log)
        res = evaluate(model, ds)
        res["seed"] = seed
        results["model"].append(res)
        log(f"test logloss {res['logloss']:.4f} {res['logloss_ci']}  acc {res['accuracy']:.3f}  "
            f"seen {res['both_sheets_seen']['logloss'] if res['both_sheets_seen'] else float('nan'):.4f}  "
            f"unseen {res['neither_sheet_seen']['logloss'] if res['neither_sheet_seen'] else float('nan'):.4f}")
        torch.save(model.state_dict(), a.out / f"model_seed{seed}.pt")
        cfg = pokemon_ratings(model, ds)
        cfg["seed"] = seed
        rating_runs.append(cfg)
        if seed == 0:
            team_ratings(model, ds).to_csv(a.out / "team_ratings.csv", index=False)

    if not a.no_ablation:
        log("\nspecies-only ablation, seed 0")
        m0 = fit(ds, seed=0, epochs=a.epochs, species_only=True, log=log)
        results["species_only"] = evaluate(m0, ds)
        log(f"test logloss {results['species_only']['logloss']:.4f}  acc {results['species_only']['accuracy']:.3f}")

    cfg_all = pd.concat(rating_runs)
    cfg = (cfg_all.groupby(["species_id", "config"])
                  .agg(rating=("rating", "mean"), rating_sd=("rating", "std"), games=("games", "first"),
                       in_vocab=("in_vocab", "first"))
                  .reset_index().sort_values("rating", ascending=False))
    cfg.to_csv(a.out / "config_ratings.csv", index=False)
    per_seed = [species_ratings(r)[["rating"]].rename(columns={"rating": f"seed{r['seed'].iloc[0]}"})
                for r in rating_runs]
    sp = species_ratings(cfg.drop(columns="rating_sd"))
    sp = sp.join(pd.concat(per_seed, axis=1))
    seed_cols = [c for c in sp.columns if c.startswith("seed")]
    sp["rating_sd_seeds"] = sp[seed_cols].std(axis=1)
    sp = sp.drop(columns=seed_cols).sort_values("rating", ascending=False)
    sp.to_csv(a.out / "species_ratings.csv")

    lls = [r["logloss"] for r in results["model"]]
    results["model_summary"] = {"logloss_mean": float(np.mean(lls)), "logloss_sd": float(np.std(lls)),
                                "accuracy_mean": float(np.mean([r["accuracy"] for r in results["model"]]))}
    (a.out / "metrics.json").write_text(json.dumps(results, indent=1, default=float))
    log(f"\ntop 15 species with 100+ games (usage-weighted rating over configurations, log-odds per team slot):")
    log(sp[sp.games >= 100].head(15).round(3).to_string())
    return 0


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
