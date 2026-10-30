"""Rankings from the saved best sheets-only model (``python -m vgcnn rankings``).

sets and species   the network member's rating of every set (configuration) it has seen, averaged over its
                   three seeds: what a Pokémon with that set adds beyond what the matchup summaries,
                   pairing and same-team terms already credit it with.  A species' rating is the usage-
                   weighted average over its sets.
counters           for the most used species, the opponents the regression member's cross-team terms say
                   it does best and worst against (beyond the two species' own strengths and the
                   summaries), with the outside sources' view of the same pairing.
teams              each of the most played team sheets (exact sets) against a field of opponents drawn from
                   the test period: the final model's average probability of winning, with both teams
                   in both seats.  The field games are new pairings, so every summary (damage, weather,
                   expected brings, ...) is computed for them from scratch with the same code and the
                   same fitted parts as the real games.
"""

from __future__ import annotations

import dataclasses
import json
import pickle
import shutil
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd
import torch

from .benchmark import design, design_names
from .best import _parts, _ridge_X, _slug, gbdt_matrices, gbdt_predict, logit, sigmoid
from .data import Dataset
from .pairnet import KnowledgeNet, knowledge_predict
from .train import batch

GROUP = "with additive, teams only"


def _networks(ds: Dataset, folder: Path, n_summary: int):
    for state in torch.load(folder / f"{_slug('with: network')}.pt"):
        net = KnowledgeNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups), n_summary)
        net.load_state_dict(state); net.eval()
        yield net


@torch.no_grad()
def set_ratings(ds: Dataset, folder: Path, n_summary: int, size=4096) -> pd.DataFrame:
    """The network's rating of every distinct set, averaged over seeds, centred on the average team slot."""
    f = np.zeros((ds.n(), 2, 6), np.float64); k = 0
    for net in _networks(ds, folder, n_summary):
        for i in range(0, ds.n(), size):
            rows = np.arange(i, min(i + size, ds.n()))
            b = batch(ds, rows)
            f[rows] += net.base.pokemon_rating(b["cat"], b["stats"], b["types"]).numpy()
        k += 1
    f = f / k
    keys = ds.config_key.ravel()
    ok = np.array([isinstance(c, str) and c.split("|")[0] != "" for c in keys])
    df = pd.DataFrame({"config": keys, "rating": f.ravel(), "train": np.repeat(ds.split == "train", 12)})[ok]
    df["rating"] -= df["rating"].mean()                     # 0 = the average team slot
    out = df.groupby("config").agg(rating=("rating", "first"), slots=("rating", "size"),
                                   train_slots=("train", "sum")).reset_index()
    parts = out["config"].str.split("|", expand=True)
    out = out.assign(species_id=parts[0], item=parts[1], ability=parts[2], moves=parts[3], tera=parts[4])
    return out.sort_values("rating", ascending=False).reset_index(drop=True)


def species_ratings(sets: pd.DataFrame, min_set_slots=50) -> pd.DataFrame:
    g = sets.assign(w=sets["rating"] * sets["slots"]).groupby("species_id")
    sp = pd.DataFrame({"rating": g["w"].sum() / g["slots"].sum(), "slots": g["slots"].sum(), "sets": g.size()})
    common = sets[sets["slots"] >= min_set_slots]
    best = common.loc[common.groupby("species_id")["rating"].idxmax()].set_index("species_id")
    sp = sp.join(best[["rating", "slots", "item", "ability", "moves", "tera"]]
                 .rename(columns={"rating": "best_set_rating", "slots": "best_set_slots"}))
    return sp.sort_values("rating", ascending=False).reset_index()


def counters(ds: Dataset, folder: Path, top_species=25, min_meetings=300, k=3) -> pd.DataFrame:
    """Best and worst opponents of the most used species by the regression member's cross-team terms."""
    names = design_names(ds)
    w = pickle.load(open(folder / f"{_slug('with: ridge')}.pkl", "rb")).coef_[0][: len(names)]
    cross = names.assign(coef=w)[names["block"] == "cross-team pairs"].copy()
    if cross.empty:
        return pd.DataFrame(columns=["species", "kind", "opponent", "pair_term", "meetings"])
    ab = cross["column"].str.split(" vs ", expand=True)
    cross["a"], cross["b"] = ab[0], ab[1]
    tr = ds.idx("train")
    V = len(ds.vocab["species"]); sp = np.array(ds.vocab["species"])
    a = ds.cat["species"][tr, 0][:, :, None]; b = ds.cat["species"][tr, 1][:, None, :]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    n = np.bincount((lo * V + hi)[a != b].ravel(), minlength=V * V)
    idx = {s: i for i, s in enumerate(sp)}
    cross["meetings"] = [n[min(idx[x], idx[y]) * V + max(idx[x], idx[y])] for x, y in zip(cross["a"], cross["b"])]
    cross = cross[cross["meetings"] >= min_meetings]
    both = pd.concat([cross[["a", "b", "coef", "meetings"]],
                      cross.rename(columns={"a": "b", "b": "a"}).assign(coef=-cross["coef"])[["a", "b", "coef", "meetings"]]])
    usage = pd.Series(np.bincount(ds.cat["species"][tr].ravel(), minlength=V), index=sp).drop("", errors="ignore")
    rows = []
    for s in usage.sort_values(ascending=False).index[:top_species]:
        t = both[both["a"] == s].sort_values("coef")
        for kind, part in (("best against", t.tail(k)[::-1]), ("worst against", t.head(k))):
            for _, r in part.iterrows():
                rows.append({"species": s, "kind": kind, "opponent": r["b"], "pair_term": r["coef"],
                             "meetings": int(r["meetings"])})
    return pd.DataFrame(rows)


def _sheet_ids(ds: Dataset) -> np.ndarray:
    return np.array(["#".join(sorted(str(c) for c in ds.config_key[g, s])) for g in range(ds.n()) for s in range(2)],
                    dtype=object).reshape(ds.n(), 2)


def _append(ds: Dataset, pairs: np.ndarray) -> Dataset:
    """ds plus one synthetic game per row of pairs = (game A, side A, game B, side B)."""
    gA, sA, gB, sB = pairs.T
    m = len(pairs)

    def two(x):                                   # (N, 2, ...) -> synthetic (m, 2, ...)
        return np.stack([x[gA, sA], x[gB, sB]], 1)

    new = dataclasses.replace(
        ds,
        battle_id=np.concatenate([ds.battle_id, np.array([f"synthetic-{i}" for i in range(m)], dtype=object)]),
        group=np.concatenate([ds.group, np.array([f"synthetic-{i}" for i in range(m)], dtype=object)]),
        split=np.concatenate([ds.split, np.array(["synthetic"] * m, dtype=object)]),
        y=np.concatenate([ds.y, np.zeros(m, ds.y.dtype)]),
        side_group=np.concatenate([ds.side_group, ds.side_group[gB]]),
        elo_diff=np.concatenate([ds.elo_diff, np.full(m, np.nan, ds.elo_diff.dtype)]),
        elo=np.concatenate([ds.elo, np.full((m, 2), np.nan, ds.elo.dtype)]),
        cat={k: np.concatenate([v, two(v)]) for k, v in ds.cat.items()},
        stats=np.concatenate([ds.stats, two(ds.stats)]),
        types=np.concatenate([ds.types, two(ds.types)]),
        sheet_key=np.concatenate([ds.sheet_key, two(ds.sheet_key)]),
        config_key=np.concatenate([ds.config_key, two(ds.config_key)]),
        brought=np.concatenate([ds.brought, np.zeros((m, 2, 6), bool)]),
        lead=np.concatenate([ds.lead, np.zeros((m, 2, 6), bool)]),
        game_number=np.concatenate([ds.game_number, np.ones(m, ds.game_number.dtype)]),
        result=np.concatenate([ds.result, np.array(["synthetic"] * m, dtype=object)]),
    )
    return new


def field_pairs(ds: Dataset, top_sheets=50, field=200, seed=0):
    """The most played exact sheets (one real instance each) and a field of opponent sides drawn at random
    from the test games; returns the instances, the field, and every (team, opponent) pairing in both seats."""
    ids = _sheet_ids(ds)
    flat = pd.DataFrame({"sheet": ids.ravel(), "g": np.repeat(np.arange(ds.n()), 2), "s": np.tile([0, 1], ds.n()),
                         "won": np.stack([ds.y == 1, ds.y == 0], 1).ravel()})
    rec = flat.groupby("sheet").agg(games=("won", "size"), wins=("won", "sum"), g=("g", "first"), s=("s", "first"))
    teams = rec.sort_values("games", ascending=False).head(top_sheets).reset_index()
    rng = np.random.default_rng(seed)
    te = ds.idx("test")
    pick = rng.choice(len(te) * 2, size=field, replace=False)
    opp = np.stack([te[pick // 2], pick % 2], 1)
    rows = []
    for t in range(len(teams)):
        for o in range(field):
            g, s = int(teams.loc[t, "g"]), int(teams.loc[t, "s"])
            rows.append((g, s, opp[o, 0], opp[o, 1]))            # team in seat A
            rows.append((opp[o, 0], opp[o, 1], g, s))            # team in seat B
    return teams, opp, np.array(rows, dtype=np.int64)


def predict_stack(ds: Dataset, build_out: Dict[str, object], folder: Path, rows: np.ndarray) -> Dict[str, np.ndarray]:
    """The saved sheets-only members and stack on the given rows of ds (summaries standardised as saved)."""
    import lightgbm as lgb
    meta = json.loads((folder / "best_meta.json").read_text())
    F = build_out["summary"][meta["summaries"]]
    mu, sd = pd.Series(meta["standardise"]["mean"]), pd.Series(meta["standardise"]["sd"])
    Z = ((F - mu) / sd).fillna(0.0).to_numpy(np.float32)
    parts = _parts(ds, Z, None, None)
    X = _ridge_X("with: ridge", ds, parts)
    ridge = pickle.load(open(folder / f"{_slug('with: ridge')}.pkl", "rb"))
    p = {"with: ridge": ridge.predict_proba(X[rows])[:, 1]}
    bst = lgb.Booster(model_str=(folder / f"{_slug('with: trees')}.lgb.txt").read_text())
    Xa, Xb = gbdt_matrices(ds, Z, True)
    p["with: trees"] = gbdt_predict(bst, Xa[rows], Xb[rows])
    extra = {"summary": Z, "psi": build_out["psi"], "chi": build_out["chi"]}
    p["with: network"] = sigmoid(np.mean([logit(knowledge_predict(net, ds, extra, rows))
                                          for net in _networks(ds, folder, Z.shape[1])], 0))
    w = meta["stack_weights"][GROUP]
    p["stack"] = sigmoid(sum(wk * logit(p[k]) for k, wk in w.items()))
    return p


def team_rankings(ds: Dataset, out: Path, smogon_dir: Path, top_sheets=50, field=200, seed=0, log=print):
    from . import knowledge
    out = Path(out); folder = out / "best"
    teams, opp, pairs = field_pairs(ds, top_sheets, field, seed)
    aug = _append(ds, pairs)
    work = out / "calc_rankings"; work.mkdir(parents=True, exist_ok=True)
    for f in (out / "calc").glob(f"damage_{ds.regulation}*"):          # same units, so the same damage table
        shutil.copy(f, work / f.name)
    shutil.copy(out / "calc" / "dex.json", work / "dex.json")
    log(f"field: {len(teams)} sheets x {field} opponents, {len(pairs):,} new pairings")
    b = knowledge.build(aug, smogon_dir, work, log=log, bring=True)
    new = np.arange(ds.n(), aug.n())
    p = predict_stack(aug, b, folder, new)
    # check: the same pipeline on real test games against the saved predictions
    te = ds.idx("test")[:2000]
    saved = pd.read_parquet(folder / "best_predictions.parquet")[f"BEST {GROUP} (stack)"].to_numpy()[te]
    again = predict_stack(aug, b, folder, te)["stack"]
    check = float(np.abs(again - saved).max())
    log(f"rebuilt stack on 2,000 real test games: largest difference from the saved predictions {check:.4f}")
    pa, pb = p["stack"][0::2], p["stack"][1::2]               # team in seat A, team in seat B
    win = ((pa + (1 - pb)) / 2).reshape(len(teams), field)
    teams = teams.assign(field_win=win.mean(1), field_win_sd=win.std(1) / np.sqrt(field),
                         observed=teams["wins"] / teams["games"])
    teams["species"] = [", ".join(sorted(c.split("|")[0] for c in s.split("#"))) for s in teams["sheet"]]
    return (teams.sort_values("field_win", ascending=False)[["species", "games", "observed", "field_win", "field_win_sd", "sheet"]]
            .reset_index(drop=True), check)
