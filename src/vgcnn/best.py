"""The best pre-game predictors we can build, with and without additive Pokémon strengths.

with the additive part   every Pokémon on a sheet has its own strength (Bradley–Terry-like main
                         effects for species, item, ability, tera and moves), plus the 38 matchup and
                         synergy summaries (``knowledge``), plus learned pair terms where they help
without it               no term for any particular Pokémon: only the summaries of how the two sheets
                         meet (damage calculator, Smogon counters and teammates, rules, written analyses)

Each is an ensemble of three model kinds, combined by a logistic regression on their validation
log-odds (the stack); the equal-weight average is reported too:
  ridge    logistic regression with a ridge penalty, tuned on the validation games
  trees    LightGBM; "sides" layout with every game in both orders when Pokémon tokens are used
  network  model 1 + summaries (``pairnet.KnowledgeNet``), or for "without", the same network with the
           additive part removed (summaries and learned pairing terms only), three seeds

Two tiers: ``teams`` uses the two sheets only; ``players`` also uses what is known about the players
before the game (Elo, their earlier record, the Bo3 score, and a term per player with 5+ training games).

Everything fitted is saved under ``<out>/best/`` (see ``save``); ``load_and_predict`` rescores games of
the same regulation from the saved files.
"""

from __future__ import annotations

import hashlib
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from .benchmark import design, fit_ridge, _side_tokens, _counts, FIELDS
from .data import Dataset
from .train import metrics, paired_difference

CS_TOKENS = (0.003, 0.01, 0.03)
CS_FEATURES = (0.03, 0.3, 3.0)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ----------------------------------------------------------------------------- inputs

def standardise(F: pd.DataFrame, tr: np.ndarray):
    mu, sd = F.iloc[tr].mean(), F.iloc[tr].std().replace(0, 1)
    return ((F - mu) / sd).fillna(0.0).to_numpy(np.float32), {"mean": mu.to_dict(), "sd": sd.to_dict()}


def context_diff(ctx: Dict[str, np.ndarray]) -> np.ndarray:
    """Player context as team A minus team B (Elo, missing-Elo flag, log games, shrunk win rate, series wins)."""
    return (ctx["side"][:, 0] - ctx["side"][:, 1]).astype(np.float32)


def player_design(ds: Dataset, processed=None, min_games: int = 5):
    """+1 for team A's player, -1 for team B's, for players with min_games training games."""
    from vgcparse import load_table
    from .data import _formats_for
    pl = load_table("players", formats=_formats_for(ds.regulation, processed), processed_dir=processed,
                    columns=["battle_id", "side", "name"])
    pl["name"] = pl["name"].astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    names = pl.pivot_table(index="battle_id", columns="side", values="name", aggfunc="first").reindex(ds.battle_id)
    tr = ds.idx("train")
    n_tr = pd.concat([names["p1"].iloc[tr], names["p2"].iloc[tr]]).value_counts()
    keep = list(n_tr[n_tr >= min_games].index)
    idx = {p: i for i, p in enumerate(keep)}
    a, b = names["p1"].map(idx), names["p2"].map(idx)
    ma, mb = a.notna().to_numpy(), b.notna().to_numpy()
    rr = np.arange(ds.n())
    P = (sparse.csr_matrix((np.ones(ma.sum(), np.float32), (rr[ma], a[ma].astype(int))), shape=(ds.n(), len(keep)))
         - sparse.csr_matrix((np.ones(mb.sum(), np.float32), (rr[mb], b[mb].astype(int))), shape=(ds.n(), len(keep))))
    return P.tocsr(), keep


def side_groups(ds: Dataset) -> sparse.csr_matrix:
    return sparse.csr_matrix((np.ones(ds.n(), np.float32), (np.arange(ds.n()), ds.side_group)),
                             shape=(ds.n(), len(ds.side_groups)))


# ----------------------------------------------------------------------------- members

def ridge_member(ds, blocks: List[sparse.spmatrix], Cs, scales: Optional[List[float]] = None):
    """Ridge logistic on the stacked blocks; ``scales`` multiplies each block (a lighter penalty for a
    block is the same as a larger scale)."""
    scales = scales or [1.0] * len(blocks)
    X = sparse.hstack([b * s for b, s in zip(blocks, scales)]).tocsr()
    m, e = fit_ridge(X, ds, Cs=Cs)
    return m, X, e


def gbdt_matrices(ds, dense_ab: np.ndarray, tokens: bool, ctx_side: Optional[np.ndarray] = None):
    """The tree inputs in both orders: (X with team A first, X with team B first)."""
    G = side_groups(ds)
    parts_ab, parts_ba = [G], [G]
    if tokens:
        tok, n = _side_tokens(ds, FIELDS, True)
        A, B = _counts(tok[:, 0], n), _counts(tok[:, 1], n)
        parts_ab = [A, B] + parts_ab; parts_ba = [B, A] + parts_ba
    one, zero = np.ones((ds.n(), 1), np.float32), np.zeros((ds.n(), 1), np.float32)
    parts_ab += [sparse.csr_matrix(one), sparse.csr_matrix(dense_ab)]
    parts_ba += [sparse.csr_matrix(zero), sparse.csr_matrix(-dense_ab)]
    if ctx_side is not None:
        parts_ab.append(sparse.csr_matrix(np.hstack([ctx_side[:, 0], ctx_side[:, 1]])))
        parts_ba.append(sparse.csr_matrix(np.hstack([ctx_side[:, 1], ctx_side[:, 0]])))
    return sparse.hstack(parts_ab).tocsr(), sparse.hstack(parts_ba).tocsr()


def gbdt_predict(bst, X, Xs):
    it = bst.best_iteration if bst.best_iteration > 0 else None
    return (bst.predict(X, num_iteration=it) + 1 - bst.predict(Xs, num_iteration=it)) / 2


def gbdt_member(ds, dense_ab: np.ndarray, tokens: bool, ctx_side: Optional[np.ndarray] = None,
                num_leaves=63, lr=0.05, rounds=4000, seed=0):
    """LightGBM.  dense_ab: antisymmetric game features (sign flips when the teams swap).  With tokens,
    both teams' token counts side by side.  Every game is used in both orders and the two predictions
    are averaged, so the model is symmetric in the players.  ctx_side (N, 2, k): per-side context."""
    import lightgbm as lgb
    X, Xs = gbdt_matrices(ds, dense_ab, tokens, ctx_side)
    tr, va = ds.idx("train"), ds.idx("valid")
    y = ds.y
    dtr = lgb.Dataset(sparse.vstack([X[tr], Xs[tr]]).tocsr(), np.concatenate([y[tr], 1 - y[tr]]))
    dva = lgb.Dataset(sparse.vstack([X[va], Xs[va]]).tocsr(), np.concatenate([y[va], 1 - y[va]]))
    params = {"objective": "binary", "learning_rate": lr, "num_leaves": num_leaves, "min_data_in_leaf": 200,
              "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "verbose": -1, "seed": seed, "num_threads": 2}
    bst = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])
    return bst, gbdt_predict(bst, X, Xs), {"rounds": bst.best_iteration, "num_leaves": num_leaves}


def network_member(ds, extra: Dict[str, np.ndarray], use_base: bool, seeds=3, epochs=30, log=print):
    from .pairnet import fit_knowledge, knowledge_predict
    rows = np.arange(ds.n())
    states, preds = [], []
    for seed in range(seeds):
        m = fit_knowledge(ds, extra, seed=seed, epochs=epochs, log=log, use_pairs=True, use_summary=True,
                          use_base=use_base)
        preds.append(logit(knowledge_predict(m, ds, extra, rows)))
        states.append({k: v.cpu() for k, v in m.state_dict().items()})
    return states, sigmoid(np.mean(preds, 0))


def stack(members: Dict[str, np.ndarray], ds: Dataset):
    """Logistic regression (no intercept) on the members' validation log-odds."""
    from sklearn.linear_model import LogisticRegression
    va = ds.idx("valid")
    names = list(members)
    L = np.column_stack([logit(members[k]) for k in names])
    lr = LogisticRegression(fit_intercept=False, C=10.0).fit(L[va], ds.y[va])
    w = dict(zip(names, lr.coef_[0].tolist()))
    return w, sigmoid(L @ lr.coef_[0]), sigmoid(L.mean(1))


# ----------------------------------------------------------------------------- the two models, two tiers

RIDGE_BLOCKS = {
    "with: ridge": (["pairs", "Z"], [1, 1]),
    "with + players: ridge": (["pairs", "Z", "C", "P"], [1, 1, 1, 3]),
    "without: ridge": (["Z", "G"], [1, 1]),
    "without + players: ridge": (["Z", "G", "C", "P"], [1, 1, 1, 3]),
}
TREES = {   # name: (tokens, with player context, leaves)
    "with: trees": (True, False, 63), "with + players: trees": (True, True, 63),
    "without: trees": (False, False, 31), "without + players: trees": (False, True, 31),
}
NETWORKS = {"with: network": True, "without: network": False}
GROUPS = {
    "with additive, teams only": ["with: ridge", "with: trees", "with: network"],
    "with additive, teams + players": ["with + players: ridge", "with + players: trees", "with: network"],
    "without additive, teams only": ["without: ridge", "without: trees", "without: network"],
    "without additive, teams + players": ["without + players: ridge", "without + players: trees", "without: network"],
}


def _ridge_X(name, ds, parts):
    names, scales = RIDGE_BLOCKS[name]
    return sparse.hstack([parts[k]() * s for k, s in zip(names, scales)]).tocsr()


def _parts(ds, Z, C, P):
    cache = {}

    def get(k, f):
        if k not in cache:
            cache[k] = f()
        return cache[k]
    return {"pairs": lambda: get("pairs", lambda: design(ds, "all_pairs")), "Z": lambda: sparse.csr_matrix(Z),
            "C": lambda: sparse.csr_matrix(C), "P": lambda: P, "G": lambda: side_groups(ds)}


def fit_all(ds: Dataset, F: pd.DataFrame, extra: Dict[str, np.ndarray], ctx: Dict[str, np.ndarray],
            P: sparse.csr_matrix, out: Path, seeds=3, epochs=30, log=print):
    tr = ds.idx("train")
    Z, zinfo = standardise(F, tr)
    C = context_diff(ctx)
    parts = _parts(ds, Z, C, P)
    preds: Dict[str, np.ndarray] = {}
    saved: Dict[str, object] = {"summaries": list(F.columns), "standardise": zinfo}
    t0 = time.time()
    # each finished member is kept in <out>/best_partial/ so an interrupted run picks up where it stopped;
    # the folder is cleared when the summaries differ from the ones it was written for
    part_dir = Path(out) / "best_partial"; part_dir.mkdir(parents=True, exist_ok=True)
    stamp = hashlib.sha1(np.ascontiguousarray(Z).tobytes()).hexdigest()
    if (part_dir / "stamp.txt").exists() and (part_dir / "stamp.txt").read_text() != stamp:
        for f in part_dir.glob("*.pkl"):
            f.unlink()
    (part_dir / "stamp.txt").write_text(stamp)

    def note(name, p, extra_info=""):
        va, te = ds.idx("valid"), ds.idx("test")
        log(f"{name}: valid {metrics(p[va], ds.y[va])['logloss']:.4f}  test {metrics(p[te], ds.y[te])['logloss']:.4f}"
            f"  {extra_info}  ({(time.time() - t0) / 60:.0f} min)")

    def member(name, fit):
        f = part_dir / f"{_slug(name)}.pkl"
        if f.exists():
            obj, p, info = pickle.load(open(f, "rb"))
            info = f"{info} (from an earlier run)"
        else:
            obj, p, info = fit()
            pickle.dump((obj, p, info), open(f, "wb"))
        preds[name] = p; saved[name] = obj; note(name, p, info)

    for name in RIDGE_BLOCKS:
        def fit_one(name=name):
            X = _ridge_X(name, ds, parts)
            m, e = fit_ridge(X, ds, Cs=CS_TOKENS if name.startswith("with") and not name.startswith("without") else CS_FEATURES)
            return m, m.predict_proba(X)[:, 1], f"C {e['C']}"
        member(name, fit_one)
    for name, (tokens, players, leaves) in TREES.items():
        def fit_one(tokens=tokens, players=players, leaves=leaves):
            bst, p, info = gbdt_member(ds, Z, tokens=tokens, ctx_side=ctx["side"] if players else None, num_leaves=leaves)
            return bst.model_to_string(), p, str(info)
        member(name, fit_one)
    for name, use_base in NETWORKS.items():
        def fit_one(use_base=use_base):
            states, p = network_member(ds, dict(extra, summary=Z), use_base=use_base, seeds=seeds, epochs=epochs,
                                       log=lambda *a: None)
            return states, p, ""
        member(name, fit_one)

    weights = {}
    for name, members in GROUPS.items():
        w, p_stack, p_avg = stack({k: preds[k] for k in members}, ds)
        preds[f"BEST {name} (stack)"] = p_stack
        preds[f"{name} (equal-weight average)"] = p_avg
        weights[name] = w
        note(f"BEST {name} (stack)", p_stack, json.dumps({k: round(v, 3) for k, v in w.items()}))
    saved["stack_weights"] = weights
    saved["groups"] = GROUPS
    return preds, saved


def _slug(k: str) -> str:
    return k.replace(" + ", "_plus_").replace(": ", "_").replace(" ", "_")


def load_and_predict(ds: Dataset, F: pd.DataFrame, extra: Dict[str, np.ndarray], ctx: Dict[str, np.ndarray],
                     P: sparse.csr_matrix, folder: Path) -> Dict[str, np.ndarray]:
    """Rescore every game of a regulation from the files ``save`` wrote.  ds, F, ctx and P must be built
    the same way as for the fit (``python -m vgcnn best`` does); the standardisation is the saved one."""
    import lightgbm as lgb
    from .pairnet import KnowledgeNet, knowledge_predict
    d = Path(folder)
    meta = json.loads((d / "best_meta.json").read_text())
    mu, sd = pd.Series(meta["standardise"]["mean"]), pd.Series(meta["standardise"]["sd"])
    Z = ((F[meta["summaries"]] - mu) / sd).fillna(0.0).to_numpy(np.float32)
    parts = _parts(ds, Z, context_diff(ctx), P)
    preds = {}
    for name in RIDGE_BLOCKS:
        m = pickle.load(open(d / f"{_slug(name)}.pkl", "rb"))
        preds[name] = m.predict_proba(_ridge_X(name, ds, parts))[:, 1]
    for name, (tokens, players, _) in TREES.items():
        bst = lgb.Booster(model_str=(d / f"{_slug(name)}.lgb.txt").read_text())
        X, Xs = gbdt_matrices(ds, Z, tokens, ctx["side"] if players else None)
        preds[name] = gbdt_predict(bst, X, Xs)
    ex = dict(extra, summary=Z)
    rows = np.arange(ds.n())
    for name, use_base in NETWORKS.items():
        out = []
        for state in torch.load(d / f"{_slug(name)}.pt"):
            m = KnowledgeNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups), Z.shape[1], use_base=use_base)
            m.load_state_dict(state)
            out.append(logit(knowledge_predict(m, ds, ex, rows)))
        preds[name] = sigmoid(np.mean(out, 0))
    for name, w in meta["stack_weights"].items():
        preds[f"BEST {name} (stack)"] = sigmoid(sum(wk * logit(preds[k]) for k, wk in w.items()))
    return preds


def save(saved: Dict[str, object], preds: Dict[str, np.ndarray], ds: Dataset, out: Path, player_names: List[str]):
    """<out>/best/: ridge models (pickle), trees (LightGBM text), networks (torch state dicts), the stack
    weights and standardisation (JSON), and every game's predictions (parquet)."""
    d = Path(out) / "best"; d.mkdir(parents=True, exist_ok=True)
    meta = {"regulation": ds.regulation, "summaries": saved["summaries"], "standardise": saved["standardise"],
            "stack_weights": saved["stack_weights"], "groups": saved["groups"], "players": player_names,
            "side_groups": ds.side_groups, "vocab_sizes": {k: len(v) for k, v in ds.vocab.items()}}
    (d / "best_meta.json").write_text(json.dumps(meta, indent=1, default=float))
    for k, v in saved.items():
        slug = _slug(k)
        if k.endswith("ridge"):
            pickle.dump(v, open(d / f"{slug}.pkl", "wb"))
        elif k.endswith("trees"):
            (d / f"{slug}.lgb.txt").write_text(v)
        elif k.endswith("network"):
            torch.save(v, d / f"{slug}.pt")
    pd.DataFrame({"battle_id": ds.battle_id, "split": ds.split, "y": ds.y,
                  **{k: v.astype(np.float32) for k, v in preds.items()}}).to_parquet(d / "best_predictions.parquet")


def evaluate(preds: Dict[str, np.ndarray], ds: Dataset, reference: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """Test metrics; paired differences against model 1 (3 seeds, from knowledge_model8_predictions.csv)."""
    te = ds.idx("test"); y, grp = ds.y[te], ds.group[te]
    base = None
    if reference is not None:
        ref = reference.set_index("battle_id").reindex(ds.battle_id[te])
        base = ref["model 1"].to_numpy()
    rows = []
    for k, p in preds.items():
        row = {"model": k, **metrics(p[te], y)}
        if base is not None:
            dd = paired_difference(p[te], base, y, grp)
            row.update({"minus_model1": dd["diff"], "lo": dd["ci"][0], "hi": dd["ci"][1]})
        rows.append(row)
    if base is not None:
        rows.append({"model": "model 1 (3 seeds)", **metrics(base, y)})
    return pd.DataFrame(rows)


def compare_bt(preds: Dict[str, np.ndarray], ds: Dataset, bt: pd.DataFrame, n_boot=1000) -> pd.DataFrame:
    """On the test games the Bradley–Terry model covers (all twelve Pokémon among its species), every
    model against the Bradley–Terry ridge fit, paired by series."""
    idx = pd.Series(np.arange(ds.n()), index=ds.battle_id)
    rows_ = idx.reindex(bt["battle_id"]).to_numpy()
    ok = ~np.isnan(rows_)
    bt = bt[ok].reset_index(drop=True); r = rows_[ok].astype(int)
    y, grp = bt["y"].to_numpy().astype(float), bt["group"].to_numpy()
    cand = {"Bradley-Terry, species only (Firth)": bt["bt_species_firth"].to_numpy(),
            "Bradley-Terry, full (Firth)": bt["bt_full_firth"].to_numpy(),
            "Bradley-Terry, full (ridge)": bt["bt_full_ridge"].to_numpy()}
    cand.update({k: v[r] for k, v in preds.items()})
    ref = cand["Bradley-Terry, full (ridge)"]
    out = []
    for k, p in cand.items():
        d = paired_difference(p, ref, y, grp, n_boot=n_boot)
        out.append({"model": k, **metrics(p, y), "minus_bt_ridge": d["diff"], "lo": d["ci"][0], "hi": d["ci"][1]})
    return pd.DataFrame(out)


def calibration(folder: Path, bins=(0, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 1)) -> pd.DataFrame:
    """Predicted against observed win rate on the test games, in bins of the prediction, for each stacked
    model, with the calibration slope (logistic regression of the outcome on the predicted log-odds)."""
    from sklearn.linear_model import LogisticRegression
    P = pd.read_parquet(Path(folder) / "best_predictions.parquet")
    t = P[P["split"] == "test"]
    rows = []
    for k in [c for c in P.columns if c.startswith("BEST ")]:
        p = t[k].to_numpy(np.float64); y = t["y"].to_numpy()
        slope = LogisticRegression(C=1e6).fit(logit(p)[:, None], y).coef_[0, 0]
        b = pd.cut(p, list(bins))
        g = pd.DataFrame({"p": p, "y": y}).groupby(b, observed=True).agg(n=("y", "size"), predicted=("p", "mean"),
                                                                          observed=("y", "mean")).reset_index()
        g = g.rename(columns={g.columns[0]: "bin"}).astype({"bin": str})
        rows.append(g[["bin", "n", "predicted", "observed"]].assign(model=k, slope=slope))
    return pd.concat(rows, ignore_index=True)

