"""Is the additive model really the best?  Common alternatives, and a simulation.

Benchmark (real outcomes, same split as everything else).  Standard model families for predicting
the winner of a paired comparison between two sets of items, all fitted on the same team-sheet
tokens (species, item, ability, tera type, moves):

* linear (ridge logistic) on token counts, team A minus team B: Bradley-Terry on species, then on
  every token, then with species|item / species|tera / species|ability / species|move conjunctions
  (a linear version of model 1's per-Pokemon rating);
* linear plus pairwise interactions: species pairs within a team (synergy), species-vs-species
  across teams (a counter table, antisymmetric);
* a factorization machine: every pair of tokens within a team, and every token against every token
  of the opponent, through low-rank embeddings;
* gradient-boosted trees (LightGBM), on both teams' tokens side by side (trees find interactions on
  their own) and on the difference;
* the neural models fitted earlier (model 1, model 5, model 7) for reference.

Simulation.  The real team sheets with outcomes drawn from a known truth: additive species ratings
(taken from the Bradley-Terry fit), plus either within-team synergy or cross-team counters of a set
size relative to the additive part.  Each model is fitted to each simulated data set and scored
against the truth, which shows whether the interaction models would find interactions of that size
in data like these if they existed.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse

from .data import Dataset
from .train import metrics, paired_difference

FIELDS = ["species", "item", "ability", "tera"]


# ----------------------------------------------------------------------------- token matrices

def _side_tokens(ds: Dataset, fields: List[str], moves: bool):
    """Per game and side, the list of token columns (with offsets per field)."""
    cols, off = [], 0
    for f in fields:
        cols.append(ds.cat[f] + off)                                 # (N, 2, 6)
        off += len(ds.vocab[f])
    if moves:
        cols.append(ds.cat["move"].reshape(ds.n(), 2, 24) + off)     # (N, 2, 24)
        off += len(ds.vocab["move"])
    return np.concatenate(cols, -1), off


def _counts(tok: np.ndarray, n_cols: int) -> sparse.csr_matrix:
    """tok (N, k) of column ids -> (N, n_cols) count matrix."""
    n, k = tok.shape
    return sparse.csr_matrix((np.ones(n * k, dtype=np.float32), (np.repeat(np.arange(n), k), tok.ravel())),
                             shape=(n, n_cols))


def _lookup(code: np.ndarray, keep: np.ndarray):
    """Position of each code in the sorted array keep, and whether it is there."""
    if len(keep) == 0:
        return np.zeros(code.shape, dtype=np.int64), np.zeros(code.shape, dtype=bool)
    idx = np.searchsorted(keep, code)
    return idx, (idx < len(keep)) & (keep[np.minimum(idx, len(keep) - 1)] == code)


def _conjunctions(ds: Dataset, tr: np.ndarray, min_count=20, keep: Optional[np.ndarray] = None):
    """species|item, species|ability, species|tera, species|move tokens kept if seen min_count times in training
    (or the given ``keep`` codes, to rebuild the same columns for games outside the data)."""
    sp = ds.cat["species"]
    parts = [(ds.cat["item"], len(ds.vocab["item"])), (ds.cat["ability"], len(ds.vocab["ability"])),
             (ds.cat["tera"], len(ds.vocab["tera"]))]
    codes, base = [], 0
    for x, v in parts:
        codes.append(base + sp * v + x); base += len(ds.vocab["species"]) * v
    mv = ds.cat["move"]
    vm = len(ds.vocab["move"])
    codes.append(base + sp[..., None] * vm + mv)
    flat = np.concatenate([c.reshape(ds.n(), 2, -1) for c in codes], -1)       # (N, 2, 6*3 + 24)
    if keep is None:
        uniq, cnt = np.unique(flat[tr].ravel(), return_counts=True)
        keep = uniq[cnt >= min_count]
    idx, hit = _lookup(flat, keep)
    col = np.where(hit, idx + 1, 0)                                            # 0 = rare conjunction
    return col, len(keep) + 1


def _pairs_within(ds: Dataset, tr: np.ndarray, min_count=30, keep: Optional[np.ndarray] = None):
    sp = np.sort(ds.cat["species"], -1)
    V = len(ds.vocab["species"])
    i, j = np.triu_indices(6, 1)
    code = sp[..., i] * V + sp[..., j]                                         # (N, 2, 15)
    if keep is None:
        uniq, cnt = np.unique(code[tr].ravel(), return_counts=True)
        keep = uniq[cnt >= min_count]
    idx, hit = _lookup(code, keep)
    return np.where(hit, idx + 1, 0), len(keep) + 1


def _pairs_across(ds: Dataset, tr: np.ndarray, min_count=30, keep: Optional[np.ndarray] = None) -> sparse.csr_matrix:
    """Antisymmetric species-vs-species features: +1 for (i on A, j on B) with i < j, -1 for i > j."""
    V = len(ds.vocab["species"])
    a = ds.cat["species"][:, 0][:, :, None]; b = ds.cat["species"][:, 1][:, None, :]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    sign = np.where(a < b, 1.0, np.where(a > b, -1.0, 0.0))
    code = (lo * V + hi).reshape(ds.n(), 36); sign = sign.reshape(ds.n(), 36)
    if keep is None:
        uniq, cnt = np.unique(code[tr][sign[tr] != 0], return_counts=True)
        keep = uniq[cnt >= min_count]
    idx, hit = _lookup(code, keep)
    hit &= sign != 0
    r, c = np.nonzero(hit)
    return sparse.csr_matrix((sign[r, c].astype(np.float32), (r, idx[r, c])), shape=(ds.n(), len(keep)))


def counter_table(ds: Dataset, coef: np.ndarray, min_count=30, top=25) -> pd.DataFrame:
    """The species-vs-species terms of the fitted counter model, largest first.  ``coef`` is the
    coefficient block of the cross-team columns, in the order _pairs_across builds them.  A positive
    value means species a does better against species b than the two additive ratings say."""
    V = len(ds.vocab["species"])
    tr = ds.idx("train")
    a = ds.cat["species"][:, 0][:, :, None]; b = ds.cat["species"][:, 1][:, None, :]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    code = (lo * V + hi)[tr].reshape(-1)
    code = code[(a != b)[tr].reshape(-1)]
    uniq, cnt = np.unique(code, return_counts=True)
    keep, kc = uniq[cnt >= min_count], cnt[cnt >= min_count]
    sp = np.array(ds.vocab["species"])
    t = pd.DataFrame({"a": sp[keep // V], "b": sp[keep % V], "games_against": kc, "a_vs_b": coef[:len(keep)]})
    t = t[(t["a"] != "") & (t["b"] != "")]
    return t.reindex(t["a_vs_b"].abs().sort_values(ascending=False).index).head(top)


def design_keeps(ds: Dataset) -> Dict[str, np.ndarray]:
    """The set-combination and pair codes ``design(ds, "all_pairs")`` keeps (chosen on the training games)."""
    tr = ds.idx("train")
    V = len(ds.vocab["species"])
    sp = ds.cat["species"]
    parts = [(ds.cat["item"], len(ds.vocab["item"])), (ds.cat["ability"], len(ds.vocab["ability"])),
             (ds.cat["tera"], len(ds.vocab["tera"]))]
    codes, base = [], 0
    for x, v in parts:
        codes.append(base + sp * v + x); base += V * v
    codes.append(base + sp[..., None] * len(ds.vocab["move"]) + ds.cat["move"])
    flat = np.concatenate([c.reshape(ds.n(), 2, -1) for c in codes], -1)
    uniq, cnt = np.unique(flat[tr].ravel(), return_counts=True)
    out = {"conjunctions": uniq[cnt >= 20]}
    srt = np.sort(sp, -1); i, j = np.triu_indices(6, 1)
    uniq, cnt = np.unique((srt[..., i] * V + srt[..., j])[tr].ravel(), return_counts=True)
    out["within"] = uniq[cnt >= 30]
    a = sp[:, 0][:, :, None]; b = sp[:, 1][:, None, :]
    code = (np.minimum(a, b) * V + np.maximum(a, b)).reshape(ds.n(), 36)
    uniq, cnt = np.unique(code[tr][(a != b).reshape(ds.n(), 36)[tr]], return_counts=True)
    out["across"] = uniq[cnt >= 30]
    return out


def design(ds: Dataset, kind: str, keeps: Optional[Dict[str, np.ndarray]] = None) -> sparse.csr_matrix:
    """Antisymmetric design matrix (team A minus team B) plus side-group columns.  ``keeps`` (from
    ``design_keeps`` on the fitted data) rebuilds the same columns for games that are not in the data."""
    tr = ds.idx("train")
    k = keeps or {}
    G = sparse.csr_matrix((np.ones(ds.n(), dtype=np.float32), (np.arange(ds.n()), ds.side_group)),
                          shape=(ds.n(), len(ds.side_groups)))
    if kind == "species":
        tok, n = _side_tokens(ds, ["species"], False)
    else:
        tok, n = _side_tokens(ds, FIELDS, True)
    X = _counts(tok[:, 0], n) - _counts(tok[:, 1], n)
    blocks = [X, G]
    if kind in ("conjunctions", "pairs_within", "pairs_across", "all_pairs"):
        col, m = _conjunctions(ds, tr, keep=k.get("conjunctions"))
        blocks.append(_counts(col[:, 0], m) - _counts(col[:, 1], m))
    if kind in ("pairs_within", "all_pairs"):
        col, m = _pairs_within(ds, tr, keep=k.get("within"))
        blocks.append(_counts(col[:, 0], m) - _counts(col[:, 1], m))
    if kind in ("pairs_across", "all_pairs"):
        blocks.append(_pairs_across(ds, tr, keep=k.get("across")))
    return sparse.hstack(blocks).tocsr()


def design_block_sizes(ds: Dataset) -> Dict[str, int]:
    return {"across": _pairs_across(ds, ds.idx("train")).shape[1]}


def design_names(ds: Dataset) -> pd.DataFrame:
    """Block and name of every column of ``design(ds, "all_pairs")``, in order."""
    tr = ds.idx("train")
    V = len(ds.vocab["species"]); sp = np.array(ds.vocab["species"])
    rows = [("tokens", f"{f}:{t or 'rare'}") for f in FIELDS + ["move"] for t in ds.vocab[f]]
    rows += [("format", g) for g in ds.side_groups]
    layout, base = [], 0
    for f in ("item", "ability", "tera"):
        layout.append((f, base, len(ds.vocab[f]))); base += V * len(ds.vocab[f])
    layout.append(("move", base, len(ds.vocab["move"])))
    col, m = _conjunctions(ds, tr)
    code = np.zeros(m, dtype=np.int64)                       # recover each kept code from the column ids
    s = ds.cat["species"]
    parts = [base_ + s * v + ds.cat[f] for f, base_, v in layout[:3]]
    parts.append(layout[3][1] + s[..., None] * layout[3][2] + ds.cat["move"])
    flat = np.concatenate([p.reshape(ds.n(), 2, -1) for p in parts], -1)
    code[col.ravel()] = flat.ravel()

    def conj(c):
        for f, b, v in reversed(layout):
            if c >= b:
                return f"{sp[(c - b) // v]} + {f}:{ds.vocab[f][(c - b) % v]}"
    rows += [("set combinations", "rare combination")] + [("set combinations", conj(c)) for c in code[1:]]
    col, m = _pairs_within(ds, tr)
    srt = np.sort(s, -1); i, j = np.triu_indices(6, 1)
    pc = np.zeros(m, dtype=np.int64); pc[col.ravel()] = (srt[..., i] * V + srt[..., j]).ravel()
    rows += [("same-team pairs", "rare pair")] + [("same-team pairs", f"{sp[c // V]} & {sp[c % V]}") for c in pc[1:]]
    a = s[:, 0][:, :, None]; b = s[:, 1][:, None, :]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    sign = np.where(a < b, 1.0, np.where(a > b, -1.0, 0.0))
    cc = (lo * V + hi).reshape(ds.n(), 36)
    uniq, cnt = np.unique(cc[tr][sign.reshape(ds.n(), 36)[tr] != 0], return_counts=True)
    rows += [("cross-team pairs", f"{sp[c // V]} vs {sp[c % V]}") for c in uniq[cnt >= 30]]
    return pd.DataFrame(rows, columns=["block", "column"])


def fit_ridge(X, ds: Dataset, Cs=(0.001, 0.003, 0.01, 0.03, 0.1, 0.3)):
    from sklearn.linear_model import LogisticRegression
    tr, va = ds.idx("train"), ds.idx("valid")
    best = None
    for C in Cs:
        m = LogisticRegression(C=C, fit_intercept=False, max_iter=3000).fit(X[tr], ds.y[tr])
        ll = metrics(m.predict_proba(X[va])[:, 1], ds.y[va])["logloss"]
        if best is None or ll < best[0]:
            best = (ll, C, m)
    return best[2], {"C": best[1], "valid_logloss": best[0], "columns": X.shape[1]}


# ----------------------------------------------------------------------------- factorization machine

class FactorizationMachine(nn.Module):
    """logit = w.(x_A - x_B) + [FM(A) - FM(B)] + u(A).v(B) - u(B).v(A) + side term, where FM(team) is the
    sum over every pair of tokens on the team of <e_i, e_j> and u, v are sums of token embeddings."""

    def __init__(self, n_tokens: int, n_side_groups: int, k=8, cross=True, within=True):
        super().__init__()
        self.w = nn.Embedding(n_tokens, 1); nn.init.zeros_(self.w.weight)
        self.e = nn.Embedding(n_tokens, k); nn.init.normal_(self.e.weight, std=0.01)
        self.u = nn.Embedding(n_tokens, k); nn.init.normal_(self.u.weight, std=0.01)
        self.v = nn.Embedding(n_tokens, k); nn.init.normal_(self.v.weight, std=0.01)
        self.side = nn.Embedding(n_side_groups, 1); nn.init.zeros_(self.side.weight)
        self.cross, self.within = cross, within

    def team(self, t):
        lin = self.w(t).sum((-1, -2))
        e = self.e(t)
        fm = 0.5 * (e.sum(-2) ** 2 - (e ** 2).sum(-2)).sum(-1) if self.within else 0.0
        return lin + fm, self.u(t).sum(-2), self.v(t).sum(-2)

    def forward(self, tA, tB, g):
        sA, uA, vA = self.team(tA); sB, uB, vB = self.team(tB)
        z = sA - sB + self.side(g).squeeze(-1)
        if self.cross:
            z = z + (uA * vB).sum(-1) - (uB * vA).sum(-1)
        return z


def fit_fm(ds: Dataset, k=8, cross=True, within=True, epochs=30, lr=3e-3, wd=1e-5, seed=0, size=2048, patience=3):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    tok, n = _side_tokens(ds, FIELDS, True)
    tok = torch.from_numpy(tok.astype(np.int64)); g = torch.from_numpy(ds.side_group.copy()); y = torch.from_numpy(ds.y.copy())
    m = FactorizationMachine(n, len(ds.side_groups), k=k, cross=cross, within=within)
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=wd)
    tr, va = ds.idx("train"), ds.idx("valid")
    pred = lambda rows: torch.sigmoid(m(tok[rows, 0], tok[rows, 1], g[rows])).detach().numpy()
    best, state, bad = np.inf, None, 0
    for ep in range(epochs):
        m.train()
        perm = rng.permutation(tr)
        for i in range(0, len(perm), size):
            r = perm[i:i + size]
            loss = F.binary_cross_entropy_with_logits(m(tok[r, 0], tok[r, 1], g[r]), y[r])
            opt.zero_grad(); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad():
            v = metrics(pred(va), ds.y[va])["logloss"]
        if v < best - 1e-4:
            best, bad, state = v, 0, {k2: x.clone() for k2, x in m.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    m.load_state_dict(state); m.eval()
    with torch.no_grad():
        return (lambda rows: pred(rows)), {"valid_logloss": best, "k": k, "cross": cross, "within": within}


def fit_fm_tuned(ds: Dataset, within=True, cross=True, wds=(1e-6, 1e-5, 1e-4, 1e-3), ks=(4, 16)):
    """Factorization machine with the weight decay and rank chosen on the validation games."""
    best = None
    for k in ks:
        for wd in wds:
            f, extra = fit_fm(ds, k=k, within=within, cross=cross, wd=wd, lr=1e-3, patience=4)
            if best is None or extra["valid_logloss"] < best[1]["valid_logloss"]:
                best = (f, {**extra, "wd": wd})
    return best


# ----------------------------------------------------------------------------- gradient boosting

def fit_gbdt(ds: Dataset, mode="sides", ctx=None, num_leaves=31, lr=0.05, rounds=4000, seed=0, constraint=None):
    """LightGBM.  mode 'sides': both teams' token counts side by side (plus a flag for which side is
    player 1), trained on every game in both orders so the model is (approximately) symmetric, and
    predictions averaged over the two orders.  mode 'diff': team A minus team B only.
    constraint (mode 'sides'): 'within' lets a tree use one team's tokens only, so the model can learn
    synergy inside a team but no interaction between the two teams; 'stumps' allows one split per tree,
    which makes the model additive in the tokens."""
    import lightgbm as lgb
    tok, n = _side_tokens(ds, FIELDS, True)
    A, B = _counts(tok[:, 0], n), _counts(tok[:, 1], n)
    G = sparse.csr_matrix(np.eye(len(ds.side_groups), dtype=np.float32)[ds.side_group])
    extra_ab = extra_ba = None
    if ctx is not None:
        s, sh = ctx["side"], ctx["shared"]
        extra_ab = sparse.csr_matrix(np.hstack([s[:, 0], s[:, 1], sh]))
        extra_ba = sparse.csr_matrix(np.hstack([s[:, 1], s[:, 0], sh]))
    if mode == "diff":
        ab = [A - B, G] + ([extra_ab] if extra_ab is not None else [])
        X = sparse.hstack(ab).tocsr()
        Xs = None
    else:
        one, zero = np.ones((ds.n(), 1), np.float32), np.zeros((ds.n(), 1), np.float32)
        X = sparse.hstack([A, B, G, sparse.csr_matrix(one)] + ([extra_ab] if extra_ab is not None else [])).tocsr()
        Xs = sparse.hstack([B, A, G, sparse.csr_matrix(zero)] + ([extra_ba] if extra_ba is not None else [])).tocsr()
    tr, va = ds.idx("train"), ds.idx("valid")
    y = ds.y
    if Xs is None:
        dtr, dva = lgb.Dataset(X[tr], y[tr]), lgb.Dataset(X[va], y[va])
    else:
        dtr = lgb.Dataset(sparse.vstack([X[tr], Xs[tr]]).tocsr(), np.concatenate([y[tr], 1 - y[tr]]))
        dva = lgb.Dataset(sparse.vstack([X[va], Xs[va]]).tocsr(), np.concatenate([y[va], 1 - y[va]]))
    params = {"objective": "binary", "learning_rate": lr, "num_leaves": num_leaves, "min_data_in_leaf": 200,
              "feature_fraction": 0.5, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 1.0,
              "verbose": -1, "seed": seed, "num_threads": 2}
    if constraint == "within":
        g = list(range(2 * n, X.shape[1]))
        params["interaction_constraints"] = [list(range(n)) + g, list(range(n, 2 * n)) + g]
        params["feature_fraction"] = 1.0
    elif constraint == "stumps":
        params["num_leaves"] = 2
    bst = lgb.train(params, dtr, rounds, valid_sets=[dva], callbacks=[lgb.early_stopping(100, verbose=False)])

    def pred(rows):
        p = bst.predict(X[rows], num_iteration=bst.best_iteration)
        return p if Xs is None else (p + 1 - bst.predict(Xs[rows], num_iteration=bst.best_iteration)) / 2
    va_ll = metrics(pred(va), y[va])["logloss"]
    return pred, {"valid_logloss": va_ll, "rounds": bst.best_iteration, "num_leaves": params["num_leaves"], "mode": mode,
                  "constraint": constraint or "none"}


def gbdt_parts(ds: Dataset, reference: Optional[pd.DataFrame], log=print) -> pd.DataFrame:
    """Where does the boosted-tree gain come from?  The same trees restricted to be additive in the
    tokens, then allowed interactions within a team only, then unrestricted."""
    te = ds.idx("test"); y, grp = ds.y[te], ds.group[te]
    base = reference["model1"].to_numpy() if reference is not None else None
    rows = []
    for c, label in [("stumps", "additive in the tokens (one split per tree)"),
                     ("within", "interactions within a team only"), (None, "unrestricted (within and across teams)")]:
        t0 = time.time()
        f, extra = fit_gbdt(ds, mode="sides", num_leaves=31, constraint=c, rounds=8000)
        p = f(te)
        d = paired_difference(p, base, y, grp) if base is not None else {"diff": np.nan, "ci": [np.nan, np.nan]}
        rows.append({"trees": label, **metrics(p, y), "minus_model1": d["diff"], "lo": d["ci"][0], "hi": d["ci"][1],
                     **extra, "minutes": (time.time() - t0) / 60})
        log(f"{label}: test {rows[-1]['logloss']:.4f}, minus model 1 {d['diff']:+.4f} {[round(x, 4) for x in d['ci']]}")
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- benchmark on real outcomes

def run_benchmark(ds: Dataset, ctx, reference: Optional[pd.DataFrame], log=print, quick=False, out_dir=None):
    """Fit every family; returns a table of test metrics and paired differences against model 1."""
    te = ds.idx("test"); y, grp = ds.y[te], ds.group[te]
    preds: Dict[str, np.ndarray] = {}
    info: Dict[str, dict] = {}

    def add(name, p, extra):
        preds[name] = p; info[name] = extra
        log(f"{name:<55} test {metrics(p, y)['logloss']:.4f}  ({json.dumps({k: v for k, v in extra.items() if k != 'columns'}, default=str)})")

    for kind, label in [("species", "linear: species only (Bradley-Terry)"), ("tokens", "linear: every sheet token"),
                        ("conjunctions", "linear: tokens + species|item/ability/tera/move"),
                        ("pairs_within", "linear + species pairs within a team"),
                        ("pairs_across", "linear + species-vs-species across teams"),
                        ("all_pairs", "linear + both kinds of pairs")]:
        t0 = time.time()
        X = design(ds, kind)
        m, extra = fit_ridge(X, ds)
        extra["minutes"] = (time.time() - t0) / 60
        add(label, m.predict_proba(X[te])[:, 1], extra)
        if kind == "pairs_across":
            n_cross = design_block_sizes(ds)["across"]
            counters = counter_table(ds, m.coef_[0][-n_cross:])
    for within, cross, label in [(True, False, "factorization machine: pairs within a team"),
                                 (False, True, "factorization machine: pairs across teams"),
                                 (True, True, "factorization machine: both")]:
        t0 = time.time()
        f, extra = fit_fm_tuned(ds, within=within, cross=cross)
        extra["minutes"] = (time.time() - t0) / 60
        add(label, f(te), extra)
    for mode, leaves in ([("diff", 31), ("sides", 31), ("sides", 127)] if not quick else [("sides", 31)]):
        t0 = time.time()
        f, extra = fit_gbdt(ds, mode=mode, num_leaves=leaves)
        extra["minutes"] = (time.time() - t0) / 60
        add(f"gradient-boosted trees: {'difference' if mode == 'diff' else 'both teams'}, {leaves} leaves", f(te), extra)
    if ctx is not None:
        t0 = time.time()
        f, extra = fit_gbdt(ds, mode="sides", num_leaves=31, ctx=ctx)
        extra["minutes"] = (time.time() - t0) / 60
        add("gradient-boosted trees: both teams + player context", f(te), extra)

    rows = []
    base = reference["model1"].to_numpy() if reference is not None else preds["linear: species only (Bradley-Terry)"]
    counters_out = counters
    # an equal-weight average of three different kinds of model, nothing tuned on the test games
    parts = [base, preds["linear + both kinds of pairs"], preds["gradient-boosted trees: both teams, 127 leaves"]] \
        if "gradient-boosted trees: both teams, 127 leaves" in preds else None
    if parts is not None:
        lg = np.mean([np.log(p / (1 - p)) for p in parts], 0)
        preds["average of model 1, ridge with pairs and boosted trees"] = 1 / (1 + np.exp(-lg))
        info["average of model 1, ridge with pairs and boosted trees"] = {}
    pd.DataFrame({"battle_id": ds.battle_id[te], "y": y, **preds}).to_csv(out_dir / "benchmark_test_predictions.csv", index=False) \
        if out_dir is not None else None
    base_label = "model 1 (3 seeds)" if reference is not None else "Bradley-Terry"
    ref = {}
    if reference is not None:
        ref = {"neural: model 1, additive ratings (3 seeds)": reference["model1"].to_numpy(),
               "neural: model 7, black box, teams only (3 seeds)": reference["team_only"].to_numpy(),
               "neural: model 7, teams + player context (3 seeds)": reference["with_context"].to_numpy()}
    for name, p in {**preds, **ref}.items():
        d = paired_difference(p, base, y, grp)
        rows.append({"model": name, **metrics(p, y), "minus_reference": d["diff"], "lo": d["ci"][0], "hi": d["ci"][1],
                     "reference": base_label, **{k: v for k, v in info.get(name, {}).items() if k != "columns"},
                     "columns": info.get(name, {}).get("columns")})
    return pd.DataFrame(rows), counters_out


# ----------------------------------------------------------------------------- simulation

def simulate(ds: Dataset, log=print, kappas=(0.25, 0.5, 1.0), seed=0, structures=("dense", "sparse"), top=100):
    """Outcomes drawn from a known truth on the real species sheets; every model scored against it.
    'dense': a random effect for every pair of species; 'sparse': effects only for the ``top`` pairs
    most often seen together (within a team) or against each other (across teams), the rest zero.
    The interaction part is scaled so that its standard deviation over the games is kappa times that
    of the additive part."""
    rng = np.random.default_rng(seed)
    V = len(ds.vocab["species"])
    sp = ds.cat["species"]
    X = design(ds, "species")
    bt, _ = fit_ridge(X, ds, Cs=(0.1,))
    r = bt.coef_[0][:V]                                                       # realistic additive ratings
    base = r[sp[:, 0]].sum(-1) - r[sp[:, 1]].sum(-1)
    sd_add = base.std()
    i, j = np.triu_indices(6, 1)
    # random synergy for every species pair (symmetric) and counters for every ordered pair (antisymmetric)
    tr = ds.idx("train")
    scen = [("additive only", 0.0, None)] if "dense" in structures else []
    for structure in structures:
        gamma = rng.normal(size=(V, V)); gamma = (gamma + gamma.T) / 2
        delta = rng.normal(size=(V, V)); delta = (delta - delta.T) / 2
        if structure == "sparse":
            within = np.zeros((V, V))
            np.add.at(within, (np.minimum(sp[tr][..., i], sp[tr][..., j]).ravel(),
                               np.maximum(sp[tr][..., i], sp[tr][..., j]).ravel()), 1)
            keep = np.zeros((V, V), bool)
            keep.flat[np.argsort(within, axis=None)[-top:]] = True
            gamma = np.where(keep | keep.T, gamma, 0.0)
            across = np.zeros((V, V))
            np.add.at(across, (sp[tr][:, 0][:, :, None].repeat(6, 2).ravel(), sp[tr][:, 1][:, None, :].repeat(6, 1).ravel()), 1)
            across = across + across.T
            np.fill_diagonal(across, 0)
            keep = np.zeros((V, V), bool)
            keep.flat[np.argsort(np.triu(across), axis=None)[-top:]] = True
            delta = np.where(keep | keep.T, delta, 0.0)
        syn = lambda t: gamma[t[:, i], t[:, j]].sum(-1)
        synergy = syn(sp[:, 0]) - syn(sp[:, 1])
        counter = delta[sp[:, 0][:, :, None], sp[:, 1][:, None, :]].sum((-1, -2))
        tag = "" if structure == "dense" else f" (top {top} pairs only)"
        scen += [(f"synergy{tag}, {k:g} x additive sd", k, synergy) for k in kappas]
        scen += [(f"counters{tag}, {k:g} x additive sd", k, counter) for k in kappas]
    te = ds.idx("test")
    out = []
    for name, k, extra in scen:
        eta = base + (k * sd_add * extra / extra.std() if extra is not None else 0.0)
        y = (rng.random(ds.n()) < 1 / (1 + np.exp(-eta))).astype(np.float32)
        d2 = replace(ds, y=y)
        oracle = metrics(1 / (1 + np.exp(-eta[te])), y[te])["logloss"]
        res = {"scenario": name, "kappa": k, "oracle": oracle,
               "structure": "none" if extra is None else ("sparse" if "top" in name else "dense"),
               "kind": "additive" if extra is None else name.split(",")[0].split(" ")[0]}
        for kind, label in [("species", "additive (Bradley-Terry)"), ("pairs_within_species", "+ pairs within a team"),
                            ("pairs_across_species", "+ species vs species across teams")]:
            if kind == "species":
                Xk = design(d2, "species")
            else:
                tr = d2.idx("train")
                G = design(d2, "species")
                if kind == "pairs_within_species":
                    col, m_ = _pairs_within(d2, tr)
                    Xk = sparse.hstack([G, _counts(col[:, 0], m_) - _counts(col[:, 1], m_)]).tocsr()
                else:
                    Xk = sparse.hstack([G, _pairs_across(d2, tr)]).tocsr()
            m, _ = fit_ridge(Xk, d2)
            res[label] = metrics(m.predict_proba(Xk[te])[:, 1], y[te])["logloss"]
        f, _ = fit_fm(_species_only(d2), within=True, cross=True)
        res["factorization machine"] = metrics(f(te), y[te])["logloss"]
        f, _ = fit_gbdt(_species_only(d2), mode="sides", num_leaves=31)
        res["gradient-boosted trees"] = metrics(f(te), y[te])["logloss"]
        from .blackbox import Config, fit_blackbox, bb_predict, context_features
        cfg = Config(fields=["species"], stats=False, pooling="mean", layers=2, width=128, emb_scale=2.0, d_token=128)
        ctx0 = {"side": np.zeros((ds.n(), 2, 5), np.float32), "shared": np.zeros((ds.n(), 2), np.float32)}
        nn_model = fit_blackbox(cfg, d2, ctx0, log=lambda *_: None)
        res["neural black box"] = metrics(bb_predict(nn_model, d2, ctx0, te), y[te])["logloss"]
        out.append(res)
        log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.items()}))
    return pd.DataFrame(out)


def _species_only(ds: Dataset) -> Dataset:
    """Same games with every token except the species blanked, so simulated data carry no other signal."""
    cat = {k: (v if k == "species" else np.zeros_like(v)) for k, v in ds.cat.items()}
    return replace(ds, cat=cat, stats=np.zeros_like(ds.stats), types=np.zeros_like(ds.types))
