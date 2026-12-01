"""The matchup study: does outside knowledge about which Pokémon beat or suit which others help?

Sources (all fixed before the validation games, nothing learned per pair from our games):
  smogon   Smogon's monthly usage statistics: counter rates from ~1M ladder games a month and teammate lift
  calc     the Smogon damage calculator on each pairing's actual sets (``mechanics``)
  rules    hand-coded interactions between team strategies (Intimidate against physical attackers, weather
           wars, Trick Room against fast teams, ...) (``mechanics.rule_features``)
  text     who-beats-whom and who-partners-whom statements labelled from Smogon's written analyses
           (``dex_text``; the labels are in nn/data/reference/smogon_text_relations.csv)

``build`` turns them into per-game summaries (``matchups``) plus the per-pairing inputs of model 8
(``pairnet``); ``ridge_table`` adds each source to the token ridge model; ``lead_table`` asks whether the
matchup of the Pokémon actually brought and led matters beyond the sheets; ``piloting_table`` asks
whether players' results beyond their teams carry over to later games.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
from scipy import sparse

from . import dex_text, matchups, mechanics, smogon
from .benchmark import design, fit_ridge
from .data import Dataset
from .train import metrics, paired_difference

RELATIONS = Path(__file__).resolve().parents[2] / "data" / "reference" / "smogon_text_relations.csv"   # nn/data/reference
CS = (0.003, 0.01, 0.03, 0.1)


def groups(cols) -> Dict[str, list]:
    return {"smogon": [c for c in cols if c.startswith("smogon")],
            "calc": [c for c in cols if c.startswith("calc") or c == "speed_edge"],
            "rules": [c for c in cols if c[:2] in ("x_", "w_")],
            "field": [c for c in cols if c.startswith("field_")],
            "bring": [c for c in cols if c.startswith("bring4_") or c.startswith("lead2_")],
            "text": [c for c in cols if c.startswith("text")]}


def _smogon_matrix(sp, sm, min_meetings=50.0, prior=100.0):
    cc = sm["counters"]
    cc = cc[cc["meetings"] >= min_meetings]
    p = (cc["p_target_out"] * cc["meetings"] + 0.5 * prior) / (cc["meetings"] + prior)
    z = pd.Series(np.log(p / (1 - p)).to_numpy(), index=pd.MultiIndex.from_arrays([cc["answer"], cc["target"]]))
    rev = z.copy(); rev.index = rev.index.swaplevel()
    both = pd.concat([z.rename("ab"), rev.rename("ba")], axis=1).fillna(0.0)
    return matchups.pair_lookup(sp, both["ab"] - both["ba"]), both["ab"] - both["ba"]


def _text_tables(relations: Path = RELATIONS):
    """Raw counts: partner statements per pair, and (a beats b) - (b beats a) statements."""
    return dex_text.pair_scores(pd.read_csv(relations))


def build(ds: Dataset, smogon_dir: Path, work: Path, relations: Path = RELATIONS, log=print,
          bring: bool = False) -> Dict[str, object]:
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    f = matchups.sheet_fields(ds)
    sp = f["species"]
    chaos = Path(smogon_dir) / "chaos"
    sm = smogon.load(ds.regulation, chaos if chaos.is_dir() else Path(smogon_dir))
    log(f"smogon statistics: {', '.join(sm['files'])}")
    partner, beats = _text_tables(relations)
    dex = mechanics.dex_tables(work / "dex.json")
    F = pd.concat([matchups.smogon_features(ds, sm, sp=sp),
                   mechanics.mechanics_features(ds, dex, sm["spreads"], work, log=log, f=f),
                   matchups.text_features(ds, partner, beats, sp=sp)],
                  axis=1)
    dmg = np.load(work / f"pair_damage_{ds.regulation}.npy").astype(np.float32)
    speed = np.load(work / f"speed_{ds.regulation}.npy")
    dmg = np.where(np.isnan(dmg), np.nanmedian(dmg), dmg)
    psi, chi, mats = pair_inputs(sp, dmg, speed, sm, partner, beats)
    if bring:
        from .bringfeat import bring_probabilities, bring_features
        pb, pl = bring_probabilities(ds, work / f"bring_probs_{ds.regulation}.npz", log=log)
        F = pd.concat([F, bring_features(mats, pb, pl)], axis=1)
    return {"summary": F, "psi": psi, "chi": chi, "mats": mats, "smogon": sm, "species": sp}


def pair_inputs(sp, dmg, speed, sm, partner, beats):
    """Per-pairing inputs of model 8 and the five matchup tables, for the games in sp (N, 2, 6).
    dmg (N, 2, 6, 6) with missing values already filled; speed (N, 2, 6)."""
    dealt = np.clip(dmg[:, 0], 0, 1.5); taken = np.clip(dmg[:, 1].transpose(0, 2, 1), 0, 1.5)
    faster = np.sign(speed[:, 0][:, :, None] - speed[:, 1][:, None, :])
    m_sm, _ = _smogon_matrix(sp, sm)
    m_tx = matchups.pair_lookup(sp, np.sign(beats) * np.log1p(beats.abs()))
    psi = np.stack([dealt, taken, faster, m_sm, m_tx], -1).astype(np.float32)
    lift = _lift_table(sm)
    pt = np.log1p(partner)
    chi = np.zeros((sp.shape[0], 2, 15, 2), np.float32)
    dl, dp = lift.to_dict(), pt.to_dict()
    for s in range(2):
        for k, (i, j) in enumerate(matchups_pairs()):
            a, b = sp[:, s, i], sp[:, s, j]
            chi[:, s, k, 0] = [dl.get((x, y), dl.get((y, x), 0.0)) for x, y in zip(a, b)]
            chi[:, s, k, 1] = [dp.get((x, y), 0.0) for x, y in zip(a, b)]
    hA = np.ceil(1 / np.maximum(dealt, 1e-3)); hB = np.ceil(1 / np.maximum(taken, 1e-3))
    one = np.where(hA < hB, 1.0, np.where(hA > hB, -1.0, faster))
    mats = {"calc_damage": dealt - taken, "calc_1v1": one, "speed_edge": faster, "smogon_counter": m_sm,
            "text_beats": m_tx}
    return psi, chi, mats


def matchups_pairs():
    return [(i, j) for i in range(6) for j in range(i + 1, 6)]


def _lift_table(sm, prior=100.0) -> pd.Series:
    tm = sm["teammates"].copy()
    n_eff = tm["species"].map(sm["usage"]) * 1e4
    tm["log_lift"] = np.log((tm["lift"] * n_eff + prior) / (n_eff + prior))
    lift = tm.groupby(["species", "mate"])["log_lift"].mean()
    return pd.concat([lift, lift.swaplevel()], axis=1).mean(axis=1).groupby(level=[0, 1]).mean()


def _standardise(F: pd.DataFrame, rows: np.ndarray) -> pd.DataFrame:
    return ((F - F.iloc[rows].mean()) / F.iloc[rows].std().replace(0, 1)).fillna(0.0)


def ridge_table(ds: Dataset, F: pd.DataFrame, log=print):
    """Token ridge model (about as good as model 1) with each source's summaries added, then all of them;
    and the summaries alone, with no Pokémon identities at all."""
    tr, te = ds.idx("train"), ds.idx("test"); y = ds.y
    Z = _standardise(F, tr)
    X0 = design(ds, "tokens")
    G = sparse.csr_matrix((np.ones(ds.n()), (np.arange(ds.n()), ds.side_group)))
    m0, e0 = fit_ridge(X0, ds, Cs=CS); p0 = m0.predict_proba(X0[te])[:, 1]
    rows, coefs, preds = [], [], {"tokens": p0}
    rows.append({"model": "tokens (ridge, about model 1)", **metrics(p0, y[te]), "C": e0["C"]})
    log(f"tokens: test {rows[-1]['logloss']:.4f} (C {e0['C']})")
    runs = [(f"tokens + {g}", cols, True) for g, cols in groups(F.columns).items()]
    runs += [("tokens + all four", list(F.columns), True), ("summaries only, no Pokémon identities", list(F.columns), False)]
    for name, cols, with_tokens in runs:
        Zc = sparse.csr_matrix(Z[cols].to_numpy())
        X = sparse.hstack([X0, Zc]).tocsr() if with_tokens else sparse.hstack([Zc, G]).tocsr()
        m, e = fit_ridge(X, ds, Cs=CS if with_tokens else (1.0,))
        p = m.predict_proba(X[te])[:, 1]; preds[name] = p
        d = paired_difference(p, p0, y[te], ds.group[te])
        rows.append({"model": name, **metrics(p, y[te]), "C": e["C"], "minus_tokens": d["diff"],
                     "lo": d["ci"][0], "hi": d["ci"][1]})
        w = m.coef_[0][-len(cols):] if with_tokens else m.coef_[0][:len(cols)]
        coefs += [{"model": name, "feature": c, "coef_per_sd": float(v)} for c, v in zip(cols, w)]
        log(f"{name}: test {rows[-1]['logloss']:.4f}, minus tokens {d['diff']:+.4f} "
            f"[{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]")
    pred = pd.DataFrame({"battle_id": ds.battle_id[te], "y": y[te], **preds})
    return pd.DataFrame(rows), pd.DataFrame(coefs), pred


WITHIN = ("smogon_teammates", "text_partner")


def synergy_table(ds: Dataset, F: pd.DataFrame, log=print):
    """How much of the gain is synergy (summaries of pairs on the same team) and how much is matchups
    (pairs across the two teams)?  Usage is left out of both: it is about single Pokémon."""
    within = [c for c in F if c in WITHIN or c.startswith("w_")]
    cross = [c for c in F if c not in within and c != "smogon_usage"]
    tr, te = ds.idx("train"), ds.idx("test"); y = ds.y
    Z = _standardise(F, tr)
    X0 = design(ds, "tokens")
    m0, e0 = fit_ridge(X0, ds, Cs=CS); p0 = m0.predict_proba(X0[te])[:, 1]
    rows = [{"model": "tokens", **metrics(p0, y[te])}]
    for name, cols in [("tokens + within-team synergy", within), ("tokens + cross-team matchups", cross),
                       ("tokens + both", within + cross)]:
        X = sparse.hstack([X0, sparse.csr_matrix(Z[cols].to_numpy())]).tocsr()
        m, e = fit_ridge(X, ds, Cs=CS); p = m.predict_proba(X[te])[:, 1]
        d = paired_difference(p, p0, y[te], ds.group[te])
        rows.append({"model": name, "features": len(cols), **metrics(p, y[te]), "minus_tokens": d["diff"],
                     "lo": d["ci"][0], "hi": d["ci"][1]})
        log(f"{name} ({len(cols)}): test {rows[-1]['logloss']:.4f}, minus tokens {d['diff']:+.4f} "
            f"[{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]")
    return pd.DataFrame(rows)


def lead_table(ds: Dataset, mats: Dict[str, np.ndarray], log=print):
    """Conditional on each player's two leads: does the lead-vs-lead matchup matter beyond the sheets
    and beyond which species led?"""
    tr, te = ds.idx("train"), ds.idx("test"); y = ds.y
    full = np.ones((ds.n(), 6), bool)
    # only the leads: the other two brought Pokémon are known only if they were seen, which depends on
    # how the game went (a team that is swept early reveals fewer), so using them would leak the result
    sets = {"sheet6": (full, full), "lead2": (ds.lead[:, 0], ds.lead[:, 1])}
    F = {}
    for sname, (ma, mb) in sets.items():
        for k, m in mats.items():
            F.update(matchups.masked_cross(m, ma, mb, f"{sname}_{k}"))
    F = pd.DataFrame(F)
    Z = _standardise(F, tr)
    nsp = len(ds.vocab["species"])
    r = np.repeat(np.arange(ds.n()), 6)

    def chosen(mask):
        a = sparse.csr_matrix((mask[:, 0].ravel().astype(float), (r, ds.cat["species"][:, 0].ravel())), shape=(ds.n(), nsp))
        b = sparse.csr_matrix((mask[:, 1].ravel().astype(float), (r, ds.cat["species"][:, 1].ravel())), shape=(ds.n(), nsp))
        return a - b

    X0 = design(ds, "tokens")
    XC = sparse.hstack([X0, chosen(ds.lead)]).tocsr()
    c6 = [c for c in F if c.startswith("sheet6")]
    specs = [("sheets", X0, None),
             ("sheets + which species led", XC, "sheets"),
             ("... + 6v6 matchups", sparse.hstack([XC, sparse.csr_matrix(Z[c6].to_numpy())]).tocsr(),
              "sheets + which species led"),
             ("... + 2v2 matchups of the two leads", sparse.hstack([XC, sparse.csr_matrix(Z.to_numpy())]).tocsr(),
              "... + 6v6 matchups")]
    rows, preds, coef = [], {}, None
    for name, X, base in specs:
        m, e = fit_ridge(X, ds, Cs=CS); p = m.predict_proba(X[te])[:, 1]; preds[name] = p
        row = {"model": name, **metrics(p, y[te]), "C": e["C"]}
        if base is not None:
            d = paired_difference(p, preds[base], y[te], ds.group[te])
            row.update({"minus_previous": d["diff"], "lo": d["ci"][0], "hi": d["ci"][1]})
        rows.append(row)
        log(f"{name}: test {row['logloss']:.4f}" + (f", minus previous {row['minus_previous']:+.4f} "
                                                     f"[{row['lo']:+.4f}, {row['hi']:+.4f}]" if base else ""))
        if X.shape[1] == XC.shape[1] + F.shape[1]:
            coef = pd.DataFrame({"feature": F.columns, "coef_per_sd": m.coef_[0][-F.shape[1]:]})
    return pd.DataFrame(rows), coef


def piloting_table(ds: Dataset, processed: Optional[Path] = None, log=print):
    """Player terms (one per player with enough training games) added to the token ridge model: if the
    part of a player's record their teams do not explain is skill, it should carry over to the test games."""
    from vgcparse import load_table
    from .data import _formats_for
    pl = load_table("players", formats=_formats_for(ds.regulation, processed), processed_dir=processed,
                    columns=["battle_id", "side", "name"])
    pl["name"] = pl["name"].astype(str).str.lower().str.replace(r"[^a-z0-9]", "", regex=True)
    names = pl.pivot_table(index="battle_id", columns="side", values="name", aggfunc="first").reindex(ds.battle_id)
    tr, te = ds.idx("train"), ds.idx("test"); y = ds.y
    n_tr = pd.concat([names["p1"].iloc[tr], names["p2"].iloc[tr]]).value_counts()
    X0 = design(ds, "tokens")
    m0, e0 = fit_ridge(X0, ds, Cs=CS); p0 = m0.predict_proba(X0[te])[:, 1]
    rows = [{"model": "sheets (tokens)", **metrics(p0, y[te])}]
    players = None
    for min_games in (5, 20):
        keep = n_tr[n_tr >= min_games].index
        idx = {p: i for i, p in enumerate(keep)}
        a, b = names["p1"].map(idx), names["p2"].map(idx)
        ma, mb = a.notna().to_numpy(), b.notna().to_numpy()
        rr = np.arange(ds.n())
        P = (sparse.csr_matrix((np.ones(ma.sum()), (rr[ma], a[ma].astype(int))), shape=(ds.n(), len(keep)))
             - sparse.csr_matrix((np.ones(mb.sum()), (rr[mb], b[mb].astype(int))), shape=(ds.n(), len(keep))))
        # player terms need a lighter penalty than the tokens: scale their columns, chosen on validation
        best = None
        for scale in (1.0, 3.0, 10.0):
            X = sparse.hstack([X0, P * scale]).tocsr()
            m, e = fit_ridge(X, ds, Cs=CS)
            if best is None or e["valid_logloss"] < best[1]["valid_logloss"]:
                best = (m, e, X, scale)
        m, e, X, scale = best
        p = m.predict_proba(X[te])[:, 1]
        d = paired_difference(p, p0, y[te], ds.group[te])
        known = (ma | mb)[te]
        dk = paired_difference(p[known], p0[known], y[te][known], ds.group[te][known])
        rows.append({"model": f"sheets + player terms (players with >= {min_games} training games)", **metrics(p, y[te]),
                     "C": e["C"], "player_scale": scale, "players": len(keep), "test_share_with_known_player": float(known.mean()),
                     "minus_sheets": d["diff"], "lo": d["ci"][0], "hi": d["ci"][1],
                     "minus_sheets_known": dk["diff"], "lo_known": dk["ci"][0], "hi_known": dk["ci"][1]})
        log(f"players >= {min_games} games ({len(keep):,}): test {rows[-1]['logloss']:.4f}, minus sheets {d['diff']:+.4f} "
            f"[{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]; on the {known.mean():.0%} of test games with a known player "
            f"{dk['diff']:+.4f} [{dk['ci'][0]:+.4f}, {dk['ci'][1]:+.4f}]")
        if min_games == 20:
            team = np.asarray(X0[tr] @ m.coef_[0][:X0.shape[1]]).ravel()
            players = pd.DataFrame({"player": keep, "piloting": m.coef_[0][X0.shape[1]:] * scale,
                                    "train_games": n_tr[keep].values})
            # how strong a player's teams were, on the same scale: mean team logit contribution as p1 or p2
            side_team = pd.concat([pd.DataFrame({"player": names["p1"].iloc[tr].values, "team": team}),
                                   pd.DataFrame({"player": names["p2"].iloc[tr].values, "team": -team})])
            players = players.merge(side_team.groupby("player")["team"].mean().rename("team_strength").reset_index(),
                                    on="player", how="left").sort_values("piloting", ascending=False)
    return pd.DataFrame(rows), players


def species_counter_table(build_out: Dict[str, object], ds: Dataset, coef: pd.DataFrame, top: int = 40) -> pd.DataFrame:
    """Species-vs-species scores from the fitted weights on the pairwise 'mean' summaries: for each of
    the most-used species, the pairing value against every other, averaged over the games where they met."""
    sp = build_out["species"]
    w = coef.set_index("feature")["coef_per_sd"]
    F = build_out["summary"]
    tr = ds.idx("train")
    total = np.zeros(sp.shape[0:1] + (6, 6))
    for k, m in build_out["mats"].items():
        name = f"{k}_mean"
        if name in w.index:
            total += w[name] * m / F[name].iloc[tr].std() / 36.0
    a = np.repeat(sp[:, 0][:, :, None], 6, 2).ravel()
    b = np.repeat(sp[:, 1][:, None, :], 6, 1).ravel()
    v = total.ravel()
    tab = pd.DataFrame({"a": np.concatenate([a, b]), "b": np.concatenate([b, a]), "value": np.concatenate([v, -v])})
    usage = pd.Series(sp.ravel()).value_counts()
    common = set(usage.index[:top])
    tab = tab[tab["a"].isin(common) & tab["b"].isin(common)]
    return tab.groupby(["a", "b"])["value"].agg(["mean", "size"]).reset_index()
