"""One game taken apart: what each piece of the best sheets-only model contributes.

``explain_game`` reads the saved best models (``<out>/best/``) and the cached damage and bring tables
(``<out>/calc/``), and returns, for one battle:

  pairings   the 36 cross-team pairings with the five per-pairing inputs
  members    each member's prediction, its stack weight and its share of the stacked log-odds
  ridge      the ridge member's log-odds split by block (tokens, format, set combinations,
             same-team pairs, cross-team pairs, matchup summaries)
  columns    every non-zero column of the ridge outside the summaries, with its coefficient
  trees      the tree member's share of split gain by group of inputs, and its log-odds for this game by
             group (TreeSHAP, averaged over the two orders of the teams); tree_summaries per summary
  summaries  each matchup summary: raw value, standardised value, ridge coefficient, contribution
  network    the network member's log-odds split into its four parts (averaged over the seeds)
  ratings    the network's rating of each of the twelve Pokémon
  network_*  the network's value for each of the 36 pairings and 30 teammate pairs, its learned pairing
             function on a grid of damage dealt / taken and speed, and its linear summary weights
  bring      the predicted chance that each Pokémon is brought and leads, and what happened
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Dict

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch

from . import knowledge, matchups, smogon
from .benchmark import design, design_names
from .best import gbdt_matrices, logit, sigmoid, _slug
from .data import Dataset
from .pairnet import KnowledgeNet, knowledge_batch, pair_surface


def explain_game(ds: Dataset, battle_id: str, out: Path, smogon_dir: Path) -> Dict[str, pd.DataFrame]:
    out = Path(out); d = out / "best"; calc = out / "calc"
    g = int(np.flatnonzero(ds.battle_id == battle_id)[0])
    meta = json.loads((d / "best_meta.json").read_text())
    group = "with additive, teams only"
    weights = meta["stack_weights"][group]
    pred = pd.read_parquet(d / "best_predictions.parquet").iloc[g]
    F = pd.read_parquet(d / "best_summaries.parquet").drop(columns="battle_id")[meta["summaries"]]
    mu, sd = pd.Series(meta["standardise"]["mean"]), pd.Series(meta["standardise"]["sd"])
    Z = ((F - mu) / sd).fillna(0.0).to_numpy(np.float32)
    keys = ds.config_key[g]
    field = lambda k: np.vectorize(lambda c: c.split("|")[k])(keys)
    sp_name, item = field(0), field(1)

    # the pairings
    sp = matchups.sheet_fields(ds.subset(np.array([g])))["species"]
    dmg_all = np.load(calc / f"pair_damage_{ds.regulation}.npy").astype(np.float32)
    fill = np.nanmedian(dmg_all)
    dmg = np.where(np.isnan(dmg_all[[g]]), fill, dmg_all[[g]]); del dmg_all
    speed = np.load(calc / f"speed_{ds.regulation}.npy")[[g]]
    chaos = Path(smogon_dir) / "chaos"
    sm = smogon.load(ds.regulation, chaos if chaos.is_dir() else Path(smogon_dir))
    partner, beats = knowledge._text_tables()
    psi, chi, mats = knowledge.pair_inputs(sp, dmg, speed, sm, partner, beats)
    pairings = pd.DataFrame([
        {"a": sp_name[0][i], "a_item": item[0][i], "b": sp_name[1][j], "b_item": item[1][j],
         "a_speed": float(speed[0, 0, i]), "b_speed": float(speed[0, 1, j]),
         "dealt": float(psi[0, i, j, 0]), "taken": float(psi[0, i, j, 1]), "a_faster": float(psi[0, i, j, 2]),
         "one_v_one": float(mats["calc_1v1"][0, i, j]), "smogon_counter": float(psi[0, i, j, 3]),
         "text_beats": float(psi[0, i, j, 4])}
        for i in range(6) for j in range(6)])

    # the members and the stack
    members = pd.DataFrame([{"member": k, "p": float(pred[k]), "log_odds": float(logit(pred[k])), "weight": w,
                             "contribution": float(w * logit(pred[k]))} for k, w in weights.items()])
    stack = float(pred[f"BEST {group} (stack)"])

    # the ridge member, block by block
    names = pd.concat([design_names(ds), pd.DataFrame({"block": "matchup summaries", "column": meta["summaries"]})],
                      ignore_index=True)
    x = np.concatenate([design(ds, "all_pairs")[g].toarray().ravel(), Z[g]])
    w = pickle.load(open(d / f"{_slug('with: ridge')}.pkl", "rb")).coef_[0]
    assert len(w) == len(x) == len(names)
    cols = names.assign(value=x, coef=w, contribution=x * w)
    ridge = cols.groupby("block", sort=False)["contribution"].sum().reset_index()
    columns = cols[(cols["value"] != 0) & (cols["block"] != "matchup summaries")].reset_index(drop=True)
    zs = len(names) - Z.shape[1]
    summaries = pd.DataFrame({"summary": meta["summaries"], "value": F.iloc[g].to_numpy(), "z": Z[g],
                              "sd": [meta["standardise"]["sd"][k] for k in meta["summaries"]],
                              "coef": w[zs:], "contribution": Z[g] * w[zs:]})

    # the network member, part by part
    extra = {"summary": Z[[g]], "psi": psi, "chi": chi}
    b = knowledge_batch(ds.subset(np.array([g])), extra, np.array([0]))
    parts, ratings, pv, hv, lin, surf = [], [], [], [], [], []
    for state in torch.load(d / f"{_slug('with: network')}.pt"):
        net = KnowledgeNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups), Z.shape[1])
        net.load_state_dict(state); net.eval()
        with torch.no_grad():
            f = net.base.pokemon_rating(b["cat"], b["stats"], b["types"])[0].numpy()
            hh = net.h(b["chi"]).squeeze(-1)[0].numpy()                          # (2, 15)
            pp = net.pair_value(b["psi"])[0].numpy()                             # (6, 6)
            parts.append({"Pokémon ratings (A minus B)": float(f[0].sum() - f[1].sum()),
                          "side term": float(net.base.offset(b)[0]),
                          "matchup summaries": float(net.lin(b["summary"])[0]),
                          "pairing function": float(pp.mean()),
                          "same-team function": float(hh[0].sum() - hh[1].sum())})
            lin.append(net.lin.weight[0].numpy())
        ratings.append(f); pv.append(pp); hv.append(hh)
        surf.append(pair_surface(net, grid=np.array([0.25, 0.5, 1.0, 1.5])))
    network = pd.DataFrame(parts).mean().rename_axis("part").reset_index(name="contribution")
    r = np.mean(ratings, 0)
    ratings = pd.DataFrame([{"side": "AB"[s], "species": sp_name[s][i], "item": item[s][i], "rating": float(r[s, i])}
                            for s in range(2) for i in range(6)])
    pv, hv = np.mean(pv, 0), np.mean(hv, 0)
    network_pairs = pd.DataFrame([{"a": sp_name[0][i], "b": sp_name[1][j], "value": float(pv[i, j])}
                                  for i in range(6) for j in range(6)])
    network_teammates = pd.DataFrame([{"side": "AB"[s], "a": sp_name[s][i], "b": sp_name[s][j],
                                       "smogon_lift": float(chi[0, s, k, 0]), "text_partner": float(chi[0, s, k, 1]),
                                       "value": float(hv[s, k])}
                                      for s in range(2) for k, (i, j) in enumerate(knowledge.matchups_pairs())])
    sv = np.mean([[row[3] for row in rows] for rows in surf], 0)
    network_surface = pd.DataFrame([row[:3] for row in surf[0]], columns=["a_faster", "dealt", "taken"]).assign(value=sv)
    lw = np.mean(lin, 0)
    network_summaries = pd.DataFrame({"summary": meta["summaries"], "weight": lw, "contribution": lw * Z[g]})

    # the tree member: what it splits on overall, and its log-odds for this game by group of inputs
    # (TreeSHAP contributions in each order of the two teams, averaged; the second order is negated)
    bst = lgb.Booster(model_str=(d / f"{_slug('with: trees')}.lgb.txt").read_text())
    Xa, Xb = (m.toarray() for m in gbdt_matrices(ds.subset(np.array([g])), Z[[g]], True))
    n_tok = (bst.num_feature() - len(ds.side_groups) - 1 - Z.shape[1]) // 2
    grp = np.array(["A's sheet"] * n_tok + ["B's sheet"] * n_tok + ["format"] * len(ds.side_groups) + ["order flag"]
                   + ["matchup summaries"] * Z.shape[1])
    swapped = np.where(grp == "A's sheet", "B's sheet", np.where(grp == "B's sheet", "A's sheet", grp))
    ca = bst.predict(Xa, pred_contrib=True)[0][:-1]; cb = bst.predict(Xb, pred_contrib=True)[0][:-1]
    gain = pd.Series(bst.feature_importance("gain")).groupby(grp).sum()
    trees = pd.DataFrame({"share_of_gain": gain / gain.sum(),
                          "this_game": (pd.Series(ca).groupby(grp).sum() - pd.Series(cb).groupby(swapped).sum()) / 2}
                         ).rename_axis("inputs").reset_index()
    imp = pd.Series(bst.feature_importance("gain")[-Z.shape[1]:], index=meta["summaries"])
    tree_summaries = (imp / bst.feature_importance("gain").sum()).rename("share_of_gain").rename_axis("summary").reset_index()

    z = np.load(calc / f"bring_probs_{ds.regulation}.npz")
    bring = pd.DataFrame([{"side": "AB"[s], "species": sp_name[s][i], "p_bring": float(z["bring"][g, s, i]),
                           "p_lead": float(z["lead"][g, s, i]), "brought": bool(ds.brought[g, s, i]),
                           "lead": bool(ds.lead[g, s, i])} for s in range(2) for i in range(6)])
    game = pd.DataFrame([{"battle_id": battle_id, "split": ds.split[g], "a_won": float(ds.y[g]), "stack": stack,
                          "equal_weight": float(pred[f"{group} (equal-weight average)"]),
                          "network_check": float(sigmoid(network["contribution"].sum()) - pred["with: network"]),
                          "ridge_check": float(ridge["contribution"].sum() - logit(pred["with: ridge"]))}])
    return {"game": game, "pairings": pairings, "members": members, "ridge": ridge, "columns": columns,
            "trees": trees, "tree_summaries": tree_summaries, "network_pairs": network_pairs,
            "network_teammates": network_teammates, "network_surface": network_surface,
            "network_summaries": network_summaries,
            "summaries": summaries,
            "network": network, "ratings": ratings, "bring": bring}
