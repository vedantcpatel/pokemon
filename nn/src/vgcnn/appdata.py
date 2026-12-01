"""Tables behind the app (``python -m vgcnn appdata``): everything the Shiny app in ``nn/app/`` shows that does
not depend on what the visitor types.  Written to ``nn/app/data/<regulation>/`` as small CSV files.

from the games and the saved predictions
  species        usage, win rate, ratings (model 1 with its bootstrap interval; the final network's rating
                 beyond matchups), lead and bring rates
  sets           the common sets of each species with their share, win rate and rating
  options        for each species, what each item / ability / tera type / move is worth in the ridge member
                 (its own coefficient plus its combination with the species), relative to the species' usual
  partners       pairs on the same team: how often, lift over chance, win rate together
  matchups       pairs across teams: meetings, win rate, and the ridge member's cross-team term
  teams          the most played teams (same six species) with their record and most common sheet
  archetypes     weather / speed-control archetype of every side, and archetype-versus-archetype records
  usage_time     weekly usage and win rate of the most used species
  leads          lead rates and results by species, and the most common lead pairs
  map            a two-dimensional map of species (who is used with whom) and of the most played teams

with the engine (``engine.Engine``; needs ``<out>/engine/``)
  field          the most played recent sheets, which the app's "against the field" numbers use
  teams          each top team's predicted win rate against that field
  pairings       species against species from the damage calculator and the network's pairing function
  extras.json    in ``<out>/engine/``: the lead model, the Elo adjustment, swap candidates
"""

from __future__ import annotations

import json
import pickle
import re
from pathlib import Path
from typing import Dict

import numpy as np
import pandas as pd

from . import matchups, mechanics
from .benchmark import design_names
from .best import _slug, logit
from .data import Dataset

REPO = Path(__file__).resolve().parents[3]
STACK = "BEST with additive, teams only (stack)"
STACK_PLAYERS = "BEST with additive, teams + players (stack)"


def _spaced(s: str) -> str:
    """ChoiceSpecs -> Choice Specs."""
    s = re.sub(r"(?<=[a-z])(of|as)(?=[A-Z])", r" \1 ", str(s))   # SwordofRuin -> Sword of Ruin
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)


class Names:
    def __init__(self):
        ref = pd.read_csv(REPO / "data" / "reference" / "species.csv").drop_duplicates("species_id").set_index("species_id")
        mv = pd.read_csv(REPO / "data" / "reference" / "moves.csv").drop_duplicates("move_id").set_index("move_id")
        self.species = ref["species"].to_dict()
        self.type1, self.type2 = ref["type1"].to_dict(), ref["type2"].fillna("").to_dict()
        self.move = mv["move"].to_dict()
        self.move_type = mv["type"].to_dict()
        self.move_cat = mv["category"].to_dict()

    def sp(self, s):
        return self.species.get(s, s)

    def mv(self, m):
        return self.move.get(m, m)

    def set_text(self, config: str) -> str:
        s, i, a, m, t = config.split("|")
        return f"{_spaced(i)} · {_spaced(a)} · {', '.join(self.mv(x) for x in m.split(',') if x)} · Tera {t}"

    def paste(self, sheet: str) -> str:
        out = []
        for c in sheet.split("#"):
            s, i, a, m, t = c.split("|")
            out.append("\n".join([f"{self.sp(s)} @ {_spaced(i)}", f"Ability: {_spaced(a)}", "Level: 50", f"Tera Type: {t}"]
                                 + [f"- {self.mv(x)}" for x in m.split(",") if x]))
        return "\n\n".join(out)


def _wilson(k, n, z=1.645):
    k, n = np.asarray(k, float), np.maximum(np.asarray(n, float), 1)
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half


def archetypes(ds: Dataset, f, dex) -> np.ndarray:
    """(N, 2) label per side: its weather, if it sets one, and its speed control."""
    speed = np.zeros(f["species"].shape)
    g = mechanics._per_mon(f, dex, speed)
    any_ = lambda k: g[k].max(2) > 0
    weather = np.full(any_("trickroom").shape, "", dtype=object)
    for w, lab in (("sand", "Sand"), ("snow", "Snow"), ("sun", "Sun"), ("rain", "Rain")):
        weather = np.where(any_(f"set_{w}"), lab, weather)
    tr, tw = any_("trickroom"), any_("tailwind")
    speedc = np.where(tr & tw, "Tailwind + Trick Room", np.where(tr, "Trick Room", np.where(tw, "Tailwind", "")))
    lab = np.where((weather != "") & (speedc != ""), weather + " + " + speedc,
                   np.where(weather != "", weather, np.where(speedc != "", speedc, "No weather or speed control")))
    return lab.astype(object)


def build_static(ds: Dataset, out: Path, app: Path, processed=None, log=print) -> Dict[str, pd.DataFrame]:
    from vgcparse import load_table
    from .data import _formats_for
    out, app = Path(out), Path(app); app.mkdir(parents=True, exist_ok=True)
    nm = Names()
    N = ds.n()
    f = matchups.sheet_fields(ds)
    sp = f["species"]                                                   # (N, 2, 6) ids
    pred = pd.read_parquet(out / "best" / "best_predictions.parquet")
    assert (pred["battle_id"].to_numpy() == ds.battle_id).all()
    p1 = pred[STACK].to_numpy(np.float64)
    won = np.stack([ds.y == 1, ds.y == 0], 1)                           # (N, 2)
    p_side = np.stack([p1, 1 - p1], 1)
    oos = np.isin(ds.split, ["valid", "test"])
    tabs: Dict[str, pd.DataFrame] = {}

    def read(name):
        p = out / name
        return pd.read_csv(p) if p.exists() else None

    # ---------------------------------------------------------------- species
    long = pd.DataFrame({"species": sp.ravel(), "won": np.repeat(won, 6), "p": np.repeat(p_side, 6),
                         "oos": np.repeat(np.repeat(oos, 2), 6), "lead": ds.lead.ravel(),
                         "config": np.where(pd.isna(ds.config_key), "", ds.config_key).ravel()})
    long = long[long["species"] != ""]
    g = long.groupby("species")
    S = pd.DataFrame({"slots": g.size(), "win": g["won"].mean(), "lead_rate": g["lead"].mean()})
    S["usage"] = S["slots"] / (2 * N)
    o = long[long["oos"]].groupby("species")
    S["win_recent"] = o["won"].mean(); S["predicted_recent"] = o["p"].mean(); S["slots_recent"] = o.size()
    S["usage_recent"] = S["slots_recent"].fillna(0) / (2 * oos.sum())
    lo, hi = _wilson(g["won"].sum(), g.size()); S["win_lo"], S["win_hi"] = lo, hi
    boot = read("species_ratings_bootstrap.csv")
    if boot is not None:
        S = S.join(boot.set_index("species_id")[["rating_mean", "rating_lo90", "rating_hi90"]]
                   .rename(columns={"rating_mean": "rating", "rating_lo90": "rating_lo", "rating_hi90": "rating_hi"}))
    rk = read("rankings_species.csv")
    if rk is not None:
        S = S.join(rk.set_index("species_id")[["rating"]].rename(columns={"rating": "rating_beyond"}))
    br = read("species_bring.csv")
    if br is not None:
        S = S.join(br.set_index("species_id")[["observed_bring_rate", "p_bring_sd"]]
                   .rename(columns={"observed_bring_rate": "bring_rate", "p_bring_sd": "bring_sd"}))
    pv = read("preview_species.csv")
    if pv is not None:
        S = S.join(pv.set_index("species_id")[["lead_minus_bench"]])
    led = long[long["lead"]].groupby("species")["won"].agg(["mean", "size"])
    notled = long[~long["lead"]].groupby("species")["won"].mean()
    S["win_led"], S["n_led"], S["win_not_led"] = led["mean"], led["size"], notled
    S = S.reset_index().rename(columns={"species": "species_id"})
    S["species"] = S["species_id"].map(nm.sp); S["type1"] = S["species_id"].map(nm.type1); S["type2"] = S["species_id"].map(nm.type2)
    S = S.sort_values("slots", ascending=False)
    tabs["species"] = S[S["slots"] >= 200]
    common = set(S.loc[S["slots"] >= 1000, "species_id"])
    log(f"species: {len(tabs['species'])} with 200+ slots, {len(common)} with 1,000+")

    # ---------------------------------------------------------------- sets
    rs = read("rankings_sets.csv")
    cfg = long[long["config"] != ""].groupby("config").agg(slots=("won", "size"), win=("won", "mean"))
    if rs is not None:
        # the same four moves in another order are the same set: pool them (rating = slot-weighted mean)
        allc = cfg.reset_index().merge(rs[["config", "rating"]], on="config", how="left")
        pp = allc["config"].str.split("|", expand=True)
        allc["species_id"] = pp[0]
        allc = allc[allc["species_id"].isin(common)]
        pp = pp.loc[allc.index]
        allc["canon"] = pp[0] + "|" + pp[1] + "|" + pp[2] + "|" + pp[3].map(lambda m: ",".join(sorted(m.split(",")))) + "|" + pp[4]
        allc["wins"] = allc["win"] * allc["slots"]
        allc["rw"] = allc["rating"] * allc["slots"]; allc["rn"] = allc["slots"].where(allc["rating"].notna(), 0)
        top_cfg = allc.sort_values("slots", ascending=False).drop_duplicates("canon").set_index("canon")["config"]
        sets = allc.groupby(["species_id", "canon"]).agg(slots=("slots", "sum"), wins=("wins", "sum"), rw=("rw", "sum"),
                                                        rn=("rn", "sum")).reset_index()
        sets["config"] = sets["canon"].map(top_cfg)
        sets["win"] = sets["wins"] / sets["slots"]; sets["rating"] = sets["rw"] / sets["rn"].replace(0, np.nan)
        sets = sets[sets["slots"] >= 30].drop(columns=["wins", "rw", "rn", "canon"])
        sets["share"] = sets["slots"] / sets["species_id"].map(S.set_index("species_id")["slots"])
        # shrink the win rate toward the species' own (a prior worth 50 slots)
        base = sets["species_id"].map(S.set_index("species_id")["win"])
        sets["win_shrunk"] = (sets["win"] * sets["slots"] + base * 50) / (sets["slots"] + 50)
        sets["rank"] = sets.groupby("species_id")["slots"].rank(ascending=False, method="first")
        sets = sets[sets["rank"] <= 25].copy()
        parts = sets["config"].str.split("|", expand=True)
        sets["item"] = parts[1].map(_spaced); sets["ability"] = parts[2].map(_spaced); sets["tera"] = parts[4]
        sets["moves"] = parts[3].map(lambda m: ", ".join(nm.mv(x) for x in m.split(",") if x))
        sets["species"] = sets["species_id"].map(nm.sp)
        tabs["sets"] = sets.sort_values(["species_id", "slots"], ascending=[True, False])

    # ---------------------------------------------------------------- options: what each choice is worth
    names = design_names(ds)
    w = pickle.load(open(out / "best" / f"{_slug('with: ridge')}.pkl", "rb")).coef_[0][: len(names)]
    coef = names.assign(coef=w)
    tok = coef[coef["block"] == "tokens"].set_index("column")["coef"].to_dict()
    conj = coef[coef["block"] == "set combinations"].set_index("column")["coef"].to_dict()
    rows = []
    cu = cfg.reset_index()                                              # one row per distinct set
    cu["wins"] = cu["win"] * cu["slots"]
    parts = cu["config"].str.split("|", expand=True)
    cu = cu.assign(species=parts[0], item=parts[1], ability=parts[2], moves=parts[3], tera=parts[4])
    cu = cu[cu["species"].isin(common)]
    for field in ("item", "ability", "tera", "move"):
        if field == "move":
            e = cu.assign(value=cu["moves"].str.split(",")).explode("value")
        else:
            e = cu.rename(columns={field: "value"})
        e = e[e["value"] != ""]
        t = e.groupby(["species", "value"]).agg(slots=("slots", "sum"), wins=("wins", "sum")).reset_index()
        t["win"] = t["wins"] / t["slots"]; t = t.drop(columns="wins")
        t["field"] = field
        t["coef"] = [tok.get(f"{field}:{v}", 0.0) + conj.get(f"{s} + {field}:{v}", 0.0) for s, v in zip(t["species"], t["value"])]
        t["own_term"] = [f"{s} + {field}:{v}" in conj for s, v in zip(t["species"], t["value"])]
        rows.append(t)
    opt = pd.concat(rows, ignore_index=True)
    tot = opt["species"].map(S.set_index("species_id")["slots"])
    opt["share"] = opt["slots"] / tot
    opt = opt[(opt["slots"] >= 50) & (opt["share"] >= 0.01)].copy()
    # relative to the species' usual choice for that field (usage-weighted mean), in log-odds
    mean = (opt["coef"] * opt["slots"]).groupby([opt["species"], opt["field"]]).transform("sum") / \
        opt["slots"].groupby([opt["species"], opt["field"]]).transform("sum")
    opt["value_logodds"] = opt["coef"] - mean
    opt["label"] = np.where(opt["field"] == "move", opt["value"].map(nm.mv), opt["value"].map(_spaced))
    opt = opt.rename(columns={"species": "species_id"})
    tabs["options"] = opt.sort_values(["species_id", "field", "slots"], ascending=[True, True, False])

    # ---------------------------------------------------------------- partners (same team)
    V = len(ds.vocab["species"]); voc = np.array(ds.vocab["species"])
    idx = ds.cat["species"]                                              # (N, 2, 6)
    i6, j6 = np.triu_indices(6, 1)
    srt = np.sort(idx, -1)
    code = (srt[..., i6] * V + srt[..., j6]).reshape(-1, 15)             # per side
    side_won = won.reshape(-1); side_p = p_side.reshape(-1); side_oos = np.repeat(oos, 2)
    pw = pd.DataFrame({"code": code.ravel(), "won": np.repeat(side_won, 15), "p": np.repeat(side_p, 15),
                       "oos": np.repeat(side_oos, 15)})
    pw = pw[(pw["code"] // V > 0) & (pw["code"] % V > 0)]
    gp = pw.groupby("code")
    P = pd.DataFrame({"sides": gp.size(), "win": gp["won"].mean()})
    P["win_recent"] = pw[pw["oos"]].groupby("code")["won"].mean()
    P["predicted_recent"] = pw[pw["oos"]].groupby("code")["p"].mean()
    P = P[P["sides"] >= 150].reset_index()
    P["a"] = voc[P["code"] // V]; P["b"] = voc[P["code"] % V]
    within = coef[coef["block"] == "same-team pairs"].set_index("column")["coef"].to_dict()
    P["pair_term"] = [within.get(f"{a} & {b}", np.nan) for a, b in zip(P["a"], P["b"])]
    teams_n = S.set_index("species_id")["slots"]
    both = pd.concat([P, P.rename(columns={"a": "b", "b": "a"})], ignore_index=True)
    both["share_of_a"] = both["sides"] / both["a"].map(teams_n)
    both["lift"] = both["share_of_a"] / (both["b"].map(teams_n) / (2 * N))
    both["win_a"] = both["a"].map(S.set_index("species_id")["win"])
    both["win_delta"] = both["win"] - both["win_a"]
    both["a_name"], both["b_name"] = both["a"].map(nm.sp), both["b"].map(nm.sp)
    tabs["partners"] = both[both["a"].isin(common)].drop(columns="code").sort_values(["a", "sides"], ascending=[True, False])

    # ---------------------------------------------------------------- matchups (across teams)
    a_ = idx[:, 0][:, :, None]; b_ = idx[:, 1][:, None, :]
    cc = (a_ * V + b_).reshape(N, 36)
    y36 = np.repeat(ds.y[:, None] == 1, 36, 1)
    mm = pd.DataFrame({"code": np.concatenate([cc.ravel(), ((b_ * V + a_) + 0 * a_).reshape(N, 36).ravel()]),
                       "won": np.concatenate([y36.ravel(), ~y36.ravel()])})
    mm = mm[(mm["code"] // V > 0) & (mm["code"] % V > 0) & (mm["code"] // V != mm["code"] % V)]
    gm = mm.groupby("code")["won"].agg(["size", "mean"]).reset_index()
    gm = gm[gm["size"] >= 300]
    gm["a"] = voc[gm["code"] // V]; gm["b"] = voc[gm["code"] % V]
    cross = coef[coef["block"] == "cross-team pairs"].set_index("column")["coef"].to_dict()
    gm["pair_term"] = [cross.get(f"{a} vs {b}", -cross.get(f"{b} vs {a}", np.nan) if f"{b} vs {a}" in cross else np.nan)
                       for a, b in zip(gm["a"], gm["b"])]
    gm = gm.rename(columns={"size": "meetings", "mean": "win_a"}).drop(columns="code")
    gm["win_a_overall"] = gm["a"].map(S.set_index("species_id")["win"])
    gm["a_name"], gm["b_name"] = gm["a"].map(nm.sp), gm["b"].map(nm.sp)
    tabs["matchups"] = gm[gm["a"].isin(common) & gm["b"].isin(common)].sort_values(["a", "meetings"], ascending=[True, False])

    # ---------------------------------------------------------------- archetypes
    dex = mechanics.dex_tables(out / "calc" / "dex.json")
    arch = archetypes(ds, f, dex)                                        # (N, 2)
    top = pd.Series(arch.ravel()).value_counts()
    keep = set(top.index[:10])
    arch = np.where(np.isin(arch, list(keep)), arch, "Other")
    am = pd.DataFrame({"a": np.concatenate([arch[:, 0], arch[:, 1]]), "b": np.concatenate([arch[:, 1], arch[:, 0]]),
                       "won": np.concatenate([won[:, 0], won[:, 1]]), "p": np.concatenate([p_side[:, 0], p_side[:, 1]]),
                       "oos": np.concatenate([oos, oos])})
    A = am.groupby(["a", "b"]).agg(games=("won", "size"), win=("won", "mean")).reset_index()
    A = A.merge(am[am["oos"]].groupby(["a", "b"]).agg(games_recent=("won", "size"), win_recent=("won", "mean"),
                                                     predicted_recent=("p", "mean")).reset_index(), on=["a", "b"], how="left")
    tabs["archetype_matrix"] = A
    ar = am.groupby("a").agg(sides=("won", "size"), win=("won", "mean")).reset_index().rename(columns={"a": "archetype"})
    ar["share"] = ar["sides"] / ar["sides"].sum()
    ar["share_recent"] = ar["archetype"].map(am[am["oos"]].groupby("a").size() / am["oos"].sum())
    tabs["archetypes"] = ar.sort_values("sides", ascending=False)

    # ---------------------------------------------------------------- teams (same six species)
    sheet = np.array(["#".join(sorted(str(c) for c in ds.config_key[g_, s_])) for g_ in range(N) for s_ in range(2)], dtype=object)
    td = pd.DataFrame({"key": ds.sheet_key.ravel(), "sheet": sheet, "won": side_won, "p": side_p, "oos": side_oos,
                       "archetype": arch.ravel()})
    gt = td.groupby("key")
    T = pd.DataFrame({"games": gt.size(), "wins": gt["won"].sum(), "win": gt["won"].mean(),
                      "archetype": gt["archetype"].first()})
    T["games_recent"] = td[td["oos"]].groupby("key").size()
    T["win_recent"] = td[td["oos"]].groupby("key")["won"].mean()
    T["predicted_recent"] = td[td["oos"]].groupby("key")["p"].mean()
    T["predicted"] = gt["p"].mean()
    T = T.sort_values("games", ascending=False).head(400).reset_index()
    lo, hi = _wilson(T["wins"], T["games"]); T["win_lo"], T["win_hi"] = lo, hi
    modal = td[td["key"].isin(T["key"])].groupby(["key", "sheet"]).size().rename("n").reset_index() \
        .sort_values("n", ascending=False).drop_duplicates("key").set_index("key")
    T["sheet"] = T["key"].map(modal["sheet"]); T["sheet_share"] = T["key"].map(modal["n"]) / T["games"]
    T["team"] = T["key"].map(lambda k: ", ".join(nm.sp(s) for s in k.split("|")))
    T["paste"] = T["sheet"].map(nm.paste)
    T["share"] = T["games"] / (2 * N)
    T["share_recent"] = T["games_recent"].fillna(0) / (2 * oos.sum())
    T["rank"] = np.arange(1, len(T) + 1)
    tabs["teams"] = T

    # ---------------------------------------------------------------- usage over time
    b = load_table("battles", formats=_formats_for(ds.regulation, processed), processed_dir=processed,
                   columns=["battle_id", "battle_start_ts"]).set_index("battle_id")["battle_start_ts"]
    ts = pd.to_datetime(b.reindex(ds.battle_id).to_numpy(), unit="s")
    week = pd.Series(ts).dt.to_period("W").dt.start_time.to_numpy()
    wk = pd.DataFrame({"week": np.repeat(np.repeat(week, 2), 6), "species": sp.ravel(), "won": np.repeat(won, 6)})
    top_sp = list(S["species_id"].head(60))
    wt = wk[wk["species"].isin(top_sp)].groupby(["week", "species"]).agg(slots=("won", "size"), win=("won", "mean")).reset_index()
    sides_week = pd.Series(week).value_counts() * 2
    wt["usage"] = wt["slots"] / wt["week"].map(sides_week)
    wt["games_week"] = wt["week"].map(sides_week) // 2
    wt = wt[wt["games_week"] >= 500]
    wt["species_name"] = wt["species"].map(nm.sp)
    tabs["usage_time"] = wt.rename(columns={"species": "species_id"})

    # ---------------------------------------------------------------- lead pairs
    li, lj = np.triu_indices(6, 1)
    lead_idx = np.where(ds.lead, idx, 0)
    ls = np.sort(lead_idx, -1)[..., -2:]                                 # the two leads' species (0 if unknown)
    lcode = (ls[..., 0] * V + ls[..., 1]).reshape(-1)
    lp = pd.DataFrame({"code": lcode, "won": side_won, "p": side_p})
    lp = lp[(lp["code"] // V > 0)]
    L = lp.groupby("code").agg(n=("won", "size"), win=("won", "mean"), predicted=("p", "mean")).reset_index()
    L = L[L["n"] >= 200].sort_values("n", ascending=False).head(400)
    L["a"] = voc[L["code"] // V]; L["b"] = voc[L["code"] % V]
    L["a_name"], L["b_name"] = L["a"].map(nm.sp), L["b"].map(nm.sp)
    L["over"] = L["win"] - L["predicted"]
    tabs["lead_pairs"] = L.drop(columns="code")

    # ---------------------------------------------------------------- maps
    try:
        from sklearn.manifold import TSNE
        from sklearn.decomposition import TruncatedSVD
        top_m = list(S.loc[S["slots"] >= 1500, "species_id"].head(140))
        pos = {s: i for i, s in enumerate(top_m)}
        C = np.zeros((len(top_m), len(top_m)))
        for a, bb, n_ in zip(P["a"], P["b"], P["sides"]):
            if a in pos and bb in pos:
                C[pos[a], pos[bb]] = C[pos[bb], pos[a]] = n_
        tot_s = np.array([teams_n[s] for s in top_m], float)
        ppmi = np.log(np.maximum(C * (2 * N) / np.outer(tot_s, tot_s), 1e-9))
        ppmi = np.where(C > 0, np.maximum(ppmi, 0), 0)
        emb = TruncatedSVD(12, random_state=0).fit_transform(ppmi)
        xy = TSNE(2, perplexity=18, random_state=0, init="pca").fit_transform(emb)
        mp = pd.DataFrame({"species_id": top_m, "x": xy[:, 0], "y": xy[:, 1]})
        mp = mp.merge(tabs["species"][["species_id", "species", "usage", "win", "rating", "rating_beyond", "type1"]], on="species_id")
        tabs["map_species"] = mp
        keys = list(T["key"].head(300))
        allsp = sorted({s for k in keys for s in k.split("|")})
        col = {s: i for i, s in enumerate(allsp)}
        Xm = np.zeros((len(keys), len(allsp)))
        for r, k in enumerate(keys):
            Xm[r, [col[s] for s in k.split("|")]] = 1
        xy2 = TSNE(2, perplexity=25, random_state=0, metric="jaccard", init="random").fit_transform(Xm.astype(bool))
        tabs["map_teams"] = pd.DataFrame({"key": keys, "x": xy2[:, 0], "y": xy2[:, 1]}).merge(
            T[["key", "team", "games", "win", "archetype", "rank"]], on="key")
    except Exception as e:                                               # the maps are optional
        log(f"maps skipped: {e}")

    # ---------------------------------------------------------------- about
    cal = read("best_calibration.csv")
    if cal is not None:
        tabs["calibration"] = cal
    bm = read("best_models.csv")
    if bm is not None:
        tabs["models"] = bm
    tb = read("turn_by_turn.csv")
    if tb is not None:
        tabs["turn_by_turn"] = tb
    te = ds.split == "test"
    ll = lambda p, y: float(-np.mean(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1))))
    meta = {"regulation": ds.regulation, "games": int(N), "sides": int(2 * N),
            "from": str(pd.Series(ts).min().date()), "to": str(pd.Series(ts).max().date()),
            "recent_from": str(pd.Series(ts[oos]).min().date()),
            "test_games": int(te.sum()), "logloss": ll(p1[te], ds.y[te]), "accuracy": float(((p1[te] > 0.5) == (ds.y[te] == 1)).mean()),
            "logloss_players": ll(pred[STACK_PLAYERS].to_numpy(np.float64)[te], ds.y[te]),
            "accuracy_players": float(((pred[STACK_PLAYERS].to_numpy()[te] > 0.5) == (ds.y[te] == 1)).mean()),
            "p05": float(np.quantile(p1[te], 0.05)), "p95": float(np.quantile(p1[te], 0.95)),
            "side_groups": ds.side_groups}
    bl = out / "bringlead_metrics.json"
    if bl.exists():
        m = json.loads(bl.read_text())
        meta["bring"] = {"exact": m["model_test"]["bring"]["exact"], "baseline": m["baseline_test"]["bring"]["exact"],
                         "lead_exact": m["model_test"]["lead"]["exact"], "lead_baseline": m["baseline_test"]["lead"]["exact"]}
    (app / "meta.json").write_text(json.dumps(meta, indent=1))
    for k, v in tabs.items():
        v.to_csv(app / f"{k}.csv", index=False, float_format="%.5g")
        log(f"{k}: {len(v):,} rows")
    return tabs


# ----------------------------------------------------------------------------- tables that need the engine

def _chunks(n: int, size: int):
    for i in range(0, n, size):
        yield np.arange(i, min(i + size, n))


def fit_lead_model(ds: Dataset, eng, log=print) -> Dict[str, object]:
    """The result given both players' leads, beyond the sheets (``knowledge.lead_table``, kept this time):
    ridge on the sheet tokens + which species led + the 6v6 summaries + the 2v2 summaries of the two leads.
    Returns the lead-species and lead-matchup coefficients, and the test log-loss of each step."""
    from scipy import sparse
    from .benchmark import design, fit_ridge
    from .train import metrics, paired_difference
    N = ds.n()
    full = np.ones((N, 6), bool)
    F: Dict[str, np.ndarray] = {}
    sp_all = np.empty((N, 2, 6), dtype=object)
    for rows in _chunks(N, 40000):
        pt = eng.pair_tables(ds.subset(rows))
        sp_all[rows] = pt["species"]
        for k, m in pt["mats"].items():
            for name, (ma, mb) in (("sheet6", (full[rows], full[rows])), ("lead2", (ds.lead[rows, 0], ds.lead[rows, 1]))):
                for col, v in matchups.masked_cross(m, ma, mb, f"{name}_{k}").items():
                    F.setdefault(col, np.zeros(N))[rows] = v
    F = pd.DataFrame(F)
    tr, te = ds.idx("train"), ds.idx("test"); y = ds.y
    mu, sd = F.iloc[tr].mean(), F.iloc[tr].std().replace(0, 1)
    Z = ((F - mu) / sd).fillna(0.0)
    nsp = len(ds.vocab["species"])
    r = np.repeat(np.arange(N), 6)
    chosen = lambda mask, s: sparse.csr_matrix((mask[:, s].ravel().astype(float), (r, ds.cat["species"][:, s].ravel())), shape=(N, nsp))
    X0 = design(ds, "tokens")
    XC = sparse.hstack([X0, chosen(ds.lead, 0) - chosen(ds.lead, 1)]).tocsr()
    c6 = [c for c in F if c.startswith("sheet6")]
    cs = (0.003, 0.01, 0.03, 0.1)
    steps = [("sheets", X0, None), ("+ which species led", XC, "sheets"),
             ("+ 6v6 matchups", sparse.hstack([XC, sparse.csr_matrix(Z[c6].to_numpy())]).tocsr(), "+ which species led"),
             ("+ 2v2 matchups of the two leads", sparse.hstack([XC, sparse.csr_matrix(Z.to_numpy())]).tocsr(), "+ 6v6 matchups")]
    rows_, preds, final = [], {}, None
    for name, X, base in steps:
        m, e = fit_ridge(X, ds, Cs=cs); p = m.predict_proba(X[te])[:, 1]; preds[name] = p
        row = {"model": name, **metrics(p, y[te]), "C": e["C"]}
        if base:
            d = paired_difference(p, preds[base], y[te], ds.group[te])
            row.update({"minus_previous": d["diff"], "lo": d["ci"][0], "hi": d["ci"][1]})
        rows_.append(row); final = m
        log(f"lead model, {name}: test {row['logloss']:.4f}")
    w = final.coef_[0]
    w_sp = w[X0.shape[1]: X0.shape[1] + nsp]; w_f = w[X0.shape[1] + nsp:]
    lm = {"species": {s: float(v) for s, v in zip(ds.vocab["species"], w_sp) if s},
          "features": {c: {"coef": float(v), "mean": float(mu[c]), "sd": float(sd[c])} for c, v in zip(F.columns, w_f)
                       if c.startswith("lead2")}}
    return {"lead_model": lm, "table": pd.DataFrame(rows_), "species": sp_all}


def lead_advice_check(ds: Dataset, eng, lm: Dict[str, object], p_stack: np.ndarray, n: int = 12000) -> pd.DataFrame:
    """Does the lead advice hold up on held-out games?  For each player in a test game, where their actual
    lead ranks among their fifteen options against the opponent's predicted leads, and how they did compared
    with what the sheets predicted."""
    from .engine import lead_tables, LEAD_PAIRS
    te = ds.idx("test")[:n]
    sub = ds.subset(te)
    pt = eng.pair_tables(sub)
    T = lead_tables(pt["mats"], pt["species"], lm)                          # (n, 15, 15), team A's view
    _, _, _, sl = eng.bring_probabilities(sub)                              # (n, 2, 15) predicted lead pairs
    index = {c: i for i, c in enumerate(LEAD_PAIRS)}
    recs = []
    for s in (0, 1):
        ev = (T * sl[:, 1][:, None, :]).sum(2) if s == 0 else (-T.transpose(0, 2, 1) * sl[:, 0][:, None, :]).sum(2)   # (n, 15)
        actual = np.array([index.get(tuple(np.flatnonzero(x)), -1) for x in sub.lead[:, s]])
        ok = actual >= 0
        rank = (ev > ev[np.arange(len(te)), np.maximum(actual, 0)][:, None]).sum(1)      # 0 = the advisor's first choice
        won = sub.y if s == 0 else 1 - sub.y
        p = p_stack[te] if s == 0 else 1 - p_stack[te]
        score = ev[np.arange(len(te)), np.maximum(actual, 0)] - ev.mean(1)
        recs.append(pd.DataFrame({"rank": rank, "score": score, "won": won, "p": p})[ok])
    d = pd.concat(recs, ignore_index=True)
    d["group"] = pd.cut(d["rank"], [-1, 0, 2, 6, 10, 14], labels=["first choice", "2nd-3rd", "4th-7th", "8th-11th", "12th-15th"])
    out = d.groupby("group", observed=True).agg(players=("won", "size"), win=("won", "mean"), predicted=("p", "mean")).reset_index()
    out["over"] = out["win"] - out["predicted"]
    out["se"] = np.sqrt(out["win"] * (1 - out["win"]) / out["players"])
    out["share"] = out["players"] / out["players"].sum()
    return out


def build_engine_tables(ds: Dataset, out: Path, app: Path, processed=None, field_n: int = 150, teams_n: int = 200,
                        log=print) -> Dict[str, pd.DataFrame]:
    from .engine import Engine
    from sklearn.linear_model import LogisticRegression
    out, app = Path(out), Path(app); app.mkdir(parents=True, exist_ok=True)
    nm = Names()
    eng = Engine.load(out)
    extras: Dict[str, object] = {}
    pred = pd.read_parquet(out / "best" / "best_predictions.parquet")
    p1 = pred[STACK].to_numpy(np.float64)
    tabs: Dict[str, pd.DataFrame] = {}

    # ---- the network's rating of the average team slot (so ratings read as "beyond an average Pokémon")
    import torch
    from .train import batch
    tot, cnt = 0.0, 0
    with torch.no_grad():
        for rows in _chunks(ds.n(), 8192):
            b = batch(ds, rows)
            f = np.mean([net.base.pokemon_rating(b["cat"], b["stats"], b["types"]).numpy() for net in eng.nets], 0)
            ok = ds.cat["species"][rows] > 0
            tot += float(f[ok].sum()); cnt += int(ok.sum())
    extras["rating_centre"] = tot / cnt

    # ---- Elo on top of the sheets: one coefficient each, fitted on the validation games
    va, te = ds.idx("valid"), ds.idx("test")
    e = ds.elo_diff.astype(np.float64)
    okv, okt = va[~np.isnan(e[va])], te[~np.isnan(e[te])]
    X = lambda r: np.column_stack([logit(p1[r]), e[r]])
    lr = LogisticRegression(fit_intercept=False, C=1e6).fit(X(okv), ds.y[okv])
    ll = lambda p, y: float(-np.mean(y * np.log(np.clip(p, 1e-9, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-9, 1))))
    pe = lr.predict_proba(X(okt))[:, 1]
    extras["elo"] = {"stack": float(lr.coef_[0][0]), "elo": float(lr.coef_[0][1]), "test_games": int(len(okt)),
                     "test_logloss": ll(pe, ds.y[okt]), "test_logloss_sheets": ll(p1[okt], ds.y[okt]),
                     "test_logloss_players_tier": ll(pred[STACK_PLAYERS].to_numpy(np.float64)[okt], ds.y[okt]),
                     "test_accuracy": float(((pe > 0.5) == (ds.y[okt] == 1)).mean())}
    log(f"Elo adjustment: logit = {extras['elo']['stack']:.2f} x sheets + {extras['elo']['elo']:.2f} x (Elo difference / 400); "
        f"test log-loss {extras['elo']['test_logloss']:.4f} (sheets {extras['elo']['test_logloss_sheets']:.4f}, "
        f"players tier {extras['elo']['test_logloss_players_tier']:.4f}) on {len(okt):,} rated games")

    # ---- the lead model, and whether its advice holds up
    lead = fit_lead_model(ds, eng, log=log)
    extras["lead_model"] = lead["lead_model"]
    lead["table"].to_csv(app / "lead_model.csv", index=False, float_format="%.5g")
    chk = lead_advice_check(ds, eng, lead["lead_model"], p1)
    tabs["lead_check"] = chk
    log("lead advice on held-out games (win rate minus the sheets' prediction, by the advisor's rank of the actual lead):\n"
        + chk.round(4).to_string(index=False))

    # ---- candidates for the swap search, from what people play
    sets = pd.read_csv(app / "sets.csv")
    sp_tab = pd.read_csv(app / "species.csv")
    top = sp_tab.sort_values("usage_recent", ascending=False).head(45)["species_id"]
    first = sets.sort_values("slots", ascending=False).drop_duplicates("species_id").set_index("species_id")["config"]
    extras["candidates"] = [{"species": s, "config": first[s]} for s in top if s in first.index]
    extras["alternative_sets"] = {s: [{"config": c} for c in g.sort_values("slots", ascending=False)["config"].head(5)]
                                  for s, g in sets.groupby("species_id")}

    # ---- the field: the most played teams of the recent period, with their most common sheet
    teams = pd.read_csv(app / "teams.csv")
    fld = teams.sort_values("games_recent", ascending=False).head(field_n)
    field = [{"sheet": r["sheet"], "species": r["team"], "games": int(r["games_recent"]), "archetype": r["archetype"],
              "rank": int(r["rank"])} for _, r in fld.iterrows() if r["games_recent"] > 0]
    (out / "engine" / "field.json").write_text(json.dumps(field))
    (out / "engine" / "extras.json").write_text(json.dumps(extras))
    eng = Engine.load(out)                                                  # with the field and the extras
    log(f"field: {len(field)} teams, {sum(t['games'] for t in field):,} recent games")

    # ---- each top team against the field
    fs = eng.field_sheets()
    w = np.array([t["games"] for t in field], float)
    cand = teams.head(teams_n)
    sheets = [[eng.from_config(c) for c in s.split("#")] for s in cand["sheet"]]
    win = np.zeros((len(sheets), len(fs)))
    for rows in _chunks(len(sheets), 40):
        pairs = [(sheets[i], t) for i in rows for t in fs]
        win[rows] = eng.win(pairs).reshape(len(rows), len(fs))
        log(f"teams against the field: {rows[-1] + 1}/{len(sheets)}")
    fw = pd.DataFrame({"key": cand["key"].to_numpy(), "field_win": (win * w).sum(1) / w.sum(),
                       "field_worst": np.sort(win, 1)[:, :max(1, len(fs) // 10)].mean(1)})
    teams = teams.drop(columns=[c for c in ("field_win", "field_worst") if c in teams]).merge(fw, on="key", how="left")
    teams.to_csv(app / "teams.csv", index=False, float_format="%.5g")
    tabs["field"] = pd.DataFrame(field).drop(columns="sheet")

    # ---- species against species with their most used sets: damage calculator and the learned pairing value
    top_sp = [s for s in sp_tab.sort_values("slots", ascending=False)["species_id"].head(120) if s in first.index]
    while len(top_sp) % 6:
        top_sp.pop()
    groups = [[eng.from_config(first[s]) for s in top_sp[i:i + 6]] for i in range(0, len(top_sp), 6)]
    pairs = [(a, b) for a in groups for b in groups]
    dsx = eng.dataset(pairs)
    bo = eng.build(dsx)
    with torch.no_grad():
        pv = np.mean([np.concatenate([net.pair_value(torch.from_numpy(bo["psi"][r])).numpy() for r in _chunks(len(pairs), 2048)])
                      for net in eng.nets], 0)
    G = len(groups)
    rows_ = []
    for g in range(len(pairs)):
        ia, ib = g // G, g % G
        for i in range(6):
            for j in range(6):
                a, b = top_sp[ia * 6 + i], top_sp[ib * 6 + j]
                if a != b:
                    rows_.append((a, b, bo["psi"][g, i, j, 0], bo["psi"][g, i, j, 1], bo["psi"][g, i, j, 2],
                                  bo["mats"]["calc_1v1"][g, i, j], bo["psi"][g, i, j, 3], bo["psi"][g, i, j, 4], pv[g, i, j]))
    pr = pd.DataFrame(rows_, columns=["a", "b", "dealt", "taken", "faster", "one_v_one", "smogon", "text", "value"])
    pr["a_name"], pr["b_name"] = pr["a"].map(nm.sp), pr["b"].map(nm.sp)
    tabs["pairings"] = pr
    for k, v in tabs.items():
        v.to_csv(app / f"{k}.csv", index=False, float_format="%.5g")
        log(f"{k}: {len(v):,} rows")
    meta = json.loads((app / "meta.json").read_text())
    meta["elo"] = extras["elo"]; meta["field_teams"] = len(field)
    (app / "meta.json").write_text(json.dumps(meta, indent=1))
    return tabs
