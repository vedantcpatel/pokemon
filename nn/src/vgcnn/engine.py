"""Scoring of any two team sheets with the saved best models, for the app (``python -m vgcnn engine``).

The batch pipeline (``knowledge.build`` -> ``best``) derives several things from the training games: the
vocabulary, which set combinations and species pairs get a column, the damage-calculator units and the
table of their damage against each other, the Smogon tables, the values that fill in unknown Pokémon, and
the two cross-fitted bring/lead models behind the expected-bring summaries.  ``build`` freezes all of them
into ``<out>/engine/``.  ``Engine.load`` then needs only that folder and ``<out>/best/``: no game data, no
Smogon files and no node, so a new pairing is scored in a fraction of a second with exactly the code and
fitted parts the saved predictions were made with (``check`` rescored real test games to confirm it).

    eng = Engine.load("nn/outputs/2026regf")
    a, b = parse_paste(text_a), parse_paste(text_b)
    eng.matchup(a, b)                 # P(a wins) with both seats averaged, and what it is made of
    eng.threats(a)                    # a against the field of most played teams
    eng.improve(a)                    # one-slot swaps ranked by the gain against the field
    eng.preview(a, b)                 # predicted brings and leads, and the lead-versus-lead table
"""

from __future__ import annotations

import json
import pickle
import re
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy import sparse

from . import knowledge, matchups, mechanics
from .benchmark import FIELDS, design, design_keeps
from .best import _slug, gbdt_matrices, gbdt_predict, logit, sigmoid
from .bringfeat import bring_features
from .data import STATS, TYPE_INDEX, Dataset
from .model import BRING_SETS, LEAD_SETS, BringLeadNet
from .pairnet import KnowledgeNet, knowledge_batch
from .smogon import to_id
from .train import batch

REPO = Path(__file__).resolve().parents[3]
GROUP = "with additive, teams only"
LEAD_PAIRS = list(combinations(range(6), 2))
BRING_FOURS = list(combinations(range(6), 4))
SHEET_FIELDS = ["species", "item", "ability", "moves", "tera"]


# ----------------------------------------------------------------------------- team sheets as text

_LINE1 = re.compile(r"^(?P<name>.+?)(?:\s+\((?P<gender>[MF])\))?\s*(?:@\s*(?P<item>.+))?$")


def parse_paste(text: str) -> List[Dict[str, object]]:
    """A Showdown team export (the text of the Import/Export box) -> one dict per Pokémon with
    species, item, ability, moves (up to four) and tera type, as written."""
    team, cur = [], None
    for raw in str(text).replace("\r", "").split("\n"):
        line = raw.strip()
        if not line:
            cur = None
            continue
        if cur is None:
            m = _LINE1.match(line)
            name = m.group("name").strip()
            inner = re.findall(r"\(([^()]+)\)", name)
            species = inner[-1] if inner and inner[-1] not in ("M", "F") else re.sub(r"\s*\((M|F)\)\s*$", "", name)
            cur = {"species": species.strip(), "item": (m.group("item") or "").strip(), "ability": "", "moves": [],
                   "tera": ""}
            team.append(cur)
        elif line.startswith("-"):
            cur["moves"].append(line.lstrip("-").strip())
        elif ":" in line:
            k, v = line.split(":", 1)
            k = k.strip().lower()
            if k == "ability":
                cur["ability"] = v.strip()
            elif k == "tera type":
                cur["tera"] = v.strip()
    for p in team:
        p["moves"] = p["moves"][:4]
    return team


def to_paste(team: Sequence[Dict[str, object]]) -> str:
    out = []
    for p in team:
        head = f"{p['species']} @ {p['item']}" if p.get("item") else str(p["species"])
        out.append("\n".join([head, f"Ability: {p.get('ability', '')}", "Level: 50", f"Tera Type: {p.get('tera', '')}"]
                             + [f"- {m}" for m in p.get("moves", [])]))
    return "\n\n".join(out)


# ----------------------------------------------------------------------------- freezing the pipeline

def _modal(ds: Dataset, f) -> Tuple[Dict[str, str], Dict[str, str]]:
    """Each species' most common item and ability in the training games (as ``mechanics.build_units``)."""
    from collections import Counter
    tr = ds.split == "train"
    mi, ma = {}, {}
    for s_, i_, a_ in zip(f["species"][tr].ravel(), f["item"][tr].ravel(), f["ability"][tr].ravel()):
        mi.setdefault(s_, Counter())[i_] += 1
        ma.setdefault(s_, Counter())[a_] += 1
    return ({s: c.most_common(1)[0][0] for s, c in mi.items()}, {s: c.most_common(1)[0][0] for s, c in ma.items()})


def build_bring_models(ds: Dataset, out: Path, epochs: int = 12, log=print) -> Path:
    """The two cross-fitted bring/lead models behind the expected-bring summaries
    (``bringfeat.bring_probabilities`` fits the same two and keeps only their predictions)."""
    from .bringlead import fit_bringlead
    d = Path(out) / "engine"; d.mkdir(parents=True, exist_ok=True)
    n = ds.n()
    fold = np.array([sum(str(g).encode()) % 2 for g in ds.group])
    train = ds.split == "train"
    states = []
    for k in (0, 1):
        dd = ds.subset(np.arange(n))
        dd.split = np.where(train & (fold != k), "train", np.where(train, "holdout", ds.split))
        log(f"bring/lead fold {k}: {int((dd.split == 'train').sum()):,} training games")
        m = fit_bringlead(dd, epochs=epochs, log=log)
        states.append({kk: v.cpu() for kk, v in m.state_dict().items()})
    torch.save(states, d / "bring_models.pt")
    return d / "bring_models.pt"


def build(ds: Dataset, out: Path, smogon_dir: Path, epochs: int = 12, log=print) -> Path:
    """Write ``<out>/engine/`` from the fitted data.  Needs the Smogon statistics and node once."""
    from . import smogon
    out = Path(out); d = out / "engine"; d.mkdir(parents=True, exist_ok=True)
    work = out / "calc"; work.mkdir(parents=True, exist_ok=True)
    f = matchups.sheet_fields(ds)
    chaos = Path(smogon_dir) / "chaos"
    sm = smogon.load(ds.regulation, chaos if chaos.is_dir() else Path(smogon_dir))
    log(f"smogon statistics: {', '.join(sm['files'])}")
    dex = mechanics.dex_tables(work / "dex.json")
    units, D, A, keys = mechanics.build_units(ds, f, dex, sm["spreads"])
    log(f"damage units: {len(units['attackers']):,} attackers x {len(units['defenders']):,} defenders")
    M, info = mechanics.damage_table(units, work / f"damage_{ds.regulation}")
    spe_unit = np.array([x["spe"] if x["spe"] is not None else np.nan for x in info["defenders"]], float)
    speed_raw = np.append(spe_unit, np.nan)[np.where(D < 0, len(spe_unit), D)]
    speed_fill = float(np.nanmedian(speed_raw))
    speed = np.where(np.isnan(speed_raw), speed_fill, speed_raw)
    dmg = mechanics.pair_damage(M, D, A)
    _, dmg_field, _ = mechanics.field_features(f, dex, M, info, keys, D, A, speed)
    fills = {"speed": speed_fill, "dmg": float(np.nanmedian(dmg)), "dmg_field": float(np.nanmedian(dmg_field)),
             "dmg16": float(np.nanmedian(dmg.astype(np.float16).astype(np.float32)))}
    del dmg, dmg_field
    modal_item, modal_ab = _modal(ds, f)

    if not (d / "bring_models.pt").exists():
        build_bring_models(ds, out, epochs=epochs, log=log)

    ref = pd.read_csv(REPO / "data" / "reference" / "species.csv").drop_duplicates("species_id").set_index("species_id")
    stat = ref[STATS].astype(float)
    z = ((stat - stat.mean()) / stat.std())
    keeps = design_keeps(ds)
    np.savez_compressed(d / "engine.npz", M=M.astype(np.float32), conjunctions=keeps["conjunctions"],
                        within=keeps["within"], across=keeps["across"], stats=z.to_numpy(np.float32),
                        type1=ref["type1"].map(TYPE_INDEX).fillna(0).astype(int).to_numpy(),
                        type2=ref["type2"].map(TYPE_INDEX).fillna(0).astype(int).to_numpy())
    sm["counters"].to_csv(d / "smogon_counters.csv", index=False)
    sm["teammates"].to_csv(d / "smogon_teammates.csv", index=False)
    sm["usage"].rename_axis("species").reset_index().to_csv(d / "smogon_usage.csv", index=False)
    pd.read_csv(knowledge.RELATIONS).to_csv(d / "text_relations.csv", index=False)
    counts = pd.Series(ds.side_group[ds.idx("train")]).value_counts()
    mv = pd.read_csv(REPO / "data" / "reference" / "moves.csv").drop_duplicates("move_id").set_index("move_id")["move"].to_dict()
    meta = {"regulation": ds.regulation, "vocab": ds.vocab, "side_groups": ds.side_groups, "move_name": mv,
            "default_side_group": int(counts.index[0]), "species_ref": list(ref.index),
            "species_name": ref["species"].to_dict() if "species" in ref else {},
            "modal_item": modal_item, "modal_ability": modal_ab,
            "defenders": [list(k) for k in keys["defenders"]], "attackers": [list(k) for k in keys["attackers"]],
            "info": info, "fills": fills, "dex": dex, "smogon_files": sm["files"]}
    (d / "engine.json").write_text(json.dumps(meta))
    log(f"engine bundle written to {d}")
    return d


# ----------------------------------------------------------------------------- the engine

class Engine:
    def __init__(self, out: Path):
        import lightgbm as lgb
        out = Path(out); d = out / "engine"; best = out / "best"
        if not (d / "engine.json").exists():
            raise FileNotFoundError(f"{d} not found: run `python -m vgcnn engine --regulation <reg> --out {out} "
                                    f"--smogon <folder> --build` once")
        m = json.loads((d / "engine.json").read_text())
        z = np.load(d / "engine.npz")
        self.out, self.meta = out, m
        self.regulation = m["regulation"]
        self.vocab: Dict[str, List[str]] = m["vocab"]
        self.side_groups: List[str] = m["side_groups"]
        self.default_group = m["default_side_group"]
        self.index = {k: {t: i for i, t in enumerate(v)} for k, v in self.vocab.items()}
        # sheets are matched to the vocabulary through ids, so "Choice Specs" finds "ChoiceSpecs"
        self.by_id = {k: {to_id(t): t for t in v if t} for k, v in self.vocab.items()}
        self.ref_row = {s: i for i, s in enumerate(m["species_ref"])}
        self.species_name = m.get("species_name", {})
        self.move_name = m.get("move_name", {})
        self.stats, self.type1, self.type2 = z["stats"], z["type1"], z["type2"]
        self.keeps = {"conjunctions": z["conjunctions"], "within": z["within"], "across": z["across"]}
        self.M = z["M"]
        self.info, self.fills, self.dex = m["info"], m["fills"], m["dex"]
        self.keys = {"defenders": [tuple(k) for k in m["defenders"]], "attackers": [tuple(k) for k in m["attackers"]]}
        self.d_idx = {k: i for i, k in enumerate(self.keys["defenders"])}
        self.a_idx = {k: i for i, k in enumerate(self.keys["attackers"])}
        self.modal_item, self.modal_ab = m["modal_item"], m["modal_ability"]
        self.dmg_move = {k for k, x in self.dex["moves"].items() if x["category"] != "Status"}
        spe = np.array([x["spe"] if x["spe"] is not None else np.nan for x in self.info["defenders"]], float)
        self.spe_unit = np.append(spe, np.nan)
        self.vec = mechanics._unit_vectors(self.dex, self.keys, self.info)
        usage = pd.read_csv(d / "smogon_usage.csv").set_index("species")["usage"]
        self.sm = {"counters": pd.read_csv(d / "smogon_counters.csv"), "teammates": pd.read_csv(d / "smogon_teammates.csv"),
                   "usage": usage}
        from .dex_text import pair_scores
        self.partner, self.beats = pair_scores(pd.read_csv(d / "text_relations.csv"))
        self._tables()

        bm = json.loads((best / "best_meta.json").read_text())
        self.summaries: List[str] = bm["summaries"]
        self.mu = pd.Series(bm["standardise"]["mean"])[self.summaries].to_numpy(np.float64)
        self.sd = pd.Series(bm["standardise"]["sd"])[self.summaries].to_numpy(np.float64)
        self.weights: Dict[str, float] = bm["stack_weights"][GROUP]
        self.ridge_w = pickle.load(open(best / f"{_slug('with: ridge')}.pkl", "rb")).coef_[0].astype(np.float64)
        self.trees = lgb.Booster(model_str=(best / f"{_slug('with: trees')}.lgb.txt").read_text())
        sizes = {k: len(v) for k, v in self.vocab.items()}
        self.nets = []
        for state in torch.load(best / f"{_slug('with: network')}.pt"):
            net = KnowledgeNet(sizes, len(self.side_groups), len(self.summaries))
            net.load_state_dict(state); net.eval()
            self.nets.append(net)
        self.bring_nets = []
        for state in torch.load(d / "bring_models.pt"):
            net = BringLeadNet(sizes, len(self.side_groups))
            net.load_state_dict(state); net.eval()
            self.bring_nets.append(net)
        self.names: Optional[pd.DataFrame] = None           # column names of the ridge, built on first use
        self.extras = json.loads((d / "extras.json").read_text()) if (d / "extras.json").exists() else {}
        fp = d / "field.json"
        self.field_teams = json.loads(fp.read_text()) if fp.exists() else []

    @classmethod
    def load(cls, out: Path) -> "Engine":
        return cls(out)

    def _tables(self, min_meetings: float = 50.0, prior: float = 100.0):
        """The lookup tables of ``matchups.smogon_features`` / ``text_features`` / ``knowledge.pair_inputs``."""
        cc = self.sm["counters"]; cc = cc[cc["meetings"] >= min_meetings]
        p = (cc["p_target_out"] * cc["meetings"] + 0.5 * prior) / (cc["meetings"] + prior)
        zz = pd.Series(np.log(p / (1 - p)).to_numpy(), index=pd.MultiIndex.from_arrays([cc["answer"], cc["target"]]))
        rev = zz.copy(); rev.index = rev.index.swaplevel()
        both = pd.concat([zz.rename("ab"), rev.rename("ba")], axis=1).fillna(0.0)
        self.t_counter = (both["ab"] - both["ba"]).to_dict()
        lift = knowledge._lift_table(self.sm)
        self.t_lift = lift.to_dict()
        usage = self.sm["usage"]
        self.t_usage = np.log(usage.clip(lower=1e-5)).to_dict()
        self.t_beats = (np.sign(self.beats) * np.log1p(self.beats.abs())).to_dict()
        self.t_partner = np.log1p(self.partner).to_dict()

    # ------------------------------------------------------------------ sheets -> arrays

    def normalise(self, team: Sequence[Dict[str, object]]) -> Tuple[List[Dict[str, object]], List[str]]:
        """Match a parsed sheet to the tokens of the data; returns the sheet and what could not be matched."""
        notes, out = [], []
        if len(team) != 6:
            raise ValueError(f"a team sheet needs six Pokémon (got {len(team)})")
        for p in team:
            sid = to_id(p.get("species", ""))
            if sid not in self.index["species"]:
                notes.append(f"{p.get('species')}: not among the species seen often in this regulation "
                             f"(treated as a rare Pokémon)")
            q = {"species": sid}
            for k in ("item", "ability", "tera"):
                raw = str(p.get(k) or "")
                tok = self.by_id[k].get(to_id(raw), "")
                if raw and not tok:
                    notes.append(f"{p.get('species')}: {k} {raw} is rare here (treated as a rare {k})")
                q[k] = tok if tok else raw.replace(" ", "")
            moves = [to_id(mv) for mv in (p.get("moves") or [])][:4]
            for mv in moves:
                if mv and mv not in self.index["move"]:
                    notes.append(f"{p.get('species')}: move {mv} is rare here")
            q["moves"] = moves + [""] * (4 - len(moves))
            q["name"] = self.species_name.get(sid, str(p.get("species", sid)))
            out.append(q)
        return out, notes

    def config(self, q: Dict[str, object]) -> str:
        return f"{q['species']}|{q['item']}|{q['ability']}|{','.join(q['moves'])}|{q['tera']}"

    def set_text(self, q: Dict[str, object]) -> str:
        moves = ", ".join(self.move_name.get(m, m) for m in q["moves"] if m)
        return f"{_spaced(q['item'])} · {_spaced(q['ability'])} · {moves} · Tera {q['tera']}"

    def pretty_column(self, block: str, column: str) -> str:
        """A readable name for one column of the ridge member."""
        sp = lambda x: self.species_name.get(x, x)

        def token(t):
            f, _, v = t.partition(":")
            if f == "species":
                return sp(v)
            if f == "move":
                return f"{self.move_name.get(v, v)} (move)"
            if f == "tera":
                return f"Tera {v}"
            return f"{_spaced(v)} ({f})"
        if block == "tokens":
            return token(column)
        if block == "set combinations" and " + " in column:
            a, b = column.split(" + ", 1)
            return f"{sp(a)} with {token(b)}"
        if block == "same-team pairs" and " & " in column:
            a, b = column.split(" & ", 1)
            return f"{sp(a)} and {sp(b)} together"
        if block == "cross-team pairs" and " vs " in column:
            a, b = column.split(" vs ", 1)
            return f"{sp(a)} against {sp(b)}"
        return column

    def from_config(self, key: str) -> Dict[str, object]:
        s, i, a, m, t = key.split("|")
        return {"species": s, "item": i, "ability": a, "moves": (m.split(",") + [""] * 4)[:4], "tera": t,
                "name": self.species_name.get(s, s)}

    def dataset(self, pairs: Sequence[Tuple[Sequence[dict], Sequence[dict]]], side_group: Optional[int] = None) -> Dataset:
        """One synthetic game per (team A, team B) of normalised sheets."""
        n = len(pairs)
        g = self.default_group if side_group is None else side_group
        cat = {k: np.zeros((n, 2, 6), np.int64) for k in ("species", "item", "ability", "tera")}
        cat["move"] = np.zeros((n, 2, 6, 4), np.int64)
        stats = np.zeros((n, 2, 6, 6), np.float32); types = np.zeros((n, 2, 6, 2), np.int64)
        config = np.empty((n, 2, 6), dtype=object); sheet = np.empty((n, 2), dtype=object)
        cache: Dict[int, tuple] = {}

        def enc(team):
            k = id(team)
            if k not in cache:
                c = {f: [self.index[f].get(q[f], 0) for q in team] for f in ("species", "item", "ability", "tera")}
                mv = [[self.index["move"].get(x, 0) for x in q["moves"]] for q in team]
                rows = [self.ref_row.get(q["species"], -1) for q in team]
                st = np.array([self.stats[r] if r >= 0 else np.zeros(6, np.float32) for r in rows], np.float32)
                st = np.nan_to_num(st, nan=0.0)
                ty = np.array([[self.type1[r], self.type2[r]] if r >= 0 else [0, 0] for r in rows], np.int64)
                cache[k] = (c, mv, st, ty, [self.config(q) for q in team], "|".join(sorted(q["species"] for q in team)))
            return cache[k]

        for r, (a, b) in enumerate(pairs):
            for s, team in enumerate((a, b)):
                c, mv, st, ty, cfg, sk = enc(team)
                for f in c:
                    cat[f][r, s] = c[f]
                cat["move"][r, s] = mv; stats[r, s] = st; types[r, s] = ty; config[r, s] = cfg; sheet[r, s] = sk
        ids = np.array([f"synthetic-{i}" for i in range(n)], dtype=object)
        return Dataset(regulation=self.regulation, battle_id=ids, group=ids.copy(),
                       split=np.array(["synthetic"] * n, dtype=object), y=np.zeros(n, np.float32),
                       side_group=np.full(n, g, np.int64), elo_diff=np.full(n, np.nan, np.float32),
                       elo=np.full((n, 2), np.nan, np.float32), cat=cat, stats=stats, types=types, vocab=self.vocab,
                       side_groups=self.side_groups, sheet_key=sheet, config_key=config,
                       brought=np.zeros((n, 2, 6), bool), lead=np.zeros((n, 2, 6), bool),
                       game_number=np.ones(n, np.int64), result=np.array(["synthetic"] * n, dtype=object))

    # ------------------------------------------------------------------ the summaries

    def _units(self, f) -> Tuple[np.ndarray, np.ndarray]:
        U = f["unique"]
        mi, ma = self.modal_item, self.modal_ab

        def d_of(s, i, a):
            j = self.d_idx.get((s, i, a))
            if j is None and s in mi:
                j = self.d_idx.get((s, mi[s], ma[s]))
            return -1 if j is None else j

        def a_of(s, i, a, m):
            j = self.a_idx.get((s, i, a, m))
            if j is None and s in mi:
                j = self.a_idx.get((s, mi[s], ma[s], m))
            return -1 if j is None else j

        D_u = np.array([d_of(s, i, a) for s, i, a in zip(U["species"], U["item"], U["ability"])], dtype=np.int64)
        A_u = np.full((len(D_u), 4), -1, dtype=np.int64)
        for r, (s, i, a, m_) in enumerate(zip(U["species"], U["item"], U["ability"], U["moves"])):
            for k, m in enumerate(m_.split(",")[:4]):
                if m in self.dmg_move:
                    A_u[r, k] = a_of(s, i, a, m)
        return D_u[f["code"]], A_u[f["code"]]

    def _lookup(self, sp, table, default=0.0):
        out = np.full((sp.shape[0], 6, 6), default, dtype=float)
        for i in range(6):
            for j in range(6):
                out[:, i, j] = [table.get((a, b), default) for a, b in zip(sp[:, 0, i], sp[:, 1, j])]
        return out

    def _within(self, sp_team, table, default=0.0):
        tot = np.zeros(sp_team.shape[0])
        for i in range(6):
            for j in range(i + 1, 6):
                tot += [table.get((a, b), table.get((b, a), default)) for a, b in zip(sp_team[:, i], sp_team[:, j])]
        return tot / 15.0

    def pair_tables(self, ds: Dataset) -> Dict[str, object]:
        """Species, speeds and the five 6x6 matchup tables of each game (what the lead model needs)."""
        f = matchups.sheet_fields(ds)
        sp = f["species"]
        D, A = self._units(f)
        speed = self.spe_unit[np.where(D < 0, len(self.spe_unit) - 1, D)]
        speed = np.where(np.isnan(speed), self.fills["speed"], speed)
        d16 = mechanics.pair_damage(self.M, D, A).astype(np.float16).astype(np.float32)
        d16 = np.where(np.isnan(d16), self.fills["dmg16"], d16)
        dealt = np.clip(d16[:, 0], 0, 1.5); taken = np.clip(d16[:, 1].transpose(0, 2, 1), 0, 1.5)
        speed32 = speed.astype(np.float32)
        faster = np.sign(speed32[:, 0][:, :, None] - speed32[:, 1][:, None, :])
        hA = np.ceil(1 / np.maximum(dealt, 1e-3)); hB = np.ceil(1 / np.maximum(taken, 1e-3))
        one = np.where(hA < hB, 1.0, np.where(hA > hB, -1.0, faster))
        return {"species": sp, "speed": speed,
                "mats": {"calc_damage": dealt - taken, "calc_1v1": one, "speed_edge": faster,
                         "smogon_counter": self._lookup(sp, self.t_counter), "text_beats": self._lookup(sp, self.t_beats)}}

    def build(self, ds: Dataset) -> Dict[str, object]:
        """``knowledge.build(..., bring=True)`` for synthetic games, from the frozen parts."""
        f = matchups.sheet_fields(ds)
        sp = f["species"]
        D, A = self._units(f)
        speed = self.spe_unit[np.where(D < 0, len(self.spe_unit) - 1, D)]
        speed = np.where(np.isnan(speed), self.fills["speed"], speed)
        dmg = mechanics.pair_damage(self.M, D, A)
        # weather and terrain in force, and the tables redone under them (``mechanics.field_features``)
        flags = mechanics._per_mon(f, self.dex, speed)
        w = mechanics.game_field(flags, speed, mechanics.FIELD_KINDS["weather"])
        t = mechanics.game_field(flags, speed, mechanics.FIELD_KINDS["terrain"])
        dmg_field = np.zeros_like(dmg)
        for wi in range(-1, 4):
            for ti in range(-1, 4):
                rows = np.flatnonzero((w == wi) & (t == ti))
                if len(rows):
                    mult = mechanics.field_multiplier(mechanics.FIELD_KINDS["weather"][wi] if wi >= 0 else None,
                                                      mechanics.FIELD_KINDS["terrain"][ti] if ti >= 0 else None, self.vec)
                    dmg_field[rows] = mechanics.pair_damage(self.M * mult, D[rows], A[rows])
        spd = speed.copy()
        for a, kind in mechanics.SPEED_ABILITY.items():
            on = (w[:, None, None] == mechanics.FIELD_KINDS["weather"].index(kind)) if kind in mechanics.FIELD_KINDS["weather"] \
                else (t[:, None, None] == mechanics.FIELD_KINDS["terrain"].index(kind))
            spd = np.where((f["ability"] == a) & on, spd * 2, spd)
        fill = lambda x, k: np.where(np.isnan(x), self.fills[k], x)
        calc = mechanics.calc_features(fill(dmg, "dmg"), speed)
        fld = mechanics.calc_features(fill(dmg_field, "dmg_field"), spd)
        fld.columns = ["field_" + c for c in fld.columns]
        fld = fld[["field_calc_damage_mean", "field_calc_damage_answer", "field_calc_damage_holes", "field_calc_1v1_mean",
                   "field_calc_1v1_answer", "field_speed_edge"]]
        rules = mechanics.rule_features(f, self.dex, speed)

        m_sm = self._lookup(sp, self.t_counter)
        sm_f = matchups.summarise_cross(m_sm, "smogon_counter")
        sm_f["smogon_teammates"] = self._within(sp[:, 0], self.t_lift) - self._within(sp[:, 1], self.t_lift)
        lmin = np.log(1e-5)
        team_u = np.vectorize(lambda s: self.t_usage.get(s, lmin))(sp)
        sm_f["smogon_usage"] = team_u[:, 0].mean(1) - team_u[:, 1].mean(1)
        m_tx = self._lookup(sp, self.t_beats)
        tx_f = matchups.summarise_cross(m_tx, "text_beats")
        tx_f["text_beats_count"] = ((m_tx > 0).sum((1, 2)) - (m_tx < 0).sum((1, 2))).astype(float)
        tx_f["text_partner"] = self._within(sp[:, 0], self.t_partner) - self._within(sp[:, 1], self.t_partner)
        F = pd.concat([pd.DataFrame(sm_f), calc, rules, fld, pd.DataFrame(tx_f)], axis=1)

        # the per-pairing inputs of the network (``knowledge.pair_inputs``; the batch pipeline reads the
        # damage back from a float16 file, so the same rounding is applied here)
        d16 = dmg.astype(np.float16).astype(np.float32)
        d16 = np.where(np.isnan(d16), self.fills["dmg16"], d16)
        dealt = np.clip(d16[:, 0], 0, 1.5); taken = np.clip(d16[:, 1].transpose(0, 2, 1), 0, 1.5)
        speed32 = speed.astype(np.float32)
        faster = np.sign(speed32[:, 0][:, :, None] - speed32[:, 1][:, None, :])
        psi = np.stack([dealt, taken, faster, m_sm, m_tx], -1).astype(np.float32)
        chi = np.zeros((sp.shape[0], 2, 15, 2), np.float32)
        for s in range(2):
            for k, (i, j) in enumerate(knowledge.matchups_pairs()):
                a, b = sp[:, s, i], sp[:, s, j]
                chi[:, s, k, 0] = [self.t_lift.get((x, y), self.t_lift.get((y, x), 0.0)) for x, y in zip(a, b)]
                chi[:, s, k, 1] = [self.t_partner.get((x, y), 0.0) for x, y in zip(a, b)]
        hA = np.ceil(1 / np.maximum(dealt, 1e-3)); hB = np.ceil(1 / np.maximum(taken, 1e-3))
        one = np.where(hA < hB, 1.0, np.where(hA > hB, -1.0, faster))
        mats = {"calc_damage": dealt - taken, "calc_1v1": one, "speed_edge": faster, "smogon_counter": m_sm,
                "text_beats": m_tx}
        pb, pl, sets_b, sets_l = self.bring_probabilities(ds)
        F = pd.concat([F, bring_features(mats, pb, pl)], axis=1)
        return {"summary": F, "psi": psi, "chi": chi, "mats": mats, "species": sp, "speed": speed, "speed_field": spd,
                "weather": w, "terrain": t, "bring": pb, "lead": pl, "bring_sets": sets_b, "lead_sets": sets_l,
                "fields": f, "dealt": dealt, "taken": taken}

    @torch.no_grad()
    def bring_probabilities(self, ds: Dataset, size: int = 4096):
        """(N, 2, 6) chance of being brought / of leading, and the (N, 2, 15) chances of each four / lead pair;
        the two fold models averaged, as for games outside the training set."""
        n = ds.n()
        g = np.repeat(np.arange(n), 2); side = np.tile([0, 1], n)
        pb = np.zeros((2 * n, 15)); pl = np.zeros((2 * n, 15))
        for net in self.bring_nets:
            for i in range(0, len(g), size):
                b = batch(ds, g[i:i + size])
                bl, ll = net(b, torch.from_numpy(side[i:i + size]))
                pb[i:i + size] += torch.softmax(bl, -1).numpy() / len(self.bring_nets)
                pl[i:i + size] += torch.softmax(ll, -1).numpy() / len(self.bring_nets)
        return ((pb @ BRING_SETS.numpy()).reshape(n, 2, 6), (pl @ LEAD_SETS.numpy()).reshape(n, 2, 6),
                pb.reshape(n, 2, 15), pl.reshape(n, 2, 15))

    # ------------------------------------------------------------------ the members and the stack

    def standardise(self, F: pd.DataFrame) -> np.ndarray:
        Z = (F[self.summaries].to_numpy(np.float64) - self.mu) / self.sd
        return np.nan_to_num(Z, nan=0.0).astype(np.float32)

    def ridge_X(self, ds: Dataset, Z: np.ndarray) -> sparse.csr_matrix:
        return sparse.hstack([design(ds, "all_pairs", keeps=self.keeps), sparse.csr_matrix(Z)]).tocsr()

    @torch.no_grad()
    def predict(self, ds: Dataset, b: Dict[str, object], detail: bool = False) -> Dict[str, np.ndarray]:
        """P(team A wins) for each synthetic game, seat as given (A = player 1)."""
        Z = self.standardise(b["summary"])
        X = self.ridge_X(ds, Z)
        out = {"with: ridge": sigmoid(np.asarray(X @ self.ridge_w).ravel())}
        Xa, Xb = gbdt_matrices(ds, Z, True)
        out["with: trees"] = gbdt_predict(self.trees, Xa, Xb)
        extra = {"summary": Z, "psi": b["psi"], "chi": b["chi"]}
        rows = np.arange(ds.n())
        lo = []
        for net in self.nets:
            lo.append(np.concatenate([net(knowledge_batch(ds, extra, rows[i:i + 4096])).numpy()
                                      for i in range(0, len(rows), 4096)]))
        out["with: network"] = sigmoid(np.mean(lo, 0))
        out["stack"] = sigmoid(sum(wk * logit(out[k]) for k, wk in self.weights.items()))
        if detail:
            out["_Z"], out["_X"] = Z, X
        return out

    def win(self, pairs: Sequence[Tuple[Sequence[dict], Sequence[dict]]], side_group: Optional[int] = None) -> np.ndarray:
        """P(first team beats second) with the two seats averaged, for many pairings at once."""
        both = list(pairs) + [(b, a) for a, b in pairs]
        ds = self.dataset(both, side_group)
        p = self.predict(ds, self.build(ds))["stack"]
        n = len(pairs)
        return (p[:n] + 1 - p[n:]) / 2

    # ------------------------------------------------------------------ what the app asks for

    def _label(self, q: Dict[str, object]) -> str:
        return str(q.get("name") or q["species"])

    @torch.no_grad()
    def matchup(self, a: Sequence[dict], b: Sequence[dict], side_group: Optional[int] = None,
                elo_a: Optional[float] = None, elo_b: Optional[float] = None) -> Dict[str, object]:
        """Everything the matchup page shows for team A against team B."""
        ds = self.dataset([(a, b), (b, a)], side_group)
        bo = self.build(ds)
        p = self.predict(ds, bo, detail=True)
        avg = lambda v: float((v[0] + 1 - v[1]) / 2)
        members = [{"member": k.split(": ")[1], "p": avg(p[k]), "weight": float(wk),
                    "log_odds": float((logit(p[k][0]) - logit(p[k][1])) / 2)} for k, wk in self.weights.items()]
        res: Dict[str, object] = {"p": avg(p["stack"]), "p_seat_a": float(p["stack"][0]), "p_seat_b": float(1 - p["stack"][1]),
                                  "members": members, "regulation": self.regulation}
        la, lb = [self._label(q) for q in a], [self._label(q) for q in b]
        res["team_a"], res["team_b"] = la, lb

        # the 36 pairings, from A's side (game 0)
        psi, mats = bo["psi"][0], {k: v[0] for k, v in bo["mats"].items()}
        pv = np.mean([net.pair_value(torch.from_numpy(bo["psi"][[0]]))[0].numpy() for net in self.nets], 0)
        res["pairings"] = [{"a": la[i], "b": lb[j], "i": i, "j": j, "dealt": float(psi[i, j, 0]), "taken": float(psi[i, j, 1]),
                            "faster": float(psi[i, j, 2]), "one_v_one": float(mats["calc_1v1"][i, j]),
                            "smogon": float(psi[i, j, 3]), "text": float(psi[i, j, 4]), "value": float(pv[i, j])}
                           for i in range(6) for j in range(6)]
        res["speed"] = {"a": [float(x) for x in bo["speed"][0, 0]], "b": [float(x) for x in bo["speed"][0, 1]],
                        "a_field": [float(x) for x in bo["speed_field"][0, 0]], "b_field": [float(x) for x in bo["speed_field"][0, 1]]}
        kinds = mechanics.FIELD_KINDS
        res["field"] = {"weather": kinds["weather"][bo["weather"][0]] if bo["weather"][0] >= 0 else "none",
                        "terrain": kinds["terrain"][bo["terrain"][0]] if bo["terrain"][0] >= 0 else "none"}

        # the ridge member by block, antisymmetrised over the seats (the format column drops out)
        if self.names is None:
            self.names = self._names()
        x = (p["_X"][0].toarray().ravel() - p["_X"][1].toarray().ravel()) / 2
        contrib = x * self.ridge_w
        cols = self.names.assign(value=x, coef=self.ridge_w, contribution=contrib)
        res["ridge_blocks"] = [{"block": k, "contribution": float(v)} for k, v in
                               cols.groupby("block", sort=False)["contribution"].sum().items()]
        nz = cols[(cols["value"] != 0)].copy()
        nz["abs"] = nz["contribution"].abs()
        nz = nz[~nz["block"].isin(["matchup summaries", "format"])].sort_values("abs", ascending=False).head(30)
        nz["label"] = [self.pretty_column(b_, c_) for b_, c_ in zip(nz["block"], nz["column"])]
        res["ridge_columns"] = nz[["block", "column", "label", "value", "coef", "contribution"]].to_dict("records")
        F = bo["summary"][self.summaries]
        zs = len(self.ridge_w) - len(self.summaries)
        Zd = (p["_Z"][0] - p["_Z"][1]) / 2
        res["summaries"] = [{"summary": s, "value": float((F.iloc[0][s] - F.iloc[1][s]) / 2), "z": float(Zd[k]),
                             "coef": float(self.ridge_w[zs + k]), "contribution": float(Zd[k] * self.ridge_w[zs + k])}
                            for k, s in enumerate(self.summaries)]

        # the network member by part, and its rating of each Pokémon
        extra = {"summary": p["_Z"], "psi": bo["psi"], "chi": bo["chi"]}
        bt = knowledge_batch(ds, extra, np.array([0, 1]))
        parts, ratings = [], []
        for net in self.nets:
            f = net.base.pokemon_rating(bt["cat"], bt["stats"], bt["types"]).numpy()        # (2, 2, 6)
            hh = net.h(bt["chi"]).squeeze(-1).numpy()
            pp = net.pair_value(bt["psi"]).numpy()
            lin = net.lin(bt["summary"]).squeeze(-1).numpy()
            parts.append({"Pokémon ratings": float(((f[0, 0].sum() - f[0, 1].sum()) - (f[1, 0].sum() - f[1, 1].sum())) / 2),
                          "matchup summaries": float((lin[0] - lin[1]) / 2),
                          "pairing function": float((pp[0].mean() - pp[1].mean()) / 2),
                          "same-team function": float(((hh[0, 0].sum() - hh[0, 1].sum()) - (hh[1, 0].sum() - hh[1, 1].sum())) / 2)})
            ratings.append(f[0])
        res["network_parts"] = [{"part": k, "contribution": float(np.mean([q[k] for q in parts]))} for k in parts[0]]
        r = np.mean(ratings, 0) - self.extras.get("rating_centre", 0.0)
        res["ratings"] = [{"side": "AB"[s], "pokemon": (la, lb)[s][i], "rating": float(r[s, i])} for s in range(2) for i in range(6)]

        # team preview: who is likely to be brought and to lead
        res["preview"] = self._preview(a, b, bo, 0)
        if elo_a is not None and elo_b is not None and "elo" in self.extras:
            e = self.extras["elo"]
            lo = e["stack"] * logit(res["p"]) + e["elo"] * (float(elo_a) - float(elo_b)) / 400.0
            res["p_with_elo"] = float(sigmoid(lo))
        return res

    def _names(self) -> pd.DataFrame:
        """Block and name of every ridge column (``benchmark.design_names`` from the frozen parts)."""
        V = len(self.vocab["species"]); sp = self.vocab["species"]
        rows = [("tokens", f"{f}:{t or 'rare'}") for f in FIELDS + ["move"] for t in self.vocab[f]]
        rows += [("format", g) for g in self.side_groups]
        layout, base = [], 0
        for f in ("item", "ability", "tera"):
            layout.append((f, base, len(self.vocab[f]))); base += V * len(self.vocab[f])
        layout.append(("move", base, len(self.vocab["move"])))

        def conj(c):
            for f, b, v in reversed(layout):
                if c >= b:
                    return f"{sp[(c - b) // v] or 'rare'} + {f}:{self.vocab[f][(c - b) % v] or 'rare'}"
        rows += [("set combinations", "rare combination")] + [("set combinations", conj(int(c))) for c in self.keeps["conjunctions"]]
        rows += [("same-team pairs", "rare pair")] + [("same-team pairs", f"{sp[c // V] or 'rare'} & {sp[c % V] or 'rare'}")
                                                      for c in self.keeps["within"]]
        rows += [("cross-team pairs", f"{sp[c // V] or 'rare'} vs {sp[c % V] or 'rare'}") for c in self.keeps["across"]]
        rows += [("matchup summaries", s) for s in self.summaries]
        names = pd.DataFrame(rows, columns=["block", "column"])
        assert len(names) == len(self.ridge_w), (len(names), len(self.ridge_w))
        return names

    # ---- team preview

    def _lead_table(self, bo: Dict[str, object], g: int) -> Optional[np.ndarray]:
        """(15, 15) log-odds for team A of each lead pair against each of B's, beyond the sheets
        (the fitted lead model: which species lead, and the two-versus-two matchup of the leads)."""
        lm = self.extras.get("lead_model")
        if not lm:
            return None
        return lead_tables({k: v[[g]] for k, v in bo["mats"].items()}, bo["species"][[g]], lm)[0]

    @torch.no_grad()
    def _preview(self, a, b, bo, g: int) -> Dict[str, object]:
        la, lb = [self._label(q) for q in a], [self._label(q) for q in b]
        pb, pl, sb, sl = bo["bring"][g], bo["lead"][g], bo["bring_sets"][g], bo["lead_sets"][g]
        out: Dict[str, object] = {
            "members": [{"side": "AB"[s], "pokemon": (la, lb)[s][i], "slot": i, "p_bring": float(pb[s, i]), "p_lead": float(pl[s, i])}
                        for s in range(2) for i in range(6)],
            "leads": [{"side": "AB"[s], "pair": f"{(la, lb)[s][i]} + {(la, lb)[s][j]}", "i": i, "j": j, "p": float(sl[s, k])}
                      for s in range(2) for k, (i, j) in enumerate(LEAD_PAIRS)],
            "fours": [{"side": "AB"[s], "four": ", ".join((la, lb)[s][i] for i in c), "slots": list(c), "p": float(sb[s, k])}
                      for s in range(2) for k, c in enumerate(BRING_FOURS)]}
        T = self._lead_table(bo, g)
        if T is not None:
            # centre on what the opponent is expected to do and what A usually does, so 0 = an average lead
            base = float(sl[0] @ T @ sl[1])
            ev = T @ sl[1] - base                               # each of A's lead pairs against B's predicted leads
            worst = T.min(1) - base
            out["lead_table"] = [{"a": f"{la[i1]} + {la[i2]}", "b": f"{lb[j1]} + {lb[j2]}", "x": x, "y": y,
                                  "value": float(T[x, y] - base), "p_b": float(sl[1, y])}
                                 for x, (i1, i2) in enumerate(LEAD_PAIRS) for y, (j1, j2) in enumerate(LEAD_PAIRS)]
            out["lead_advice"] = sorted([{"pair": f"{la[i1]} + {la[i2]}", "i": i1, "j": i2, "expected": float(ev[x]),
                                          "worst_case": float(worst[x]), "usual": float(sl[0, x])}
                                         for x, (i1, i2) in enumerate(LEAD_PAIRS)], key=lambda r: -r["expected"])
        # the back line: each of A's Pokémon against B's likely four, by the network's pairing function and
        # the damage calculator (a matchup score, not fitted to outcomes: the brought four are only seen
        # when they come in, so their effect on winning cannot be estimated without bias)
        with torch.no_grad():
            pv = np.mean([net.pair_value(torch.from_numpy(bo["psi"][[g]]))[0].numpy() for net in self.nets], 0)
        wB = pb[1] / pb[1].sum()
        out["matchup_into_their_four"] = [{"pokemon": la[i], "slot": i, "pairing_value": float(pv[i] @ wB / 6),
                                           "damage_edge": float(bo["mats"]["calc_damage"][g][i] @ wB),
                                           "outspeeds": float(((bo["mats"]["speed_edge"][g][i] > 0) * wB).sum())}
                                          for i in range(6)]
        return out

    def preview(self, a, b, side_group: Optional[int] = None) -> Dict[str, object]:
        ds = self.dataset([(a, b)], side_group)
        bo = self.build(ds)
        return self._preview(a, b, bo, 0)

    # ---- a team against the field

    def field_sheets(self) -> List[List[dict]]:
        return [[self.from_config(c) for c in t["sheet"].split("#")] for t in self.field_teams]

    def threats(self, a: Sequence[dict], side_group: Optional[int] = None) -> Dict[str, object]:
        """Team A against each of the most played teams of the regulation."""
        field = self.field_sheets()
        if not field:
            raise RuntimeError("no field of teams in the engine bundle")
        p = self.win([(a, t) for t in field], side_group)
        w = np.array([t["games"] for t in self.field_teams], float)
        rows = [{"rank": int(t.get("rank", i + 1)), "team": t["species"], "archetype": t.get("archetype", ""), "games": int(t["games"]),
                 "share": float(t["games"] / w.sum()), "p": float(p[i])} for i, t in enumerate(self.field_teams)]
        # which opposing Pokémon the bad matchups have in common
        sp = [[self._label(q) for q in t] for t in field]
        mons: Dict[str, List[float]] = {}
        for t, pi, wi in zip(sp, p, w):
            for s in set(t):
                mons.setdefault(s, []).append((pi, wi))
        overall = float(np.average(p, weights=w))
        by_mon = [{"pokemon": s, "teams": len(v), "p": float(np.average([x[0] for x in v], weights=[x[1] for x in v]))}
                  for s, v in mons.items() if len(v) >= 5]
        return {"overall": overall, "unweighted": float(p.mean()), "teams": rows,
                "by_pokemon": sorted(by_mon, key=lambda r: r["p"])}

    def improve(self, a: Sequence[dict], slots: Optional[Sequence[int]] = None, per_slot: int = 12, field_n: int = 60,
                side_group: Optional[int] = None) -> Dict[str, object]:
        """One-change variants of team A against the most played teams: each slot replaced by a popular
        Pokémon (its most used set) that is not already on the team, and each Pokémon's other common sets."""
        field = self.field_sheets()[:field_n]
        w = np.array([t["games"] for t in self.field_teams[:field_n]], float)
        cands = self.extras.get("candidates", [])
        alts = self.extras.get("alternative_sets", {})
        have = {q["species"] for q in a}
        variants, desc = [list(a)], [{"kind": "current", "slot": -1, "out": "", "in": "", "detail": ""}]
        for s in (range(6) if slots is None else slots):
            for c in [c for c in cands if c["species"] not in have][:per_slot]:
                v = list(a); v[s] = self.from_config(c["config"]); variants.append(v)
                desc.append({"kind": "swap", "slot": int(s), "out": self._label(a[s]), "in": self._label(v[s]),
                             "detail": self.set_text(v[s])})
            for c in alts.get(a[s]["species"], [])[:4]:
                if _canon(c["config"]) == _canon(self.config(a[s])):
                    continue
                v = list(a); v[s] = self.from_config(c["config"]); variants.append(v)
                desc.append({"kind": "set", "slot": int(s), "out": self._label(a[s]), "in": self._label(v[s]),
                             "detail": self.set_text(v[s])})
        pairs = [(v, t) for v in variants for t in field]
        p = self.win(pairs, side_group).reshape(len(variants), len(field))
        mean = (p * w).sum(1) / w.sum()
        worst = np.sort(p, 1)[:, :max(1, len(field) // 10)].mean(1)          # the worst tenth of the field
        rows = [dict(d, p=float(mean[i]), gain=float(mean[i] - mean[0]), worst=float(worst[i]),
                     worst_gain=float(worst[i] - worst[0])) for i, d in enumerate(desc)]
        return {"current": rows[0], "variants": sorted(rows[1:], key=lambda r: -r["gain"]), "field": len(field)}


LA = np.array(LEAD_PAIRS)                                              # (15, 2) slots of each lead pair


def lead_features(m: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """``matchups.masked_cross`` for every lead pair against every lead pair at once.
    m (N, 6, 6) -> mean and answer, each (N, 15, 15)."""
    sub = m[:, LA[:, :, None, None], LA[None, None, :, :]]             # (N, 15, 2, 15, 2): a's two leads x b's two
    mean = sub.mean((2, 4))
    best_a = sub.max(2).mean(-1)                                       # A's best answer to each of b's leads
    best_b = (-sub).max(4).mean(2)                                     # B's best answer to each of a's leads
    return mean, best_a - best_b


def lead_tables(mats: Dict[str, np.ndarray], sp: np.ndarray, lm: Dict[str, object]) -> np.ndarray:
    """(N, 15, 15) log-odds for team A of each of its lead pairs against each of B's under the lead model."""
    coef_sp = lm["species"]
    la = np.vectorize(lambda x: coef_sp.get(x, 0.0))(sp[:, 0]).astype(float)   # (N, 6)
    lb = np.vectorize(lambda x: coef_sp.get(x, 0.0))(sp[:, 1]).astype(float)
    out = la[:, LA].sum(-1)[:, :, None] - lb[:, LA].sum(-1)[:, None, :]
    for k, m in mats.items():
        mean, answer = lead_features(m)
        for name, val in ((f"lead2_{k}_mean", mean), (f"lead2_{k}_answer", answer)):
            c = lm["features"].get(name)
            if c is not None:
                out = out + c["coef"] * (val - c["mean"]) / c["sd"]
    return out


def _spaced(s: str) -> str:
    """ChoiceSpecs -> Choice Specs."""
    s = re.sub(r"(?<=[a-z])(of|as)(?=[A-Z])", r" \1 ", str(s))   # SwordofRuin -> Sword of Ruin
    return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s)


def _canon(config: str) -> str:
    """A set with its moves in a fixed order, so the same four moves in another order compare equal."""
    s, i, a, m, t = config.split("|")
    return "|".join([s, i, a, ",".join(sorted(m.split(","))), t])


# ----------------------------------------------------------------------------- checks against the saved predictions

def check(ds: Dataset, out: Path, n: int = 2000, log=print) -> Dict[str, float]:
    """Real test games pushed through the engine as if they were new pairings, against the saved summaries
    and predictions."""
    eng = Engine.load(out)
    te = ds.idx("test")[:n]
    teams = [[[eng.from_config(c) for c in ds.config_key[g, s]] for s in range(2)] for g in te]
    syn = eng.dataset([(t[0], t[1]) for t in teams])
    syn.side_group = ds.side_group[te].copy()
    for k in ("species", "item", "ability", "tera", "move"):
        assert (syn.cat[k] == ds.cat[k][te]).all(), k
    assert np.allclose(syn.stats, ds.stats[te]) and (syn.types == ds.types[te]).all()
    bo = eng.build(syn)
    saved = pd.read_parquet(Path(out) / "best" / "best_summaries.parquet").iloc[te]
    diff = (bo["summary"][eng.summaries].to_numpy() - saved[eng.summaries].to_numpy())
    worst = pd.Series(np.abs(diff).max(0), index=eng.summaries)
    fixed = [c for c in eng.summaries if not (c.startswith("bring4_") or c.startswith("lead2_"))]
    p = eng.predict(syn, bo)
    old = pd.read_parquet(Path(out) / "best" / "best_predictions.parquet").iloc[te]
    res = {"summaries_max_diff": float(worst[fixed].max()),
           "bring_summaries_max_diff_in_sd": float((worst.drop(fixed) / pd.Series(eng.sd, index=eng.summaries).drop(fixed)).max()),
           "ridge": float(np.abs(p["with: ridge"] - old["with: ridge"]).max()),
           "trees": float(np.abs(p["with: trees"] - old["with: trees"]).max()),
           "network": float(np.abs(p["with: network"] - old["with: network"]).max()),
           "stack": float(np.abs(p["stack"] - old[f"BEST {GROUP} (stack)"]).max()),
           "stack_mean_abs": float(np.abs(p["stack"] - old[f"BEST {GROUP} (stack)"]).mean())}
    log(f"engine on {len(te):,} real test games: " + ", ".join(f"{k} {v:.2e}" for k, v in res.items()))
    return res
