"""Game-mechanics matchup and synergy features from the damage calculator and Showdown's data.

Damage: every Pokémon is reduced to a defender unit (species, item, ability) and, for each damaging
move, an attacker unit (species, item, ability, move).  Units seen often enough in the training games
are kept as they are; the rest fall back to the species' most common item and ability.  EVs and
nature are Smogon's most common spread for the species.  ``nn/calc/damage_table.mjs`` then runs the
Smogon damage calculator for every attacker unit against every defender unit (level 50, doubles,
no weather or boosts), and a Pokémon's damage against another is its best move.

From the 6x6 damage tables each game gets cross-team features (see ``matchups.summarise_cross``):
  calc_damage   share of HP a takes off b minus share b takes off a (capped at 150%)
  calc_1v1      +1 if a would win a one-on-one (fewer hits to KO, or the same and faster), -1 if b would
  calc_ohko     a one-hit KOs b minus b one-hit KOs a
  speed_edge    a outspeeds b (+1) or b outspeeds a (-1)
and hand-coded interactions between known team strategies (``rule_features``), and the same damage and
speed tables redone under the weather and terrain each game will have (``field_features``).
"""

from __future__ import annotations

import json
import subprocess
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .data import Dataset
from .matchups import sheet_fields, summarise_cross

CALC_DIR = Path(__file__).resolve().parents[2] / "calc"


def dex_tables(out: Path) -> dict:
    out = Path(out)
    if not out.exists():
        subprocess.run(["node", str(CALC_DIR / "dex_tables.mjs"), str(out)], check=True)
    return json.loads(out.read_text())


def _spread(spreads: pd.DataFrame, species: str, base: Optional[dict]) -> dict:
    if species in spreads.index:
        r = spreads.loc[species]
        return {"nature": r["nature"], "evs": {k: int(r[k]) for k in ["hp", "atk", "def", "spa", "spd", "spe"]}}
    # no Smogon spread: max HP, the better attacking stat and Speed
    if base is None:
        return {"nature": "Serious", "evs": {"hp": 252}}
    atk = "atk" if base["atk"] >= base["spa"] else "spa"
    return {"nature": "Serious", "evs": {"hp": 4, atk: 252, "spe": 252}}


def build_units(ds: Dataset, f: Dict[str, np.ndarray], dex: dict, spreads: pd.DataFrame,
                min_unit: int = 100, min_fallback: int = 10):
    """Choose the attacker and defender units and map every Pokémon in every game onto them."""
    tr = ds.split == "train"
    sp, it, ab, mv = f["species"], f["item"], f["ability"], f["moves"]
    species_n = Counter(sp[tr].ravel())
    modal_item, modal_ab = {}, {}
    for s_, i_, a_ in zip(sp[tr].ravel(), it[tr].ravel(), ab[tr].ravel()):
        modal_item.setdefault(s_, Counter())[i_] += 1
        modal_ab.setdefault(s_, Counter())[a_] += 1
    modal_item = {s: c.most_common(1)[0][0] for s, c in modal_item.items()}
    modal_ab = {s: c.most_common(1)[0][0] for s, c in modal_ab.items()}
    dmg_move = {m for m, x in dex["moves"].items() if x["category"] != "Status"}

    def_n = Counter(zip(sp[tr].ravel(), it[tr].ravel(), ab[tr].ravel()))
    defenders = {k for k, c in def_n.items() if c >= min_unit}
    defenders |= {(s, modal_item[s], modal_ab[s]) for s, c in species_n.items() if c >= min_fallback}
    att_n = Counter()
    for s_, i_, a_, m_ in zip(sp[tr].ravel(), it[tr].ravel(), ab[tr].ravel(), mv[tr].ravel()):
        for m in m_.split(","):
            if m in dmg_move:
                att_n[(s_, i_, a_, m)] += 1
    attackers = {k for k, c in att_n.items() if c >= min_unit}
    sm_n = Counter()
    for (s_, i_, a_, m), c in att_n.items():
        sm_n[(s_, m)] += c
    attackers |= {(s, modal_item[s], modal_ab[s], m) for (s, m), c in sm_n.items()
                  if c >= min_fallback and species_n[s] >= min_fallback}
    defenders, attackers = sorted(defenders), sorted(attackers)
    d_idx = {k: i for i, k in enumerate(defenders)}
    a_idx = {k: i for i, k in enumerate(attackers)}

    def d_of(s, i, a):
        j = d_idx.get((s, i, a))
        if j is None and s in modal_item:
            j = d_idx.get((s, modal_item[s], modal_ab[s]))
        return -1 if j is None else j

    def a_of(s, i, a, m):
        j = a_idx.get((s, i, a, m))
        if j is None and s in modal_item:
            j = a_idx.get((s, modal_item[s], modal_ab[s], m))
        return -1 if j is None else j

    U = f["unique"]
    D_u = np.array([d_of(s, i, a) for s, i, a in zip(U["species"], U["item"], U["ability"])], dtype=np.int64)
    A_u = np.full((len(D_u), 4), -1, dtype=np.int64)
    for r, (s, i, a, m_) in enumerate(zip(U["species"], U["item"], U["ability"], U["moves"])):
        for k, m in enumerate(m_.split(",")[:4]):
            if m in dmg_move:
                A_u[r, k] = a_of(s, i, a, m)
    D = D_u[f["code"]]
    A = A_u[f["code"]]
    sp_base = dex["species"]
    units = {
        "defenders": [{"species": s, "item": i, "ability": a, **_spread(spreads, s, sp_base.get(s, {}).get("baseStats"))}
                      for s, i, a in defenders],
        "attackers": [{"species": s, "item": i, "ability": a, "move": m,
                       **_spread(spreads, s, sp_base.get(s, {}).get("baseStats"))} for s, i, a, m in attackers],
    }
    return units, D, A, {"defenders": defenders, "attackers": attackers}


def damage_table(units: dict, prefix: Path):
    prefix = Path(prefix)
    if not Path(str(prefix) + ".f32").exists():
        Path(str(prefix) + "_units.json").write_text(json.dumps(units))
        subprocess.run(["node", str(CALC_DIR / "damage_table.mjs"), str(prefix) + "_units.json", str(prefix)],
                       check=True)
    info = json.loads(Path(str(prefix) + ".json").read_text())
    M = np.fromfile(str(prefix) + ".f32", dtype=np.float32).reshape(len(units["attackers"]), len(units["defenders"]))
    return M, info


def pair_damage(M: np.ndarray, D: np.ndarray, A: np.ndarray) -> np.ndarray:
    """(N, 2, 6, 6): [n, s, i, j] = best damage of side s member i against the other side's member j."""
    n = D.shape[0]
    Mp = np.vstack([np.nan_to_num(M, nan=0.0), np.zeros((1, M.shape[1]), np.float32)])
    Mp = np.hstack([Mp, np.full((Mp.shape[0], 1), np.nan, np.float32)])   # unknown defender -> nan
    A_ = np.where(A < 0, Mp.shape[0] - 1, A)
    D_ = np.where(D < 0, Mp.shape[1] - 1, D)
    out = np.zeros((n, 2, 6, 6), np.float32)
    for s in range(2):
        for i in range(6):
            for j in range(6):
                out[:, s, i, j] = Mp[A_[:, s, i, :], D_[:, 1 - s, j][:, None]].max(1)
    return out


def calc_features(dmg: np.ndarray, speed: np.ndarray) -> pd.DataFrame:
    """dmg (N, 2, 6, 6) from ``pair_damage``; speed (N, 2, 6) in-battle Speed stats."""
    fill = np.nanmedian(dmg)
    dmg = np.where(np.isnan(dmg), fill, dmg)
    dA = np.clip(dmg[:, 0], 0, 1.5)                      # A_i -> B_j
    dB = np.clip(dmg[:, 1].transpose(0, 2, 1), 0, 1.5)   # B_j -> A_i, laid out [i, j]
    sA = speed[:, 0][:, :, None]; sB = speed[:, 1][:, None, :]
    faster = np.sign(sA - sB)
    hA = np.ceil(1.0 / np.maximum(dA, 1e-3)); hB = np.ceil(1.0 / np.maximum(dB, 1e-3))
    one = np.where(hA < hB, 1.0, np.where(hA > hB, -1.0, faster))
    one_tr = np.where(hA < hB, 1.0, np.where(hA > hB, -1.0, -faster))
    feats = {}
    feats.update(summarise_cross(dA - dB, "calc_damage"))
    feats.update(summarise_cross(one, "calc_1v1"))
    feats.update(summarise_cross(one_tr, "calc_1v1_trickroom"))
    feats["calc_ohko"] = ((dA >= 1).astype(float) - (dB >= 1).astype(float)).mean((1, 2))
    feats["speed_edge"] = faster.mean((1, 2))
    return pd.DataFrame(feats)


# ----------------------------------------------------------------------------- strategy rules

SETUP = {"swordsdance", "nastyplot", "calmmind", "dragondance", "bellydrum", "quiverdance", "bulkup", "coil",
         "shellsmash", "geomancy", "tidyup", "victorydance", "agility", "irondefense", "cosmicpower", "shiftgear",
         "filletaway", "clangoroussoul", "noretreat", "tailglow", "workup", "growth"}
REDIRECT = {"followme", "ragepowder", "spotlight"}
INTIM_IMMUNE = {"innerfocus", "oblivious", "owntempo", "scrappy", "hypercutter", "fullmetalbody", "clearbody",
                "whitesmoke", "mirrorarmor", "guarddog"}
INTIM_PUNISH = {"defiant", "competitive", "rattled", "guarddog"}
FAKEOUT_BLOCK = {"innerfocus", "armortail", "dazzling", "queenlymajesty", "psychicsurge", "shielddust"}
POWDER_BLOCK_AB = {"overcoat", "sweetveil", "insomnia", "vitalspirit", "purifyingsalt", "comatose"}
REDIRECT_IGNORE = {"stalwart", "propellertail"}
WEATHER_SET = {"drought": "sun", "orichalcumpulse": "sun", "drizzle": "rain", "sandstream": "sand",
               "snowwarning": "snow", "primordialsea": "rain", "desolateland": "sun"}
WEATHER_MOVE = {"sunnyday": "sun", "raindance": "rain", "sandstorm": "sand", "snowscape": "snow"}
WEATHER_ABUSE_AB = {"chlorophyll": "sun", "solarpower": "sun", "protosynthesis": "sun", "flowergift": "sun",
                    "harvest": "sun", "swiftswim": "rain", "raindish": "rain", "hydration": "rain",
                    "sandrush": "sand", "sandforce": "sand", "sandveil": "sand", "slushrush": "snow",
                    "icebody": "snow", "snowcloak": "snow", "orichalcumpulse": "sun"}
WEATHER_ABUSE_MOVE = {"solarbeam": "sun", "solarblade": "sun", "weatherball": None, "hydrosteam": "sun",
                      "thunder": "rain", "hurricane": "rain", "blizzard": "snow", "auroraveil": "snow"}
TERRAIN_SET = {"electricsurge": "electric", "hadronengine": "electric", "psychicsurge": "psychic",
               "grassysurge": "grassy", "mistysurge": "misty", "seedsower": "grassy"}
TERRAIN_ABUSE_AB = {"quarkdrive": "electric", "surgesurfer": "electric", "hadronengine": "electric",
                    "grasspelt": "grassy"}
TERRAIN_ABUSE_MOVE = {"risingvoltage": "electric", "expandingforce": "psychic", "grassyglide": "grassy",
                      "mistyexplosion": "misty", "terrainpulse": None, "psyblade": "electric"}


def _per_mon(f: Dict[str, np.ndarray], dex: dict, speed: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-Pokémon flags, each (N, 2, 6) float."""
    moves = dex["moves"]; species = dex["species"]
    U = f["unique"]
    uniq = list(zip(U["species"], U["item"], U["ability"], U["moves"]))
    code = f["code"]
    flat = lambda fn: np.array([fn(*x) for x in uniq], dtype=float)[code]
    ms = lambda m_: set(m_.split(","))
    types = lambda s: set(species.get(s, {}).get("types", []))

    def physical(s, i, a, m_):
        cats = [moves[m]["category"] for m in ms(m_) if m in moves and moves[m]["category"] != "Status"]
        return float(len(cats) > 0 and cats.count("Physical") > len(cats) / 2)

    def spread_user(s, i, a, m_):
        return float(any(m in moves and moves[m]["category"] != "Status" and
                         moves[m]["target"] in ("allAdjacentFoes", "allAdjacent") for m in ms(m_)))

    def weather_of(s, i, a, m_):
        w = WEATHER_SET.get(a)
        if w is None:                         # the first weather move in the sheet's order
            w = next((WEATHER_MOVE[m] for m in m_.split(",") if m in WEATHER_MOVE), None)
        return w

    def abuses(s, i, a, m_):
        out = set()
        if a in WEATHER_ABUSE_AB: out.add(WEATHER_ABUSE_AB[a])
        for m in ms(m_):
            if m in WEATHER_ABUSE_MOVE and WEATHER_ABUSE_MOVE[m]: out.add(WEATHER_ABUSE_MOVE[m])
        if a == "protosynthesis" and i == "boosterenergy": out.discard("sun")
        return out

    flags = {
        "intimidate": flat(lambda s, i, a, m: float(a == "intimidate")),
        "intim_immune": flat(lambda s, i, a, m: float(a in INTIM_IMMUNE or i == "clearamulet")),
        "intim_punish": flat(lambda s, i, a, m: float(a in INTIM_PUNISH)),
        "physical": flat(physical),
        "fakeout": flat(lambda s, i, a, m: float("fakeout" in ms(m))),
        "fakeout_block": flat(lambda s, i, a, m: float(a in FAKEOUT_BLOCK or i == "covertcloak" or "Ghost" in types(s))),
        "sleep_powder": flat(lambda s, i, a, m: float(bool({"spore", "sleeppowder"} & ms(m)))),
        "powder_block": flat(lambda s, i, a, m: float("Grass" in types(s) or a in POWDER_BLOCK_AB or i == "safetygoggles")),
        "redirect": flat(lambda s, i, a, m: float(bool(REDIRECT & ms(m)) or a in ("lightningrod", "stormdrain"))),
        "redirect_ignore": flat(lambda s, i, a, m: float(a in REDIRECT_IGNORE or "snipeshot" in ms(m))),
        "spread": flat(spread_user),
        "wideguard": flat(lambda s, i, a, m: float("wideguard" in ms(m))),
        "prankster": flat(lambda s, i, a, m: float(a == "prankster")),
        "dark": flat(lambda s, i, a, m: float("Dark" in types(s) or a == "goodasgold")),
        "trickroom": flat(lambda s, i, a, m: float("trickroom" in ms(m))),
        "tailwind": flat(lambda s, i, a, m: float("tailwind" in ms(m))),
        "taunt": flat(lambda s, i, a, m: float(bool({"taunt", "imprison"} & ms(m)))),
        "setup": flat(lambda s, i, a, m: float(bool(SETUP & ms(m)))),
        "attacker": flat(lambda s, i, a, m: float(sum(1 for x in ms(m) if x in moves and moves[x]["category"] != "Status") >= 2)),
    }
    for w in ["sun", "rain", "sand", "snow"]:
        flags[f"set_{w}"] = flat(lambda s, i, a, m, w=w: float(weather_of(s, i, a, m) == w))
        flags[f"use_{w}"] = flat(lambda s, i, a, m, w=w: float(w in abuses(s, i, a, m)))
    for t in ["electric", "psychic", "grassy", "misty"]:
        flags[f"set_{t}"] = flat(lambda s, i, a, m, t=t: float(TERRAIN_SET.get(a) == t))
        flags[f"use_{t}"] = flat(lambda s, i, a, m, t=t: float(TERRAIN_ABUSE_AB.get(a) == t or
                                                               any(TERRAIN_ABUSE_MOVE.get(x) == t for x in ms(m))))
    flags["speed"] = speed
    return flags


def rule_features(f: Dict[str, np.ndarray], dex: dict, speed: np.ndarray) -> pd.DataFrame:
    """Known interactions between team strategies, each as team A's value minus team B's."""
    g = _per_mon(f, dex, speed)
    S = lambda k, s: g[k][:, s].sum(1)          # count on side s
    feats = {}

    def both(fn):
        return fn(0, 1) - fn(1, 0)

    # cross-team: a tool on one side against what it meets on the other
    feats["x_intimidate"] = both(lambda a, b: S("intimidate", a) * ((g["physical"][:, b] * (1 - g["intim_immune"][:, b])).sum(1)
                                                                   - 2 * S("intim_punish", b)) / 6)
    feats["x_fakeout_blocked"] = both(lambda a, b: S("fakeout", a) * S("fakeout_block", b) / 6)
    feats["x_sleep_blocked"] = both(lambda a, b: S("sleep_powder", a) * S("powder_block", b) / 6)
    feats["x_redirect_bypassed"] = both(lambda a, b: S("redirect", a) * (S("redirect_ignore", b) + S("spread", b)) / 6)
    feats["x_wideguard"] = both(lambda a, b: S("wideguard", a) * S("spread", b) / 6)
    feats["x_prankster_blocked"] = both(lambda a, b: S("prankster", a) * S("dark", b) / 6)
    feats["x_trickroom_taunted"] = both(lambda a, b: S("trickroom", a) * S("taunt", b))
    mean_spe = lambda s: speed[:, s].mean(1)
    feats["x_trickroom_speed"] = both(lambda a, b: np.minimum(S("trickroom", a), 1) * (mean_spe(b) - mean_spe(a)) / 50)
    feats["x_tailwind_speed"] = both(lambda a, b: np.minimum(S("tailwind", a), 1) * (mean_spe(b) - mean_spe(a)) / 50)

    # weather and terrain: whose weather is up when both sides set one (slower setter's goes up last)
    def field_war(kinds):
        val = np.zeros((speed.shape[0], 2))
        for s in range(2):
            o = 1 - s
            for w in kinds:
                has = g[f"set_{w}"][:, s].max(1) > 0
                users = g[f"use_{w}"][:, s].sum(1)
                own_spe = np.where(g[f"set_{w}"][:, s] > 0, speed[:, s], np.inf).min(1)
                other = np.zeros(speed.shape[0], bool); other_spe = np.full(speed.shape[0], np.inf)
                for v in kinds:
                    if v == w:
                        continue
                    hv = g[f"set_{v}"][:, o].max(1) > 0
                    other |= hv
                    other_spe = np.minimum(other_spe, np.where(g[f"set_{v}"][:, o] > 0, speed[:, o], np.inf).min(1))
                keep = np.where(~other, 1.0, np.where(own_spe < other_spe, 1.0, np.where(own_spe == other_spe, 0.5, 0.0)))
                val[:, s] += has * users * keep
        return val[:, 0] - val[:, 1]

    feats["x_weather_war"] = field_war(["sun", "rain", "sand", "snow"])
    feats["x_terrain_war"] = field_war(["electric", "psychic", "grassy", "misty"])

    # within-team synergy
    slow = (speed < 80).astype(float) * g["attacker"]
    fast_mid = ((speed >= 60) & (speed < 140)).astype(float) * g["attacker"]
    feats["w_trickroom_slow"] = both(lambda a, b: np.minimum(S("trickroom", a), 1) * slow[:, a].sum(1))
    feats["w_tailwind_mid"] = both(lambda a, b: np.minimum(S("tailwind", a), 1) * fast_mid[:, a].sum(1))
    feats["w_redirect_setup"] = both(lambda a, b: np.minimum(S("redirect", a), 1) * S("setup", a))
    feats["w_weather"] = both(lambda a, b: sum(np.minimum(S(f"set_{w}", a), 1) * S(f"use_{w}", a)
                                                for w in ["sun", "rain", "sand", "snow"]))
    feats["w_terrain"] = both(lambda a, b: sum(np.minimum(S(f"set_{t}", a), 1) * S(f"use_{t}", a)
                                                for t in ["electric", "psychic", "grassy", "misty"]))
    feats["w_shared_weakness"] = -both(lambda a, b: _shared_weakness(f["species"][:, a], f["ability"][:, a], dex))
    return pd.DataFrame(feats)


def _shared_weakness(sp: np.ndarray, ab: np.ndarray, dex: dict) -> np.ndarray:
    """Largest number of team members weak to one attacking type, less those that resist or are immune."""
    types = list(dex["types"].keys())
    types = [t for t in types if t != "Stellar"]
    cache = {}

    def chart(s, a):
        key = (s, a)
        if key not in cache:
            mine = dex["species"].get(s, {}).get("types", [])
            row = []
            for t in types:
                mult = 1.0
                for d in mine:
                    code = dex["types"][d].get(t, 0)
                    mult *= {0: 1.0, 1: 2.0, 2: 0.5, 3: 0.0}[code]
                if (a == "levitate" and t == "Ground") or (a in ("waterabsorb", "stormdrain", "dryskin") and t == "Water") \
                        or (a in ("voltabsorb", "lightningrod", "motordrive") and t == "Electric") \
                        or (a in ("flashfire", "wellbakedbody") and t == "Fire") or (a == "sapsipper" and t == "Grass") \
                        or (a == "eartheater" and t == "Ground"):
                    mult = 0.0
                if a == "thickfat" and t in ("Fire", "Ice"):
                    mult *= 0.5
                row.append(1.0 if mult > 1 else (-1.0 if mult < 1 else 0.0))
            cache[key] = np.array(row)
        return cache[key]

    n = sp.shape[0]
    tot = np.zeros((n, len(types)))
    for k in range(6):
        tot += np.stack([chart(s, a) for s, a in zip(sp[:, k], ab[:, k])])
    return tot.max(1)


# ----------------------------------------------------------------------------- weather and terrain

FIELD_KINDS = {"weather": ["sun", "rain", "sand", "snow"], "terrain": ["electric", "psychic", "grassy", "misty"]}
SPEED_ABILITY = {"swiftswim": "rain", "chlorophyll": "sun", "sandrush": "sand", "slushrush": "snow",
                 "surgesurfer": "electric"}


def game_field(flags: Dict[str, np.ndarray], speed: np.ndarray, kinds: List[str]) -> np.ndarray:
    """The weather (or terrain) in force for each game: the one side's if only one side sets one, the
    slower setter's if both do (it comes in last), none on a speed tie.  Returns an index into kinds
    or -1, and is the same whichever team is called A."""
    n = speed.shape[0]
    side_kind = np.full((n, 2), -1); side_spe = np.full((n, 2), np.inf)
    for k, w in enumerate(kinds):
        for s in range(2):
            setters = flags[f"set_{w}"][:, s] > 0
            spe = np.where(setters, speed[:, s], np.inf).min(1)
            take = setters.any(1) & (spe < side_spe[:, s])
            side_kind[take, s] = k; side_spe[take, s] = spe[take]
    a, b = side_kind[:, 0], side_kind[:, 1]
    out = np.where(a < 0, b, np.where(b < 0, a, -1))
    both = (a >= 0) & (b >= 0)
    slower = np.where(side_spe[:, 0] < side_spe[:, 1], a, np.where(side_spe[:, 0] > side_spe[:, 1], b, -1))
    out = np.where(both, np.where(a == b, a, slower), out)
    return out


def _unit_vectors(dex: dict, keys: dict, info: dict):
    sp = dex["species"]
    a_type = np.array([x["type"] for x in info["attackers"]], dtype=object)
    a_cat = np.array([x["category"] for x in info["attackers"]], dtype=object)
    a_move = np.array([k[3] for k in keys["attackers"]], dtype=object)
    a_ground = np.array([("Flying" not in sp.get(k[0], {}).get("types", [])) and k[2] != "levitate"
                         for k in keys["attackers"]])
    d_types = [set(sp.get(k[0], {}).get("types", [])) for k in keys["defenders"]]
    d_ground = np.array([("Flying" not in t) and k[2] != "levitate" for t, k in zip(d_types, keys["defenders"])])
    d_rock = np.array(["Rock" in t for t in d_types]); d_ice = np.array(["Ice" in t for t in d_types])
    return a_type, a_cat, a_move, a_ground, d_ground, d_rock, d_ice


def field_multiplier(weather: Optional[str], terrain: Optional[str], vec) -> np.ndarray:
    """(attackers, defenders) damage multipliers for one weather and terrain (main effects only)."""
    a_type, a_cat, a_move, a_ground, d_ground, d_rock, d_ice = vec
    row = np.ones(len(a_type)); mat = None
    if weather == "sun":
        row *= np.where(a_type == "Fire", 1.5, np.where((a_type == "Water") & (a_move != "hydrosteam"), 0.5, 1.0))
        row *= np.where(a_move == "hydrosteam", 1.5, 1.0)
    elif weather == "rain":
        row *= np.where(a_type == "Water", 1.5, np.where(a_type == "Fire", 0.5, 1.0))
    if terrain in ("electric", "psychic", "grassy"):
        t = {"electric": "Electric", "psychic": "Psychic", "grassy": "Grass"}[terrain]
        row *= np.where((a_type == t) & a_ground, 1.3, 1.0)
    out = np.outer(row, np.ones(len(d_ground)))
    if weather == "sand":
        out *= np.where(np.outer(a_cat == "Special", d_rock), 2 / 3, 1.0)
    elif weather == "snow":
        out *= np.where(np.outer(a_cat == "Physical", d_ice), 2 / 3, 1.0)
    if terrain == "grassy":
        quake = np.isin(a_move, ["earthquake", "bulldoze", "magnitude"])
        out *= np.where(np.outer(quake, d_ground), 0.5, 1.0)
    elif terrain == "misty":
        out *= np.where(np.outer(a_type == "Dragon", d_ground), 0.5, 1.0)
    return out.astype(np.float32)


def field_features(f, dex, M, info, keys, D, A, speed) -> Tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """The damage and speed tables redone under each game's weather and terrain (who sets what and who
    moves last decide which one is up), summarised like ``calc_features``."""
    flags = _per_mon(f, dex, speed)
    w = game_field(flags, speed, FIELD_KINDS["weather"])
    t = game_field(flags, speed, FIELD_KINDS["terrain"])
    vec = _unit_vectors(dex, keys, info)
    dmg = np.zeros(D.shape[:1] + (2, 6, 6), np.float32)
    for wi in range(-1, 4):
        for ti in range(-1, 4):
            rows = np.flatnonzero((w == wi) & (t == ti))
            if len(rows) == 0:
                continue
            mult = field_multiplier(FIELD_KINDS["weather"][wi] if wi >= 0 else None,
                                    FIELD_KINDS["terrain"][ti] if ti >= 0 else None, vec)
            dmg[rows] = pair_damage(M * mult, D[rows], A[rows])
    spd = speed.copy()
    ab = f["ability"]
    for a, kind in SPEED_ABILITY.items():
        on = (w[:, None, None] == FIELD_KINDS["weather"].index(kind)) if kind in FIELD_KINDS["weather"] \
            else (t[:, None, None] == FIELD_KINDS["terrain"].index(kind))
        spd = np.where((ab == a) & on, spd * 2, spd)
    out = calc_features(dmg, spd)
    out.columns = ["field_" + c for c in out.columns]
    keep = ["field_calc_damage_mean", "field_calc_damage_answer", "field_calc_damage_holes", "field_calc_1v1_mean",
            "field_calc_1v1_answer", "field_speed_edge"]
    return out[keep], dmg, spd


def mechanics_features(ds: Dataset, dex: dict, spreads: pd.DataFrame, work: Path, log=print,
                       f: Optional[Dict[str, np.ndarray]] = None) -> pd.DataFrame:
    work = Path(work); work.mkdir(parents=True, exist_ok=True)
    if f is None:
        f = sheet_fields(ds)
    units, D, A, keys = build_units(ds, f, dex, spreads)
    log(f"damage units: {len(units['attackers']):,} attackers x {len(units['defenders']):,} defenders")
    M, info = damage_table(units, work / f"damage_{ds.regulation}")
    spe_unit = np.array([d["spe"] if d["spe"] is not None else np.nan for d in info["defenders"]], float)
    spe_unit = np.append(spe_unit, np.nan)
    speed = spe_unit[np.where(D < 0, len(spe_unit) - 1, D)]
    speed = np.where(np.isnan(speed), np.nanmedian(speed), speed)
    dmg = pair_damage(M, D, A)
    field, dmg_field, spd_field = field_features(f, dex, M, info, keys, D, A, speed)
    out = pd.concat([calc_features(dmg, speed), rule_features(f, dex, speed), field], axis=1)
    np.save(work / f"pair_damage_field_{ds.regulation}.npy", dmg_field.astype(np.float16))
    np.save(work / f"speed_field_{ds.regulation}.npy", spd_field.astype(np.float32))
    np.save(work / f"pair_damage_{ds.regulation}.npy", dmg.astype(np.float16))
    np.save(work / f"speed_{ds.regulation}.npy", speed.astype(np.float32))
    return out
