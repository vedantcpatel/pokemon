"""Role classification of a team-sheet Pokémon from its four moves, item and ability.

This is *derived* data, kept out of the log parser on purpose: the parser records what the
log says; this module adds an interpretation that can be revised without re-parsing.

Primary role (one label, used to split BT units into e.g. ``Incineroar:support``):

* ``physical`` – ≥2 attacking moves, all physical
* ``special``  – ≥2 attacking moves, all special
* ``mixed``    – ≥2 attacking moves of both categories
* ``support``  – ≤1 attacking move (the rest is status: redirection, speed control, screens…)

Moves the game files label Physical or Special but which say nothing about the user's own
offensive investment — fixed-damage moves (Ruination, Foul Play, Seismic Toss, Counter, …),
Defense-based Body Press, and weak stat-drop attacks run as speed control (Snarl, Icy Wind,
Electroweb, Breaking Swipe, …) and pivot attacks (U-turn, Volt Switch, Flip Turn) — are counted
as status for the role (``UTILITY_ATTACKS``).

Secondary tags (booleans, any number can be true): ``speed_control`` (Tailwind / Trick Room /
Icy Wind / Electroweb / Bleakwind Storm / Thunder Wave…), ``redirect`` (Follow Me / Rage Powder),
``pivot`` (U-turn family), ``setup`` (stat-boosting moves), ``fake_out``, ``protect``,
``weather_terrain_setter`` (ability or move), ``choice_item``, ``bulk_item`` (Assault Vest /
Sitrus / Leftovers / Rocky Helmet / Covert Cloak), ``offense_item`` (Life Orb / Booster Energy /
type gems & plates / Specs / Band).

The definitions are deliberately simple and transparent so they can be reported in the paper
and validated (see ``role_summary``).
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional

import pandas as pd

from .refdata import move_category_map, moves_table

SPEED_CONTROL = {"tailwind", "trickroom", "icywind", "electroweb", "bleakwindstorm", "thunderwave",
                 "glare", "stunspore", "scaryface", "bulldoze", "rocktomb", "nuzzle", "stringshot",
                 "chillingwater", "snarl"}
REDIRECT = {"followme", "ragepowder", "allyswitch"}
PIVOT = {"uturn", "voltswitch", "flipturn", "partingshot", "batonpass", "teleport", "chillyreception", "shedtail"}
SETUP = {"swordsdance", "nastyplot", "calmmind", "dragondance", "bulkup", "quiverdance", "agility",
         "irondefense", "curse", "shellsmash", "victorydance", "tidyup", "coil", "workup", "growth",
         "bellydrum", "tailglow", "geomancy", "clangoroussoul", "noretreat", "dragoncheer", "honeclaws"}
PROTECT = {"protect", "detect", "spikyshield", "banefulbunker", "kingsshield", "obstruct", "silktrap",
           "burningbulwark", "wideguard", "quickguard", "matblock", "craftyshield"}
WEATHER_ABILITIES = {"Drought", "Drizzle", "SandStream", "SnowWarning", "GrassySurge", "ElectricSurge",
                     "PsychicSurge", "MistySurge", "OrichalcumPulse", "HadronEngine", "Protosynthesis",
                     "QuarkDrive"}
WEATHER_MOVES = {"sunnyday", "raindance", "sandstorm", "snowscape", "chillyreception", "grassyterrain",
                 "electricterrain", "psychicterrain", "mistyterrain"}
#: "Attacks" whose damage does not depend on the user's Attack / Sp. Atk — treated as status
#: when deciding physical / special / support.
UTILITY_ATTACKS = {
    # damage independent of the user's attacking stats
    "ruination", "foulplay", "seismictoss", "nightshade", "superfang", "naturesmadness", "counter",
    "mirrorcoat", "metalburst", "comeuppance", "endeavor", "finalgambit", "bide", "painsplit",
    "bodypress",                                   # scales with Defense
    # weak attacks run for their stat-drop / speed-control effect
    "snarl", "icywind", "electroweb", "bulldoze", "rocktomb", "chillingwater", "breakingswipe",
    # pivot attacks run for the switch
    "uturn", "voltswitch", "flipturn",
}
CHOICE_ITEMS = {"ChoiceScarf", "ChoiceBand", "ChoiceSpecs"}
BULK_ITEMS = {"AssaultVest", "SitrusBerry", "Leftovers", "RockyHelmet", "CovertCloak", "SafetyGoggles",
              "ClearAmulet", "Eviolite", "MentalHerb", "LumBerry", "AguavBerry", "FigyBerry", "IapapaBerry",
              "MagoBerry", "WikiBerry"}
OFFENSE_ITEMS = {"LifeOrb", "BoosterEnergy", "ChoiceSpecs", "ChoiceBand", "ExpertBelt", "ThroatSpray",
                 "WeaknessPolicy", "FocusSash"}


def classify(move_ids: Iterable[str], item: Optional[str], ability: Optional[str],
             catmap: Optional[Dict[str, str]] = None) -> Dict[str, object]:
    """Return a dict with ``role`` and the secondary tags for one team-sheet Pokémon."""
    catmap = catmap or move_category_map()
    mids = [m for m in (list(move_ids) if move_ids is not None else []) if m]
    cats = ["Status" if m in UTILITY_ATTACKS else catmap.get(m, "Unknown") for m in mids]
    n_phys = sum(c == "Physical" for c in cats)
    n_spec = sum(c == "Special" for c in cats)
    n_status = sum(c == "Status" for c in cats)
    n_attack = n_phys + n_spec
    if n_attack <= 1:
        role = "support"
    elif n_spec == 0:
        role = "physical"
    elif n_phys == 0:
        role = "special"
    else:
        role = "mixed"
    s = set(mids)
    return {
        "role": role,
        "n_physical_moves": n_phys, "n_special_moves": n_spec, "n_status_moves": n_status,
        "speed_control": bool(s & SPEED_CONTROL), "redirect": bool(s & REDIRECT),
        "pivot": bool(s & PIVOT), "setup": bool(s & SETUP), "fake_out": "fakeout" in s,
        "protect": bool(s & PROTECT),
        "weather_terrain_setter": (ability in WEATHER_ABILITIES) or bool(s & WEATHER_MOVES),
        "choice_item": item in CHOICE_ITEMS, "bulk_item": item in BULK_ITEMS,
        "offense_item": item in OFFENSE_ITEMS,
    }


ROLE_COLUMNS = ["role", "n_physical_moves", "n_special_moves", "n_status_moves", "speed_control",
                "redirect", "pivot", "setup", "fake_out", "protect", "weather_terrain_setter",
                "choice_item", "bulk_item", "offense_item"]


def add_roles(pokemon: pd.DataFrame) -> pd.DataFrame:
    """Append the role columns to a ``pokemon`` table (needs move_ids, item, ability)."""
    catmap = move_category_map()
    recs = [classify(m, i, a, catmap) for m, i, a in zip(pokemon["move_ids"], pokemon["item"], pokemon["ability"])]
    out = pokemon.copy()
    for c in ROLE_COLUMNS:
        out[c] = [r[c] for r in recs]
    out["species_role"] = out["species"] + ":" + out["role"]
    return out


def role_summary(pokemon_with_roles: pd.DataFrame, min_n: int = 200) -> pd.DataFrame:
    """Per species: share of each primary role — for validating the labels by eye."""
    t = (pokemon_with_roles.groupby(["species", "role"]).size().unstack(fill_value=0))
    t["n"] = t.sum(axis=1)
    t = t[t.n >= min_n]
    for c in ("physical", "special", "mixed", "support"):
        if c in t:
            t[c] = (t[c] / t.n).round(3)
    return t.sort_values("n", ascending=False)
