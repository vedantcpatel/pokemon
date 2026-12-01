"""Shared inclusion / exclusion rules and split assignment, so the BT and NN projects
analyse the same games.

    from vgcdata.clean import clean_battles, assign_splits
    b = load_table("battles"); b, report = clean_battles(b)
    b = assign_splits(b)          # adds 'split' in {train, valid, test} by upload time, series-aware

Rules (each is a column in the report so the paper can quote the counts):
* drop games with non-standard tournament rules (Inverse Mod, Scalemons, Terastal Clause, …)
* drop ties and timeouts (loss due to inactivity is not a strategic outcome)
* drop games whose winner could not be matched to a player
* keep forfeits (23 % of games) — flagged in ``result_type`` for sensitivity analyses
* optional: minimum Elo for both players (``min_rating``), rated ladder games only (``ladder_only``)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

#: Extra rules that do not change what a team can be (shown tera types, banned evasion / sleep /
#: OHKO moves, timer mods).  Games with any *other* extra rule (Inverse Mod, Scalemons Mod,
#: Terastal Clause, 1 Ability Clause, No Switching, ...) are a different game and are dropped.
BENIGN_RULES = {"Tera Type Preview", "HP Percentage Mod", "Endless Battle Clause", "Evasion Moves Clause",
                "Sleep Moves Clause", "OHKO Clause", "Mega Rayquaza Clause", "Cancel Mod", "Evasion Clause",
                "Evasion Abilities Clause", "Evasion Items Clause", "Sleep Clause Mod", "Accuracy Moves Clause"}


def clean_battles(battles: pd.DataFrame, players: Optional[pd.DataFrame] = None,
                  min_rating: Optional[int] = None, ladder_only: bool = False,
                  drop_forfeits: bool = False) -> Tuple[pd.DataFrame, Dict[str, int]]:
    b = battles.copy()
    report: Dict[str, int] = {"input": len(b)}
    def _bad_rules(x) -> bool:
        if x is None or isinstance(x, float):
            return False
        return any(r not in BENIGN_RULES for r in list(x))
    m = ~b["nonstandard_rules"].map(_bad_rules)
    report["dropped_nonstandard_rules"] = int((~m).sum()); b = b[m]
    m = ~b["tie"].astype(bool)
    report["dropped_tie"] = int((~m).sum()); b = b[m]
    m = b["result_type"] != "timeout"
    report["dropped_timeout"] = int((~m).sum()); b = b[m]
    m = b["winner_side"].isin(["p1", "p2"])
    report["dropped_no_winner"] = int((~m).sum()); b = b[m]
    if drop_forfeits:
        m = b["result_type"] != "forfeit"
        report["dropped_forfeit"] = int((~m).sum()); b = b[m]
    if ladder_only:
        m = b["rated_kind"] == "ladder"
        report["dropped_not_ladder"] = int((~m).sum()); b = b[m]
    if min_rating is not None:
        if players is None:
            raise ValueError("players table needed for min_rating")
        r = players.pivot(index="battle_id", columns="side", values="rating_before")
        ok = r[(r["p1"] >= min_rating) & (r["p2"] >= min_rating)].index
        m = b["battle_id"].isin(ok)
        report["dropped_below_min_rating"] = int((~m).sum()); b = b[m]
    report["kept"] = len(b)
    return b.reset_index(drop=True), report


def assign_splits(battles: pd.DataFrame, valid_frac: float = 0.1, test_frac: float = 0.1,
                  by: str = "upload_ts") -> pd.DataFrame:
    """Time-ordered split: the earliest games are train, the latest are test, computed per
    format.  Games of the same Bo3 series always share a split (the series is placed by its
    first game's time)."""
    b = battles.copy()
    key = b["series_id"].fillna(b["battle_id"])
    first_ts = b.groupby(key)[by].transform("min")
    b["_group"] = key
    b["_t"] = first_ts
    out = []
    for fmt, g in b.groupby("format_id"):
        groups = g.drop_duplicates("_group").sort_values("_t")
        n = len(groups)
        n_test = int(round(n * test_frac)); n_valid = int(round(n * valid_frac))
        lab = np.array(["train"] * n, dtype=object)
        if n_valid:
            lab[n - n_test - n_valid: n - n_test] = "valid"
        if n_test:
            lab[n - n_test:] = "test"
        split_map = dict(zip(groups["_group"], lab))
        gg = g.copy(); gg["split"] = gg["_group"].map(split_map)
        out.append(gg)
    b = pd.concat(out).drop(columns=["_group", "_t"])
    return b.sort_values(["format_id", by]).reset_index(drop=True)
