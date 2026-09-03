"""Tests for the derived-data package (roles, cleaning, splits, BT builder)."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from vgcparse import parse_battle, iter_battles
from vgcdata.roles import classify, add_roles
from vgcdata.clean import clean_battles, assign_splits, BENIGN_RULES
from vgcdata.refdata import lookup_species, moves_table

FIXTURE = Path(__file__).parent / "fixtures" / "sample_logs.json"


def test_reference_tables_present():
    mv = moves_table()
    assert set(mv.category.dropna()) == {"Physical", "Special", "Status"}
    assert mv.set_index("move_id").loc["surgingstrikes", "category"] == "Physical"
    assert mv.set_index("move_id").loc["fakeout", "priority"] == 3
    sp = lookup_species("Urshifu-Rapid-Strike")
    assert sp["type1"] == "Fighting" and sp["type2"] == "Water" and sp["base_atk"] == 130
    assert lookup_species("Ogerpon-Wellspring-Tera")["base_species"] == "Ogerpon"
    assert lookup_species("Made-Up-Form-Of-Kyogre") is None and lookup_species("Kyogre-Primal-Foo")["species"] == "Kyogre-Primal"
    assert lookup_species("Chien-Pao")["base_species"] == "Chien-Pao"


def test_classify_roles():
    r = classify(["fakeout", "knockoff", "partingshot", "flareblitz"], "SafetyGoggles", "Intimidate")
    assert r["role"] == "physical" and r["fake_out"] and r["pivot"] and r["bulk_item"]
    r = classify(["tailwind", "bleakwindstorm", "rainDance".lower(), "protect"], "CovertCloak", "Prankster")
    assert r["role"] == "support" and r["speed_control"] and r["protect"]
    r = classify(["moonblast", "shadowball", "icywind", "protect"], "BoosterEnergy", "Protosynthesis")
    assert r["role"] == "special" and r["speed_control"] and r["weather_terrain_setter"] and r["offense_item"]
    r = classify(["closecombat", "shadowball", "protect", "swordsdance"], None, None)
    assert r["role"] == "mixed" and r["setup"]
    assert classify([], None, None)["role"] == "support"
    # fixed-damage / utility attacks do not count: Ting-Lu is physical, Foul Play Grimmsnarl is support
    assert classify(["ruination", "stompingtantrum", "throatchop", "protect"], "Leftovers", "VesselofRuin")["role"] == "physical"
    assert classify(["foulplay", "reflect", "lightscreen", "thunderwave"], "LightClay", "Prankster")["role"] == "support"


def test_add_roles_on_fixture():
    rows = []
    for bid, ts, log in iter_battles(FIXTURE, stream=False):
        rows.extend(parse_battle(bid, ts, log, keep_events=False).pokemon)
    pk = add_roles(pd.DataFrame(rows))
    assert set(pk.role) <= {"physical", "special", "mixed", "support"}
    assert (pk.species_role.str.count(":") == 1).all()
    assert pk.loc[pk.species == "Rillaboom", "role"].iloc[0] == "physical"


def _fixture_battles():
    b = [parse_battle(bid, ts, log, keep_events=False).battle for bid, ts, log in iter_battles(FIXTURE, stream=False)]
    return pd.DataFrame(b)


def test_clean_battles_rules():
    b = _fixture_battles()
    kept, rep = clean_battles(b)
    assert rep["input"] == len(b)
    assert rep["dropped_timeout"] == 1 and rep["kept"] == len(b) - 1
    # a benign extra rule is kept, a game-changing one is dropped
    b2 = b.copy()
    b2.loc[0, "nonstandard_rules"] = ["Tera Type Preview"]
    b2.loc[1, "nonstandard_rules"] = ["Inverse Mod"]
    kept2, rep2 = clean_battles(b2)
    assert rep2["dropped_nonstandard_rules"] == 1 and "Tera Type Preview" in BENIGN_RULES


def test_assign_splits_time_ordered_and_series_aware():
    n = 100
    b = pd.DataFrame({
        "battle_id": [f"x-{i}" for i in range(n)], "format_id": "f",
        "upload_ts": np.arange(n) * 100, "series_id": [None] * n,
    })
    b.loc[[97, 98], "series_id"] = "s"      # same series -> same split
    b.loc[[0, 1], "series_id"] = "t"
    s = assign_splits(b, valid_frac=0.1, test_frac=0.1)
    counts = s.split.value_counts().to_dict()
    # 98 groups (two 2-game series): 10 groups each in valid/test; the test series adds a game
    assert counts["test"] == 11 and counts["valid"] == 10 and counts["train"] == 79
    assert s.set_index("battle_id").loc[["x-97", "x-98"], "split"].nunique() == 1
    assert (s[s.split == "train"].upload_ts.max() < s[s.split == "valid"].upload_ts.min() < s[s.split == "test"].upload_ts.min())
