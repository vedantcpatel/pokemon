"""Unit tests for vgcparse on a handful of real battles (shared/tests/fixtures/sample_logs.json).

Run with ``pytest`` from the repo root.
"""

import json
from pathlib import Path

import pytest

from vgcparse import parse_battle, parse_line, parse_showteam, iter_battles
from vgcparse.protocol import parse_hp, parse_details, split_ident, to_id
from vgcparse.teamsheet import base_species

FIXTURE = Path(__file__).parent / "fixtures" / "sample_logs.json"


@pytest.fixture(scope="module")
def battles():
    return {bid: parse_battle(bid, ts, log) for bid, ts, log in iter_battles(FIXTURE, stream=False)}


# ---------------------------------------------------------------- protocol ---

def test_parse_line_kwargs():
    ln = parse_line("|move|p1a: Flutter Mane|Dazzling Gleam|p2a: Glimmora|[spread] p2a,p2b")
    assert ln.tag == "move"
    assert ln.args == ["p1a: Flutter Mane", "Dazzling Gleam", "p2a: Glimmora"]
    assert ln.kwargs == {"spread": "p2a,p2b"}
    ln = parse_line("|-damage|p1b: Chien-Pao|82/100 psn|[from] psn")
    assert ln.kwargs == {"from": "psn"}
    ln = parse_line("|-miss|p2b: Iron Bundle|p1b: Chien-Pao")
    assert ln.args == ["p2b: Iron Bundle", "p1b: Chien-Pao"]
    assert parse_line("camala64 has agreed to open team sheets.") is None
    assert parse_line("|").tag == ""


def test_parse_hp():
    assert parse_hp("82/100") == (82.0, None, False)
    assert parse_hp("71/100 psn") == (71.0, "psn", False)
    assert parse_hp("0 fnt") == (0.0, "fnt", True)
    assert parse_hp("187/187")[0] == 100.0


def test_parse_details_and_ident():
    d = parse_details("Tornadus, L50, M, shiny")
    assert d == {"species": "Tornadus", "level": 50, "gender": "M", "shiny": True}
    assert parse_details("Chien-Pao, L50")["gender"] is None
    assert split_ident("p1a: Flutter Mane") == ("p1", "a", "Flutter Mane")
    assert split_ident("p2: LostCause239") == ("p2", "", "LostCause239")
    assert to_id("Urshifu-Rapid-Strike") == "urshifurapidstrike"


def test_base_species():
    assert base_species("Urshifu-Rapid-Strike") == "Urshifu"
    assert base_species("Chien-Pao") == "Chien-Pao"
    assert base_species("Ogerpon-Wellspring-Tera") == "Ogerpon"
    assert base_species("Iron Bundle") == "Iron Bundle"


# ---------------------------------------------------------------- team sheet ---

def test_parse_showteam():
    packed = ("Arcanine-Hisui||ChoiceBand|Intimidate|RockSlide,FlareBlitz,ExtremeSpeed,TeraBlast|||F|||50|,,,,,Fairy]"
              "Urshifu-Rapid-Strike||MysticWater|UnseenFist|SurgingStrikes,CloseCombat,Taunt,Protect|||F|||50|,,,,,Water")
    team = parse_showteam(packed)
    assert [m.species for m in team] == ["Arcanine-Hisui", "Urshifu-Rapid-Strike"]
    assert team[0].item == "ChoiceBand" and team[0].ability == "Intimidate"
    assert team[0].moves == ["RockSlide", "FlareBlitz", "ExtremeSpeed", "TeraBlast"]
    assert team[0].tera_type == "Fairy" and team[0].gender == "F" and team[0].level == 50
    assert team[0].nature is None and team[0].evs is None and team[0].ivs is None
    assert team[1].base_species == "Urshifu"
    assert team[1].move_ids == ["surgingstrikes", "closecombat", "taunt", "protect"]


# ---------------------------------------------------------------- whole battles ---

def test_every_fixture_has_two_full_teams(battles):
    for bid, pb in battles.items():
        assert len(pb.pokemon) == 12, bid
        assert len(pb.players) == 2
        assert pb.battle["has_showteam_p1"] and pb.battle["has_showteam_p2"]
        assert pb.battle["n_turns"] >= 1
        assert pb.battle["winner_side"] in ("p1", "p2")
        assert pb.battle["n_warnings"] == 0, pb.warnings
        # brought <= 4 per side, leads == 2 per side
        for s in ("p1", "p2"):
            mons = [m for m in pb.pokemon if m["side"] == s]
            assert 1 <= sum(m["brought"] for m in mons) <= 4
            assert sum(m["lead"] for m in mons) == 2
            assert all(m["level"] == 50 for m in mons)


def test_ko_battle_details(battles):
    pb = battles["gen9vgc2023regd-2331452298"]
    b = pb.battle
    assert b["format_name"] == "[Gen 9] VGC 2023 Reg D"
    assert b["rated_kind"] == "tournament"
    assert b["result_type"] == "ko"
    assert b["winner_name"] == "camala64" and b["winner_side"] == "p1"
    assert b["n_turns"] == 6 and b["duration_s"] == 302
    assert b["ots_agreed_p1"] and b["ots_agreed_p2"]
    p1 = {m["species"]: m for m in pb.pokemon if m["side"] == "p1"}
    assert p1["Flutter Mane"]["lead"] and p1["Tornadus"]["lead"]
    assert p1["Flutter Mane"]["terastallized"] and p1["Flutter Mane"]["tera_type_used"] == "Fairy"
    assert p1["Flutter Mane"]["tera_type"] == "Fairy"      # sheet agrees with what was used
    assert p1["Rillaboom"]["kos"] == 2 and p1["Rillaboom"]["damage_dealt"] == 170.0
    assert p1["Rillaboom"]["moves_used"] == ["woodhammer"]
    assert p1["Arcanine-Hisui"]["brought"] is False and p1["Arcanine-Hisui"]["nickname"] is None
    assert p1["Urshifu-Rapid-Strike"]["preview_species"] == "Urshifu-*"
    # moves table: first action of turn 1 is Chi-Yu's Protect (priority +4)
    t1 = [m for m in pb.moves if m["turn"] == 1]
    assert t1[0]["move"] == "Protect" and t1[0]["priority"] == 4 and t1[0]["order_in_turn"] == 1
    gleam = t1[1]
    assert gleam["move"] == "Dazzling Gleam" and gleam["protected_against"] == 1 and gleam["damage_dealt"] == 18.0
    assert t1[3]["ko"] == 1 and t1[3]["supereffective"] == 1
    # turn snapshots
    assert [t["turn"] for t in pb.turns] == [1, 2, 3, 4, 5, 6]
    assert pb.turns[2]["p1a_status"] == "psn" and pb.turns[2]["p1a_tera"] == "Fairy"
    assert pb.turns[4]["terrain"] == "grassyterrain"
    assert pb.turns[3]["p1_side_conditions"] == ["toxicspikes"]


def test_forfeit_and_timeout(battles):
    kinds = {pb.battle["result_type"] for pb in battles.values()}
    assert {"ko", "forfeit", "timeout"} <= kinds
    for pb in battles.values():
        if pb.battle["result_type"] in ("forfeit", "timeout"):
            loser = "p2" if pb.battle["winner_side"] == "p1" else "p1"
            pl = [p for p in pb.players if p["side"] == loser][0]
            assert pl["forfeited"] or pl["timed_out"]
            assert pb.battle["forfeit_by"] == pl["name"]


def test_rated_ladder_and_nicknames(battles):
    pb = battles["gen9vgc2026regi-2565917660"]
    assert pb.battle["rated_kind"] == "ladder"
    for p in pb.players:
        assert p["rating_before"] is not None and p["rating_after"] is not None
        assert (p["rating_delta"] > 0) == p["won"]
    assert any(m["has_nickname"] for m in pb.pokemon)


def test_bo3_series_and_pivot(battles):
    pb = battles["gen9vgc2025regjbo3-2413663453"]
    assert pb.battle["is_bo3_format"]
    assert pb.battle["series_id"] == "game-bestof3-gen9vgc2025regjbo3-2413660843"
    assert pb.battle["series_length"] == 3 and pb.battle["game_number"] == 3
    piv = [s for s in pb.switches if s["is_pivot"]]
    assert piv and piv[0]["reason"] == "pivot:uturn"
    assert sum(1 for s in pb.switches if s["is_lead"]) == 4


def test_damage_bookkeeping_consistent(battles):
    """Direct damage dealt by a side equals direct damage taken by the other side."""
    for bid, pb in battles.items():
        for s, o in (("p1", "p2"), ("p2", "p1")):
            dealt = sum(m["damage_dealt"] for m in pb.pokemon if m["side"] == s)
            taken = sum(m["damage_taken_direct"] for m in pb.pokemon if m["side"] == o)
            # self-hits / ally hits (spread moves, confusion) make these differ slightly
            assert abs(dealt - taken) <= 100.0 + 1e-6, (bid, s, dealt, taken)
        assert sum(m["damage_dealt"] for m in pb.moves) == pytest.approx(
            sum(m["damage_dealt"] for m in pb.pokemon))


def test_events_table_optional():
    bid, ts, log = next(iter_battles(FIXTURE, stream=False))
    assert parse_battle(bid, ts, log, keep_events=False).events == []
    ev = parse_battle(bid, ts, log).events
    assert ev and {"battle_id", "turn", "seq", "tag", "a0"} <= set(ev[0])
