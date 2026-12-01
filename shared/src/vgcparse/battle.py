"""Parse one Showdown battle log into flat, table-ready records.

Everything the log states directly is *observed*; a few fields are *derived*
(marked in the field comments below).  Nothing here uses outside knowledge of
the game except a small table of move priorities (``MOVE_PRIORITY``) and the
list of pivot moves (``PIVOT_MOVES``), both used only to annotate rows.

The public entry point is :func:`parse_battle`.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .protocol import Line, parse_line, split_ident, parse_details, parse_hp, to_id
from .teamsheet import TeamMember, parse_showteam, base_species

# --------------------------------------------------------------------------- #
# Small static tables (annotation only)
# --------------------------------------------------------------------------- #

#: Moves that switch the user out on success (used to label pivot switches).
PIVOT_MOVES = {
    "uturn", "voltswitch", "flipturn", "partingshot", "batonpass", "teleport",
    "chillyreception", "shedtail",
}

#: Protect-family moves (counted as "protect usage").
PROTECT_MOVES = {
    "protect", "detect", "spikyshield", "banefulbunker", "kingsshield",
    "obstruct", "silktrap", "burningbulwark", "wideguard", "quickguard",
    "matblock", "craftyshield", "maxguard",
}

#: Redirection moves.
REDIRECT_MOVES = {"followme", "ragepowder", "allyswitch", "spotlight"}

#: Base priority of common moves (Gen 9).  Anything not listed is 0.  Ability
#: modifiers (Prankster, Gale Wings, Triage) are NOT applied here.
MOVE_PRIORITY = {
    "helpinghand": 5,
    "protect": 4, "detect": 4, "spikyshield": 4, "banefulbunker": 4, "kingsshield": 4,
    "obstruct": 4, "silktrap": 4, "burningbulwark": 4, "endure": 4, "maxguard": 4,
    "fakeout": 3, "quickguard": 3, "wideguard": 3, "craftyshield": 3, "upperhand": 3,
    "extremespeed": 2, "feint": 2, "followme": 2, "ragepowder": 2, "allyswitch": 2,
    "firstimpression": 2, "spotlight": 3, "matblock": 0,
    "suckerpunch": 1, "aquajet": 1, "bulletpunch": 1, "iceshard": 1, "shadowsneak": 1,
    "quickattack": 1, "machpunch": 1, "accelerock": 1, "jetpunch": 1, "vacuumwave": 1,
    "watershuriken": 1, "babydolleyes": 1, "thunderclap": 1, "grassyglide": 0,
    "iondeluge": 1, "powdersnow": 0, "bide": 1,
    "vitalthrow": -1, "focuspunch": -3, "beakblast": -3, "shelltrap": -3,
    "avalanche": -4, "revenge": -4, "counter": -5, "mirrorcoat": -5,
    "roar": -6, "whirlwind": -6, "dragontail": -6, "circlethrow": -6, "teleport": -6,
    "trickroom": -7,
}

#: Reasons in |cant| lines that Showdown emits.
CANT_REASONS_NOTE = "flinch, par, slp, frz, recharge, Taunt, Disable, Encore, Imprison, Gravity, ..."

_STD_RULES = {"Species Clause", "Item Clause"}

_BESTOF_RE = re.compile(r'href="/game-bestof(\d)-([a-z0-9]+)-(\d+)"')
_GAMENO_RE = re.compile(r"Game (\d+)")
_NEXT_RE = re.compile(r'href="/battle-([a-z0-9]+-\d+)"')
_RATING_RE = re.compile(r"^(.*)'s rating: (\d+) &rarr; <strong>(\d+)</strong>")
_OTS_RE = re.compile(r"^(.*) has agreed to open team sheets\.$")


# --------------------------------------------------------------------------- #
# Runtime state objects
# --------------------------------------------------------------------------- #


@dataclass
class MonState:
    side: str
    member: TeamMember
    preview_species: Optional[str] = None
    nickname: Optional[str] = None
    current_species: Optional[str] = None       # updated by detailschange
    forms: List[Tuple[str, int]] = field(default_factory=list)
    shiny_seen: Optional[bool] = None
    gender_seen: Optional[str] = None
    level_seen: Optional[int] = None
    brought: bool = False
    brought_order: Optional[int] = None
    lead: bool = False
    hp: float = 100.0
    status: Optional[str] = None
    fainted: bool = False
    faint_turn: Optional[int] = None
    tera_type_used: Optional[str] = None
    tera_turn: Optional[int] = None
    turns_active: int = 0
    switch_ins: int = 0
    switch_outs: int = 0
    moves_used: Counter = field(default_factory=Counter)
    moves_called: Counter = field(default_factory=Counter)
    n_move_attempts: int = 0
    n_cant: int = 0
    protects: int = 0
    protects_succeeded: int = 0
    redirects: int = 0
    damage_dealt: float = 0.0          # direct damage (pct of target HP) from this mon's moves
    damage_taken_direct: float = 0.0
    damage_taken_indirect: float = 0.0
    healing_received: float = 0.0
    kos: int = 0
    crits_landed: int = 0
    crits_taken: int = 0
    boosts: Dict[str, int] = field(default_factory=dict)
    n_boosts: int = 0
    n_unboosts: int = 0
    statuses_received: List[str] = field(default_factory=list)
    item_ended: Optional[str] = None
    item_ended_turn: Optional[int] = None
    item_changed_to: Optional[str] = None
    ability_activations: int = 0
    ability_seen: Optional[str] = None
    paradox_boost_stat: Optional[str] = None
    volatiles: List[str] = field(default_factory=list)  # -start effects received (distinct)
    last_damage_from_row: Optional[int] = None


@dataclass
class MoveRow:
    seq: int
    turn: int
    side: str
    slot: str
    attacker: Optional[MonState]
    move: Optional[str]
    move_id: Optional[str]
    target_ident: Optional[str]
    order_in_turn: int
    row: Dict[str, object]


@dataclass
class ParsedBattle:
    battle: Dict[str, object]
    players: List[Dict[str, object]]
    pokemon: List[Dict[str, object]]
    moves: List[Dict[str, object]]
    switches: List[Dict[str, object]]
    turns: List[Dict[str, object]]
    events: List[Dict[str, object]]
    warnings: List[str]


# --------------------------------------------------------------------------- #
# Member resolution
# --------------------------------------------------------------------------- #


def _match_member(states: List[MonState], species: str) -> Optional[MonState]:
    """Find the team member whose sheet species corresponds to ``species`` seen in a
    |switch|/|drag| details field.  Exact species first, then base species (the
    scraper guarantees base species are unique within a team), then prefix."""
    sid = to_id(species)
    for st in states:
        if to_id(st.member.species) == sid:
            return st
    bs = to_id(base_species(species))
    cands = [st for st in states if to_id(st.member.base_species) == bs]
    if len(cands) == 1:
        return cands[0]
    if len(cands) > 1:
        # prefer one not yet seen (no nickname assigned)
        unseen = [c for c in cands if c.nickname is None]
        if len(unseen) == 1:
            return unseen[0]
        return cands[0]
    for st in states:
        a, b = to_id(st.member.species), sid
        if a.startswith(b) or b.startswith(a):
            return st
    return None


# --------------------------------------------------------------------------- #
# Main parser
# --------------------------------------------------------------------------- #


def parse_battle(battle_id: str, upload_ts: Optional[int], log: str,
                 keep_events: bool = True) -> ParsedBattle:
    """Parse a single battle.  Never raises on malformed content; problems are
    appended to ``ParsedBattle.warnings`` and the affected fields left ``None``."""
    warnings: List[str] = []
    lines = log.split("\n")

    # ---- battle-level accumulators ------------------------------------------------
    fmt_id = battle_id.rsplit("-", 1)[0]
    b: Dict[str, object] = {
        "battle_id": battle_id,
        "format_id": fmt_id,
        "format_name": None,          # |tier|
        "is_bo3_format": fmt_id.endswith("bo3"),
        "series_id": None,            # from |uhtml|bestof| (game-bestof3-<fmt>-<id>)
        "series_length": None,        # 3 for best-of-3
        "game_number": None,          # "Game N" of the series
        "next_battle_id": None,       # from |uhtml|next|
        "gen": None,
        "gametype": None,
        "rated_kind": "unrated",      # 'ladder' (|rated| empty), 'tournament', 'unrated'
        "rules": [],                  # all |rule| names
        "nonstandard_rules": [],      # rules other than Species/Item clause (derived)
        "teamsize": None,
        "n_to_bring": None,           # |teampreview|N
        "timer_on": False,
        "ots_agreed_p1": False,
        "ots_agreed_p2": False,
        "upload_ts": upload_ts,
        "start_ts": None,             # first |t:|
        "battle_start_ts": None,      # |t:| right before |start| (after team preview)
        "end_ts": None,               # last |t:|
        "duration_s": None,
        "preview_duration_s": None,   # battle_start_ts - start_ts
        "n_turns": 0,
        "winner_side": None,          # 'p1' / 'p2' / None (tie)
        "winner_name": None,
        "tie": False,
        "result_type": "ko",          # ko / forfeit / timeout / tie / unknown (derived)
        "forfeit_by": None,
        "p1_alive_end": None,
        "p2_alive_end": None,
        "p1_brought": 0,              # Pokémon actually seen on the field (revealed)
        "p2_brought": 0,
        "p1_selected": None,          # number chosen at preview when the log states it (|teamsize| after preview, 2025+)
        "p2_selected": None,
        "n_lines": len(lines),
        "n_chat_lines": 0,
        "has_showteam_p1": False,
        "has_showteam_p2": False,
        "n_warnings": 0,
    }
    players: Dict[str, Dict[str, object]] = {
        s: {
            "battle_id": battle_id, "side": s, "name": None, "avatar": None,
            "rating_before": None, "rating_after": None, "rating_delta": None,
            "won": None, "n_brought": 0, "n_fainted": 0, "n_alive_end": None,
            "preview_order": [], "lead_slots": [], "brought_slots": [],
            "n_chat_lines": 0, "n_switch_actions": 0, "n_move_actions": 0,
            "n_protects": 0, "n_terastallized": 0, "tera_turn": None,
            "total_damage_dealt": 0.0, "total_damage_taken": 0.0, "kos": 0,
            "forfeited": False, "timed_out": False,
        }
        for s in ("p1", "p2")
    }
    preview: Dict[str, List[Dict[str, object]]] = {"p1": [], "p2": []}
    states: Dict[str, List[MonState]] = {"p1": [], "p2": []}
    nick_map: Dict[Tuple[str, str], MonState] = {}
    active: Dict[str, Dict[str, Optional[MonState]]] = {"p1": {}, "p2": {}}
    last_fainted_slot: Dict[str, Dict[str, MonState]] = {"p1": {}, "p2": {}}

    field_state = {"weather": None, "terrain": None, "pseudo": set()}
    side_conds: Dict[str, set] = {"p1": set(), "p2": set()}

    moves_rows: List[Dict[str, object]] = []
    switch_rows: List[Dict[str, object]] = []
    turn_rows: List[Dict[str, object]] = []
    events: List[Dict[str, object]] = []

    turn = 0
    seq = 0
    order_in_turn = 0
    ctx: Optional[MoveRow] = None
    last_ts: Optional[int] = None
    turn_ts: Dict[int, int] = {}
    started = False
    brought_counter = {"p1": 0, "p2": 0}
    first_ts_seen = None

    def resolve(ident: str) -> Tuple[Optional[str], Optional[str], Optional[MonState]]:
        side, slot, nick = split_ident(ident)
        if side is None:
            return None, None, None
        st = nick_map.get((side, nick))
        return side, slot, st

    def snapshot_turn(n: int) -> None:
        row: Dict[str, object] = {
            "battle_id": battle_id, "turn": n,
            "turn_ts": None,
            "weather": field_state["weather"], "terrain": field_state["terrain"],
            "trick_room": "trickroom" in field_state["pseudo"],
            "gravity": "gravity" in field_state["pseudo"],
            "pseudo_weather": sorted(field_state["pseudo"]),
        }
        for s in ("p1", "p2"):
            row[f"{s}_side_conditions"] = sorted(side_conds[s])
            row[f"{s}_tailwind"] = "tailwind" in side_conds[s]
            alive = [st for st in states[s] if st.brought and not st.fainted]
            row[f"{s}_alive"] = len(alive)
            row[f"{s}_unrevealed"] = sum(1 for st in states[s] if not st.brought)
            for slot in ("a", "b"):
                st = active[s].get(slot)
                row[f"{s}{slot}_slot"] = st.member.slot if st else None
                row[f"{s}{slot}_species"] = (st.current_species or st.member.species) if st else None
                row[f"{s}{slot}_hp"] = st.hp if st else None
                row[f"{s}{slot}_status"] = st.status if st else None
                row[f"{s}{slot}_tera"] = st.tera_type_used if st else None
                row[f"{s}{slot}_boosts"] = json.dumps(st.boosts) if st and st.boosts else None
                if st:
                    st.turns_active += 1
        turn_rows.append(row)

    def do_switch(tagname: str, ln: Line) -> None:
        nonlocal ctx
        ident = ln.arg(0) or ""
        side, slot, nick = split_ident(ident)
        if side not in ("p1", "p2"):
            warnings.append(f"{tagname}: bad ident {ident!r}")
            return
        det = parse_details(ln.arg(1) or "")
        st = nick_map.get((side, nick))
        if st is None:
            st = _match_member(states[side], str(det["species"]))
            if st is None:
                warnings.append(f"{tagname}: cannot match {det['species']!r} to sheet for {side}")
                return
            if st.nickname is not None and st.nickname != nick:
                warnings.append(f"{tagname}: member {st.member.species} already nicknamed {st.nickname!r}, now {nick!r}")
            st.nickname = nick
            nick_map[(side, nick)] = st
        # outgoing
        out_st = active[side].get(slot)
        reason = tagname
        if turn == 0 and out_st is None and not ln.kwargs.get("from"):
            reason = "lead"
        elif tagname == "switch":
            if out_st is None and slot in last_fainted_slot[side]:
                reason = "replace_fainted"
            elif ln.kwargs.get("from"):
                src = ln.kwargs["from"]
                sid = to_id(src.split(":", 1)[-1])
                if sid in PIVOT_MOVES:
                    reason = f"pivot:{sid}"
                elif sid in ("ejectbutton", "ejectpack"):
                    reason = f"eject:{sid}"
                else:
                    reason = f"from:{sid}"
            elif ctx is not None and ctx.turn == turn and ctx.attacker is out_st and ctx.move_id in PIVOT_MOVES:
                reason = f"pivot:{ctx.move_id}"
            elif out_st is not None and out_st.item_ended in ("Eject Button", "Eject Pack") and out_st.item_ended_turn == turn:
                reason = f"eject:{to_id(out_st.item_ended)}"
        if out_st is not None and out_st is not st:
            out_st.switch_outs += 1
        hp, status, fnt = parse_hp(ln.arg(2) or "")
        if not st.brought:
            st.brought = True
            brought_counter[side] += 1
            st.brought_order = brought_counter[side]
            if reason == "lead":
                st.lead = True
        st.switch_ins += 1
        st.current_species = str(det["species"])
        st.shiny_seen = bool(det["shiny"])
        st.gender_seen = det["gender"]  # type: ignore[assignment]
        st.level_seen = int(det["level"])  # type: ignore[arg-type]
        if hp is not None:
            st.hp = hp
        st.status = status if status not in (None, "fnt") else st.status
        st.boosts = {}
        st.volatiles = st.volatiles  # volatiles reset on switch, but keep history list
        active[side][slot] = st
        last_fainted_slot[side].pop(slot, None)
        players[side]["n_switch_actions"] += 1 if reason not in ("lead", "replace_fainted", "drag") else 0
        switch_rows.append({
            "battle_id": battle_id, "turn": turn, "seq": seq, "side": side, "slot": slot,
            "member_slot": st.member.slot, "species": st.current_species,
            "nickname": nick, "reason": reason,
            "out_member_slot": out_st.member.slot if out_st else None,
            "out_species": (out_st.current_species or out_st.member.species) if out_st else None,
            "hp_on_entry": hp, "status_on_entry": st.status,
            "is_lead": reason == "lead", "is_drag": tagname == "drag",
            "is_pivot": reason.startswith("pivot") or reason.startswith("eject"),
        })

    # ------------------------------------------------------------------------------ #
    for raw in lines:
        ln = parse_line(raw)
        if ln is None:
            m = _OTS_RE.match(raw)
            if m:
                name = m.group(1)
                for s in ("p1", "p2"):
                    if players[s]["name"] == name:
                        b[f"ots_agreed_{s}"] = True
            continue
        seq += 1
        tag = ln.tag
        if keep_events and tag not in ("j", "l", "n", "c", "html", "raw", "badge", "inactive", "inactiveoff", "uhtmlchange", ""):
            a = ln.args
            events.append({
                "battle_id": battle_id, "turn": turn, "seq": seq, "tag": tag,
                "a0": a[0] if len(a) > 0 else None,
                "a1": a[1] if len(a) > 1 else None,
                "a2": a[2] if len(a) > 2 else None,
                "a3": a[3] if len(a) > 3 else None,
                "extra_args": json.dumps(a[4:]) if len(a) > 4 else None,
                "kwargs": json.dumps(ln.kwargs) if ln.kwargs else None,
            })

        # ---------------- header / meta ----------------
        if tag == "player":
            side = ln.arg(0)
            name = ln.arg(1)
            if side in players and name:
                if players[side]["name"] is None:
                    players[side]["name"] = name
                    players[side]["avatar"] = ln.arg(2)
                    r = ln.arg(3)
                    if r and r.isdigit():
                        players[side]["rating_before"] = int(r)
        elif tag == "tier":
            b["format_name"] = ln.arg(0)
        elif tag == "gen":
            b["gen"] = int(ln.arg(0)) if (ln.arg(0) or "").isdigit() else ln.arg(0)
        elif tag == "gametype":
            b["gametype"] = ln.arg(0)
        elif tag == "rated":
            msg = ln.arg(0) or ""
            b["rated_kind"] = "tournament" if "Tournament" in msg else ("ladder" if msg == "" else msg)
        elif tag == "rule":
            name = (ln.arg(0) or "").split(":")[0].strip()
            b["rules"].append(name)
            if name not in _STD_RULES:
                b["nonstandard_rules"].append(name)
        elif tag == "teamsize":
            side, n = ln.arg(0), ln.arg(1)
            n = int(n) if (n or "").isdigit() else None
            if b["n_to_bring"] is None:
                b["teamsize"] = n                       # before preview: team size (6)
            elif side in ("p1", "p2"):
                b[f"{side}_selected"] = n               # after preview (2025+ logs): number actually chosen
        elif tag == "teampreview":
            b["n_to_bring"] = int(ln.arg(0)) if (ln.arg(0) or "").isdigit() else None
        elif tag == "clearpoke":
            preview = {"p1": [], "p2": []}
        elif tag == "poke":
            side = ln.arg(0)
            if side in preview:
                det = parse_details(ln.arg(1) or "")
                det["item_flag"] = ln.arg(2) or None
                preview[side].append(det)
        elif tag == "showteam":
            side = ln.arg(0)
            packed = "|".join(ln.args[1:])
            # kwargs would have swallowed nothing here: packed fields never start with '['
            if side in states and not states[side]:
                try:
                    members = parse_showteam(packed)
                except Exception as e:  # pragma: no cover
                    warnings.append(f"showteam {side}: {e}")
                    members = []
                states[side] = [MonState(side=side, member=m) for m in members]
                b[f"has_showteam_{side}"] = True
        elif tag == "uhtml":
            kind, html = ln.arg(0) or "", ln.arg(1) or ""
            if kind == "bestof":
                m = _BESTOF_RE.search(html)
                if m:
                    b["series_id"] = f"game-bestof{m.group(1)}-{m.group(2)}-{m.group(3)}"
                    b["series_length"] = int(m.group(1))
                g = _GAMENO_RE.search(html)
                if g:
                    b["game_number"] = int(g.group(1))
            elif kind == "next":
                m = _NEXT_RE.search(html)
                if m:
                    b["next_battle_id"] = m.group(1)
        elif tag == "t:":
            ts = int(ln.arg(0)) if (ln.arg(0) or "").isdigit() else None
            if ts is not None:
                if first_ts_seen is None:
                    first_ts_seen = ts
                last_ts = ts
        elif tag == "inactive":
            if "Battle timer is ON" in (ln.arg(0) or ""):
                b["timer_on"] = True
        elif tag == "c":
            b["n_chat_lines"] += 1
            who = (ln.arg(0) or "").lstrip("☆‽+%@#&~ ")
            for s in ("p1", "p2"):
                if players[s]["name"] == who:
                    players[s]["n_chat_lines"] += 1
        elif tag == "raw":
            m = _RATING_RE.match(ln.arg(0) or "")
            if m:
                for s in ("p1", "p2"):
                    if players[s]["name"] == m.group(1):
                        players[s]["rating_after"] = int(m.group(3))
                        if players[s]["rating_before"] is None:
                            players[s]["rating_before"] = int(m.group(2))
        elif tag == "start":
            started = True
            b["battle_start_ts"] = last_ts
            # attach preview species to sheet members (same order as showteam; verified by species)
            for s in ("p1", "p2"):
                for i, det in enumerate(preview[s]):
                    if i < len(states[s]):
                        states[s][i].preview_species = str(det["species"])
                        pv = to_id(str(det["species"]).replace("-*", ""))
                        sh = to_id(states[s][i].member.species)
                        if not (sh.startswith(pv) or pv.startswith(sh)):
                            warnings.append(f"preview/showteam order mismatch {s} #{i+1}: {det['species']} vs {states[s][i].member.species}")
                players[s]["preview_order"] = [str(d["species"]) for d in preview[s]]
            if not states["p1"] or not states["p2"]:
                warnings.append("missing showteam for a side")
        elif tag == "turn":
            turn = int(ln.arg(0)) if (ln.arg(0) or "").isdigit() else turn + 1
            order_in_turn = 0
            ctx = None
            snapshot_turn(turn)
            if last_ts is not None:
                turn_ts[turn] = last_ts

        # ---------------- switches ----------------
        elif tag in ("switch", "drag", "replace"):
            do_switch(tag, ln)
        elif tag == "swap":
            side, slot, st = resolve(ln.arg(0) or "")
            if side and st is not None:
                pos = ln.arg(1)
                slots = ["a", "b", "c", "d"]
                if pos is not None and pos.isdigit():
                    other = slots[int(pos)]
                    a_st, b_st = active[side].get(slot), active[side].get(other)
                    active[side][slot], active[side][other] = b_st, a_st
        elif tag == "detailschange" or tag == "-formechange":
            side, slot, st = resolve(ln.arg(0) or "")
            if st is not None:
                det = parse_details(ln.arg(1) or "")
                st.current_species = str(det["species"])
                st.forms.append((st.current_species, turn))

        # ---------------- actions ----------------
        elif tag == "move":
            side, slot, st = resolve(ln.arg(0) or "")
            move = ln.arg(1)
            mid = to_id(move or "")
            target = ln.arg(2) or None
            order_in_turn += 1
            row: Dict[str, object] = {
                "battle_id": battle_id, "turn": turn, "seq": seq, "order_in_turn": order_in_turn,
                "side": side, "slot": slot, "member_slot": st.member.slot if st else None,
                "species": (st.current_species or st.member.species) if st else None,
                "move": move, "move_id": mid, "priority": MOVE_PRIORITY.get(mid, 0),
                "target_ident": target, "target_side": None, "target_member_slot": None,
                "spread_targets": ln.kwargs.get("spread"),
                "n_targets_hit": 0, "missed": "miss" in ln.kwargs or False,
                "no_target": "notarget" in ln.kwargs, "still": "still" in ln.kwargs,
                "from": ln.kwargs.get("from"), "of": ln.kwargs.get("of"),
                "protected_against": 0, "failed": False, "immune": 0,
                "crit": 0, "supereffective": 0, "resisted": 0, "hit_count": None,
                "damage_dealt": 0.0, "ko": 0, "recoil": 0.0, "drain": 0.0,
                "is_protect": mid in PROTECT_MOVES, "is_redirect": mid in REDIRECT_MOVES,
                "is_pivot": mid in PIVOT_MOVES, "cant": None, "cant_move": None,
                "terastallized_before": bool(st and st.tera_turn == turn) if st else False,
            }
            if target:
                tside, tslot, tst = resolve(target)
                row["target_side"] = tside
                row["target_member_slot"] = tst.member.slot if tst else None
            moves_rows.append(row)
            ctx = MoveRow(seq=seq, turn=turn, side=side or "", slot=slot or "", attacker=st,
                          move=move, move_id=mid, target_ident=target, order_in_turn=order_in_turn, row=row)
            if st is not None:
                st.n_move_attempts += 1
                frm = ln.kwargs.get("from", "")
                if frm.startswith("move:") or frm.startswith("ability:"):
                    st.moves_called[mid] += 1      # Metronome / Sleep Talk / Dancer / Copycat ...
                else:
                    st.moves_used[mid] += 1
                if mid in PROTECT_MOVES:
                    st.protects += 1
                    players[st.side]["n_protects"] += 1
                if mid in REDIRECT_MOVES:
                    st.redirects += 1
                players[st.side]["n_move_actions"] += 1
        elif tag == "cant":
            side, slot, st = resolve(ln.arg(0) or "")
            order_in_turn += 1
            moves_rows.append({
                "battle_id": battle_id, "turn": turn, "seq": seq, "order_in_turn": order_in_turn,
                "side": side, "slot": slot, "member_slot": st.member.slot if st else None,
                "species": (st.current_species or st.member.species) if st else None,
                "move": None, "move_id": None, "priority": None, "target_ident": None,
                "target_side": None, "target_member_slot": None, "spread_targets": None,
                "n_targets_hit": 0, "missed": False, "no_target": False, "still": False,
                "from": ln.kwargs.get("from"), "of": ln.kwargs.get("of"),
                "protected_against": 0, "failed": False, "immune": 0, "crit": 0,
                "supereffective": 0, "resisted": 0, "hit_count": None, "damage_dealt": 0.0,
                "ko": 0, "recoil": 0.0, "drain": 0.0, "is_protect": False, "is_redirect": False,
                "is_pivot": False, "cant": ln.arg(1), "cant_move": ln.arg(2),
                "terastallized_before": False,
            })
            ctx = None
            if st is not None:
                st.n_cant += 1

        # ---------------- damage / healing / faint ----------------
        elif tag == "-damage":
            side, slot, st = resolve(ln.arg(0) or "")
            hp, status, fnt = parse_hp(ln.arg(1) or "")
            if st is not None and hp is not None:
                delta = max(0.0, st.hp - hp)
                st.hp = hp
                if status and status != "fnt":
                    st.status = status
                src = ln.kwargs.get("from")
                if src is None and ctx is not None and ctx.turn == turn and ctx.attacker is not None:
                    # direct damage from the move in context
                    ctx.row["damage_dealt"] = float(ctx.row["damage_dealt"]) + delta
                    ctx.row["n_targets_hit"] = int(ctx.row["n_targets_hit"]) + 1
                    ctx.attacker.damage_dealt += delta
                    st.damage_taken_direct += delta
                    st.last_damage_from_row = ctx.seq
                    if hp == 0:
                        ctx.row["ko"] = int(ctx.row["ko"]) + 1
                        if ctx.attacker.side != st.side:
                            ctx.attacker.kos += 1
                else:
                    st.damage_taken_indirect += delta
                    if ctx is not None and ctx.turn == turn and ctx.attacker is st:
                        s_id = to_id(src or "")
                        if s_id == "recoil":
                            ctx.row["recoil"] = float(ctx.row["recoil"]) + delta
        elif tag == "-heal":
            side, slot, st = resolve(ln.arg(0) or "")
            hp, status, fnt = parse_hp(ln.arg(1) or "")
            if st is not None and hp is not None:
                delta = max(0.0, hp - st.hp)
                st.hp = hp
                st.healing_received += delta
                if ctx is not None and ctx.turn == turn and ctx.attacker is st and to_id(ln.kwargs.get("from", "")) == "drain":
                    ctx.row["drain"] = float(ctx.row["drain"]) + delta
        elif tag == "-sethp":
            side, slot, st = resolve(ln.arg(0) or "")
            hp, status, fnt = parse_hp(ln.arg(1) or "")
            if st is not None and hp is not None:
                st.hp = hp
        elif tag == "faint":
            side, slot, st = resolve(ln.arg(0) or "")
            if st is not None:
                st.fainted = True
                st.faint_turn = turn
                st.hp = 0.0
                players[st.side]["n_fainted"] += 1
                if slot in active[st.side] and active[st.side][slot] is st:
                    active[st.side][slot] = None
                    last_fainted_slot[st.side][slot] = st

        # ---------------- outcome annotations on the current move ----------------
        elif tag == "-crit":
            side, slot, st = resolve(ln.arg(0) or "")
            if ctx is not None and ctx.turn == turn:
                ctx.row["crit"] = int(ctx.row["crit"]) + 1
                if ctx.attacker is not None:
                    ctx.attacker.crits_landed += 1
            if st is not None:
                st.crits_taken += 1
        elif tag == "-supereffective":
            if ctx is not None and ctx.turn == turn:
                ctx.row["supereffective"] = int(ctx.row["supereffective"]) + 1
        elif tag == "-resisted":
            if ctx is not None and ctx.turn == turn:
                ctx.row["resisted"] = int(ctx.row["resisted"]) + 1
        elif tag == "-immune":
            if ctx is not None and ctx.turn == turn:
                ctx.row["immune"] = int(ctx.row["immune"]) + 1
        elif tag == "-miss":
            if ctx is not None and ctx.turn == turn:
                ctx.row["missed"] = True
        elif tag == "-fail":
            if ctx is not None and ctx.turn == turn:
                ctx.row["failed"] = True
        elif tag == "-hitcount":
            if ctx is not None and ctx.turn == turn:
                n = ln.arg(1)
                ctx.row["hit_count"] = int(n) if n and n.isdigit() else None
        elif tag == "-activate":
            side, slot, st = resolve(ln.arg(0) or "")
            eff = ln.arg(1) or ""
            eid = to_id(eff.split(":", 1)[-1])
            if eff.startswith("move:") and eid in PROTECT_MOVES:
                if ctx is not None and ctx.turn == turn:
                    ctx.row["protected_against"] = int(ctx.row["protected_against"]) + 1
                if st is not None:
                    st.protects_succeeded += 1
            if eff.startswith("ability:") and st is not None:
                st.ability_activations += 1
                st.ability_seen = eff.split(":", 1)[1].strip()
        elif tag == "-singleturn":
            side, slot, st = resolve(ln.arg(0) or "")
            eff = to_id((ln.arg(1) or "").split(":", 1)[-1])
            # Protect-family success is signalled by -singleturn (the -activate comes when hit)
        elif tag == "-ability":
            side, slot, st = resolve(ln.arg(0) or "")
            if st is not None:
                st.ability_activations += 1
                st.ability_seen = ln.arg(1)
        elif tag == "-endability":
            pass
        elif tag == "-enditem":
            side, slot, st = resolve(ln.arg(0) or "")
            if st is not None:
                st.item_ended = ln.arg(1)
                st.item_ended_turn = turn
        elif tag == "-item":
            side, slot, st = resolve(ln.arg(0) or "")
            if st is not None:
                st.item_changed_to = ln.arg(1)

        # ---------------- boosts / status / volatiles ----------------
        elif tag in ("-boost", "-unboost", "-setboost"):
            side, slot, st = resolve(ln.arg(0) or "")
            stat, amt = ln.arg(1), ln.arg(2)
            if st is not None and stat and amt and amt.lstrip("-").isdigit():
                n = int(amt)
                if tag == "-boost":
                    st.boosts[stat] = st.boosts.get(stat, 0) + n
                    st.n_boosts += n
                elif tag == "-unboost":
                    st.boosts[stat] = st.boosts.get(stat, 0) - n
                    st.n_unboosts += n
                else:
                    st.boosts[stat] = n
        elif tag in ("-clearallboost", "-clearboost", "-clearnegativeboost", "-clearpositiveboost", "-invertboost"):
            if tag == "-clearallboost":
                for s in ("p1", "p2"):
                    for st in active[s].values():
                        if st is not None:
                            st.boosts = {}
            else:
                side, slot, st = resolve(ln.arg(0) or "")
                if st is not None:
                    if tag == "-clearboost":
                        st.boosts = {}
                    elif tag == "-clearnegativeboost":
                        st.boosts = {k: v for k, v in st.boosts.items() if v > 0}
                    elif tag == "-clearpositiveboost":
                        st.boosts = {k: v for k, v in st.boosts.items() if v < 0}
                    elif tag == "-invertboost":
                        st.boosts = {k: -v for k, v in st.boosts.items()}
        elif tag == "-copyboost":
            side, slot, st = resolve(ln.arg(0) or "")
            _, _, src = resolve(ln.arg(1) or "")
            if st is not None and src is not None:
                st.boosts = dict(src.boosts)
        elif tag == "-swapboost":
            side, slot, st = resolve(ln.arg(0) or "")
            _, _, src = resolve(ln.arg(1) or "")
            if st is not None and src is not None:
                st.boosts, src.boosts = dict(src.boosts), dict(st.boosts)
        elif tag == "-status":
            side, slot, st = resolve(ln.arg(0) or "")
            if st is not None:
                st.status = ln.arg(1)
                st.statuses_received.append(f"{ln.arg(1)}@{turn}")
        elif tag == "-curestatus":
            side, slot, st = resolve(ln.arg(0) or "")
            if st is not None:
                st.status = None
        elif tag == "-start":
            side, slot, st = resolve(ln.arg(0) or "")
            eff = ln.arg(1) or ""
            if st is not None:
                eid = to_id(eff.split(":", 1)[-1])
                if eid.startswith("quarkdrive") or eid.startswith("protosynthesis"):
                    stat = eid.replace("quarkdrive", "").replace("protosynthesis", "")
                    if stat:
                        st.paradox_boost_stat = stat
                if eid not in st.volatiles:
                    st.volatiles.append(eid)
        elif tag == "-terastallize":
            side, slot, st = resolve(ln.arg(0) or "")
            if st is not None:
                st.tera_type_used = ln.arg(1)
                st.tera_turn = turn
                players[st.side]["n_terastallized"] += 1
                if players[st.side]["tera_turn"] is None:
                    players[st.side]["tera_turn"] = turn

        # ---------------- field ----------------
        elif tag == "-weather":
            w = ln.arg(0) or ""
            field_state["weather"] = None if w in ("none", "") else w
        elif tag == "-fieldstart":
            eff = to_id((ln.arg(0) or "").split(":", 1)[-1])
            if eff.endswith("terrain"):
                field_state["terrain"] = eff
            else:
                field_state["pseudo"].add(eff)
        elif tag == "-fieldend":
            eff = to_id((ln.arg(0) or "").split(":", 1)[-1])
            if eff.endswith("terrain"):
                if field_state["terrain"] == eff:
                    field_state["terrain"] = None
            else:
                field_state["pseudo"].discard(eff)
        elif tag == "-sidestart":
            side, _, _ = split_ident(ln.arg(0) or "")
            eff = to_id((ln.arg(1) or "").split(":", 1)[-1])
            if side in side_conds:
                side_conds[side].add(eff)
        elif tag == "-sideend":
            side, _, _ = split_ident(ln.arg(0) or "")
            eff = to_id((ln.arg(1) or "").split(":", 1)[-1])
            if side in side_conds:
                side_conds[side].discard(eff)
        elif tag == "-swapsideconditions":
            side_conds["p1"], side_conds["p2"] = side_conds["p2"], side_conds["p1"]

        # ---------------- end of battle ----------------
        elif tag == "win":
            name = ln.arg(0)
            b["winner_name"] = name
            for s in ("p1", "p2"):
                if players[s]["name"] == name:
                    b["winner_side"] = s
        elif tag == "tie":
            b["tie"] = True
            b["result_type"] = "tie"
        elif tag == "-message":
            msg = ln.arg(0) or ""
            if msg.endswith(" forfeited."):
                who = msg[: -len(" forfeited.")]
                b["result_type"] = "forfeit"
                b["forfeit_by"] = who
                for s in ("p1", "p2"):
                    if players[s]["name"] == who:
                        players[s]["forfeited"] = True
            elif msg.endswith(" lost due to inactivity."):
                who = msg[: -len(" lost due to inactivity.")]
                b["result_type"] = "timeout"
                b["forfeit_by"] = who
                for s in ("p1", "p2"):
                    if players[s]["name"] == who:
                        players[s]["timed_out"] = True

    # ---- finalise --------------------------------------------------------------------
    b["start_ts"] = first_ts_seen
    b["end_ts"] = last_ts
    if first_ts_seen is not None and last_ts is not None:
        b["duration_s"] = last_ts - first_ts_seen
    if b["battle_start_ts"] is not None and first_ts_seen is not None:
        b["preview_duration_s"] = int(b["battle_start_ts"]) - first_ts_seen
    b["n_turns"] = turn
    if b["winner_side"] is None and not b["tie"]:
        if b["winner_name"] is None:
            b["result_type"] = "unknown"
        else:
            warnings.append(f"winner name {b['winner_name']!r} matches neither player")
    for s in ("p1", "p2"):
        alive = sum(1 for st in states[s] if st.brought and not st.fainted)
        players[s]["n_alive_end"] = alive
        b[f"{s}_alive_end"] = alive
        players[s]["n_brought"] = brought_counter[s]
        b[f"{s}_brought"] = brought_counter[s]
        players[s]["won"] = (b["winner_side"] == s) if b["winner_side"] else None
        rb, ra = players[s]["rating_before"], players[s]["rating_after"]
        players[s]["rating_delta"] = (ra - rb) if (rb is not None and ra is not None) else None
        players[s]["lead_slots"] = [st.member.slot for st in states[s] if st.lead]
        players[s]["brought_slots"] = [st.member.slot for st in sorted(states[s], key=lambda x: (x.brought_order or 99)) if st.brought]
        players[s]["total_damage_dealt"] = sum(st.damage_dealt for st in states[s])
        players[s]["total_damage_taken"] = sum(st.damage_taken_direct + st.damage_taken_indirect for st in states[s])
        players[s]["kos"] = sum(st.kos for st in states[s])
    for row in turn_rows:
        row["turn_ts"] = turn_ts.get(int(row["turn"]))
    b["n_warnings"] = len(warnings)

    # ---- pokemon rows ----
    pokemon_rows: List[Dict[str, object]] = []
    for s in ("p1", "p2"):
        won = players[s]["won"]
        for st in states[s]:
            m = st.member
            pokemon_rows.append({
                "battle_id": battle_id, "side": s, "member_slot": m.slot,
                "species": m.species, "species_id": m.species_id, "base_species": m.base_species,
                "preview_species": st.preview_species, "final_species": st.current_species,
                "form_changes": [f"{f}@{t}" for f, t in st.forms] or None,
                "nickname": st.nickname,
                # Showdown's default "nickname" is the base species, so only count real renames
                "has_nickname": (st.nickname is not None and to_id(st.nickname) not in
                                 {to_id(m.species), to_id(m.base_species), to_id((st.preview_species or "").replace("-*", ""))}),
                "item": m.item, "ability": m.ability,
                "move1": m.moves[0] if len(m.moves) > 0 else None,
                "move2": m.moves[1] if len(m.moves) > 1 else None,
                "move3": m.moves[2] if len(m.moves) > 2 else None,
                "move4": m.moves[3] if len(m.moves) > 3 else None,
                "moves": m.moves, "move_ids": m.move_ids,
                "gender": m.gender, "level": m.level, "tera_type": m.tera_type,
                "nature": m.nature, "evs": m.evs, "ivs": m.ivs,          # empty under OTS
                "shiny": st.shiny_seen, "level_seen": st.level_seen,
                "brought": st.brought, "brought_order": st.brought_order, "lead": st.lead,
                "terastallized": st.tera_type_used is not None, "tera_type_used": st.tera_type_used,
                "tera_turn": st.tera_turn,
                "fainted": st.fainted, "faint_turn": st.faint_turn,
                "final_hp": st.hp if st.brought else None, "final_status": st.status if st.brought else None,
                "turns_active": st.turns_active, "switch_ins": st.switch_ins, "switch_outs": st.switch_outs,
                "n_move_attempts": st.n_move_attempts, "n_cant": st.n_cant,
                "moves_used": sorted(st.moves_used.keys()) or None,
                "n_distinct_moves_used": len(st.moves_used),
                "moves_called": sorted(st.moves_called.keys()) or None,   # via Metronome/Sleep Talk/Dancer/...
                "moves_used_not_on_sheet": sorted(k for k in st.moves_used if k not in m.move_ids and k != "struggle") or None,
                "protects": st.protects, "protects_succeeded": st.protects_succeeded, "redirects": st.redirects,
                "damage_dealt": st.damage_dealt, "damage_taken_direct": st.damage_taken_direct,
                "damage_taken_indirect": st.damage_taken_indirect, "healing_received": st.healing_received,
                "kos": st.kos, "crits_landed": st.crits_landed, "crits_taken": st.crits_taken,
                "n_boosts": st.n_boosts, "n_unboosts": st.n_unboosts,
                "statuses_received": st.statuses_received or None,
                "item_ended": st.item_ended, "item_ended_turn": st.item_ended_turn,
                "item_changed_to": st.item_changed_to,
                "ability_activations": st.ability_activations, "ability_seen": st.ability_seen,
                "paradox_boost_stat": st.paradox_boost_stat,
                "volatiles": st.volatiles or None,
                "won": won,
            })

    return ParsedBattle(
        battle=b, players=[players["p1"], players["p2"]], pokemon=pokemon_rows,
        moves=moves_rows, switches=switch_rows, turns=turn_rows, events=events,
        warnings=warnings,
    )
