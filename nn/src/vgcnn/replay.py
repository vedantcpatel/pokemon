"""Win probability turn by turn for one replay (model 6 on a single log), for the app.

``replay_curve`` parses a Showdown replay log with ``vgcparse``, turns the open team sheets and the
state at the start of each turn into the turn model's inputs, and returns P(player 1 wins) at every
turn with the largest swings and what happened in the turn before each of them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import torch

from vgcparse import parse_battle
from .turns import TurnNet, predict_turns, turn_data


def load_turn_model(engine) -> TurnNet:
    path = Path(engine.out) / "engine" / "turns.pt"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: the turn model has not been saved for this regulation")
    m = TurnNet({k: len(v) for k, v in engine.vocab.items()}, len(engine.side_groups))
    m.load_state_dict(torch.load(path)); m.eval()
    return m


def _events(pb, n_turns: int) -> Dict[int, List[str]]:
    """A few words on what happened during each turn (knock-outs and terastallizations)."""
    out: Dict[int, List[str]] = {t: [] for t in range(1, n_turns + 2)}
    names = {p["side"]: p.get("name") or p["side"] for p in pb.players}
    for m in pb.pokemon:
        who = f"{m['species']} ({names.get(m['side'], m['side'])})"
        ft, tt = m.get("faint_turn"), m.get("tera_turn")
        if ft is not None and not (isinstance(ft, float) and np.isnan(ft)):
            out.setdefault(int(ft), []).append(f"{who} fainted")
        if tt is not None and not (isinstance(tt, float) and np.isnan(tt)):
            out.setdefault(int(tt), []).append(f"{who} terastallized")
    return out


def replay_curve(engine, model: TurnNet, log: str, battle_id: str = "replay") -> Dict[str, object]:
    if "|turn|" not in log:
        raise ValueError("this does not look like a Showdown replay log (no turns found)")
    pb = parse_battle(battle_id, None, log, keep_events=False)
    mons = pd.DataFrame(pb.pokemon)
    if mons.empty or mons["item"].isna().all():
        raise ValueError("no open team sheets in this replay: the turn model needs the |showteam| lines")
    teams = []
    for side in ("p1", "p2"):
        t = mons[mons["side"] == side].sort_values("member_slot")
        team = [{"species": r["species"], "item": r["item"] or "", "ability": r["ability"] or "",
                 "moves": list(r["moves"]) if r["moves"] is not None else [], "tera": r["tera_type"] or ""}
                for _, r in t.iterrows()]
        if len(team) != 6:
            raise ValueError(f"{side} has {len(team)} Pokémon on its sheet; six are needed")
        teams.append(engine.normalise(team)[0])
    ds = engine.dataset([(teams[0], teams[1])])
    ds.battle_id = np.array([battle_id], dtype=object)
    fmt = str(pb.battle.get("format_id") or "")
    kind = str(pb.battle.get("rated_kind") or "ladder")
    if f"{fmt}/{kind}" in engine.side_groups:
        ds.side_group[:] = engine.side_groups.index(f"{fmt}/{kind}")
    td = turn_data(ds, pd.DataFrame(pb.turns), mons[["battle_id", "side", "member_slot", "faint_turn", "tera_turn"]])
    p = predict_turns(model, ds, td, np.arange(len(td.game)))
    sheets = float(engine.predict(ds, engine.build(ds))["stack"][0])
    names = {q["side"]: q.get("name") or q["side"] for q in pb.players}
    winner = pb.battle.get("winner_side")
    ev = _events(pb, int(td.turn.max()))
    rows = [{"turn": 0, "p": sheets, "what": "team sheets only (before team preview choices)"}]
    for k, t in enumerate(td.turn):
        rows.append({"turn": int(t), "p": float(p[k]), "what": "; ".join(ev.get(int(t) - 1, [])) if t > 1 else "leads on the field"})
    final = 1.0 if winner == "p1" else 0.0 if winner == "p2" else None
    if final is not None:
        rows.append({"turn": int(td.turn.max()) + 1, "p": final, "what": "; ".join(ev.get(int(td.turn.max()), [])) or "game over"})
    for a, b in zip(rows[:-1], rows[1:]):
        b["swing"] = b["p"] - a["p"]
    rows[0]["swing"] = 0.0
    label = lambda team: [engine._label(q) for q in team]
    return {"id": battle_id, "p1": names.get("p1", "p1"), "p2": names.get("p2", "p2"), "winner": winner,
            "format": fmt, "turns": rows, "team_p1": label(teams[0]), "team_p2": label(teams[1]),
            "in_regulation": fmt.replace("bo3", "").endswith(engine.regulation)}
