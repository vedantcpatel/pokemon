"""vgcparse - extract structured tables from Pokémon Showdown VGC battle logs.

The raw data are the JSON files of the Hugging Face dataset
``cameronangliss/vgc-battle-logs-sv``.  Each file maps a battle id to a
``[upload_time, log_text]`` pair, where ``log_text`` is the Showdown battle
protocol (one ``|tag|arg|arg...`` line per event).

Typical use::

    from vgcparse import parse_battle, iter_battles
    for battle_id, upload_ts, log in iter_battles("data/raw/logs_gen9vgc2025regi.json"):
        parsed = parse_battle(battle_id, upload_ts, log)
        parsed.battle      # dict  (one row of the battles table)
        parsed.players     # list of 2 dicts
        parsed.pokemon     # list of 12 dicts
        parsed.moves       # list of dicts, one per move attempt / cant
        parsed.switches    # list of dicts
        parsed.turns       # list of dicts, one per turn (field state snapshot)
        parsed.events      # list of dicts, one per protocol line

or from the command line::

    python -m vgcparse extract data/raw/*.json --out data/processed

and later::

    from vgcparse import load_table
    battles = load_table("battles")            # pandas DataFrame, all formats
    mons    = load_table("pokemon", formats=["gen9vgc2025regibo3"])
"""

from .protocol import parse_line, Line
from .teamsheet import parse_showteam, TeamMember
from .battle import parse_battle, ParsedBattle
from .io import iter_battles
from .load import load_table, list_formats, TABLES

__all__ = [
    "parse_line",
    "Line",
    "parse_showteam",
    "TeamMember",
    "parse_battle",
    "ParsedBattle",
    "iter_battles",
    "load_table",
    "list_formats",
    "TABLES",
]

__version__ = "0.1.0"
