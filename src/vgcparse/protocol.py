"""Tokenizer for Pokémon Showdown battle-protocol lines.

A protocol line looks like ``|tag|arg1|arg2|...``.  Trailing arguments that
start with ``[`` are *keyword* arguments, e.g. ``[from] ability: Grassy Surge``
or ``[spread] p2a,p2b`` or bare flags such as ``[miss]`` / ``[silent]``.

Reference: https://github.com/smogon/pokemon-showdown/blob/master/sim/SIM-PROTOCOL.md
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

_KW_RE = re.compile(r"^\[([a-zA-Z0-9_-]+)\]\s?(.*)$")


@dataclass
class Line:
    tag: str
    args: List[str] = field(default_factory=list)
    kwargs: Dict[str, str] = field(default_factory=dict)
    raw: str = ""

    def arg(self, i: int, default: Optional[str] = None) -> Optional[str]:
        return self.args[i] if i < len(self.args) else default


def parse_line(line: str) -> Optional[Line]:
    """Parse one protocol line.  Returns ``None`` for non-protocol text
    (e.g. the plain ``X has agreed to open team sheets.`` lines).

    The empty line ``|`` (a "spacer" that separates major sections) is returned
    with ``tag == ""``.
    """
    if not line.startswith("|"):
        return None
    parts = line.split("|")[1:]
    if not parts:
        return Line(tag="", raw=line)
    tag = parts[0]
    args: List[str] = []
    kwargs: Dict[str, str] = {}
    for p in parts[1:]:
        m = _KW_RE.match(p)
        if m:
            kwargs[m.group(1)] = m.group(2)
        else:
            args.append(p)
    return Line(tag=tag, args=args, kwargs=kwargs, raw=line)


_IDENT_RE = re.compile(r"^(p[1-4])([a-d]?): (.*)$")


def split_ident(ident: str) -> Tuple[Optional[str], Optional[str], str]:
    """``'p1a: Flutter Mane'`` -> ``('p1', 'a', 'Flutter Mane')``.

    Side-level identifiers such as ``'p1: camala64'`` (used by -sidestart)
    give ``('p1', '', 'camala64')``.
    """
    m = _IDENT_RE.match(ident)
    if not m:
        return None, None, ident
    return m.group(1), m.group(2), m.group(3)


def parse_details(details: str) -> Dict[str, object]:
    """``'Tornadus, L50, M, shiny'`` -> species/level/gender/shiny.

    ``details`` is the comma separated field used by ``|poke|``, ``|switch|``,
    ``|drag|``, ``|detailschange|`` and ``|replace|``.
    """
    parts = [p.strip() for p in details.split(",")]
    out: Dict[str, object] = {
        "species": parts[0],
        "level": 100,
        "gender": None,
        "shiny": False,
    }
    for p in parts[1:]:
        if p.startswith("L") and p[1:].isdigit():
            out["level"] = int(p[1:])
        elif p in ("M", "F"):
            out["gender"] = p
        elif p == "shiny":
            out["shiny"] = True
        elif p == "tera:" or p.startswith("tera:"):
            out["tera"] = p.split(":", 1)[1].strip()
    return out


_HP_RE = re.compile(r"^(\d+)/(\d+)(?:\s+(\w+))?$")


def parse_hp(hp: str) -> Tuple[Optional[float], Optional[str], bool]:
    """``'82/100'`` -> (82.0, None, False); ``'71/100 psn'`` -> (71.0, 'psn', False);
    ``'0 fnt'`` -> (0.0, 'fnt', True).

    HP is returned as a percentage in [0, 100].  Spectator replays show every
    Pokémon's HP as ``x/100`` so no information is lost; if a log ever contains
    raw HP (``187/187``) it is normalised to a percentage.
    """
    hp = hp.strip()
    if hp.startswith("0 fnt") or hp == "0 fnt":
        return 0.0, "fnt", True
    m = _HP_RE.match(hp)
    if not m:
        return None, None, False
    cur, mx, status = int(m.group(1)), int(m.group(2)), m.group(3)
    pct = 100.0 * cur / mx if mx else None
    return pct, status, False


def to_id(name: str) -> str:
    """Showdown ``toID``: lowercase alphanumerics only."""
    return re.sub(r"[^a-z0-9]", "", name.lower())
