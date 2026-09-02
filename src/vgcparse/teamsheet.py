"""Parser for the ``|showteam|`` line (Open Team Sheets).

Showdown writes the team in its *packed* format, one Pokémon per ``]``-separated
chunk, each chunk being ``|``-separated fields::

    NICKNAME|SPECIES|ITEM|ABILITY|MOVES|NATURE|EVS|GENDER|IVS|SHINY|LEVEL|EXTRA

* If ``SPECIES`` is empty the nickname field *is* the species.
* ``MOVES`` is comma-separated with spaces removed (``SurgingStrikes``).
* ``EXTRA`` is ``HAPPINESS,POKEBALL,HIDDENPOWERTYPE,GIGANTAMAX,DYNAMAXLEVEL,TERATYPE``.
* Under VGC Open Team Sheets, Showdown deliberately blanks nickname, nature,
  EVs, IVs and shiny, so those fields are empty in this dataset (verified on
  ~340k team members: 0 populated).  The parser still reads them in case a
  different source populates them.

Example chunk::

    Arcanine-Hisui||ChoiceBand|Intimidate|RockSlide,FlareBlitz,ExtremeSpeed,TeraBlast|||F|||50|,,,,,Fairy
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from .protocol import to_id

# Canonical display names for moves/items/abilities are not recoverable from the
# packed form alone ("SurgingStrikes" -> "Surging Strikes" needs a dictionary), so
# we keep the packed spelling and ALSO provide an id form for joining with move
# names seen in |move| lines (which use display names).


@dataclass
class TeamMember:
    slot: int                      # 1-6, order on the team sheet
    species: str                   # e.g. "Urshifu-Rapid-Strike"
    nickname: Optional[str]        # None unless the sheet carries one (never, under OTS)
    item: Optional[str]            # packed spelling, e.g. "ChoiceBand"
    ability: Optional[str]         # packed spelling, e.g. "UnseenFist"
    moves: List[str] = field(default_factory=list)  # packed spellings
    nature: Optional[str] = None
    evs: Optional[List[int]] = None
    gender: Optional[str] = None
    ivs: Optional[List[int]] = None
    shiny: bool = False
    level: int = 50
    happiness: Optional[int] = None
    pokeball: Optional[str] = None
    hidden_power_type: Optional[str] = None
    gigantamax: bool = False
    dynamax_level: Optional[int] = None
    tera_type: Optional[str] = None

    # convenience ids for joins
    @property
    def species_id(self) -> str:
        return to_id(self.species)

    @property
    def base_species(self) -> str:
        return base_species(self.species)

    @property
    def move_ids(self) -> List[str]:
        return [to_id(m) for m in self.moves]

    def to_row(self) -> Dict[str, object]:
        d = asdict(self)
        d["species_id"] = self.species_id
        d["base_species"] = self.base_species
        d["move_ids"] = self.move_ids
        return d


# Species whose *name* contains a hyphen but which are a single base species.
# Splitting these on "-" would produce a wrong base.  (Type: Null, Ho-Oh, Porygon-Z,
# Jangmo-o line, Kommo-o, Wo-Chien, Chien-Pao, Ting-Lu, Chi-Yu, Mr. Mime etc.)
_HYPHEN_BASE = {
    "hooh", "porygonz", "jangmoo", "hakamoo", "kommoo", "wochien", "chienpao",
    "tinglu", "chiyu", "typenull", "nidoranf", "nidoranm", "mrmime", "mrrime",
    "mimejr", "farfetchd", "sirfetchd", "kangaskhan", "tapukoko", "tapulele",
    "tapubulu", "tapufini", "ironvaliant", "ironhands", "ironbundle", "ironjugulis",
    "ironmoth", "ironthorns", "irontreads", "ironleaves", "ironboulder", "ironcrown",
    "greattusk", "screamtail", "brutebonnet", "fluttermane", "slitherwing",
    "sandyshocks", "roaringmoon", "walkingwake", "gougingfire", "ragingbolt",
}


def base_species(species: str) -> str:
    """``'Urshifu-Rapid-Strike'`` -> ``'Urshifu'``; ``'Chien-Pao'`` -> ``'Chien-Pao'``;
    ``'Ogerpon-Wellspring-Tera'`` -> ``'Ogerpon'``.  Returned in display spelling."""
    if to_id(species) in _HYPHEN_BASE:
        return species
    # Two-word hyphenated legends handled above; everything else: first token.
    head = species.split("-")[0]
    # "Ho-Oh"-style names are covered; keep "Type: Null" intact
    return head


def _parse_int_list(s: str) -> Optional[List[int]]:
    if not s:
        return None
    out = []
    for x in s.split(","):
        out.append(int(x) if x.strip() != "" else 0)
    return out


def parse_packed_member(chunk: str, slot: int) -> TeamMember:
    f = chunk.split("|")
    # pad to 12 fields
    f = f + [""] * (12 - len(f))
    nick, species, item, ability, moves, nature, evs, gender, ivs, shiny, level, extra = f[:12]
    if not species:
        species, nick = nick, None
    else:
        nick = nick or None
    extra_parts = (extra.split(",") + [""] * 6)[:6]
    happiness, pokeball, hp_type, gmax, dmax, tera = extra_parts
    return TeamMember(
        slot=slot,
        species=species.strip(),
        nickname=nick,
        item=item or None,
        ability=ability or None,
        moves=[m for m in moves.split(",") if m] if moves else [],
        nature=nature or None,
        evs=_parse_int_list(evs),
        gender=gender or None,
        ivs=_parse_int_list(ivs),
        shiny=bool(shiny),
        level=int(level) if level.isdigit() else 100,
        happiness=int(happiness) if happiness.isdigit() else None,
        pokeball=pokeball or None,
        hidden_power_type=hp_type or None,
        gigantamax=(gmax == "G"),
        dynamax_level=int(dmax) if dmax.isdigit() else None,
        tera_type=tera or None,
    )


def parse_showteam(packed: str) -> List[TeamMember]:
    """Parse the payload of a ``|showteam|pN|<packed>`` line.

    ``packed`` is everything after the player id, joined back with ``|``
    (the packed format itself uses ``|`` as a field separator).
    """
    members = []
    for i, chunk in enumerate(packed.split("]")):
        if not chunk.strip():
            continue
        members.append(parse_packed_member(chunk, slot=i + 1))
    return members


_SPACE_RE = re.compile(r"(?<=[a-z])(?=[A-Z])")


def unpack_name(packed: str) -> str:
    """Best-effort ``'SurgingStrikes' -> 'Surging Strikes'``.  Exact for the
    common CamelCase cases; not exact for names with internal punctuation
    (``'U-turn'`` is packed as ``'Uturn'`` and comes back as ``'Uturn'``).
    Use :func:`vgcparse.protocol.to_id` for joins instead of relying on this."""
    return _SPACE_RE.sub(" ", packed)
