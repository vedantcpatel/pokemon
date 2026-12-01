"""vgcdata - derived datasets built on top of the vgcparse tables.

* ``refdata``  static species / move reference tables (types, base stats, move categories)
* ``roles``    role classification of a team-sheet Pokémon (physical / special / mixed / support + tags)
* ``clean``    shared inclusion rules and time-ordered, series-aware train/valid/test splits
* ``bt``       Bradley–Terry design matrices (per format; species / species:role / base-species units)

Kept separate from ``vgcparse`` on purpose: the parser only records what the logs say, this
package adds interpretation that may change without re-parsing 936k battles.
"""
from .clean import clean_battles, assign_splits
from .roles import add_roles, classify, role_summary
from .bt import build_bt, build_bt_format
from .refdata import species_table, moves_table, lookup_species, export_reference_csvs

__all__ = ["clean_battles", "assign_splits", "add_roles", "classify", "role_summary",
           "build_bt", "build_bt_format", "species_table", "moves_table", "lookup_species",
           "export_reference_csvs"]
