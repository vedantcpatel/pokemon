"""    python -m vgcdata refdata                       # write data/reference/{species,moves}.csv (needs poke-env)
    python -m vgcdata bt [--formats F ...] [--unit species|species_role|base_species]
                         [--team sheet|brought] [--min-games 100] [--no-other] [--min-rating 1200]
                         [--ladder-only] [--drop-forfeits] [--out data/bt]
    python -m vgcdata roles [--formats F ...]        # print a role-share table per species (validation)
    python -m vgcdata csv --regulation 2026regf [--out data/csv] [--turns] [--gzip]   # flat CSVs of one regulation
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vgcdata", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("refdata")
    pb = sub.add_parser("bt")
    pb.add_argument("--formats", nargs="*", default=None)
    pb.add_argument("--processed", type=Path, default=None)
    pb.add_argument("--out", type=Path, default=None)
    pb.add_argument("--unit", default="species", choices=["species", "species_role", "base_species"])
    pb.add_argument("--team", default="sheet", choices=["sheet", "brought"])
    pb.add_argument("--min-games", type=int, default=100)
    pb.add_argument("--no-other", action="store_true", help="drop rare units instead of pooling them into OTHER")
    pb.add_argument("--min-rating", type=int, default=None)
    pb.add_argument("--ladder-only", action="store_true")
    pb.add_argument("--drop-forfeits", action="store_true")
    pb.add_argument("--no-pool", action="store_true", help="keep Bo1 and Bo3 files of a regulation separate")
    pr = sub.add_parser("roles")
    pr.add_argument("--formats", nargs="*", default=None)
    pr.add_argument("--min-n", type=int, default=500)
    pc = sub.add_parser("csv", help="flat CSV export of one regulation (games, pokemon, players[, turns])")
    pc.add_argument("--regulation", required=True, help="e.g. 2026regf; pools the Bo1 and Bo3 files")
    pc.add_argument("--processed", type=Path, default=None)
    pc.add_argument("--out", type=Path, default=Path("data/csv"))
    pc.add_argument("--turns", action="store_true", help="also write the turn-by-turn table (large)")
    pc.add_argument("--gzip", action="store_true", help="write .csv.gz")
    a = p.parse_args(argv)

    if a.cmd == "refdata":
        from .refdata import export_reference_csvs
        print(export_reference_csvs())
        return 0
    if a.cmd == "bt":
        from .bt import build_bt, DEFAULT_PROCESSED, DEFAULT_OUT
        res = build_bt(a.formats, a.processed or DEFAULT_PROCESSED, a.out or DEFAULT_OUT, unit=a.unit, team=a.team,
                       min_games=a.min_games, other_bucket=not a.no_other, min_rating=a.min_rating,
                       ladder_only=a.ladder_only, drop_forfeits=a.drop_forfeits, pool=not a.no_pool)
        for r in res:
            print(f"{r['format_id']:<22} matches {r['n_matches']:>8,}  units kept {r['n_units_kept']:>4}/{r['n_units_total']:<4} "
                  f"slots covered {r['share_slots_in_kept_units']:.1%}  pairs {r['n_pairs']:>7,}  cleaning {r['cleaning']}")
        return 0
    if a.cmd == "csv":
        from .csv import export_csv
        r = export_csv(a.regulation, a.out, processed=a.processed, turns=a.turns, gzip=a.gzip)
        rows = ", ".join(f"{k} {v:,}" for k, v in r["rows"].items())
        print(f"{a.regulation}: {r['n_raw']:,} games parsed, {r['cleaning']['kept']:,} kept -> {r['out']} ({rows})")
        return 0
    if a.cmd == "roles":
        import pandas as pd
        from vgcparse import load_table
        from .roles import add_roles, role_summary
        pk = load_table("pokemon", formats=a.formats, columns=["battle_id", "side", "species", "item", "ability", "move_ids"])
        pk = add_roles(pk)
        pd.set_option("display.width", 200); pd.set_option("display.max_rows", 60)
        print(pk.role.value_counts(normalize=True).round(3).to_dict())
        print(role_summary(pk, min_n=a.min_n).head(40))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
