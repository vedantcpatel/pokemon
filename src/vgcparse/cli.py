"""Command line interface.

    python -m vgcparse extract data/raw/*.json --out data/processed [--no-events] [--workers 4] [--limit N]
    python -m vgcparse count   data/raw/*.json
    python -m vgcparse show    data/raw/logs_gen9vgc2023regd.json [--n 1]
    python -m vgcparse summary data/processed
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _expand(paths):
    """Expand ``*`` globs ourselves so the CLI behaves the same in PowerShell/cmd
    (which do not expand wildcards) and in bash."""
    import glob
    out = []
    for p in paths:
        s = str(p)
        if any(ch in s for ch in "*?["):
            out.extend(Path(x) for x in sorted(glob.glob(s)))
        elif Path(s).exists():
            out.append(Path(s))
    from .io import is_lfs_pointer
    kept = []
    for p in out:
        if is_lfs_pointer(p):
            print(f"skipping {p}: git-LFS pointer only (run `git lfs pull`)", file=sys.stderr)
        else:
            kept.append(p)
    return kept


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="vgcparse", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pe = sub.add_parser("extract", help="parse raw JSON logs into parquet tables")
    pe.add_argument("sources", nargs="+", type=Path)
    pe.add_argument("--out", type=Path, default=Path("data/processed"))
    pe.add_argument("--no-events", action="store_true", help="skip the (large) per-line events table")
    pe.add_argument("--workers", type=int, default=1, help="parallel processes (one file each)")
    pe.add_argument("--limit", type=int, default=None, help="only the first N battles per file")

    pc = sub.add_parser("count", help="count battles per file (streams)")
    pc.add_argument("sources", nargs="+", type=Path)

    ps = sub.add_parser("show", help="pretty-print the parsed record(s) of the first battle(s)")
    ps.add_argument("source", type=Path)
    ps.add_argument("--n", type=int, default=1)
    ps.add_argument("--table", default="battle", help="battle|players|pokemon|moves|switches|turns|events|warnings")

    pm = sub.add_parser("summary", help="print the manifests under a processed dir")
    pm.add_argument("processed", type=Path, default=Path("data/processed"), nargs="?")

    a = p.parse_args(argv)

    if a.cmd == "extract":
        from .extract import extract_many
        srcs = _expand(a.sources)
        if not srcs:
            print("no input files found", file=sys.stderr)
            return 2
        res = extract_many(srcs, a.out, keep_events=not a.no_events, limit=a.limit, workers=a.workers)
        tot = sum(r["n_battles"] for r in res)
        print(f"extracted {tot:,} battles from {len(res)} file(s) into {a.out}")
        return 0

    if a.cmd == "count":
        from .io import count_battles
        total = 0
        for s in _expand(a.sources):
            n = count_battles(s)
            total += n
            print(f"{n:>9,}  {s}")
        print(f"{total:>9,}  TOTAL")
        return 0

    if a.cmd == "show":
        from .io import iter_battles
        from .battle import parse_battle
        for battle_id, ts, log in iter_battles(a.source, limit=a.n):
            pb = parse_battle(battle_id, ts, log)
            obj = getattr(pb, a.table)
            print(json.dumps(obj, indent=2, default=str))
        return 0

    if a.cmd == "summary":
        for m in sorted(a.processed.glob("*/_manifest.json")):
            d = json.loads(m.read_text())
            print(f"{d['format_id']:<24} {d['n_battles']:>9,} battles  warnings:{d['n_battles_with_warnings']:>7,}  {d['seconds']:>7}s")
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
