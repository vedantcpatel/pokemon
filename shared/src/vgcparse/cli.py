"""Command line interface.

    python -m vgcparse extract data/raw/*.json --out data/processed [--no-events] [--workers 4] [--limit N]
    python -m vgcparse count   data/raw/*.json
    python -m vgcparse show    data/raw/logs_gen9vgc2023regd.json [--n 1]
    python -m vgcparse summary data/processed
    python -m vgcparse download [--only regd regfbo3]    # fetch the raw logs from Hugging Face into data/raw
    python -m vgcparse import-downloads                  # move already-downloaded logs from ~/Downloads into data/raw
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

    pd_ = sub.add_parser("download", help="download the raw logs from Hugging Face (needs huggingface_hub)")
    pd_.add_argument("--only", nargs="*", default=None, help="only files whose name contains one of these substrings")
    pd_.add_argument("--dest", type=Path, default=None, help="default: <repo>/data/raw")

    pi = sub.add_parser("import-downloads", help="move logs_gen9vgc*.json from your Downloads folder into data/raw")
    pi.add_argument("--src", type=Path, default=Path.home() / "Downloads")
    pi.add_argument("--dest", type=Path, default=None, help="default: <repo>/data/raw")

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

    raw_default = Path(__file__).resolve().parents[3] / "data" / "raw"

    if a.cmd == "download":
        from huggingface_hub import HfApi, hf_hub_download
        repo = "cameronangliss/vgc-battle-logs-sv"
        dest = a.dest or raw_default
        dest.mkdir(parents=True, exist_ok=True)
        files = [f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.endswith(".json")]
        if a.only:
            files = [f for f in files if any(sub in f for sub in a.only)]
        for f in files:
            print("downloading", f, file=sys.stderr)
            hf_hub_download(repo, f, repo_type="dataset", local_dir=dest)
        print(f"{len(files)} file(s) in {dest}")
        return 0

    if a.cmd == "import-downloads":
        import shutil
        dest = a.dest or raw_default
        dest.mkdir(parents=True, exist_ok=True)
        moved = 0
        for f in sorted(a.src.glob("logs_gen9vgc*.json")):
            target = dest / f.name
            if target.exists() and target.stat().st_size == f.stat().st_size:
                print(f"skip (already present): {f.name}")
                continue
            print(f"moving {f.name} ({f.stat().st_size / 1e6:,.0f} MB)")
            shutil.move(str(f), str(target))
            moved += 1
        print(f"{moved} file(s) moved into {dest}")
        return 0

    if a.cmd == "summary":
        for m in sorted(a.processed.glob("*/_manifest.json")):
            d = json.loads(m.read_text())
            print(f"{d['format_id']:<24} {d['n_battles']:>9,} battles  warnings:{d['n_battles_with_warnings']:>7,}  {d['seconds']:>7}s")
        return 0
    return 1


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
