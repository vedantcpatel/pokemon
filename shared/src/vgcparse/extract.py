"""Run the parser over raw log files and write Parquet tables.

Output layout (one directory per source file / format)::

    data/processed/<format_id>/battles.parquet
    data/processed/<format_id>/players.parquet
    data/processed/<format_id>/pokemon.parquet
    data/processed/<format_id>/moves.parquet
    data/processed/<format_id>/switches.parquet
    data/processed/<format_id>/turns.parquet
    data/processed/<format_id>/events.parquet     (optional, large)
    data/processed/<format_id>/warnings.parquet
    data/processed/<format_id>/_manifest.json

Tables are written in row-group batches so memory stays flat even for the
1.6 GB files.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import pyarrow as pa
import pyarrow.parquet as pq

from .battle import parse_battle
from .io import iter_battles

TABLE_NAMES = ["battles", "players", "pokemon", "moves", "switches", "turns", "events", "warnings"]


class _ParquetSink:
    """Append dict rows to a parquet file in batches, inferring the schema from
    the first batch and coercing later batches to it."""

    def __init__(self, path: Path, batch_rows: int = 50_000):
        self.path = path
        self.batch_rows = batch_rows
        self.buf: List[Dict[str, object]] = []
        self.writer: Optional[pq.ParquetWriter] = None
        self.schema: Optional[pa.Schema] = None
        self.n = 0

    def add(self, rows: Iterable[Dict[str, object]]) -> None:
        self.buf.extend(rows)
        if len(self.buf) >= self.batch_rows:
            self.flush()

    def flush(self) -> None:
        if not self.buf:
            return
        table = pa.Table.from_pylist(self.buf, schema=self.schema)
        if self.writer is None:
            self.schema = _widen_schema(table.schema)
            table = table.cast(self.schema)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.writer = pq.ParquetWriter(self.path, self.schema, compression="zstd")
        self.writer.write_table(table)
        self.n += len(self.buf)
        self.buf = []

    def close(self) -> None:
        self.flush()
        if self.writer is not None:
            self.writer.close()


_INT_SUFFIXES = ("_turn", "_slot", "_selected", "_order", "_length", "_number", "_before", "_after", "_delta")
_INT_NAMES = {"teamsize", "n_to_bring", "gen", "hit_count", "priority", "level_seen", "member_slot"}
_FLOAT_SUFFIXES = ("_hp", "_s")


def _null_type_for(name: str) -> pa.DataType:
    """Type to use for a column whose first batch is entirely null, so that the same column
    has the same type in every output file (older formats lack e.g. p1_selected)."""
    if name in _INT_NAMES or name.endswith(_INT_SUFFIXES):
        return pa.int64()
    if name.endswith(_FLOAT_SUFFIXES) or name in ("final_hp", "hp_on_entry"):
        return pa.float64()
    return pa.string()


def _widen_schema(schema: pa.Schema) -> pa.Schema:
    """Nulls inferred from an all-None first batch get a name-based type (see
    ``_null_type_for``); ints become int64; lists of null become list<string>."""
    fields = []
    for f in schema:
        t = f.type
        if pa.types.is_null(t):
            t = _null_type_for(f.name)
        elif pa.types.is_list(t) and pa.types.is_null(t.value_type):
            t = pa.list_(pa.string())
        elif pa.types.is_integer(t):
            t = pa.int64()
        elif pa.types.is_floating(t):
            t = pa.float64()
        fields.append(pa.field(f.name, t, nullable=True))
    return pa.schema(fields)


def extract_file(src: Path, out_dir: Path, keep_events: bool = True,
                 limit: Optional[int] = None, progress: bool = True,
                 format_id: Optional[str] = None) -> Dict[str, object]:
    """Parse one raw JSON file into ``out_dir/<format_id>/*.parquet``."""
    src = Path(src)
    if format_id is None:
        format_id = src.stem.replace("logs_", "").replace("logs-", "")
    dest = Path(out_dir) / format_id
    dest.mkdir(parents=True, exist_ok=True)
    sinks = {name: _ParquetSink(dest / f"{name}.parquet") for name in TABLE_NAMES if keep_events or name != "events"}
    t0 = time.time()
    n = 0
    n_warn = 0
    for battle_id, upload_ts, log in iter_battles(src, limit=limit):
        try:
            pb = parse_battle(battle_id, upload_ts, log, keep_events=keep_events)
        except Exception as e:  # keep going; record the failure
            sinks["warnings"].add([{"battle_id": battle_id, "warning": f"PARSE ERROR: {type(e).__name__}: {e}"}])
            n_warn += 1
            n += 1
            continue
        sinks["battles"].add([pb.battle])
        sinks["players"].add(pb.players)
        sinks["pokemon"].add(pb.pokemon)
        sinks["moves"].add(pb.moves)
        sinks["switches"].add(pb.switches)
        sinks["turns"].add(pb.turns)
        if keep_events:
            sinks["events"].add(pb.events)
        if pb.warnings:
            sinks["warnings"].add([{"battle_id": battle_id, "warning": w} for w in pb.warnings])
            n_warn += 1
        n += 1
        if progress and n % 5000 == 0:
            el = time.time() - t0
            print(f"  {src.name}: {n:,} battles  {el:6.0f}s  ({n / el:,.0f}/s)", file=sys.stderr, flush=True)
    for s in sinks.values():
        s.close()
    manifest = {
        "source_file": str(src), "format_id": format_id, "n_battles": n,
        "n_battles_with_warnings": n_warn, "seconds": round(time.time() - t0, 1),
        "rows": {k: v.n for k, v in sinks.items()}, "keep_events": keep_events,
    }
    (dest / "_manifest.json").write_text(json.dumps(manifest, indent=2))
    if progress:
        print(f"done {src.name}: {n:,} battles in {manifest['seconds']}s -> {dest}", file=sys.stderr, flush=True)
    return manifest


def extract_many(sources: List[Path], out_dir: Path, keep_events: bool = True,
                 limit: Optional[int] = None, workers: int = 1) -> List[Dict[str, object]]:
    """Extract several files, optionally in parallel processes (one file per worker)."""
    sources = [Path(s) for s in sources]
    if workers <= 1 or len(sources) == 1:
        return [extract_file(s, out_dir, keep_events=keep_events, limit=limit) for s in sources]
    from concurrent.futures import ProcessPoolExecutor
    # biggest files first so the pool stays busy
    sources = sorted(sources, key=lambda p: p.stat().st_size, reverse=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(extract_file, s, out_dir, keep_events, limit, True) for s in sources]
        return [f.result() for f in futs]
