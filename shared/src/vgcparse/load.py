"""Convenience loaders for the processed Parquet tables.

    from vgcparse import load_table, list_formats
    list_formats()                                  # ['gen9vgc2023regd', ...]
    battles = load_table("battles")                 # every format, one DataFrame
    mons    = load_table("pokemon", formats=["gen9vgc2025regibo3"], columns=["battle_id", "species", "won"])

The default processed directory is ``<repo>/data/processed``; override with
``processed_dir=`` or the ``VGC_PROCESSED_DIR`` environment variable.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, List, Optional, Union

TABLES = ("battles", "players", "pokemon", "moves", "switches", "turns", "events", "warnings")


def default_processed_dir() -> Path:
    env = os.environ.get("VGC_PROCESSED_DIR")
    if env:
        return Path(env)
    # shared/src/vgcparse/load.py -> repo root is three levels up
    return Path(__file__).resolve().parents[3] / "data" / "processed"


def list_formats(processed_dir: Optional[Union[str, Path]] = None) -> List[str]:
    root = Path(processed_dir) if processed_dir else default_processed_dir()
    if not root.exists():
        return []
    return sorted(p.name for p in root.iterdir() if p.is_dir() and (p / "battles.parquet").exists())


def load_table(table: str, formats: Optional[Iterable[str]] = None,
               columns: Optional[List[str]] = None,
               processed_dir: Optional[Union[str, Path]] = None,
               filters=None):
    """Load one table across formats as a pandas DataFrame.

    ``filters`` is passed to ``pyarrow.parquet.read_table`` (e.g.
    ``[("rated_kind", "=", "ladder")]``).  A ``format_id`` column is present on
    every table so rows can be traced back to their source file.
    """
    import pandas as pd
    import pyarrow.parquet as pq

    if table not in TABLES:
        raise ValueError(f"unknown table {table!r}; choose from {TABLES}")
    root = Path(processed_dir) if processed_dir else default_processed_dir()
    fmts = list(formats) if formats is not None else list_formats(root)
    frames = []
    for fmt in fmts:
        path = root / fmt / f"{table}.parquet"
        if not path.exists():
            continue
        t = pq.read_table(path, columns=columns, filters=filters)
        df = t.to_pandas()
        if "format_id" not in df.columns:
            df.insert(0, "format_id", fmt)
        frames.append(df)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)
