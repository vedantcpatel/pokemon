"""Streaming reader for the Hugging Face log files.

Each file is one JSON object ``{battle_id: [upload_ts, log], ...}``.  The
largest files are >1.5 GB, so we stream them with ``ijson`` when it is
installed (``pip install ijson``) and fall back to ``json.load`` otherwise.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterator, Optional, Tuple, Union

try:  # optional dependency
    import ijson  # type: ignore
except Exception:  # pragma: no cover
    ijson = None


def iter_battles(path: Union[str, Path], limit: Optional[int] = None,
                 stream: Optional[bool] = None) -> Iterator[Tuple[str, Optional[int], str]]:
    """Yield ``(battle_id, upload_ts, log_text)`` for every battle in ``path``.

    ``stream=None`` picks streaming when ijson is available.  ``limit`` stops
    after that many battles (handy for tests and quick looks).
    """
    path = Path(path)
    use_stream = (ijson is not None) if stream is None else stream
    n = 0
    if use_stream and ijson is not None:
        with path.open("rb") as f:
            for battle_id, value in ijson.kvitems(f, ""):
                yield _unpack(battle_id, value)
                n += 1
                if limit is not None and n >= limit:
                    return
    else:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        for battle_id, value in data.items():
            yield _unpack(battle_id, value)
            n += 1
            if limit is not None and n >= limit:
                return


def _unpack(battle_id: str, value) -> Tuple[str, Optional[int], str]:
    if isinstance(value, (list, tuple)) and len(value) >= 2:
        ts = value[0]
        try:
            ts = int(ts)
        except (TypeError, ValueError):
            ts = None
        return battle_id, ts, str(value[1])
    if isinstance(value, str):
        return battle_id, None, value
    return battle_id, None, ""


def count_battles(path: Union[str, Path]) -> int:
    """Number of battles in a file (streams; does not hold the file in memory)."""
    return sum(1 for _ in iter_battles(path))
