"""A small local HTTP service around ``engine.Engine`` for the Shiny app (``python -m vgcnn serve``).

    python -m vgcnn serve --regulation 2026regf --out nn/outputs/2026regf --port 8765

JSON in, JSON out, standard library only.  Team sheets are sent as Showdown export text.

    GET  /health                      {"ok": true, "regulation": ...}
    POST /matchup  {a, b, format?, elo_a?, elo_b?}     win probability and what it is made of, team preview
    POST /threats  {a, format?}                        team a against the most played teams
    POST /improve  {a, format?, slots?}                one-change variants of team a against those teams
    POST /replay   {log, id?}                          win probability turn by turn for one replay log

It listens on 127.0.0.1 only.  One request is handled at a time (the models are small; a matchup takes
well under a second, the swap search some tens of seconds).
"""

from __future__ import annotations

import json
import math
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Dict

import numpy as np

from .engine import Engine, parse_paste


def _clean(x):
    """Plain JSON: numpy scalars to Python, NaN / inf to null."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        x = float(x)
        return x if math.isfinite(x) else None
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


class Service:
    def __init__(self, out: Path):
        self.engine = Engine.load(out)
        self.lock = threading.Lock()
        self.turns = None

    def _team(self, text: str):
        team = parse_paste(text or "")
        if not team:
            raise ValueError("no team found in the text: paste a Showdown export (Import/Export in the teambuilder)")
        return self.engine.normalise(team)

    def _group(self, body: Dict[str, object]):
        g = body.get("format")
        if g is None or g == "":
            return None
        if isinstance(g, str) and not g.isdigit():
            return self.engine.side_groups.index(g)
        return int(g)

    def handle(self, path: str, body: Dict[str, object]) -> Dict[str, object]:
        e = self.engine
        if path == "/matchup":
            a, na = self._team(body.get("a")); b, nb = self._team(body.get("b"))
            res = e.matchup(a, b, self._group(body), body.get("elo_a"), body.get("elo_b"))
            res["notes"] = [f"Your team: {n}" for n in na] + [f"Opponent: {n}" for n in nb]
            return res
        if path == "/threats":
            a, na = self._team(body.get("a"))
            res = e.threats(a, self._group(body)); res["notes"] = na
            return res
        if path == "/improve":
            a, na = self._team(body.get("a"))
            res = e.improve(a, slots=body.get("slots"), per_slot=int(body.get("per_slot", 12)),
                            field_n=int(body.get("field", 60)), side_group=self._group(body))
            res["notes"] = na
            return res
        if path == "/replay":
            from .replay import replay_curve
            if self.turns is None:
                from .replay import load_turn_model
                self.turns = load_turn_model(e)
            return replay_curve(e, self.turns, str(body.get("log") or ""), str(body.get("id") or "replay"))
        raise KeyError(path)


def serve(out: Path, port: int = 8765, host: str = "127.0.0.1", log=print):
    t0 = time.time()
    svc = Service(out)
    log(f"engine for {svc.engine.regulation} loaded in {time.time() - t0:.1f}s; listening on http://{host}:{port}")

    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, obj):
            data = json.dumps(_clean(obj)).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path.startswith("/health"):
                e = svc.engine
                self._send(200, {"ok": True, "regulation": e.regulation, "side_groups": e.side_groups,
                                 "default_format": e.default_group, "field": len(e.field_teams),
                                 "lead_model": "lead_model" in e.extras, "replay": (Path(out) / "engine" / "turns.pt").exists()})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            try:
                n = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(n).decode("utf-8") or "{}")
                with svc.lock:
                    t = time.time()
                    res = svc.handle(self.path.split("?")[0], body)
                    res["seconds"] = round(time.time() - t, 2)
                self._send(200, res)
            except (ValueError, KeyError) as ex:
                self._send(400, {"error": str(ex)})
            except Exception as ex:                                      # report, keep serving
                traceback.print_exc()
                self._send(500, {"error": f"{type(ex).__name__}: {ex}"})

        def log_message(self, fmt, *args):
            pass

    httpd = ThreadingHTTPServer((host, port), Handler)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        httpd.server_close()
