"""Who Smogon's written analyses say beats whom, and who pairs well with whom.

The input is the strategy text from Smogon's Scarlet/Violet dex pages (``dex_strategies.json``, one
entry per page: a list of analyses, each with a format, an overview, comments split into headed
sections, and a description per moveset).  Only doubles formats are read.

``mentions`` finds every sentence that names another Pokémon (by link or by name).  Many sentences
describe a relation between two Pokémon neither of which is the page's (on the Volcarona page,
"Rillaboom can check both Ursaluna formes"), and the direction depends on the wording, so keyword
rules did poorly.  The 4,596 sentences were instead labelled by a language model (Claude), six batches
of about 770, with the instruction: for each sentence, list every "a beats b" (a checks, counters,
threatens, KOs, walls or resists b, or b struggles against a) and every "a and b are partners"
stated in it, using only the Pokémon the sentence names, and nothing for mere lists of examples.  The
result is ``nn/data/reference/smogon_text_relations.csv`` (page, format, section, a, rel, b; the
sentences themselves are not stored).  ``pair_scores`` turns it into pair tables.
"""

from __future__ import annotations

import html as htmllib
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd

DOUBLES = re.compile(r"^(VGC|Doubles$|Battle Stadium Doubles)")
LINK = re.compile(r'<a href="/dex/sv/pokemon/([a-z0-9-]+)/[^"]*"[^>]*>(.*?)</a>', re.S)
TAG = re.compile(r"<[^>]+>")


def to_id(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _blocks(strategy: dict):
    """(section, html) pieces of one analysis."""
    if strategy.get("overview"):
        yield "overview", strategy["overview"]
    parts = re.split(r"<h3>(.*?)</h3>", strategy.get("comments") or "")
    if parts[0].strip():
        yield "comments", parts[0]
    for head, body in zip(parts[1::2], parts[2::2]):
        yield TAG.sub("", head).strip().lower(), body
    for ms in strategy.get("movesets") or []:
        if ms.get("description"):
            yield "set", ms["description"]


def _sentences(block_html: str) -> List[str]:
    text = LINK.sub(lambda m: f"[[{m.group(1)}|{TAG.sub('', m.group(2))}]]", block_html)
    text = re.sub(r"</(li|p)>", "\n", text)
    text = htmllib.unescape(TAG.sub("", text))
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if para:
            out += [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z\[])", para) if s.strip()]
    return out


def mentions(path: Path) -> pd.DataFrame:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    # names as the analyses write them: link texts, plus the slug itself
    alias: Dict[str, str] = {}
    for page, strategies in data.items():
        alias[page.replace("-", " ")] = page
        for st in strategies:
            for _, b in _blocks(st):
                for slug, txt in LINK.findall(b):
                    t = TAG.sub("", txt).strip()
                    if len(t) >= 4:
                        alias.setdefault(t.lower(), slug)
    names = sorted(alias, key=len, reverse=True)
    name_re = re.compile(r"(?<![A-Za-z\-])(" + "|".join(re.escape(n) for n in names) + r")(?![A-Za-z\-])", re.I)

    rows = []
    for page, strategies in data.items():
        for st in strategies:
            if not DOUBLES.match(st.get("format") or ""):
                continue
            for section, b in _blocks(st):
                for sent in _sentences(b):
                    found = {}
                    for slug, txt in re.findall(r"\[\[([a-z0-9-]+)\|(.*?)\]\]", sent):
                        found.setdefault(slug, txt)
                    plain = re.sub(r"\[\[[a-z0-9-]+\|.*?\]\]", lambda m: " " * len(m.group(0)), sent)
                    for m in name_re.finditer(plain):
                        found.setdefault(alias[m.group(1).lower()], m.group(1))
                    clean = re.sub(r"\[\[[a-z0-9-]+\|(.*?)\]\]", r"\1", sent)
                    for slug, txt in found.items():
                        if slug == page:
                            continue
                        rows.append({"page": page, "species": to_id(page), "other": to_id(slug), "other_text": txt,
                                     "format": st["format"], "section": section, "sentence": clean})
    return pd.DataFrame(rows).drop_duplicates(["page", "other", "format", "sentence"])


def labelling_batches(m: pd.DataFrame, out_dir: Path, k: int = 6) -> pd.DataFrame:
    """One line per sentence, with every Pokémon it names, split into k JSON Lines files for labelling."""
    g = (m.groupby(["page", "species", "format", "section", "sentence"], sort=False)
           .apply(lambda d: dict(zip(d["other"], d["other_text"]))).reset_index(name="others"))
    g["id"] = np.arange(len(g))
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    for c in range(k):
        part = g.iloc[c * len(g) // k:(c + 1) * len(g) // k]
        with open(out_dir / f"chunk{c}.jsonl", "w") as f:
            for r in part.itertuples():
                f.write(json.dumps({"id": int(r.id), "page": r.species, "format": r.format, "section": r.section,
                                    "sentence": r.sentence, "named": {r.species: r.page, **r.others}}) + "\n")
    return g


def relations_table(relations: pd.DataFrame, sentences: pd.DataFrame) -> pd.DataFrame:
    """Join labelled relations (id, a, rel, b) to where they came from (page, format, section)."""
    src = sentences.set_index("id")[["species", "format", "section"]].rename(columns={"species": "page"})
    out = relations.join(src, on="id")
    return out[["page", "format", "section", "a", "rel", "b"]].drop_duplicates().reset_index(drop=True)


def pair_scores(rel: pd.DataFrame):
    """partner: number of statements that a and b pair well (symmetric);
    beats: statements that a beats b minus statements that b beats a (antisymmetric)."""
    p = rel[rel["rel"] == "partner"].groupby(["a", "b"]).size()
    partner = pd.concat([p, p.swaplevel()]).groupby(level=[0, 1]).sum()
    w = rel[rel["rel"] == "beats"].groupby(["a", "b"]).size()
    rev = w.copy(); rev.index = rev.index.swaplevel()
    beats = pd.concat([w.rename("w"), rev.rename("l")], axis=1).fillna(0)
    return partner, beats["w"] - beats["l"]
