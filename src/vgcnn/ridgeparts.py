"""What each block of the ridge member does: how much it moves the saved model's predictions, and how
much worse the model gets without it (refitted with every other block kept, same penalty grid)."""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

from .benchmark import design, design_names, fit_ridge
from .best import CS_TOKENS, _slug
from .data import Dataset
from .train import metrics, paired_difference


def ridge_blocks(ds: Dataset, out: Path, log=print) -> pd.DataFrame:
    d = Path(out) / "best"
    meta = json.loads((d / "best_meta.json").read_text())
    F = pd.read_parquet(d / "best_summaries.parquet")[meta["summaries"]]
    mu, sd = pd.Series(meta["standardise"]["mean"]), pd.Series(meta["standardise"]["sd"])
    Z = sparse.csr_matrix(((F - mu) / sd).fillna(0.0).to_numpy(np.float32))
    X = sparse.hstack([design(ds, "all_pairs"), Z]).tocsr()
    blk = pd.concat([design_names(ds)["block"], pd.Series(["matchup summaries"] * Z.shape[1])], ignore_index=True).to_numpy()
    w = pickle.load(open(d / f"{_slug('with: ridge')}.pkl", "rb")).coef_[0]
    assert len(w) == X.shape[1] == len(blk)
    te = ds.idx("test"); y, grp = ds.y[te], ds.group[te]
    order = list(dict.fromkeys(blk))
    part = {b: np.asarray(X[te][:, blk == b] @ w[blk == b]).ravel() for b in order}
    total = sum(part.values())
    full = 1 / (1 + np.exp(-np.asarray(X[te] @ w).ravel()))
    rows = []
    for b in order:
        row = {"block": b, "columns": int((blk == b).sum()), "sd_of_contribution": float(part[b].std()),
               "corr_with_total": float(np.corrcoef(part[b], total)[0, 1])}
        if b != "format":
            keep = np.flatnonzero(blk != b)
            m, info = fit_ridge(X[:, keep], ds, Cs=CS_TOKENS)
            p = m.predict_proba(X[te][:, keep])[:, 1]
            r = paired_difference(p, full, y, grp)
            row.update({"logloss_without": metrics(p, y)["logloss"], "worse_by": r["diff"], "lo": r["ci"][0],
                        "hi": r["ci"][1], "C": info["C"]})
            log(f"without {b}: worse by {r['diff']:+.4f} [{r['ci'][0]:+.4f}, {r['ci'][1]:+.4f}]")
        rows.append(row)
    log(f"full: {metrics(full, y)['logloss']:.4f}")
    return pd.DataFrame(rows)
