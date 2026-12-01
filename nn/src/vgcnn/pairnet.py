"""Model 8: model 1 plus a matchup term learned from outside knowledge about each pairing.

    logit = s(A) - s(B) + side                                   model 1 (additive ratings)
          + w . z(A, B)                                          the matchup / synergy summaries, linear
          + mean_ij [g(psi(a_i, b_j)) - g(psi(b_j, a_i))]         learned function of each cross pairing
          + sum_{i<j} h(chi(a_i, a_j)) - sum_{i<j} h(chi(b_i, b_j))   learned function of each teammate pair

psi(a, b) describes a meeting from a's side: the share of b's HP a's best move takes, the share a
loses to b, who is faster, Smogon's counter score and the written analyses' verdict.  Swapping the
roles gives psi(b, a), so the term is antisymmetric by construction and needs no per-pair
parameters: g is a small network shared by every pairing, and its shape (for instance how the value
of a meeting depends on damage dealt and taken) is the "formula" the data support.
chi(a, a') holds Smogon's teammate lift and the analyses' partner count.
"""

from __future__ import annotations

import time
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import Dataset
from .model import AdditiveRatingNet
from .train import batch as base_batch, metrics

PSI = ["dealt", "taken", "faster", "smogon", "text"]
CHI = ["smogon_lift", "text_partner"]
PAIRS = [(i, j) for i in range(6) for j in range(i + 1, 6)]


def swap_psi(psi: torch.Tensor) -> torch.Tensor:
    """psi(a, b) -> psi(b, a): exchange dealt/taken, flip the antisymmetric entries."""
    return torch.stack([psi[..., 1], psi[..., 0], -psi[..., 2], -psi[..., 3], -psi[..., 4]], -1)


class KnowledgeNet(nn.Module):
    def __init__(self, vocab_sizes: Dict[str, int], n_side_groups: int, n_summary: int, hidden=16,
                 use_pairs=True, use_summary=True, use_base=True):
        super().__init__()
        self.base = AdditiveRatingNet(vocab_sizes, n_side_groups)
        self.use_pairs, self.use_summary, self.use_base = use_pairs, use_summary, use_base
        if not use_base:                      # no strength per Pokémon: keep only the base's side term
            for p in self.base.parameters():
                p.requires_grad_(False)
            self.base.side_bias.weight.requires_grad_(True)
        self.lin = nn.Linear(n_summary, 1, bias=False)
        nn.init.zeros_(self.lin.weight)
        self.g = nn.Sequential(nn.Linear(len(PSI), hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.h = nn.Sequential(nn.Linear(len(CHI), hidden), nn.Tanh(), nn.Linear(hidden, 1))

    def pair_value(self, psi: torch.Tensor) -> torch.Tensor:
        return (self.g(psi) - self.g(swap_psi(psi))).squeeze(-1)

    def forward(self, b) -> torch.Tensor:
        out = self.base(b) if self.use_base else self.base.offset(b)
        if self.use_summary:
            out = out + self.lin(b["summary"]).squeeze(-1)
        if self.use_pairs:
            out = out + self.pair_value(b["psi"]).mean((1, 2))
            w = self.h(b["chi"]).squeeze(-1).sum(-1)        # (B, 2)
            out = out + w[:, 0] - w[:, 1]
        return out


def knowledge_batch(ds: Dataset, extra: Dict[str, np.ndarray], rows: np.ndarray):
    b = base_batch(ds, rows)
    for k, v in extra.items():
        b[k] = torch.from_numpy(v[rows].astype(np.float32))
    return b


@torch.no_grad()
def knowledge_predict(model, ds, extra, rows, size=4096) -> np.ndarray:
    model.eval()
    out = [torch.sigmoid(model(knowledge_batch(ds, extra, rows[i:i + size]))).numpy()
           for i in range(0, len(rows), size)]
    return np.concatenate(out) if out else np.zeros(0)


def fit_knowledge(ds: Dataset, extra: Dict[str, np.ndarray], seed=0, epochs=30, size=1024, lr=1e-3,
                  weight_decay=1e-4, patience=6, log=print, **kw) -> KnowledgeNet:
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    model = KnowledgeNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups),
                         extra["summary"].shape[1], **kw)
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    scalars = [p for n, p in trainable if "side_bias" in n or n.startswith("lin.")]
    rest = [p for n, p in trainable if not ("side_bias" in n or n.startswith("lin."))]
    opt = torch.optim.AdamW([{"params": rest, "weight_decay": weight_decay},
                             {"params": scalars, "weight_decay": 0.0}], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    tr, va = ds.idx("train"), ds.idx("valid")
    best_state, best_ll, bad = None, np.inf, 0
    for ep in range(epochs):
        t0 = time.time(); model.train(); perm = rng.permutation(tr); tot = 0.0
        for i in range(0, len(perm), size):
            b = knowledge_batch(ds, extra, perm[i:i + size])
            loss = F.binary_cross_entropy_with_logits(model(b), b["y"])
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b["y"])
        sched.step()
        ll = metrics(knowledge_predict(model, ds, extra, va), ds.y[va])["logloss"]
        log(f"epoch {ep + 1:2d}  train {tot / len(tr):.4f}  valid {ll:.4f}  ({time.time() - t0:.0f}s)")
        if ll < best_ll - 1e-4:
            best_ll, bad = ll, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(best_state); model.eval()
    return model


@torch.no_grad()
def pair_surface(model: KnowledgeNet, grid=np.linspace(0, 1.5, 31), faster=(-1.0, 0.0, 1.0)):
    """Value of one meeting as a function of damage dealt and taken (other inputs at 0), for the plot."""
    rows = []
    for f in faster:
        for d in grid:
            for t in grid:
                psi = torch.tensor([[d, t, f, 0.0, 0.0]], dtype=torch.float32)
                rows.append((f, d, t, float(model.pair_value(psi))))
    return rows
