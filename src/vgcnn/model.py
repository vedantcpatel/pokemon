"""Neural models on the team sheets.

Every model takes a batch dict with keys ``cat`` (species/item/ability/tera (B, 2, 6) and move
(B, 2, 6, 4) indices), ``stats`` (B, 2, 6, 6), ``types`` (B, 2, 6, 2), ``side_group`` (B,) and
``elo`` (B,) = (Elo p1 - Elo p2) / 400 with 0 where either rating is missing.

Model 1  ``AdditiveRatingNet``   f(p) per Pokemon, s(team) = sum of f, logit = s(A) - s(B) + side [+ beta * elo]
Model 2  ``SynergyNet``          model 1 frozen, plus g(team) from a set network over the six Pokemon,
                                 optionally a low-rank matchup term u(A).v(B) - u(B).v(A)
Model 3  ``BringLeadNet``        scores each of a player's six Pokemon for being brought / leading,
                                 given both sheets
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict

import torch
import torch.nn as nn

BRING_SETS = torch.tensor([[1 if i in c else 0 for i in range(6)] for c in combinations(range(6), 4)],
                          dtype=torch.float32)      # (15, 6)
LEAD_SETS = torch.tensor([[1 if i in c else 0 for i in range(6)] for c in combinations(range(6), 2)],
                         dtype=torch.float32)       # (15, 6)


class PokemonEncoder(nn.Module):
    """One Pokemon -> a vector: embeddings of species, item, ability, moves (averaged) and tera type,
    type embeddings and z-scored base stats, then two dense layers."""

    def __init__(self, vocab_sizes: Dict[str, int], d_species=32, d_item=16, d_ability=16, d_move=16,
                 d_tera=8, d_type=8, hidden=64, dropout=0.1):
        super().__init__()
        self.species = nn.Embedding(vocab_sizes["species"], d_species)
        self.item = nn.Embedding(vocab_sizes["item"], d_item)
        self.ability = nn.Embedding(vocab_sizes["ability"], d_ability)
        self.move = nn.Embedding(vocab_sizes["move"], d_move, padding_idx=0)
        self.tera = nn.Embedding(vocab_sizes["tera"], d_tera)
        self.ptype = nn.Embedding(20, d_type, padding_idx=0)
        d_in = d_species + d_item + d_ability + d_move + d_tera + 2 * d_type + 6
        self.mlp = nn.Sequential(nn.Linear(d_in, hidden), nn.ReLU(), nn.Dropout(dropout),
                                 nn.Linear(hidden, hidden // 2), nn.ReLU())
        self.out_dim = hidden // 2

    def forward(self, cat: Dict[str, torch.Tensor], stats: torch.Tensor, types: torch.Tensor) -> torch.Tensor:
        moves = self.move(cat["move"])
        n_moves = (cat["move"] > 0).sum(-1, keepdim=True).clamp(min=1)
        moves = moves.sum(-2) / n_moves
        x = torch.cat([self.species(cat["species"]), self.item(cat["item"]), self.ability(cat["ability"]),
                       moves, self.tera(cat["tera"]), self.ptype(types[..., 0]), self.ptype(types[..., 1]),
                       stats], dim=-1)
        return self.mlp(x)


def _species_dropout(cat, p, training):
    if not training or p <= 0:
        return cat
    keep = torch.rand(cat["species"].shape, device=cat["species"].device) >= p
    return dict(cat, species=cat["species"] * keep)


class AdditiveRatingNet(nn.Module):
    """Model 1."""

    def __init__(self, vocab_sizes: Dict[str, int], n_side_groups: int, species_dropout=0.1,
                 species_only=False, use_elo=False, **enc_kwargs):
        super().__init__()
        self.encoder = PokemonEncoder(vocab_sizes, **enc_kwargs)
        self.rating = nn.Linear(self.encoder.out_dim, 1)
        self.side_bias = nn.Embedding(n_side_groups, 1)
        nn.init.zeros_(self.side_bias.weight)
        self.species_dropout = species_dropout
        self.species_only = species_only
        self.use_elo = use_elo
        self.elo_coef = nn.Parameter(torch.zeros(1)) if use_elo else None
        if species_only:                       # ablation: the species embedding is the only input
            for name in ("item", "ability", "move", "tera", "ptype"):
                emb = getattr(self.encoder, name)
                emb.weight.requires_grad_(False)
                emb.weight.zero_()

    def pokemon_rating(self, cat, stats, types) -> torch.Tensor:
        """f(p) for every Pokemon in the batch; shape = cat['species'].shape."""
        if self.species_only:
            stats = torch.zeros_like(stats)
        return self.rating(self.encoder(cat, stats, types)).squeeze(-1)

    def team_strength(self, cat, stats, types) -> torch.Tensor:
        """s(team) = sum over the slot axis of f(p)."""
        return self.pokemon_rating(cat, stats, types).sum(-1)

    def offset(self, b) -> torch.Tensor:
        """Side term plus (optionally) the Elo term: everything in the logit that is not the teams."""
        off = self.side_bias(b["side_group"]).squeeze(-1)
        if self.use_elo:
            off = off + self.elo_coef * b["elo"]
        return off

    def forward(self, b) -> torch.Tensor:
        cat = _species_dropout(b["cat"], self.species_dropout, self.training)
        s = self.team_strength(cat, b["stats"], b["types"])
        return s[:, 0] - s[:, 1] + self.offset(b)


class SynergyNet(nn.Module):
    """Model 2: s(team) = sum f(p) + g(team), with f (model 1) frozen.

    g has its own Pokemon encoder so it can learn features the additive part does not need, and
    either DeepSets pooling (``kind='deepsets'``) or self-attention across the six Pokemon
    (``kind='transformer'``).  ``matchup_k > 0`` adds the antisymmetric low-rank matchup term
    u(A).v(B) - u(B).v(A) (Blade-Chest), which lets the model express non-transitive matchups."""

    def __init__(self, base: AdditiveRatingNet, vocab_sizes: Dict[str, int], kind="transformer", d_model=64,
                 n_layers=2, n_heads=4, dropout=0.1, matchup_k=0, species_dropout=0.1, freeze_base=True):
        super().__init__()
        self.base = base
        self.freeze_base = freeze_base
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)
        self.kind = kind
        self.encoder = PokemonEncoder(vocab_sizes, dropout=dropout)
        self.proj = nn.Linear(self.encoder.out_dim, d_model)
        if kind == "transformer":
            layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                                               batch_first=True, norm_first=True)
            self.set_layers = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        elif kind == "deepsets":
            self.set_layers = None
        else:
            raise ValueError(kind)
        self.head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        nn.init.zeros_(self.head[-1].weight); nn.init.zeros_(self.head[-1].bias)
        self.matchup_k = matchup_k
        if matchup_k:
            self.u = nn.Linear(d_model, matchup_k)
            self.v = nn.Linear(d_model, matchup_k)
            nn.init.normal_(self.u.weight, std=1e-3); nn.init.normal_(self.v.weight, std=1e-3)
        self.species_dropout = species_dropout

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_base:
            self.base.eval()                   # the frozen part never uses dropout
        return self

    def team_vectors(self, cat, stats, types) -> torch.Tensor:
        """(..., 6, feats) -> pooled team vector (..., d_model)."""
        h = self.proj(self.encoder(cat, stats, types))
        shape = h.shape
        if self.set_layers is not None:
            h = self.set_layers(h.reshape(-1, 6, shape[-1])).reshape(shape)
        return torch.relu(h).mean(-2)

    def synergy(self, cat, stats, types) -> torch.Tensor:
        """g(team), shape = cat['species'].shape[:-1]."""
        return self.head(self.team_vectors(cat, stats, types)).squeeze(-1)

    def team_strength(self, cat, stats, types) -> torch.Tensor:
        return self.base.team_strength(cat, stats, types) + self.synergy(cat, stats, types)

    def forward(self, b) -> torch.Tensor:
        cat = _species_dropout(b["cat"], self.species_dropout, self.training)
        if self.freeze_base:
            with torch.no_grad():
                f_sum = self.base.team_strength(b["cat"], b["stats"], b["types"])
        else:
            f_sum = self.base.team_strength(cat, b["stats"], b["types"])
        t = self.team_vectors(cat, b["stats"], b["types"])            # (B, 2, d)
        s = f_sum + self.head(t).squeeze(-1)
        logit = s[:, 0] - s[:, 1] + self.base.offset(b)
        if self.matchup_k:
            u, v = self.u(t), self.v(t)
            logit = logit + (u[:, 0] * v[:, 1]).sum(-1) - (u[:, 1] * v[:, 0]).sum(-1)
        return logit


class BringLeadNet(nn.Module):
    """Model 3: which 4 of its 6 does a player bring, and which 2 lead, given both sheets.

    Each of the player's six Pokemon attends to the opponent's six (cross-attention) after
    self-attention over its own team; a Pokemon's score is read off its final vector.  A 4-of-6
    choice scores as the sum of its members' bring scores, a 2-of-6 lead choice as the sum of the
    lead scores, and each gets a softmax over its 15 possible sets."""

    def __init__(self, vocab_sizes: Dict[str, int], n_side_groups: int, d_model=64, n_heads=4, dropout=0.1,
                 species_dropout=0.1):
        super().__init__()
        self.encoder = PokemonEncoder(vocab_sizes, dropout=dropout)
        self.proj = nn.Linear(self.encoder.out_dim, d_model)
        self.side_emb = nn.Embedding(2, d_model)                    # own team / opponent's team
        self.group_emb = nn.Embedding(n_side_groups, d_model)
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.bring = nn.Linear(d_model, 1)
        self.lead = nn.Linear(d_model, 1)
        self.species_dropout = species_dropout

    def member_scores(self, b, own: torch.Tensor):
        """own: (B,) 0 or 1 = which side is choosing. Returns bring and lead scores (B, 6)."""
        cat = _species_dropout(b["cat"], self.species_dropout, self.training)
        h = self.proj(self.encoder(cat, b["stats"], b["types"]))    # (B, 2, 6, d)
        idx = torch.arange(len(own), device=own.device)
        mine, theirs = h[idx, own], h[idx, 1 - own]
        x = torch.cat([mine + self.side_emb.weight[0], theirs + self.side_emb.weight[1]], dim=1)
        x = x + self.group_emb(b["side_group"])[:, None]
        x = self.mixer(x)[:, :6]
        return self.bring(x).squeeze(-1), self.lead(x).squeeze(-1)

    def forward(self, b, own):
        bring, lead = self.member_scores(b, own)
        return bring @ BRING_SETS.T.to(bring), lead @ LEAD_SETS.T.to(lead)   # (B, 15) each


class PreviewNet(AdditiveRatingNet):
    """Model 4: model 1 plus what each player chose at team preview.

    Each Pokemon's score depends on its status: 0 = not brought (or not revealed), 1 = brought but
    not leading, 2 = lead.  s(team) = sum over the six of f(p, status), logit = s(A) - s(B) + side.
    With ``leads_only`` the brought-but-not-lead status is folded into 0, so only the leads (always
    visible) are used and every game can be scored."""

    def __init__(self, vocab_sizes: Dict[str, int], n_side_groups: int, leads_only=False, d_status=8, **kw):
        super().__init__(vocab_sizes, n_side_groups, **kw)
        self.leads_only = leads_only
        self.status_emb = nn.Embedding(3, d_status)
        d = self.encoder.out_dim
        self.rating = nn.Sequential(nn.Linear(d + d_status, d), nn.ReLU(), nn.Linear(d, 1))

    def _status(self, status):
        return torch.where(status == 1, torch.zeros_like(status), status) if self.leads_only else status

    def rating_with_status(self, cat, stats, types, status) -> torch.Tensor:
        h = self.encoder(cat, stats, types)
        return self.rating(torch.cat([h, self.status_emb(self._status(status))], -1)).squeeze(-1)

    def pokemon_rating(self, cat, stats, types) -> torch.Tensor:
        raise NotImplementedError("model 4 ratings depend on status; use rating_with_status")

    def forward(self, b) -> torch.Tensor:
        cat = _species_dropout(b["cat"], self.species_dropout, self.training)
        s = self.rating_with_status(cat, b["stats"], b["types"], b["status"]).sum(-1)
        return s[:, 0] - s[:, 1] + self.offset(b)


class MatchupNet(AdditiveRatingNet):
    """Model 5: the unconstrained team-vs-team network.

    logit = s(A) - s(B) + m(A | B) - m(B | A) + side, where s is an additive rating as in model 1
    and m(A | B) reads A's six Pokemon after they have attended to B's six (and to each other)
    through two layers of self-attention over all twelve.  Every interaction model 2 could express
    is a special case, so it is the most the two team sheets can predict with this encoder; the
    difference construction keeps P(A beats B) + P(B beats A) = 1."""

    def __init__(self, vocab_sizes: Dict[str, int], n_side_groups: int, d_model=64, n_layers=2, n_heads=4,
                 dropout=0.1, **kw):
        super().__init__(vocab_sizes, n_side_groups, **kw)
        self.m_encoder = PokemonEncoder(vocab_sizes, dropout=dropout)
        self.m_proj = nn.Linear(self.m_encoder.out_dim, d_model)
        self.team_emb = nn.Embedding(2, d_model)                     # "mine" / "theirs"
        layer = nn.TransformerEncoderLayer(d_model, n_heads, dim_feedforward=2 * d_model, dropout=dropout,
                                           batch_first=True, norm_first=True)
        self.mixer = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.m_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))
        nn.init.zeros_(self.m_head[-1].weight); nn.init.zeros_(self.m_head[-1].bias)

    def matchup(self, cat, stats, types) -> torch.Tensor:
        """m(A | B) for side 0 and m(B | A) for side 1: (B, 2)."""
        h = self.m_proj(self.m_encoder(cat, stats, types))            # (B, 2, 6, d)
        out = []
        for me in (0, 1):
            x = torch.cat([h[:, me] + self.team_emb.weight[0], h[:, 1 - me] + self.team_emb.weight[1]], dim=1)
            x = self.mixer(x)[:, :6]
            out.append(self.m_head(torch.relu(x).mean(1)).squeeze(-1))
        return torch.stack(out, 1)

    def forward(self, b) -> torch.Tensor:
        cat = _species_dropout(b["cat"], self.species_dropout, self.training)
        s = self.team_strength(cat, b["stats"], b["types"])
        m = self.matchup(cat, b["stats"], b["types"])
        return s[:, 0] - s[:, 1] + m[:, 0] - m[:, 1] + self.offset(b)
