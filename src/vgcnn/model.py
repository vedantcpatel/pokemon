"""Model 1: additive Pokémon ratings.

    f(p)      = MLP(embeddings of species, item, ability, moves, tera; base stats; types)   one number
    s(team)   = sum of f over the six sheet members
    logit     = s(A) - s(B) + b[side group]
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class PokemonEncoder(nn.Module):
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
        moves = self.move(cat["move"])                                   # (..., 4, d)
        n_moves = (cat["move"] > 0).sum(-1, keepdim=True).clamp(min=1)
        moves = moves.sum(-2) / n_moves
        x = torch.cat([self.species(cat["species"]), self.item(cat["item"]), self.ability(cat["ability"]),
                       moves, self.tera(cat["tera"]), self.ptype(types[..., 0]), self.ptype(types[..., 1]),
                       stats], dim=-1)
        return self.mlp(x)


class AdditiveRatingNet(nn.Module):
    def __init__(self, vocab_sizes: Dict[str, int], n_side_groups: int, species_dropout=0.1,
                 species_only=False, **enc_kwargs):
        super().__init__()
        self.encoder = PokemonEncoder(vocab_sizes, **enc_kwargs)
        self.rating = nn.Linear(self.encoder.out_dim, 1)
        self.side_bias = nn.Embedding(n_side_groups, 1)
        nn.init.zeros_(self.side_bias.weight)
        self.species_dropout = species_dropout
        self.species_only = species_only
        if species_only:                       # ablation: the species embedding is the only input
            for name in ("item", "ability", "move", "tera", "ptype"):
                emb = getattr(self.encoder, name)
                emb.weight.requires_grad_(False)
                emb.weight.zero_()

    def pokemon_rating(self, cat, stats, types) -> torch.Tensor:
        """f(p) for every Pokémon in the batch; shape = cat['species'].shape."""
        if self.species_only:
            stats = torch.zeros_like(stats)
        return self.rating(self.encoder(cat, stats, types)).squeeze(-1)

    def team_strength(self, cat, stats, types) -> torch.Tensor:
        """s(team) = sum over the last (slot) axis of f(p)."""
        return self.pokemon_rating(cat, stats, types).sum(-1)

    def forward(self, cat, stats, types, side_group) -> torch.Tensor:
        if self.training and self.species_dropout > 0:
            keep = torch.rand_like(cat["species"], dtype=torch.float32) >= self.species_dropout
            cat = dict(cat, species=cat["species"] * keep)
        s = self.team_strength(cat, stats, types)                        # (B, 2)
        return s[:, 0] - s[:, 1] + self.side_bias(side_group).squeeze(-1)
