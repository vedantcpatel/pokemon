"""Neural battle-outcome models on the parsed team sheets.

    python -m vgcnn fit --regulation 2026regf --out outputs/nn/2026regf

Model 1 (``AdditiveRatingNet``): each Pokémon on a sheet is scored by a shared network
f(species, item, ability, moves, tera, base stats, types); a team's strength is the sum of its six
scores; P(A wins) = sigmoid(s(A) - s(B) + side term). f is the Pokémon rating, s the team rating.
"""

from .data import build_dataset, Dataset
from .model import AdditiveRatingNet
from .train import fit, evaluate, baselines

__all__ = ["build_dataset", "Dataset", "AdditiveRatingNet", "fit", "evaluate", "baselines"]
