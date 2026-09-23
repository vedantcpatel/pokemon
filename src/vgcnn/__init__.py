"""Neural battle-outcome models on the parsed team sheets.

    python -m vgcnn fit       --regulation 2026regf --out outputs/nn/2026regf
    python -m vgcnn synergy   --regulation 2026regf --out outputs/nn/2026regf
    python -m vgcnn bootstrap --regulation 2026regf --out outputs/nn/2026regf
    python -m vgcnn bringlead --regulation 2026regf --out outputs/nn/2026regf

Model 1 (``AdditiveRatingNet``): each Pokemon on a sheet is scored by a shared network
f(species, item, ability, moves, tera, base stats, types); a team's strength is the sum of its six
scores; P(A wins) = sigmoid(s(A) - s(B) + side term [+ Elo term]). f is the Pokemon rating.
Model 2 (``SynergyNet``): model 1 frozen plus a set-network synergy term g(team) and an optional
low-rank matchup term. Model 3 (``BringLeadNet``): which 4 a player brings and which 2 lead.
"""

from .data import build_dataset, Dataset
from .model import AdditiveRatingNet, SynergyNet, BringLeadNet
from .train import fit, fit_synergy, evaluate, baselines

__all__ = ["build_dataset", "Dataset", "AdditiveRatingNet", "SynergyNet", "BringLeadNet", "fit",
           "fit_synergy", "evaluate", "baselines"]
