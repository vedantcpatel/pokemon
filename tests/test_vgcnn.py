"""Tests for the neural model package: tensorisation, antisymmetry, training loop."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vgcparse.extract import extract_file
from vgcnn.data import build_dataset
from vgcnn.model import AdditiveRatingNet
from vgcnn.train import fit, evaluate, pokemon_ratings, species_ratings, team_ratings

FIXTURE = Path(__file__).parent / "fixtures" / "sample_logs.json"


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    extract_file(FIXTURE, out, keep_events=False, format_id="gen9vgc2023regd")   # 5 games from 3 formats
    return build_dataset("2023regd", processed=out, min_count=1)


def test_dataset_shapes_and_vocab(ds):
    n = ds.n()
    assert n == 4                                   # one fixture game ended by timeout and is dropped by the cleaning rules
    assert ds.cat["species"].shape == (n, 2, 6) and ds.cat["move"].shape == (n, 2, 6, 4)
    assert ds.stats.shape == (n, 2, 6, 6) and ds.types.shape == (n, 2, 6, 2)
    assert (ds.cat["species"] > 0).all(), "every slot on a full sheet should be in the vocabulary at min_count=1"
    assert (ds.types[..., 0] > 0).all(), "every species should join the reference table for its first type"
    assert set(ds.split) <= {"train", "valid", "test"}
    assert all(k.count("|") == 5 for k in ds.sheet_key.ravel())
    assert all(k.count("|") == 4 for k in ds.config_key.ravel())


def test_antisymmetry(ds):
    torch.manual_seed(0)
    model = AdditiveRatingNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups))
    model.eval()
    cat = {k: torch.from_numpy(v) for k, v in ds.cat.items()}
    stats, types = torch.from_numpy(ds.stats), torch.from_numpy(ds.types)
    sg = torch.zeros(ds.n(), dtype=torch.long)
    with torch.no_grad():
        fwd = model(cat, stats, types, sg)
        swapped = model({k: v.flip(1) for k, v in cat.items()}, stats.flip(1), types.flip(1), sg)
        f = model.pokemon_rating(cat, stats, types)
        perm = torch.randperm(6)
        f_perm = model.pokemon_rating({k: v[:, :, perm] for k, v in cat.items()}, stats[:, :, perm], types[:, :, perm])
    assert torch.allclose(fwd, -swapped, atol=1e-5), "swapping the sides must flip the logit"
    assert torch.allclose(f[:, :, perm], f_perm, atol=1e-6), "the rating of a Pokemon must not depend on its slot"
    assert f.shape == (ds.n(), 2, 6)


def test_fit_and_ratings(ds):
    ds.split[:] = "train"
    ds.split[-1] = "valid"
    model = fit(ds, epochs=2, batch=2, log=lambda *_: None)
    res = evaluate(model, ds, split="valid")
    assert 0 < res["logloss"] < 2 and res["n"] == 1
    cfg = pokemon_ratings(model, ds)
    assert len(cfg) == cfg["config"].nunique() and cfg["games"].sum() == ds.n() * 12
    sp = species_ratings(cfg)
    assert abs(np.average(cfg["rating"], weights=cfg["games"])) < 1e-4, "ratings are centred on the average slot"
    assert set(sp.columns) >= {"rating", "best_config_rating", "n_configs", "games"}
    teams = team_ratings(model, ds)
    assert teams["games"].sum() == ds.n() * 2
