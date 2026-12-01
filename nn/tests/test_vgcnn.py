"""Tests for the neural model package: tensorisation, antisymmetry, training loop."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from vgcparse.extract import extract_file
from vgcnn.data import build_dataset
from vgcnn.model import AdditiveRatingNet, SynergyNet, BringLeadNet
from vgcnn.train import fit, fit_synergy, evaluate, pokemon_ratings, species_ratings, team_ratings, batch
from vgcnn.bringlead import samples, evaluate_sets, fit_bringlead

FIXTURE = Path(__file__).resolve().parents[2] / "shared" / "tests" / "fixtures" / "sample_logs.json"


_PROCESSED = {}


def ds_processed_dir(ds):
    return _PROCESSED[id(ds)]


@pytest.fixture(scope="module")
def ds(tmp_path_factory):
    out = tmp_path_factory.mktemp("processed")
    extract_file(FIXTURE, out, keep_events=False, format_id="gen9vgc2023regd")   # 5 games from 3 formats
    d = build_dataset("2023regd", processed=out, min_count=1)
    _PROCESSED[id(d)] = out
    return d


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


def _swap(b):
    return dict(b, cat={k: v.flip(1) for k, v in b["cat"].items()}, stats=b["stats"].flip(1),
                types=b["types"].flip(1), elo=-b["elo"])


def test_antisymmetry(ds):
    torch.manual_seed(0)
    vs = {k: len(v) for k, v in ds.vocab.items()}
    rows = np.arange(ds.n())
    b = batch(ds, rows)
    b["side_group"] = torch.zeros(ds.n(), dtype=torch.long)
    b["elo"] = torch.linspace(-1, 1, ds.n())
    base = AdditiveRatingNet(vs, len(ds.side_groups), use_elo=True)
    with torch.no_grad():
        base.elo_coef.fill_(0.7)
    models = [base, SynergyNet(base, vs, kind="deepsets"), SynergyNet(base, vs, kind="transformer", matchup_k=3)]
    for m in models[1:]:
        with torch.no_grad():
            m.head[-1].weight.normal_()        # zero-initialised: make the synergy term non-trivial
    for m in models:
        m.eval()
        with torch.no_grad():
            assert torch.allclose(m(b), -m(_swap(b)), atol=1e-5), f"{type(m).__name__}: swapping sides must flip the logit"
    perm = torch.randperm(6)
    with torch.no_grad():
        f = base.pokemon_rating(b["cat"], b["stats"], b["types"])
        f_perm = base.pokemon_rating({k: v[:, :, perm] for k, v in b["cat"].items()}, b["stats"][:, :, perm],
                                     b["types"][:, :, perm])
        g = models[2].synergy(b["cat"], b["stats"], b["types"])
        g_perm = models[2].synergy({k: v[:, :, perm] for k, v in b["cat"].items()}, b["stats"][:, :, perm],
                                   b["types"][:, :, perm])
    assert torch.allclose(f[:, :, perm], f_perm, atol=1e-6), "a Pokemon's rating must not depend on its slot"
    assert torch.allclose(g, g_perm, atol=1e-5), "team synergy must not depend on slot order"


def test_fit_and_ratings(ds):
    ds.split[:] = "train"
    ds.split[-1] = "valid"
    model = fit(ds, epochs=2, size=2, log=lambda *_: None)
    res = evaluate(model, ds, split="valid")
    assert 0 < res["logloss"] < 2 and res["n"] == 1
    cfg = pokemon_ratings(model, ds)
    assert len(cfg) == cfg["config"].nunique() and cfg["games"].sum() == ds.n() * 12
    sp = species_ratings(cfg)
    assert abs(np.average(cfg["rating"], weights=cfg["games"])) < 1e-4, "ratings are centred on the average slot"
    assert set(sp.columns) >= {"rating", "best_config_rating", "n_configs", "games"}
    teams = team_ratings(model, ds)
    assert teams["games"].sum() == ds.n() * 2


def test_synergy_and_bringlead(ds):
    base = fit(ds, epochs=1, size=2, log=lambda *_: None)
    m = fit_synergy(ds, base, kind="transformer", matchup_k=2, epochs=1, size=2, log=lambda *_: None)
    assert all(not p.requires_grad for p in m.base.parameters()), "model 1 stays frozen inside model 2"
    teams = team_ratings(m, ds)
    assert np.allclose(teams["strength"], teams["additive"] + teams["synergy"], atol=1e-4)
    g, side, bt, lt = samples(ds, np.arange(ds.n()))
    assert (lt >= 0).all(), "both leads are always known"
    assert ((bt >= 0) == (ds.brought[g, side].sum(1) == 4)).all()
    bl = fit_bringlead(ds, epochs=1, size=2, log=lambda *_: None)
    res = evaluate_sets(bl, ds, ds.idx("valid"))
    assert 0 <= res["lead"]["exact"] <= 1 and res["lead"]["overlap"] <= 2


def test_preview_and_sets(ds):
    from vgcnn.model import PreviewNet
    from vgcnn.preview import CHOICES, fit_preview, status_scores
    from vgcnn.sets import recommend_sets
    assert CHOICES.shape == (90, 6) and len({tuple(c) for c in CHOICES}) == 90
    assert ((CHOICES > 0).sum(1) == 4).all() and ((CHOICES == 2).sum(1) == 2).all()
    vs = {k: len(v) for k, v in ds.vocab.items()}
    m = PreviewNet(vs, len(ds.side_groups)).eval()
    b = batch(ds, np.arange(ds.n()))
    b["side_group"] = torch.zeros(ds.n(), dtype=torch.long)
    swapped = dict(_swap(b), status=b["status"].flip(1))
    with torch.no_grad():
        assert torch.allclose(m(b), -m(swapped), atol=1e-5), "swapping sides must flip the logit"
    assert (b["status"].numpy() == np.where(ds.lead, 2, np.where(ds.brought, 1, 0))).all()
    lead_only = PreviewNet(vs, len(ds.side_groups), leads_only=True).eval()
    with torch.no_grad():
        s1 = lead_only.rating_with_status(b["cat"], b["stats"], b["types"], torch.ones_like(b["status"]))
        s0 = lead_only.rating_with_status(b["cat"], b["stats"], b["types"], torch.zeros_like(b["status"]))
    assert torch.allclose(s1, s0), "the leads-only variant must not see who was brought"
    mp = fit_preview(ds, leads_only=False, epochs=1, size=2, log=lambda *_: None)
    assert status_scores(mp, ds, np.arange(ds.n())).shape == (ds.n(), 2, 6, 3)
    base = fit(ds, epochs=1, size=2, log=lambda *_: None)
    sets = recommend_sets(base, ds, min_species_slots=1, min_config_slots=1, min_option_slots=1, rounds=1)
    assert len(sets) > 0 and (sets["searched_rating"] >= sets["most_used_rating"] - 1e-6).all()


def test_matchup_and_transitivity(ds):
    from vgcnn.model import MatchupNet
    from vgcnn.transitivity import _fit_gradient, model_matrix
    vs = {k: len(v) for k, v in ds.vocab.items()}
    m = MatchupNet(vs, len(ds.side_groups)).eval()
    with torch.no_grad():
        m.m_head[-1].weight.normal_()
    b = batch(ds, np.arange(ds.n()))
    b["side_group"] = torch.zeros(ds.n(), dtype=torch.long)
    with torch.no_grad():
        assert torch.allclose(m(b), -m(_swap(b)), atol=1e-5), "swapping sides must flip the logit"
    # a perfectly transitive set of results leaves no residual; a pure cycle leaves only residual
    i = np.array([0, 1, 0]); j = np.array([1, 2, 2]); w = np.ones(3)
    s, r = _fit_gradient(i, j, np.array([1.0, 1.0, 2.0]), w, 3)
    assert np.allclose(r, 0, atol=1e-8) and np.isclose(s.sum(), 0)
    _, r = _fit_gradient(i, j, np.array([1.0, 1.0, -1.0]), w, 3)   # 0 beats 1, 1 beats 2, 2 beats 0
    assert np.abs(r).sum() > 1
    mm = model_matrix(fit(ds, epochs=1, size=2, log=lambda *_: None), ds, k=8)
    assert abs(mm["transitive_share"] - 1) < 1e-4, "model 1 is transitive by construction"


def test_turn_model(ds):
    from vgcnn.turns import build_turns, TurnNet, turn_batch, fit_turns, heuristic
    td = build_turns(ds, processed=Path(ds_processed_dir(ds)))
    assert len(td.game) > ds.n() and (td.turn >= 1).all()
    first = td.turn == 1
    assert (td.flags[first][..., 2].sum(-1) == 2).all(), "exactly two revealed per side at turn 1 (the leads)"
    assert (td.flags[first][..., 1] == 0).all() and (td.hp[first] == 100).all()
    m = TurnNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups)).eval()
    b = turn_batch(ds, td, np.arange(len(td.game)))
    b["side_group"] = torch.zeros(len(td.game), dtype=torch.long)
    b["elo"] = torch.zeros(len(td.game))
    sw = dict(_swap(b), hp=b["hp"].flip(1), status=b["status"].flip(1), boosts=b["boosts"].flip(1),
              flags=b["flags"].flip(1), side=b["side"].flip(1))
    with torch.no_grad():
        assert torch.allclose(m(b), -m(sw), atol=1e-5), "swapping sides must flip the logit"
    assert set(np.unique(heuristic(td, np.arange(len(td.game))))) <= {0.0, 0.5, 1.0}


def test_checks(ds):
    from vgcnn.checks import calibration_summary, calibration_table, turn_feature_importance, TURN_GROUPS
    from vgcnn.turns import build_turns, TurnNet
    assert set(ds.result) <= {"ko", "forfeit"}
    rng = np.random.default_rng(0)
    p = rng.uniform(0.05, 0.95, 20000); y = (rng.uniform(size=p.size) < p).astype(float)
    c = calibration_summary(p, y)
    assert c["ece"] < 0.02 and abs(c["calibration_slope"] - 1) < 0.1, "a calibrated forecast should look calibrated"
    assert calibration_table(p, y)["n"].sum() == p.size
    td = build_turns(ds, processed=Path(ds_processed_dir(ds)))
    m = TurnNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups)).eval()
    imp = turn_feature_importance(m, ds, td, np.arange(len(td.game)), reps=1)
    assert len(imp) == len(TURN_GROUPS) and np.isfinite(imp["logloss_increase"]).all()


def test_blackbox(ds):
    from vgcnn.blackbox import Config, BlackBoxNet, context_features, bb_batch, fit_blackbox, bb_predict
    ctx = context_features(ds, processed=Path(ds_processed_dir(ds)))
    assert ctx["side"].shape == (ds.n(), 2, 5) and np.isfinite(ctx["side"]).all()
    assert (ctx["side"][..., 2][ds.split == ds.split[0]] >= 0).all()
    for cfg in (Config(context=["elo", "history", "series"]), Config(pooling="attention", combine="rich"),
                Config(fields=[], stats=False, context=["elo", "history"])):
        m = BlackBoxNet(cfg, {k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups)).eval()
        b = bb_batch(ds, ctx, np.arange(ds.n()))
        b["side_group"] = torch.zeros(ds.n(), dtype=torch.long)
        b["elo"] = torch.zeros(ds.n())
        sw = dict(_swap(b), ctx=b["ctx"].flip(1), shared=b["shared"])
        with torch.no_grad():
            assert torch.allclose(m(b), -m(sw), atol=1e-5), "swapping the players must flip the logit"


def test_benchmark_designs(ds):
    from vgcnn.benchmark import design, FactorizationMachine, _side_tokens, FIELDS
    for kind in ("species", "tokens", "conjunctions", "pairs_within", "pairs_across", "all_pairs"):
        X = design(ds, kind)
        assert X.shape[0] == ds.n()
    from vgcnn.benchmark import design_names
    names = design_names(ds)
    assert len(names) == design(ds, "all_pairs").shape[1]
    tok, n = _side_tokens(ds, FIELDS, True)
    t = torch.from_numpy(tok.astype(np.int64)); g = torch.zeros(ds.n(), dtype=torch.long)
    m = FactorizationMachine(n, 1, k=4)
    with torch.no_grad():
        nn_init = [torch.nn.init.normal_(p, std=0.1) for p in m.parameters()]
        assert torch.allclose(m(t[:, 0], t[:, 1], g) - m.side(g).squeeze(-1),
                              -(m(t[:, 1], t[:, 0], g) - m.side(g).squeeze(-1)), atol=1e-5)


def test_matchup_summaries_antisymmetric():
    from vgcnn.matchups import summarise_cross, masked_cross
    rng = np.random.default_rng(0)
    m = rng.normal(size=(5, 6, 6))
    swapped = -m.transpose(0, 2, 1)                 # the same games seen from team B's side
    a, b = summarise_cross(m, "x"), summarise_cross(swapped, "x")
    for k in a:
        assert np.allclose(a[k], -b[k]), k
    ma, mb = rng.random((5, 6)) < 0.4, rng.random((5, 6)) < 0.4
    a, b = masked_cross(m, ma, mb, "x"), masked_cross(swapped, mb, ma, "x")
    for k in a:
        assert np.allclose(a[k], -b[k]), k


def test_text_pair_scores():
    import pandas as pd
    from vgcnn.dex_text import pair_scores
    rel = pd.DataFrame({"a": ["x", "x", "y", "x"], "rel": ["beats", "beats", "beats", "partner"], "b": ["y", "y", "x", "z"]})
    partner, beats = pair_scores(rel)
    assert beats[("x", "y")] == 1 and beats[("y", "x")] == -1
    assert partner[("x", "z")] == 1 and partner[("z", "x")] == 1


def test_knowledge_net_antisymmetric(ds):
    from vgcnn.pairnet import KnowledgeNet, knowledge_batch, swap_psi
    torch.manual_seed(0)
    n = ds.n()
    rng = np.random.default_rng(0)
    extra = {"summary": rng.normal(size=(n, 3)).astype(np.float32),
             "psi": rng.normal(size=(n, 6, 6, 5)).astype(np.float32),
             "chi": rng.normal(size=(n, 2, 15, 2)).astype(np.float32)}
    model = KnowledgeNet({k: len(v) for k, v in ds.vocab.items()}, len(ds.side_groups), 3)
    with torch.no_grad():
        model.lin.weight.normal_()
    model.eval()
    rows = np.arange(n)
    b = knowledge_batch(ds, extra, rows)
    b["side_group"] = torch.zeros(n, dtype=torch.long)
    s = _swap(b)
    s["summary"] = -b["summary"]
    s["psi"] = swap_psi(b["psi"]).transpose(1, 2)
    s["chi"] = b["chi"].flip(1)
    with torch.no_grad():
        assert torch.allclose(model(b), -model(s), atol=1e-5)


def test_best_members(ds):
    from scipy import sparse
    from vgcnn.best import ridge_member, gbdt_member, network_member, stack, side_groups
    from vgcnn.benchmark import design
    rng = np.random.default_rng(0)
    ds = ds.subset(np.tile(np.arange(ds.n()), 5))
    n = ds.n()
    ds.y[:] = np.arange(n) % 2
    ds.split[:] = np.where(np.arange(n) < 12, "train", np.where(np.arange(n) < 16, "valid", "test"))
    Z = rng.normal(size=(n, 3)).astype(np.float32)
    m, X, e = ridge_member(ds, [design(ds, "tokens"), sparse.csr_matrix(Z)], (1.0,))
    assert m.predict_proba(X).shape == (n, 2)
    m, X, e = ridge_member(ds, [sparse.csr_matrix(Z), side_groups(ds)], (1.0,))
    for tokens in (True, False):
        bst, p, info = gbdt_member(ds, Z, tokens=tokens, rounds=5)
        assert p.shape == (n,) and np.all((p > 0) & (p < 1))
    extra = {"summary": Z, "psi": rng.normal(size=(n, 6, 6, 5)).astype(np.float32),
             "chi": rng.normal(size=(n, 2, 15, 2)).astype(np.float32)}
    for use_base in (True, False):
        states, p = network_member(ds, extra, use_base=use_base, seeds=1, epochs=1, log=lambda *a: None)
        assert p.shape == (n,)
    w, ps, pa = stack({"a": np.full(n, 0.6), "b": np.full(n, 0.4) + 0.01 * np.arange(n)}, ds)
    assert set(w) == {"a", "b"} and ps.shape == (n,)


def test_best_save_and_reload(ds, tmp_path):
    import pandas as pd
    from scipy import sparse
    from vgcnn.best import fit_all, save, load_and_predict
    rng = np.random.default_rng(1)
    ds = ds.subset(np.tile(np.arange(ds.n()), 5))
    n = ds.n()
    ds.y[:] = np.arange(n) % 2
    ds.split[:] = np.where(np.arange(n) < 12, "train", np.where(np.arange(n) < 16, "valid", "test"))
    F = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    extra = {"summary": F.to_numpy(np.float32), "psi": rng.normal(size=(n, 6, 6, 5)).astype(np.float32),
             "chi": rng.normal(size=(n, 2, 15, 2)).astype(np.float32)}
    ctx = {"side": rng.normal(size=(n, 2, 5)).astype(np.float32), "shared": np.zeros((n, 2), np.float32)}
    P = sparse.csr_matrix(rng.choice([-1.0, 0.0, 1.0], size=(n, 4)))
    preds, saved = fit_all(ds, F, extra, ctx, P, tmp_path, seeds=1, epochs=1, log=lambda *a: None)
    save(saved, preds, ds, tmp_path, ["p1", "p2", "p3", "p4"])
    again = load_and_predict(ds, F, extra, ctx, P, tmp_path / "best")
    for k, v in again.items():
        assert np.allclose(v, preds[k], atol=1e-4), k
    # rankings: set ratings, counters, and the stack rebuilt on real and appended games
    from vgcnn.rankings import set_ratings, species_ratings, counters, field_pairs, _append, predict_stack
    sets = set_ratings(ds, tmp_path / "best", 3)
    assert abs(sets["rating"].mean()) < 1 and len(species_ratings(sets, min_set_slots=1)) > 0
    counters(ds, tmp_path / "best", min_meetings=1)
    teams, opp, pairs = field_pairs(ds, top_sheets=2, field=2)
    aug = _append(ds, pairs)
    assert aug.n() == ds.n() + len(pairs)
    assert (aug.config_key[ds.n(), 0] == ds.config_key[pairs[0, 0], pairs[0, 1]]).all()
    assert (aug.config_key[ds.n(), 1] == ds.config_key[pairs[0, 2], pairs[0, 3]]).all()
    rows = np.arange(ds.n())
    p = predict_stack(ds, {"summary": F, **{k: extra[k] for k in ("psi", "chi")}}, tmp_path / "best", rows)
    assert np.allclose(p["stack"], preds["BEST with additive, teams only (stack)"], atol=1e-4)


def test_btprior_pair_means_antisymmetric(ds):
    from vgcnn.btprior import species_pair_means, SOURCES
    rng = np.random.default_rng(2)
    ds = ds.subset(np.arange(ds.n()))
    ds.split[:] = "train"
    mats = {k: rng.normal(size=(ds.n(), 6, 6)) for k in SOURCES}
    M = species_pair_means(ds, mats)
    for k in SOURCES:
        assert np.allclose(M[k], -M[k].T)
    from pathlib import Path
    import pandas as pd
    from vgcnn.btprior import export_prior_tables
    ref = Path(__file__).resolve().parents[2] / "data" / "reference" / "species.csv"
    usage = pd.Series(0.01, index=ds.vocab["species"][1:])
    chi = rng.normal(size=(ds.n(), 2, 15, 2))
    t = export_prior_tables(ds, {"mats": mats, "chi": chi, "smogon": {"usage": usage}}, ref)
    assert len(t["species"]) == len(ds.vocab["species"]) - 1
    assert (t["cross_pairs"]["train_meetings"] > 0).all() and len(t["within_pairs"]) > 0


def test_field_and_bring_features_symmetric():
    from vgcnn.mechanics import game_field, FIELD_KINDS
    from vgcnn.bringfeat import bring_features
    rng = np.random.default_rng(3)
    n = 50
    flags = {f"set_{w}": (rng.random((n, 2, 6)) < 0.08).astype(float) for w in FIELD_KINDS["weather"]}
    speed = rng.integers(50, 200, size=(n, 2, 6)).astype(float)
    swapped = {k: v[:, ::-1] for k, v in flags.items()}
    assert (game_field(flags, speed, FIELD_KINDS["weather"]) == game_field(swapped, speed[:, ::-1], FIELD_KINDS["weather"])).all()
    one = {f"set_{w}": np.zeros((1, 2, 6)) for w in FIELD_KINDS["weather"]}
    one["set_rain"][0, 0, 5] = 1; one["set_sun"][0, 1, 5] = 1           # A sets rain, B sets sun
    spe = np.full((1, 2, 6), 100.0); spe[0, 0, 5] = 60; spe[0, 1, 5] = 150
    assert game_field(one, spe, FIELD_KINDS["weather"])[0] == FIELD_KINDS["weather"].index("rain")   # slower setter's
    spe[0, 0, 5] = 200
    assert game_field(one, spe, FIELD_KINDS["weather"])[0] == FIELD_KINDS["weather"].index("sun")
    m = {"x": rng.normal(size=(n, 6, 6))}
    b, l = rng.random((n, 2, 6)), rng.random((n, 2, 6))
    a = bring_features(m, b, l)
    s = bring_features({"x": -m["x"].transpose(0, 2, 1)}, b[:, ::-1], l[:, ::-1])
    assert np.allclose(a.to_numpy(), -s.to_numpy())


def test_frozen_design_and_engine_helpers(ds):
    """The pieces of the live engine that do not need the Smogon files or node."""
    from vgcnn.benchmark import design, design_keeps
    from vgcnn.engine import parse_paste, to_paste, lead_features, lead_tables, LEAD_PAIRS
    from vgcnn.serve import _clean
    from vgcnn import matchups
    # the same columns rebuilt from the frozen codes, for all games and for one game on its own
    keeps = design_keeps(ds)
    full, frozen = design(ds, "all_pairs"), design(ds, "all_pairs", keeps=keeps)
    assert full.shape == frozen.shape and abs(full - frozen).sum() == 0
    one = design(ds.subset(np.array([1])), "all_pairs", keeps=keeps)
    assert one.shape[1] == full.shape[1] and abs(one - full[[1]]).sum() == 0

    text = ("Fishy (Urshifu-Rapid-Strike) (F) @ Mystic Water\nAbility: Unseen Fist\nLevel: 50\nTera Type: Water\n"
            "EVs: 4 HP / 252 Atk / 252 Spe\nAdamant Nature\n- Surging Strikes\n- Close Combat\n- Taunt\n- Protect\n\n"
            "Flutter Mane @ Choice Specs\nAbility: Protosynthesis\nTera Type: Fairy\n- Moonblast\n- Icy Wind\n\n"
            "Tornadus (M)\nAbility: Prankster\n- Tailwind\n")
    team = parse_paste(text)
    assert [p["species"] for p in team] == ["Urshifu-Rapid-Strike", "Flutter Mane", "Tornadus"]
    assert team[0]["item"] == "Mystic Water" and team[0]["tera"] == "Water" and team[0]["ability"] == "Unseen Fist"
    assert team[0]["moves"] == ["Surging Strikes", "Close Combat", "Taunt", "Protect"] and team[2]["item"] == ""
    assert parse_paste(to_paste(team))[1]["moves"] == ["Moonblast", "Icy Wind"]

    rng = np.random.default_rng(0)
    m = rng.normal(size=(3, 6, 6))
    mean, answer = lead_features(m)
    for x, (i1, i2) in enumerate(LEAD_PAIRS):
        for y, (j1, j2) in ((0, LEAD_PAIRS[0]), (7, LEAD_PAIRS[7]), (14, LEAD_PAIRS[14])):
            ma = np.zeros((3, 6), bool); ma[:, [i1, i2]] = True
            mb = np.zeros((3, 6), bool); mb[:, [j1, j2]] = True
            r = matchups.masked_cross(m, ma, mb, "p")
            assert np.allclose(r["p_mean"], mean[:, x, y]) and np.allclose(r["p_answer"], answer[:, x, y])
    # swapping the teams negates the lead table and transposes it
    sp = np.array([[["a", "b", "c", "d", "e", "f"], ["g", "h", "i", "j", "k", "l"]]], dtype=object)
    lm = {"species": {"a": 0.2, "h": -0.1}, "features": {"lead2_x_mean": {"coef": 0.5, "mean": 0.0, "sd": 2.0},
                                                         "lead2_x_answer": {"coef": 0.3, "mean": 0.0, "sd": 1.0}}}
    t_ab = lead_tables({"x": m[[0]]}, sp, lm)[0]
    t_ba = lead_tables({"x": -m[[0]].transpose(0, 2, 1)}, sp[:, ::-1], lm)[0]
    assert np.allclose(t_ab, -t_ba.T)
    assert _clean({"a": np.float32("nan"), "b": [np.int64(2), np.bool_(True)], "c": np.arange(2)}) == {"a": None, "b": [2, True], "c": [0, 1]}
