"""Leakage and invariance tests for the v2 research pipeline (sequence dataset, Model A, Model B, market features)."""
import numpy as np
import pandas as pd
import pytest

from tennis_predictor.deep import econ
from tennis_predictor.deep.market import DECISION_OFFSET, path_features, trade_features
from tennis_predictor.deep.seqdata import build_v2
from tests.test_deep_model import _frame


def test_history_tokens_are_strictly_earlier_than_the_match():
    _, A = build_v2(_frame(60), start_output="2020-01-01")
    for h in ("hist1", "hist2"):
        idx = A[h]
        used = idx >= 0
        days = np.where(used, A["tok_day"][np.clip(idx, 0, None)], -10**9)
        assert (days < A["day"][:, None]).all(), "a history token is dated on or after its own match"


def test_features_do_not_depend_on_the_match_result():
    df = _frame(30)
    _, A = build_v2(df, start_output="2020-01-01")
    df2 = df.copy()
    last = df2.index[-1]
    df2.loc[last, ["winner_id", "loser_id"]] = df2.loc[last, ["loser_id", "winner_id"]].to_numpy()
    _, B = build_v2(df2, start_output="2020-01-01")
    # same players, result reversed: the pre-match inputs of the last match are identical up to orientation
    a = set(map(tuple, (A["hist1"][-1], A["hist2"][-1])))
    b = set(map(tuple, (B["hist1"][-1], B["hist2"][-1])))
    assert a == b


def test_model_a_variants_are_antisymmetric():
    torch = pytest.importorskip("torch")
    from tennis_predictor.deep.model import swap_static
    from tennis_predictor.deep.model2 import ModelConfig, Trainer2

    _, A = build_v2(_frame(60), start_output="2020-01-10")
    A["weight"] = np.ones(len(A["y"]), dtype=np.float32)
    rows = np.arange(len(A["y"]))
    for cfg in (ModelConfig(encoder="gru", seq_len=16), ModelConfig(encoder="transformer", seq_len=8, attn_pool=True),
                ModelConfig(encoder="lstm", seq_len=8, player_emb=8, emb_min_matches=1, multitask=True)):
        t = Trainer2(cfg, A, epochs=1, batch=16)
        t.fit(rows, rows, weight=A["weight"], log=lambda *_: None)
        p = t.predict(rows)
        S = dict(A)
        S["static"] = swap_static(A["static"])
        S["hist1"], S["hist2"], S["p1"], S["p2"] = A["hist2"], A["hist1"], A["p2"], A["p1"]
        t2 = Trainer2(cfg, S, epochs=1, batch=16)
        t2.load(t.state())
        assert np.allclose(p + t2.predict(rows), 1, atol=1e-4), cfg.encoder
    assert torch is not None


def _history(gs):
    t = np.arange(gs - 30 * 3600, gs + 2 * 3600, 300)
    p = 0.55 + 0.02 * np.sin(t / 7000.0)
    return np.column_stack([t, p]).tolist()


def test_market_features_ignore_everything_after_the_decision_time():
    gs = 1_780_000_000
    h = _history(gs)
    base = path_features(h, gs)
    t0 = gs - DECISION_OFFSET
    # rewrite every bar after t0 (as if the match went in-play and the price collapsed)
    h2 = [[t, p if t <= t0 else 0.02] for t, p in h]
    alt = path_features(h2, gs)
    for k, v in base.items():
        if k in ("p_exec", "p_close"):  # execution and closing references are outcomes of the trade, not inputs
            continue
        assert np.allclose(v, alt[k]), k
    trades = [[t0 - 500, 0.56, 100, 1], [t0 - 100, 0.54, 50, 0], [t0 + 60, 0.10, 5000, 0]]
    a = trade_features(trades, t0)
    b = trade_features(trades[:2], t0)
    assert a == b and a["tr_n"] == 2


def test_model_b_is_the_market_before_training_and_antisymmetric():
    pytest.importorskip("torch")
    from tennis_predictor.deep.model_b import ModelB, ResidualNet
    import torch

    net = ResidualNet(3, 2, path_hidden=4)
    ml = torch.randn(16)
    s, u, path, mask = torch.randn(16, 3), torch.randn(16, 2), torch.randn(16, 10), torch.ones(16, 10)
    logit, corr = net(ml, s, u, path, mask)
    assert torch.allclose(logit, ml) and torch.all(corr == 0)
    rng = np.random.default_rng(0)
    n = 400
    S, U = rng.normal(size=(n, 3)), rng.normal(size=(n, 2))
    m = rng.normal(size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-(m + 0.8 * S[:, 0])))).astype(float)
    P, M = rng.normal(size=(n, 10)).astype(np.float32), np.ones((n, 10), dtype=np.float32)
    mb = ModelB(epochs=5, seeds=(0,), path_hidden=4).fit(m, S, U, y, P, M)
    p, _ = mb.predict(m, S, U, P, M)
    q, _ = mb.predict(-m, -S, U, -P, M)
    assert np.allclose(p + q, 1, atol=1e-5)


def _mkt(n=200, seed=0):
    rng = np.random.default_rng(seed)
    p = rng.uniform(0.2, 0.8, n)
    return pd.DataFrame({
        "market_id": [str(i) for i in range(n)], "gs": pd.date_range("2026-03-01", periods=n, freq="6h", tz="UTC"),
        "tier": "C", "p0": p, "p_exec": p, "p_close": p, "half_spread": 0.02, "fee_rate": 0.05, "tick": 0.001,
        "tr_n": 10.0, "tr_usd": 5000.0, "suspect_live": 0.0, "y": (rng.random(n) < p).astype(float)})


def test_costs_are_charged_and_no_edge_means_no_bets():
    df = _mkt()
    assert len(econ.simulate(df, df["p0"], theta=0.0)) == 0  # a model equal to the market never clears the costs
    q = np.clip(df["p0"] + 0.10, 0, 1)
    theo = econ.simulate(df, q, 0.0, executable=False)
    real = econ.simulate(df, q, 0.0, executable=True)
    assert (real["cost"].to_numpy() > theo["cost"].to_numpy()[: len(real)]).all()
    row = real.iloc[0]
    p = df["p0"].iloc[0] + 0.02
    assert row["cost"] == pytest.approx(p + 0.05 * p * (1 - p))
    assert row["ret"] == pytest.approx(row["win"] / row["cost"] - 1)


def test_unliquid_and_suspect_markets_are_not_executable():
    df = _mkt()
    df.loc[:99, "tr_n"] = 0
    df.loc[100:149, "suspect_live"] = 1
    b = econ.simulate(df, np.clip(df["p0"] + 0.2, 0, 1), 0.0)
    assert set(b["market_id"]) <= set(df["market_id"][150:])
