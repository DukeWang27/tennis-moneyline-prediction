import re

import numpy as np
import pandas as pd
import pytest

from tennis_predictor.deep.data import parse_games
from tennis_predictor.deep.features import STATIC_NAMES, StateEngine, build_dataset
from tennis_predictor.deep.polymarket import PlayerIndex, norm, prices_at, tier_from_league


def _frame(n=40):
    rows = []
    for i in range(n):
        w, l = ("A", "B") if i % 3 else ("B", "C")
        rows.append({
            "tourney_id": f"T{i // 4}", "tourney_name": "M15 Test", "surface": "Hard", "level": "I15",
            "date": pd.Timestamp("2020-01-06") + pd.Timedelta(days=i), "round_order": 8, "best_of": 3,
            "winner_id": w, "loser_id": l, "winner_name": w, "loser_name": l, "walkover": False, "retired": False,
            "w_games": 12, "l_games": 8, "w_sets": 2, "l_sets": 0,
            **{f"{s}_{c}": np.nan for s in ("winner", "loser") for c in ("age", "ht", "rank", "rank_points")},
            "winner_hand": "R", "loser_hand": "R",
            **{f"{p}_{c}": np.nan for p in ("w", "l") for c in ("svpt", "1stWon", "2ndWon")},
        })
    return pd.DataFrame(rows)


def test_swap_pairs_are_mirror_features():
    from tennis_predictor.deep.model import swap_index

    perm = swap_index()
    for i, j in enumerate(perm):
        if i != j:
            assert re.sub("[12]", "#", STATIC_NAMES[i]) == re.sub("[12]", "#", STATIC_NAMES[j])


def test_model_is_antisymmetric():
    torch = pytest.importorskip("torch")
    from tennis_predictor.deep.model import DeepTrainer, swap_static

    _, A = build_dataset(_frame(), start_output="2020-01-10")
    t = DeepTrainer(epochs=1, batch=8)
    t.fit(A["static"], A["seq1"], A["seq2"], A["y"], np.ones(len(A["y"])))
    p = t.predict(A["static"], A["seq1"], A["seq2"])
    q = t.predict(swap_static(A["static"]), A["seq2"], A["seq1"])
    assert np.allclose(p + q, 1, atol=1e-5)
    assert torch is not None


def test_snapshot_does_not_see_its_own_result():
    df = _frame(10)
    eng = StateEngine()
    _, A = build_dataset(df, start_output="2020-01-01", engine=eng)
    # First match: both players brand new, so the Elo difference must be exactly zero.
    assert A["static"][0, STATIC_NAMES.index("elo_diff")] == 0
    # Rebuilding with the last match's result flipped cannot change that match's features.
    df2 = df.copy()
    df2.loc[df2.index[-1], ["winner_id", "loser_id"]] = df2.loc[df2.index[-1], ["loser_id", "winner_id"]].to_numpy()
    _, B = build_dataset(df2, start_output="2020-01-01")
    from tennis_predictor.deep.model import swap_static

    last = len(A["y"]) - 1
    # Same random orientation flag, but winner/loser swapped, so player 1 is the other person:
    # the features must be exactly the mirror image (labels follow the flag, so they are equal).
    assert A["flip"][last] == B["flip"][last]
    assert np.allclose(A["static"][last], swap_static(B["static"][last][None])[0])
    assert np.allclose(A["seq1"][last], B["seq2"][last])
    assert A["y"][last] == B["y"][last]


def test_parse_games():
    assert parse_games("6-4 3-6 7-6(5)") == (16, 16, 2, 1)
    assert parse_games("6-3 2-1 RET") == (8, 4, 1, 0)  # unfinished set counts games, not a set


def test_prices_at_uses_only_earlier_points():
    h = [[100, 0.4], [200, 0.5], [900, 0.9]]
    out = prices_at(h, gs=1000, offsets=(15 * 60,))
    assert out["p_15m"] == 0.4  # gs - 15 min = t 100; later points are ignored


def test_tier_and_names():
    assert tier_from_league("M15 Monastir", "M15 Monastir: A vs B") == "I15"
    assert tier_from_league("W35 Heraklion", "") == "W_ITF"
    assert tier_from_league("Cary", "Cary: A vs B") == "C"
    assert norm("Jérémy  Chardy-Test") == "jeremy chardy test"
    m = pd.DataFrame({"date": [pd.Timestamp("2025-01-01")], "winner_id": ["1"], "loser_id": ["2"],
                      "winner_name": ["Rei Sakamoto"], "loser_name": ["Jules Leroux"]})
    idx = PlayerIndex(m)
    assert idx.resolve(norm("Rei Sakamoto")) == "1"
    assert idx.resolve(norm("Unknown Person")) is None
