"""Paper-trading signals for open Polymarket men's tennis moneylines.

usage: python scripts/deep/pm_live_signals.py EVAL_DIR BUILD_DIR [--edge 0.05] [--hours 24]

Uses models.pkl and engine_forward.pkl written by pm_evaluate.py. Prints each open market with
the model probability, the current best bid/ask and the edge against the ask after the taker fee.
This is for paper trading only: no orders are sent.

Note: the forward engine only knows results up to the time pm_evaluate.py was run. Re-run it
(or feed newer results) before trusting signals for players with recent matches.
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from pm_recorder import events, moneylines  # noqa: E402

from tennis_predictor.deep.features import STATIC_NAMES  # noqa: E402
from tennis_predictor.deep.model import swap_static  # noqa: E402
from tennis_predictor.deep.polymarket import SPORTS_TAKER_RATE, PlayerIndex, norm, tier_from_league  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("eval_dir")
ap.add_argument("build")
ap.add_argument("--edge", type=float, default=0.05)
ap.add_argument("--hours", type=float, default=24)
ap.add_argument("--model", default="deep+lightgbm", choices=["elo", "lightgbm", "deep", "deep+lightgbm"])
a = ap.parse_args()

models = pickle.load(open(os.path.join(a.eval_dir, "models.pkl"), "rb"))
fwd = pickle.load(open(os.path.join(a.eval_dir, "engine_forward.pkl"), "rb"))
engine = fwd["engine"]
m = pd.read_parquet(os.path.join(a.build, "matches.parquet"))
idx = PlayerIndex(m)
eb = STATIC_NAMES.index("elo_blend_diff")
level_map = {"I15": "I15", "I25": "I25", "C": "C", "Q": "Q", "TOUR": "A", "ITF?": "I15", "UTR": "I15"}
now = pd.Timestamp.now(tz="UTC")
epoch = pd.Timestamp("1970-01-01", tz="UTC")
out = []
for ev in events(closed=False):
    for mk, title, league, outs, toks in moneylines(ev):
        gs = pd.to_datetime(str(mk.get("gameStartTime")).replace("+00", "+00:00"), utc=True, errors="coerce")
        if pd.isna(gs) or not (now < gs < now + pd.Timedelta(hours=a.hours)):
            continue
        tier = tier_from_league(league, title)
        if tier == "W_ITF":
            continue
        id1, id2 = idx.resolve(norm(outs[0])), idx.resolve(norm(outs[1]))
        if not id1 or not id2:
            continue
        day = int((gs - epoch).days)
        s, q1, q2 = engine.snapshot(id1, id2, day=day, surface="Hard", level=level_map.get(tier, "C"),
                                    round_order=8, best_of=3, event_key=f"PM-{league}-{day // 7}")
        st = s[None, :]
        p = {"elo": models["elo"].predict_proba(st[:, eb][:, None])[:, 1][0],
             "lightgbm": 0.5 * (models["lightgbm"].predict_proba(st)[:, 1][0] + 1 - models["lightgbm"].predict_proba(swap_static(st))[:, 1][0])}
        p["deep"] = float(np.mean([t.predict(st, q1[None].astype(np.float16), q2[None].astype(np.float16))[0] for t in models["deep"]]))
        p["deep+lightgbm"] = 0.5 * (p["deep"] + p["lightgbm"])
        q = p[a.model]
        bid, ask = mk.get("bestBid"), mk.get("bestAsk")
        if bid is None or ask is None:
            continue
        # Player 1 at the ask, or player 2 at (1 - bid).
        e1 = q - ask - SPORTS_TAKER_RATE * ask * (1 - ask)
        e2 = (1 - q) - (1 - bid) - SPORTS_TAKER_RATE * bid * (1 - bid)
        out.append({"start": gs.strftime("%m-%d %H:%M"), "match": title[:60], "tier": tier, "model_p1": round(q, 3),
                    "bid": bid, "ask": ask, "edge_p1": round(e1, 3), "edge_p2": round(e2, 3),
                    "liquidity": round(float(mk.get("liquidityNum") or 0))})
df = pd.DataFrame(out)
if df.empty:
    print("no resolvable open markets in the window")
else:
    df["best_edge"] = df[["edge_p1", "edge_p2"]].max(axis=1)
    print(df.sort_values("best_edge", ascending=False).to_string(index=False))
    sig = df[df["best_edge"] >= a.edge]
    print(f"\n{len(sig)} markets with edge >= {a.edge} after spread and fee (paper only; see the report before trusting this)")
print(json.dumps({"engine_results_through": fwd["through"]}))
