"""Paper-trading ledger for open Polymarket men's tennis moneylines (no orders are ever sent).

usage:
  python scripts/deep/paper_trade.py signal ART_DIR BUILD_DIR LEDGER.jsonl [--hours 3] [--edge 0.02] [--stake 100]
  python scripts/deep/paper_trade.py settle ART_DIR BUILD_DIR LEDGER.jsonl
  python scripts/deep/paper_trade.py report LEDGER.jsonl

ART_DIR holds builder_forward.pkl(.gz), model_a_ckpt/fold2_seed*.pt and blend.json; a ready-made
copy is committed under artifacts/paper/. BUILD_DIR holds matches.parquet or matches.csv.gz (player
names). Example:  python scripts/deep/paper_trade.py signal artifacts/paper artifacts/paper paper/ledger.jsonl

signal  logs every resolvable market starting within --hours once (first sighting wins), with the
        live best bid/ask, the model probability and whether the paper rule would bet.
settle  looks up finished markets, records the result and profit, and feeds the winner into the
        forward player state so later signals know about it.
report  ROI, interval over weeks, drawdown for the paper bets so far.

This is the prospective holdout: entries are timestamped before the match and never rewritten.
"""
import argparse
import glob
import gzip
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))

ap = argparse.ArgumentParser()
ap.add_argument("cmd", choices=["signal", "settle", "report"])
ap.add_argument("paths", nargs="+")
ap.add_argument("--hours", type=float, default=3.0)
ap.add_argument("--edge", type=float, default=0.02)
ap.add_argument("--stake", type=float, default=100.0)
a = ap.parse_args()
LEVEL = {"I15": "I15", "I25": "I25", "C": "C", "Q": "Q", "TOUR": "A", "ITF?": "I15", "UTR": "I15"}
EPOCH = pd.Timestamp("1970-01-01", tz="UTC")


def read(path):
    return [json.loads(x) for x in open(path)] if os.path.exists(path) else []


def lg(p):
    p = min(max(p, 0.005), 0.995)
    return np.log(p / (1 - p))


if a.cmd == "report":
    from tennis_predictor.deep.metrics import block_bootstrap_mean, max_drawdown
    rows = pd.DataFrame([r for r in read(a.paths[0]) if r.get("settled")])
    if rows.empty:
        sys.exit("nothing settled yet")
    print(f"markets logged and settled: {len(rows)}")
    from tennis_predictor.deep.metrics import log_loss
    print(f"log loss  model {log_loss(rows['p_model'], rows['y']):.4f}  market mid {log_loss(rows['mid'], rows['y']):.4f}  "
          f"(two-sided books only: spread under 10 cents, n={int((rows['ask'] - rows['bid'] < 0.10).sum())})")
    b = rows[rows["bet_side"] > 0].sort_values("start")
    if len(b):
        wk = pd.to_datetime(b["start"]).dt.strftime("%G-%V").to_numpy()
        bb = block_bootstrap_mean(b["ret"].to_numpy(), wk)
        print(f"paper bets {len(b)}  ROI {b['ret'].mean():+.1%}  95% interval {bb['ci_low']:+.1%} to {bb['ci_high']:+.1%} "
              f"({bb['clusters']} weeks)  profit ${b['pnl'].sum():+,.0f} on ${b['stake'].sum():,.0f}  max drawdown {max_drawdown(b['ret'].to_numpy()):.1f} stakes")
    sys.exit(0)

art, build, ledger_path = a.paths[:3]
from pm_recorder import events, moneylines  # noqa: E402
from tennis_predictor.collect.http import HttpClient  # noqa: E402
from tennis_predictor.collect.polymarket import parse_settlement  # noqa: E402
from tennis_predictor.deep.features import LEVEL_INDEX, SURFACE_INDEX  # noqa: E402
from tennis_predictor.deep.polymarket import PlayerIndex, norm, tier_from_league  # noqa: E402

state_path = os.path.join(art, "builder_live.pkl")
src = next(p for p in (state_path, os.path.join(art, "builder_forward.pkl"), os.path.join(art, "builder_forward.pkl.gz")) if os.path.exists(p))
fw = pickle.load(gzip.open(src, "rb") if src.endswith(".gz") else open(src, "rb"))
builder = fw["builder"]
ledger = read(ledger_path)
seen = {r["market_id"] for r in ledger}


def ctx_for(league, tier, gs):
    day = int((gs - EPOCH).days)
    return dict(day=day, surface="Hard", level=LEVEL.get(tier, "C"), round_order=8, best_of=3,
                event_key=f"PM-{str(league).lower()}-{day // 7}")


if a.cmd == "signal":
    import torch
    from tennis_predictor.deep.model2 import ModelConfig, Trainer2
    blend = json.load(open(os.path.join(art, "blend.json")))
    mp = os.path.join(build, "matches.parquet")
    idx = PlayerIndex(pd.read_parquet(mp) if os.path.exists(mp) else pd.read_csv(os.path.join(build, "matches.csv.gz"), parse_dates=["date"]))
    states = [torch.load(p, weights_only=False) for p in sorted(glob.glob(os.path.join(art, "model_a_ckpt", "fold2_seed*.pt")))]
    now = pd.Timestamp.now(tz="UTC")
    new = []
    for ev in events(closed=False):
        for mk, title, league, outs, toks in moneylines(ev):
            mid_ = str(mk.get("id"))
            gs = pd.to_datetime(str(mk.get("gameStartTime")).replace("+00", "+00:00"), utc=True, errors="coerce")
            if mid_ in seen or pd.isna(gs) or not (now < gs < now + pd.Timedelta(hours=a.hours)):
                continue
            tier = tier_from_league(league, title)
            id1, id2 = idx.resolve(norm(outs[0])), idx.resolve(norm(outs[1]))
            bid, ask = mk.get("bestBid"), mk.get("bestAsk")
            if tier == "W_ITF" or not id1 or not id2 or id1 == id2 or bid is None or ask is None or not (0 < bid < ask < 1):
                continue
            ctx = ctx_for(league, tier, gs)
            s, h1, h2, i1, i2 = builder.snapshot(id1, id2, ctx)
            d = {"static": s[None], "hist1": h1[None], "hist2": h2[None], "p1": np.array([i1]), "p2": np.array([i2]),
                 "day": np.array([ctx["day"]]), "surface": np.array([SURFACE_INDEX.get("Hard", 0)]),
                 "level": np.array([LEVEL_INDEX[ctx["level"]]]), "y": np.zeros(1, np.float32),
                 "aux_sets": np.zeros(1, np.float32), "aux_mask": np.zeros(1, np.float32), **builder.store.arrays()}
            ps = []
            for st in states:
                t = Trainer2(ModelConfig(**st["config"]), d, seed=st["seed"])
                t.load(st)
                ps.append(float(t.predict(np.arange(1))[0]))
            pa = float(np.mean(ps))
            mid = (bid + ask) / 2
            q = float(1 / (1 + np.exp(-(blend["w_market"] * lg(mid) + blend["w_model"] * lg(pa)))))
            rate = float((mk.get("feeSchedule") or {}).get("rate", 0.0)) if mk.get("feesEnabled") else 0.0
            c1, c2 = ask + rate * ask * (1 - ask), (1 - bid) + rate * bid * (1 - bid)
            e1, e2 = q - c1, (1 - q) - c2
            side = 1 if e1 >= e2 else 2
            edge, cost = (e1, c1) if side == 1 else (e2, c2)
            new.append({"market_id": mid_, "logged_at": now.isoformat(), "start": gs.isoformat(), "title": title, "league": league,
                        "tier": tier, "id1": id1, "id2": id2, "bid": bid, "ask": ask, "mid": mid, "fee_rate": rate,
                        "p_model_a": round(pa, 4), "p_model": round(q, 4), "edge": round(edge, 4), "cost": round(cost, 4),
                        "bet_side": side if edge > a.edge else 0, "stake": a.stake if edge > a.edge else 0.0,
                        "liquidity": float(mk.get("liquidityNum") or 0), "settled": False})
            seen.add(mid_)
    with open(ledger_path, "a") as f:
        for r in new:
            f.write(json.dumps(r) + "\n")
    print(f"logged {len(new)} new markets, {sum(r['bet_side'] > 0 for r in new)} paper bets (edge > {a.edge}); state through {fw.get('through')}")
else:  # settle
    http = HttpClient("polymarket", requests_per_second=3)
    open_rows = [r for r in ledger if not r["settled"] and pd.Timestamp(r["start"]) < pd.Timestamp.now(tz="UTC")]
    done = 0
    for i in range(0, len(open_rows), 50):
        chunk = open_rows[i:i + 50]
        qs = "&".join("id=" + r["market_id"] for r in chunk)
        res = http.get_json(f"https://gamma-api.polymarket.com/markets?closed=true&limit=100&{qs}")
        got = {str(m.get("id")): parse_settlement(m) for m in res or []}
        for r in sorted(chunk, key=lambda r: r["start"]):
            s = got.get(r["market_id"])
            if not s or s.get("winner_index") is None:
                continue
            y = 1.0 if s["winner_index"] == 0 else 0.0
            r.update(settled=True, y=y, settled_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
            if r["bet_side"]:
                win = y if r["bet_side"] == 1 else 1 - y
                r["ret"] = win / r["cost"] - 1
                r["pnl"] = r["stake"] * r["ret"]
            w, l = (r["id1"], r["id2"]) if y == 1 else (r["id2"], r["id1"])
            builder.update(w, l, ctx_for(r["league"], r["tier"], pd.Timestamp(r["start"])))
            done += 1
    if done:
        fw["through"] = max(r["start"] for r in ledger if r["settled"])
        with open(state_path, "wb") as f:
            pickle.dump(fw, f)
        with open(ledger_path + ".tmp", "w") as f:
            for r in ledger:
                f.write(json.dumps(r) + "\n")
        os.replace(ledger_path + ".tmp", ledger_path)
    print(f"settled {done} of {len(open_rows)} finished markets")
