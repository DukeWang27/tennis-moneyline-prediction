"""Score models against real Polymarket pre-match prices (men's singles; ATP ids required).

usage: python scripts/deep/pm_evaluate.py BUILD_DIR PM_MONEYLINES_CSV PM_PRICES_JSONL OUT_DIR
          [--train-end 2025-10-01 --val-end 2026-01-01 --seeds 3]

Models are fitted on matches before --train-end (early stopping on [train-end, val-end)) and
are never refitted on the evaluation window, which starts at --val-end.

Two evaluation periods:
  A. val-end .. last Sackmann date: each Polymarket market is joined to the Sackmann match
     (same two player ids, date within 8 days), so features are complete.
  B. after the last Sackmann date: the state engine is carried forward using Polymarket
     results only (winner known, no score/stats), and each market is snapshotted before
     its result is applied.
"""
import argparse
import copy
import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from tennis_predictor.deep.features import STATIC_NAMES, StateEngine
from tennis_predictor.deep.model import DeepTrainer, swap_static
from tennis_predictor.deep.polymarket import PlayerIndex, load_moneylines

ap = argparse.ArgumentParser()
ap.add_argument("build")
ap.add_argument("ml_csv")
ap.add_argument("prices")
ap.add_argument("out")
ap.add_argument("--train-end", default="2025-10-01")
ap.add_argument("--val-end", default="2026-01-01")
ap.add_argument("--seeds", type=int, default=3)
ap.add_argument("--epochs", type=int, default=8)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

A = np.load(os.path.join(args.build, "dataset.npz"))
m = pd.read_parquet(os.path.join(args.build, "matches.parquet"))
static, seq1, seq2, y = A["static"], A["seq1"], A["seq2"], A["y"]
rows, flip = A["row"], A["flip"]
meta = m.iloc[rows].reset_index(drop=True)
weight = np.where(meta["retired"].to_numpy(), 0.5, 1.0)
d = meta["date"]
tr = (d < args.train_end).to_numpy()
va = ((d >= args.train_end) & (d < args.val_end)).to_numpy()
last_date = m["date"].max()

# ---------------------------------------------------------------- fit models (no eval data)
eb = STATIC_NAMES.index("elo_blend_diff")
elo_lr = LogisticRegression(C=1e6, fit_intercept=False).fit(
    np.concatenate([static[tr, eb], -static[tr, eb]])[:, None], np.concatenate([y[tr], 1 - y[tr]]))
gbm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=200,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
gbm.fit(np.concatenate([static[tr], swap_static(static[tr])]), np.concatenate([y[tr], 1 - y[tr]]),
        sample_weight=np.concatenate([weight[tr], weight[tr]]),
        eval_set=[(np.concatenate([static[va], swap_static(static[va])]), np.concatenate([y[va], 1 - y[va]]))],
        callbacks=[lgb.early_stopping(100, verbose=False)])
deeps = []
for s in range(args.seeds):
    t = DeepTrainer(epochs=args.epochs, seed=s)
    t.fit(static[tr], seq1[tr], seq2[tr], y[tr], weight[tr], val=(static[va], seq1[va], seq2[va], y[va]),
          log=lambda msg, s=s: print(f"[seed {s}] {msg}", flush=True))
    deeps.append(t)
with open(os.path.join(args.out, "models.pkl"), "wb") as f:
    pickle.dump({"elo": elo_lr, "lightgbm": gbm, "deep": deeps, "train_end": args.train_end}, f)


def predict_all(st, q1, q2):
    st = np.asarray(st, dtype=np.float32)
    out = {"elo": elo_lr.predict_proba(st[:, eb][:, None])[:, 1],
           "lightgbm": 0.5 * (gbm.predict_proba(st)[:, 1] + 1 - gbm.predict_proba(swap_static(st))[:, 1])}
    out["deep"] = np.mean([t.predict(st, q1, q2) for t in deeps], axis=0)
    out["deep+lightgbm"] = 0.5 * (out["deep"] + out["lightgbm"])
    return out


# ---------------------------------------------------------------- Polymarket rows
ml = load_moneylines(args.ml_csv, args.prices)
ml = ml[ml["gs"] >= pd.Timestamp(args.val_end, tz="UTC")]
idx = PlayerIndex(m)
ml["id1"], ml["id2"] = ml["n1"].map(idx.resolve), ml["n2"].map(idx.resolve)
ml = ml[ml["id1"].notna() & ml["id2"].notna() & (ml["id1"] != ml["id2"]) & (ml["tier"] != "W_ITF")].copy()
print("Polymarket men's markets with both players resolved:", len(ml))

# Period A: join to Sackmann rows.
ev = meta.assign(i=np.arange(len(meta)))
ev = ev[ev["date"] >= pd.Timestamp(args.val_end)]
key = {}
for i, w, l, dt in zip(ev["i"], ev["winner_id"].astype(str), ev["loser_id"].astype(str), ev["date"]):
    key.setdefault(frozenset((w, l)), []).append((dt, i))
part_a = []
for r in ml[ml["gs"] <= pd.Timestamp(last_date, tz="UTC") + pd.Timedelta(days=1)].itertuples():
    cands = key.get(frozenset((r.id1, r.id2)), [])
    gsd = r.gs.tz_convert(None)
    best = min(cands, key=lambda c: abs((c[0] - gsd).days), default=None)
    if best is None or abs((best[0] - gsd).days) > 8:
        continue
    i = best[1]
    w = str(meta.at[i, "winner_id"])
    # Dataset row orientation: y[i]==1 means dataset player1 won. Is Polymarket player1 = dataset player1?
    ds_p1 = w if y[i] == 1 else str(meta.at[i, "loser_id"])
    same = ds_p1 == r.id1
    pm_y_from_results = 1.0 if w == r.id1 else 0.0
    part_a.append({"market_id": r.market_id, "i": i, "same": same, "result_agrees": pm_y_from_results == r.y,
                   "level": meta.at[i, "level"]})
pa = pd.DataFrame(part_a)
print("period A joined:", len(pa), " result agreement:", pa["result_agrees"].mean() if len(pa) else None)
pa = pa[pa["result_agrees"]]
pred_a = predict_all(static[pa["i"]], seq1[pa["i"]], seq2[pa["i"]])
A_rows = ml.set_index("market_id").loc[pa["market_id"]].reset_index()
A_rows["level"] = pa["level"].to_numpy()
A_rows["period"] = "A"
for k, p in pred_a.items():
    A_rows[k] = np.where(pa["same"].to_numpy(), p, 1 - p)

# Period B: carry the engine forward with Polymarket results.
with open(os.path.join(args.build, "engine.pkl"), "rb") as f:
    engine: StateEngine = pickle.load(f)
surf_by_event = m.sort_values("date").groupby(m["tourney_name"].str.replace(r"\s+\d+$", "", regex=True).str.lower())["surface"].last()
level_map = {"I15": "I15", "I25": "I25", "C": "C", "Q": "Q", "TOUR": "A", "ITF?": "I15", "UTR": "I15"}
epoch = pd.Timestamp("1970-01-01", tz="UTC")
B = ml[ml["gs"] > pd.Timestamp(last_date, tz="UTC") + pd.Timedelta(days=1)].copy()
snaps, sq1, sq2, levels = [], [], [], []
for r in B.itertuples():
    lg = str(r.league).lower()
    lg = lg.replace("itf ", "").strip()
    lg = pd.Series([lg]).str.replace(r"^[mw]\d+\s+", "", regex=True).str.replace(r"\s+\d+$", "", regex=True).iloc[0]
    surface = surf_by_event.get(lg, "Hard")
    level = level_map.get(r.tier, "C")
    day = int((r.gs - epoch).days)
    ctx = dict(day=day, surface=surface, level=level, round_order=8, best_of=3, event_key=f"PM-{lg}-{day // 7}")
    s, q1, q2 = engine.snapshot(r.id1, r.id2, **ctx)
    snaps.append(s), sq1.append(q1), sq2.append(q2), levels.append(level)
    w, l = (r.id1, r.id2) if r.y == 1 else (r.id2, r.id1)
    engine.update(w, l, **ctx)
B["level"] = levels
B["period"] = "B"
if len(B):
    pred_b = predict_all(np.array(snaps), np.array(sq1, dtype=np.float16), np.array(sq2, dtype=np.float16))
    for k, p in pred_b.items():
        B[k] = p
with open(os.path.join(args.out, "engine_forward.pkl"), "wb") as f:
    pickle.dump({"engine": engine, "through": str(B["gs"].max()) if len(B) else str(last_date)}, f)
res = pd.concat([A_rows, B], ignore_index=True)
res.to_parquet(os.path.join(args.out, "pm_predictions.parquet"))
print("saved", len(res), "rows; period A", len(A_rows), "period B", len(B))
