"""Out-of-sample Model A (sport-only) predictions for every Polymarket market row.

usage: python scripts/deep/ma_predict_markets.py BUILD_DIR MARKET_TABLE.parquet OUT.parquet
          --model '{"encoder":"gru","seq_len":16}' [--seeds 0,1,2] [--epochs 6]

Walk-forward in two folds so that no market is ever predicted by a model that saw its date:
  fold 1: train < 2025-10-01, early stopping on 2025-10-01..2025-12-31
          -> predicts markets up to the last Sackmann date (period A: full features).
  fold 2: train < 2026-03-01, early stopping on 2026-03-01..last Sackmann date
          -> predicts markets after the last Sackmann date (period B). For period B the state
             is carried forward with Polymarket results only (winner known; no score, stats,
             rank or round), so features are thinner than in training. This is reported.
Benchmarks (Elo, logistic regression, LightGBM) are fitted on exactly the same folds.
"""
import argparse
import json
import os
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression

from tennis_predictor.deep.data import LEVELS
from tennis_predictor.deep.experiment import load_data
from tennis_predictor.deep.features import LEVEL_INDEX, STATIC_NAMES, SURFACE_INDEX
from tennis_predictor.deep.model import Standardizer, swap_static
from tennis_predictor.deep.model2 import ModelConfig, Trainer2

ap = argparse.ArgumentParser()
ap.add_argument("build")
ap.add_argument("table")
ap.add_argument("out")
ap.add_argument("--model", required=True)
ap.add_argument("--seeds", default="0,1,2")
ap.add_argument("--epochs", type=int, default=6)
ap.add_argument("--ckpt-dir", default=None)
a = ap.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]
mc = ModelConfig(**json.loads(a.model))
ckpt_dir = a.ckpt_dir or os.path.join(os.path.dirname(a.out), "model_a_ckpt")
os.makedirs(ckpt_dir, exist_ok=True)

d = load_data(a.build)
m = pd.read_parquet(os.path.join(a.build, "matches.parquet"), columns=["date", "winner_id", "loser_id", "tourney_name", "surface"])
last_date = pd.Timestamp(m["date"].max())
tab = pd.read_parquet(a.table)
date = d["date"]
ts = lambda s: np.datetime64(pd.Timestamp(s))
FOLDS = [
    {"name": "fold1", "train_end": "2025-10-01", "val_end": "2026-01-01"},
    {"name": "fold2", "train_end": "2026-03-01", "val_end": str((last_date + pd.Timedelta(days=1)).date())},
]

# ------------------------------------------------------------------ period A join (Sackmann rows)
meta_w = m["winner_id"].astype(str).to_numpy()[d["row"]]
meta_l = m["loser_id"].astype(str).to_numpy()[d["row"]]
recent = np.where(date >= ts("2025-12-20"))[0]
key = {}
for i in recent:
    key.setdefault(frozenset((meta_w[i], meta_l[i])), []).append(i)
cut = pd.Timestamp(last_date, tz="UTC") + pd.Timedelta(days=1)
tab["period"] = np.where(tab["gs"] <= cut, "A", "B")
join_i = np.full(len(tab), -1)
same = np.zeros(len(tab), bool)
for k, r in enumerate(tab.itertuples()):
    if r.period != "A":
        continue
    gsd = np.datetime64(r.gs.tz_convert(None))
    cands = key.get(frozenset((r.id1, r.id2)), [])
    best = min(cands, key=lambda i: abs((date[i] - gsd) / np.timedelta64(1, "D")), default=None)
    if best is None or abs((date[best] - gsd) / np.timedelta64(1, "D")) > 8:
        continue
    ds_p1 = meta_w[best] if d["y"][best] == 1 else meta_l[best]
    result_p1 = 1.0 if meta_w[best] == r.id1 else 0.0
    if result_p1 != r.y:
        continue  # the two sources disagree on the winner: drop rather than guess
    join_i[k], same[k] = best, ds_p1 == r.id1
tab["sack_row"] = join_i
print("period A markets:", int((tab.period == "A").sum()), "joined to Sackmann:", int((join_i >= 0).sum()))

# ------------------------------------------------------------------ period B forward state
with open(os.path.join(a.build, "builder.pkl"), "rb") as f:
    builder = pickle.load(f)
surf_by_event = m.sort_values("date").groupby(
    m["tourney_name"].astype(str).str.replace(r"^[MW]\d+\s+", "", regex=True).str.replace(r"\s+\d+$", "", regex=True).str.lower()
)["surface"].last().to_dict()
level_map = {"I15": "I15", "I25": "I25", "C": "C", "Q": "Q", "TOUR": "A", "ITF?": "I15", "UTR": "I15"}
epoch = pd.Timestamp("1970-01-01", tz="UTC")
B = tab[tab.period == "B"]
fw = {k: [] for k in ("static", "hist1", "hist2", "p1", "p2", "day", "surface", "level")}
fw_index, seen = [], {}
for r in B.itertuples():
    lg = str(r.league).lower().replace("itf ", "").strip()
    lg = pd.Series([lg]).str.replace(r"^[mw]\d+\s+", "", regex=True).str.replace(r"\s+\d+$", "", regex=True).iloc[0]
    level = level_map.get(r.tier, "C")
    day = int((r.gs - epoch).days)
    ctx = dict(day=day, surface=surf_by_event.get(lg, "Hard"), level=level, round_order=8, best_of=3,
               event_key=f"PM-{lg}-{day // 7}")
    dup = seen.get((frozenset((r.id1, r.id2)), day))
    s, h1, h2, i1, i2 = builder.snapshot(r.id1, r.id2, ctx)
    for k, v in zip(fw, (s, h1, h2, i1, i2, day, SURFACE_INDEX.get(ctx["surface"], 0), LEVEL_INDEX[level])):
        fw[k].append(v)
    fw_index.append(r.Index)
    if dup is None:  # apply each real match once even if it has several markets
        w, l = (r.id1, r.id2) if r.y == 1 else (r.id2, r.id1)
        builder.update(w, l, ctx)
        seen[(frozenset((r.id1, r.id2)), day)] = True
fwd = {k: np.array(v) for k, v in fw.items()}
fwd.update(builder.store.arrays())
n_fw = len(fw_index)
fwd["y"] = np.zeros(n_fw, dtype=np.float32)
fwd["aux_sets"] = fwd["aux_mask"] = np.zeros(n_fw, dtype=np.float32)
with open(os.path.join(os.path.dirname(a.out), "builder_forward.pkl"), "wb") as f:
    pickle.dump({"builder": builder, "through": str(B["gs"].max()) if len(B) else str(last_date)}, f)
print("period B markets:", n_fw)

# ------------------------------------------------------------------ fit per fold and predict
eb = STATIC_NAMES.index("elo_blend_diff")
out = {k: np.full(len(tab), np.nan) for k in ("a_elo", "a_logreg", "a_lgbm", "a_deep", "a_deep_std")}
level_col = np.array(["" for _ in range(len(tab))], dtype=object)
rowsA = np.where(join_i >= 0)[0]
level_col[rowsA] = [LEVELS[x] for x in d["level"][join_i[rowsA]]]
level_col[fw_index] = [LEVELS[x] for x in fwd["level"]]


def orient(p, k):
    return np.where(same[k], p, 1 - p)


for fold, target in zip(FOLDS, ("A", "B")):
    tr = np.where(date < ts(fold["train_end"]))[0]
    va = np.where((date >= ts(fold["train_end"])) & (date < ts(fold["val_end"])))[0]
    st, y, w = d["static"], d["y"], d["weight"]
    X2 = lambda r: np.concatenate([st[r], swap_static(st[r])])
    Y2 = lambda r: np.concatenate([y[r], 1 - y[r]])
    elo = LogisticRegression(C=1e6, fit_intercept=False).fit(X2(tr)[:, [eb]], Y2(tr))
    sc = Standardizer().fit(st[tr])
    logreg = LogisticRegression(C=0.05, fit_intercept=False, max_iter=300).fit(sc(X2(tr)), Y2(tr), sample_weight=np.concatenate([w[tr], w[tr]]))
    gbm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=200, subsample=0.8,
                             subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
    gbm.fit(X2(tr), Y2(tr), sample_weight=np.concatenate([w[tr], w[tr]]), eval_set=[(X2(va), Y2(va))],
            callbacks=[lgb.early_stopping(100, verbose=False)])
    trainers = []
    for seed in seeds:
        ck = os.path.join(ckpt_dir, f"{fold['name']}_seed{seed}.pt")
        t = Trainer2(mc, d, epochs=a.epochs, seed=seed)
        if os.path.exists(ck):
            t.load(torch.load(ck, weights_only=False))
        else:
            t.fit(tr, va, weight=w, log=lambda msg, s=seed, f=fold["name"]: print(f"[{f} seed {s}] {msg}", flush=True))
            torch.save(t.state(), ck)
        trainers.append(t)

    def base_preds(S):
        W = swap_static(S)
        return {"a_elo": elo.predict_proba(S[:, [eb]])[:, 1],
                "a_logreg": 0.5 * (logreg.predict_proba(sc(S))[:, 1] + 1 - logreg.predict_proba(sc(W))[:, 1]),
                "a_lgbm": 0.5 * (gbm.predict_proba(S)[:, 1] + 1 - gbm.predict_proba(W)[:, 1])}

    if target == "A":
        rows = join_i[rowsA]
        bp = base_preds(st[rows])
        deep = np.stack([t.predict(rows) for t in trainers])
        for k, v in bp.items():
            out[k][rowsA] = orient(v, rowsA)
        out["a_deep"][rowsA] = orient(deep.mean(0), rowsA)
        out["a_deep_std"][rowsA] = deep.std(0)
    elif n_fw:
        bp = base_preds(fwd["static"])
        preds = []
        for t in trainers:
            t2 = Trainer2(mc, fwd, seed=t.seed)
            t2.load(t.state())
            preds.append(t2.predict(np.arange(n_fw)))
        deep = np.stack(preds)
        for k, v in bp.items():
            out[k][fw_index] = v
        out["a_deep"][fw_index] = deep.mean(0)
        out["a_deep_std"][fw_index] = deep.std(0)
for k, v in out.items():
    tab[k] = v
tab["level"] = level_col
n1 = STATIC_NAMES.index("n1_log")
exp = np.full((len(tab), 2), np.nan)
exp[rowsA] = np.where(same[rowsA, None], d["static"][join_i[rowsA]][:, [n1, n1 + 1]], d["static"][join_i[rowsA]][:, [n1 + 1, n1]])
if n_fw:
    exp[fw_index] = fwd["static"][:, [n1, n1 + 1]]
tab["exp1"], tab["exp2"] = exp[:, 0], exp[:, 1]
res = tab[tab["a_deep"].notna()].reset_index(drop=True)
res.to_parquet(a.out)
print("rows with Model A predictions:", len(res), "(A:", int((res.period == "A").sum()), "B:", int((res.period == "B").sum()), ")")
