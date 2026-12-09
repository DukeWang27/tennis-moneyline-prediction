"""Out-of-sample comparison: Elo vs LightGBM vs deep model.

usage: python scripts/deep/benchmark.py BUILD_DIR OUT_DIR [--train-end 2024-07-01 --val-end 2025-01-01 --test-end 2026-01-01]

Train on matches before --train-end, early-stop on [train-end, val-end), and score on
[val-end, test-end). Nothing from the test window is used for fitting anything.
"""
import argparse
import json
import os

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from tennis_predictor.deep.features import STATIC_NAMES
from tennis_predictor.deep.model import DeepTrainer, swap_static

ap = argparse.ArgumentParser()
ap.add_argument("build")
ap.add_argument("out")
ap.add_argument("--train-end", default="2024-07-01")
ap.add_argument("--val-end", default="2025-01-01")
ap.add_argument("--test-end", default="2026-01-01")
ap.add_argument("--epochs", type=int, default=8)
ap.add_argument("--seeds", type=int, default=3)
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

A = np.load(os.path.join(args.build, "dataset.npz"))
m = pd.read_parquet(os.path.join(args.build, "matches.parquet"))
rows = A["row"]
meta = m.iloc[rows][["date", "level", "tourney_name", "winner_name", "loser_name", "retired"]].reset_index(drop=True)
static, seq1, seq2, y = A["static"], A["seq1"], A["seq2"], A["y"]
weight = np.where(meta["retired"].to_numpy(), 0.5, 1.0)
d = meta["date"]
tr = (d < args.train_end).to_numpy()
va = ((d >= args.train_end) & (d < args.val_end)).to_numpy()
te = ((d >= args.val_end) & (d < args.test_end)).to_numpy()
print("train", tr.sum(), "val", va.sum(), "test", te.sum())


def ll(p, yy):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(yy * np.log(p) + (1 - yy) * np.log(1 - p)))


preds = {}
# 1. Elo blend with a fitted logistic scale.
eb = STATIC_NAMES.index("elo_blend_diff")
lr = LogisticRegression(C=1e6, fit_intercept=False).fit(
    np.concatenate([static[tr, eb], -static[tr, eb]])[:, None], np.concatenate([y[tr], 1 - y[tr]]))
preds["elo"] = lr.predict_proba(static[te, eb][:, None])[:, 1]

# 2. LightGBM on the same hand-made features (trained on both orientations, symmetrised).
import lightgbm as lgb

Xtr = np.concatenate([static[tr], swap_static(static[tr])])
ytr = np.concatenate([y[tr], 1 - y[tr]])
wtr = np.concatenate([weight[tr], weight[tr]])
gbm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=200,
                         subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
gbm.fit(Xtr, ytr, sample_weight=wtr,
        eval_set=[(np.concatenate([static[va], swap_static(static[va])]), np.concatenate([y[va], 1 - y[va]]))],
        callbacks=[lgb.early_stopping(100, verbose=False)])
preds["lightgbm"] = 0.5 * (gbm.predict_proba(static[te])[:, 1] + 1 - gbm.predict_proba(swap_static(static[te]))[:, 1])

# 3. Deep model, ensemble of seeds.
deep = []
for s in range(args.seeds):
    t = DeepTrainer(epochs=args.epochs, seed=s)
    t.fit(static[tr], seq1[tr], seq2[tr], y[tr], weight[tr], val=(static[va], seq1[va], seq2[va], y[va]),
          log=lambda msg, s=s: print(f"[seed {s}] {msg}", flush=True))
    deep.append(t.predict(static[te], seq1[te], seq2[te]))
preds["deep"] = np.mean(deep, axis=0)
preds["deep+lightgbm"] = 0.5 * (preds["deep"] + preds["lightgbm"])

yt = y[te]
lv = meta.loc[te, "level"].to_numpy()
groups = {"all": np.ones(len(yt), bool), "ITF (I15+I25)": np.isin(lv, ["I15", "I25"]), "Challenger": lv == "C",
          "Tour qualifying": lv == "Q", "Tour main (G/M/A)": np.isin(lv, ["G", "M", "A"])}
rows_out = []
for g, mask in groups.items():
    for name, p in preds.items():
        rows_out.append({"segment": g, "model": name, "matches": int(mask.sum()), "log_loss": ll(p[mask], yt[mask]),
                         "brier": float(np.mean((p[mask] - yt[mask]) ** 2)),
                         "accuracy": float(np.mean((p[mask] > 0.5) == (yt[mask] == 1)))})
res = pd.DataFrame(rows_out)
res.to_csv(os.path.join(args.out, "benchmark.csv"), index=False)
print(res.pivot(index="segment", columns="model", values="log_loss").round(4))
print(res.pivot(index="segment", columns="model", values="accuracy").round(4))
json.dump({k: vars(args)[k] for k in ("train_end", "val_end", "test_end", "epochs", "seeds")},
          open(os.path.join(args.out, "benchmark_config.json"), "w"))
