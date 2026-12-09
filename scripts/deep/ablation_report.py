"""Summarise the Model A ablation runs against the classical benchmarks on identical splits.

usage: python scripts/deep/ablation_report.py BUILD_DIR RUNS_DIR CONFIG.yaml OUT.md

Benchmarks (Elo, logistic regression, LightGBM) are fitted on the same training rows. Differences
are tested with a bootstrap over calendar weeks on the test period. The validation column is the
only one used for model choice.
"""
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from tennis_predictor.deep.experiment import SEGMENTS, load_data, split_rows
from tennis_predictor.deep.data import LEVELS
from tennis_predictor.deep.features import STATIC_NAMES
from tennis_predictor.deep.metrics import block_bootstrap_diff, pointwise_ll, score
from tennis_predictor.deep.model import Standardizer, swap_static

build, runs, cfg_path, out = sys.argv[1:5]
cfg = yaml.safe_load(open(cfg_path))
d = load_data(build)
tr, va, te = split_rows(d, cfg["defaults"]["data"])
st, y, w = d["static"], d["y"], d["weight"]
X2 = lambda r: np.concatenate([st[r], swap_static(st[r])])
Y2 = lambda r: np.concatenate([y[r], 1 - y[r]])
W2 = np.concatenate([w[tr], w[tr]])
eb = STATIC_NAMES.index("elo_blend_diff")
elo = LogisticRegression(C=1e6, fit_intercept=False).fit(X2(tr)[:, [eb]], Y2(tr))
sc = Standardizer().fit(st[tr])
lr = LogisticRegression(C=0.05, fit_intercept=False, max_iter=300).fit(sc(X2(tr)), Y2(tr), sample_weight=W2)
gbm = lgb.LGBMClassifier(n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=200, subsample=0.8,
                         subsample_freq=1, colsample_bytree=0.8, reg_lambda=5.0, verbose=-1, n_jobs=2)
gbm.fit(X2(tr), Y2(tr), sample_weight=W2, eval_set=[(X2(va), Y2(va))], callbacks=[lgb.early_stopping(100, verbose=False)])
sym = lambda f, r: 0.5 * (f(st[r]) + 1 - f(swap_static(st[r])))
P = {"elo": {k: elo.predict_proba(st[r][:, [eb]])[:, 1] for k, r in (("val", va), ("test", te))},
     "logistic_regression": {k: sym(lambda S: lr.predict_proba(sc(S))[:, 1], r) for k, r in (("val", va), ("test", te))},
     "lightgbm": {k: sym(lambda S: gbm.predict_proba(S)[:, 1], r) for k, r in (("val", va), ("test", te))}}
meta = {}
for e in cfg["experiments"]:
    p = os.path.join(runs, e["name"])
    if os.path.exists(os.path.join(p, "metrics.json")):
        P[e["name"]] = {"val": np.load(os.path.join(p, "pred_val.npy")), "test": np.load(os.path.join(p, "pred_test.npy"))}
        meta[e["name"]] = json.load(open(os.path.join(p, "metrics.json")))
    else:
        meta[e["name"]] = None
week = pd.to_datetime(d["date"][te]).strftime("%G-%V").to_numpy()
lev = np.array(LEVELS)[d["level"][te]]
ll = {k: pointwise_ll(v["test"], y[te]) for k, v in P.items()}
L = ["# Model A (sport-only) ablations\n",
     f"Train {cfg['defaults']['data']['train_start']} to {cfg['defaults']['data']['train_end']} ({len(tr):,} matches), "
     f"validation to {cfg['defaults']['data']['val_end']} ({len(va):,}), test to {cfg['defaults']['data']['test_end']} ({len(te):,}). "
     "One seed, six epochs, identical data for every run. Model choice uses the validation column only.\n",
     "| run | validation log loss | test log loss | Brier | accuracy | calibration error | ITF | Challenger | tour main | vs LightGBM (test) | 95% interval | vs existing design | 95% interval | parameters | minutes |",
     "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
ref = "gru16_static"
seg = lambda p, levels: float(p[np.isin(lev, levels)].mean())
for k in sorted(P, key=lambda k: score(P[k]["val"], y[va])["log_loss"]):
    s = score(P[k]["test"], y[te])
    a = block_bootstrap_diff(ll[k], ll["lightgbm"], week)
    b = block_bootstrap_diff(ll[k], ll[ref], week)
    m = meta.get(k) or {}
    L.append(f"| {k} | {score(P[k]['val'], y[va])['log_loss']:.4f} | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['accuracy']:.4f} | {s['ece']:.4f} | "
             f"{seg(ll[k], SEGMENTS['ITF']):.4f} | {seg(ll[k], SEGMENTS['Challenger']):.4f} | {seg(ll[k], SEGMENTS['Tour main']):.4f} | "
             f"{a['mean']:+.4f} | {a['ci_low']:+.4f} to {a['ci_high']:+.4f} | {b['mean']:+.4f} | {b['ci_low']:+.4f} to {b['ci_high']:+.4f} | "
             f"{m.get('params', '-')} | {m.get('minutes', '-')} |")
missing = [k for k, v in meta.items() if v is None]
if missing:
    L.append(f"\nNot completed (compute budget on a 4-core CPU): {', '.join(missing)}.")
L.append(f"\n`{ref}` reproduces the design of the network that existed before this study (GRU over 16 matches plus engineered features).")
open(out, "w").write("\n".join(L) + "\n")
print("\n".join(L))
