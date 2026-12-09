"""Report: do the models know anything the Polymarket price doesn't, and does it survive costs?

usage: python scripts/deep/pm_report.py OUT_DIR   (reads OUT_DIR/pm_predictions.parquet)
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from tennis_predictor.deep.polymarket import SPORTS_TAKER_RATE

out = sys.argv[1]
df = pd.read_parquet(os.path.join(out, "pm_predictions.parquet"))
MODELS = ["elo", "lightgbm", "deep", "deep+lightgbm"]
df["mkt"] = df["p_15m"].fillna(df["p_60m"])
df["mkt_early"] = df["p_360m"]
ok = df["mkt"].between(0.03, 0.97) & (df["n_pre"] >= 3)
df = df[ok].copy()
df["seg"] = df["level"].map({"I15": "ITF", "I25": "ITF", "C": "Challenger", "Q": "Tour qual", "A": "Tour main",
                             "M": "Tour main", "G": "Tour main"}).fillna("Other")
lg = lambda p: np.log(np.clip(p, 1e-4, 1 - 1e-4) / (1 - np.clip(p, 1e-4, 1 - 1e-4)))


def ll(p, y):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


lines = []
P = lambda s="": lines.append(s)

P("## Accuracy against the market (log loss, lower is better)")
tab = []
for (seg, per), g in df.groupby(["seg", "period"]):
    r = {"segment": seg, "period": per, "markets": len(g), "market": ll(g["mkt"], g["y"])}
    for k in MODELS:
        r[k] = ll(g[k], g["y"])
    tab.append(r)
for per, g in df.groupby("period"):
    r = {"segment": "ALL", "period": per, "markets": len(g), "market": ll(g["mkt"], g["y"])}
    for k in MODELS:
        r[k] = ll(g[k], g["y"])
    tab.append(r)
tab = pd.DataFrame(tab).sort_values(["period", "segment"])
P(tab.round(4).to_markdown(index=False))
tab.to_csv(os.path.join(out, "pm_logloss.csv"), index=False)

P("\n## Does the model add information to the price? (logistic regression y ~ logit(market) + logit(model))")
info = []
for k in MODELS:
    X = np.column_stack([lg(df["mkt"]), lg(df[k])])
    yv = df["y"].to_numpy()
    lr = LogisticRegression(C=1e6).fit(X, yv)
    p = lr.predict_proba(X)[:, 1]
    W = p * (1 - p)
    Xa = np.column_stack([np.ones(len(X)), X])
    cov = np.linalg.inv(Xa.T @ (Xa * W[:, None]))
    se = np.sqrt(np.diag(cov))
    coefs = np.r_[lr.intercept_, lr.coef_[0]]
    # Out-of-sample: fit on the earlier half of markets, score on the later half.
    half = len(df) // 2
    lr2 = LogisticRegression(C=1e6).fit(X[:half], yv[:half])
    oos_blend = ll(lr2.predict_proba(X[half:])[:, 1], yv[half:])
    oos_mkt = ll(df["mkt"].to_numpy()[half:], yv[half:])
    info.append({"model": k, "w_market": coefs[1], "w_model": coefs[2], "se_model": se[2], "z_model": coefs[2] / se[2],
                 "later_half_logloss_market": oos_mkt, "later_half_logloss_blend": oos_blend})
info = pd.DataFrame(info)
P(info.round(4).to_markdown(index=False))

P("\n## Betting simulation (flat $1, out-of-sample, taker at mid + half-spread + Polymarket sports fee)")


def sim(g, prob, price, thr, half_spread, fee=True):
    p_m = price.to_numpy()
    q = prob.to_numpy()
    yv = g["y"].to_numpy()
    side1 = q - p_m >= thr
    side2 = (1 - q) - (1 - p_m) >= thr
    paid = np.where(side1, p_m + half_spread, 1 - p_m + half_spread)
    paid = np.clip(paid, 0.01, 0.99)
    win = np.where(side1, yv == 1, yv == 0)
    bet = side1 | side2
    gross = np.where(win, 1 / paid - 1, -1.0)
    feecost = SPORTS_TAKER_RATE * (1 - paid) if fee else 0.0
    pnl = (gross - feecost)[bet]
    if len(pnl) == 0:
        return 0, np.nan, np.nan, np.nan
    rng = np.random.default_rng(0)
    boots = [rng.choice(pnl, len(pnl)).mean() for _ in range(1000)]
    return len(pnl), pnl.mean(), np.percentile(boots, 2.5), np.percentile(boots, 97.5)


rows = []
for seg in ["ALL", "ITF", "Challenger", "Tour qual", "Tour main"]:
    g = df if seg == "ALL" else df[df["seg"] == seg]
    for k in ["deep", "lightgbm", "deep+lightgbm"]:
        for thr in (0.03, 0.05, 0.08):
            for label, hs, fee in (("taker, 1c spread", 0.005, True), ("taker, 4c spread", 0.02, True),
                                   ("maker at mid, no fee (upper bound)", 0.0, False)):
                n, roi, lo, hi = sim(g, g[k], g["mkt"], thr, hs, fee)
                rows.append({"segment": seg, "model": k, "edge>=": thr, "execution": label, "bets": n,
                             "roi": roi, "ci_low": lo, "ci_high": hi})
bets = pd.DataFrame(rows)
bets.to_csv(os.path.join(out, "pm_betting.csv"), index=False)
show = bets[(bets["execution"] != "taker, 4c spread")]
P(show.round(4).to_markdown(index=False))

P("\n## Line-movement test: bet 6h before start at the 6h price, value at the 15-minute price")
g = df[df["mkt_early"].between(0.03, 0.97)].copy()
for k in ["deep", "lightgbm", "deep+lightgbm"]:
    e = g[k] - g["mkt_early"]
    move = g["mkt"] - g["mkt_early"]
    for thr in (0.05, 0.08):
        s = e.abs() >= thr
        sign = np.sign(e[s])
        clv = (move[s] * sign).mean()
        P(f"- {k}, edge >= {thr}: {int(s.sum())} bets, mean price move toward model {clv * 100:+.2f}c, "
          f"share moving toward model {(move[s] * sign > 0).mean():.3f}")

P("\n## Market calibration by price bucket (is there a favourite-longshot bias?)")
b = pd.cut(df["mkt"], [0.03, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.97])
cal = df.groupby(b, observed=True).agg(markets=("y", "size"), price=("mkt", "mean"), won=("y", "mean"))
P(cal.round(4).to_markdown())

text = "\n".join(lines)
open(os.path.join(out, "pm_report.md"), "w").write(text)
print(text)
json.dump({"markets": int(len(df))}, open(os.path.join(out, "pm_report_meta.json"), "w"))
