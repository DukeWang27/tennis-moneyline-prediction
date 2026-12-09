"""Model B walk-forward on the development period, and the one-shot locked-holdout evaluation.

usage: python scripts/deep/mb_run.py TABLE_WITH_MODEL_A.parquet OUT_DIR [--config configs/model_b.yaml]
       python scripts/deep/mb_run.py TABLE OUT_DIR --holdout --frozen configs/model_b_frozen.yaml

Development mode never reads a row of the holdout period. Holdout mode refits every model on the
whole development period, predicts the holdout once, and writes a stamp file; it refuses to run
a second time.

Every model outputs P(player 1 wins) for one row per market at the decision time. Models:
  market        raw price                         market_cal   one-parameter recalibration
  a_elo/a_logreg/a_lgbm/a_deep   sport-only Model A and its benchmarks (out-of-sample)
  blend         logistic blend of market and Model A log-odds
  lgbm_resid    LightGBM residual on market log-odds (all features)
  mb_market     residual net, market features only
  mb_sport      residual net, market price + Model A disagreement only
  mb_full       residual net, market + sport features
  mb_full_path  + GRU over the 24h price path (trained from scratch)
  mb_full_ssl   + GRU pretrained by self-supervision on unlabeled price paths (frozen)
  mb_full_hpo   mb_full with per-fold hyperparameter choice on the inner validation slice
If the table carries Kalshi columns (see deep/kalshi.py):
  kalshi_mid    Kalshi mid-price where quoted, else the Polymarket price
  venue_blend   logistic blend of the two venues' log-odds
  mb_full_kalshi  mb_full + cross-venue disagreement, Kalshi spread and volume
and every model is also simulated on Kalshi at the observed ask.
"""
import argparse
import json
import os
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml
from sklearn.linear_model import LogisticRegression

from tennis_predictor.deep import econ
from tennis_predictor.deep.market import SIGNED, TIERS, UNSIGNED, fill_half_spread
from tennis_predictor.deep.metrics import block_bootstrap_diff, pointwise_ll, score
from tennis_predictor.deep.model_b import ModelB, pretrain_path_encoder

ap = argparse.ArgumentParser()
ap.add_argument("table")
ap.add_argument("out")
ap.add_argument("--config", default="configs/model_b.yaml")
ap.add_argument("--holdout", action="store_true")
ap.add_argument("--frozen", default=None)
ap.add_argument("--models", default=None, help="comma list (development mode only)")
ap.add_argument("--train-cap", type=int, default=0, help="keep only the most recent N training rows (learning curves)")
ap.add_argument("--first-test-month", default=None)
ap.add_argument("--ssl-paths", default=None, help="parquet with extra unlabeled paths for pretraining")
a = ap.parse_args()
cfg = yaml.safe_load(open(a.config))
os.makedirs(a.out, exist_ok=True)
DEV_END = pd.Timestamp(cfg["dev_end"], tz="UTC")
HOLD_END = pd.Timestamp(cfg["holdout_end"], tz="UTC")
stamp = os.path.join(a.out, "HOLDOUT_USED.json")
if a.holdout:
    if os.path.exists(stamp):
        sys.exit("The locked holdout has already been evaluated (see HOLDOUT_USED.json). Refusing to run again.")
    if not a.frozen:
        sys.exit("--holdout requires --frozen with the frozen configuration chosen on development data.")


def lg(p):
    p = np.clip(np.asarray(p, dtype=float), 0.005, 0.995)
    return np.log(p / (1 - p))


def sig(z):
    return 1 / (1 + np.exp(-z))


tab = pd.read_parquet(a.table)
tab = tab[tab["gs"] < (HOLD_END if a.holdout else DEV_END)].sort_values(["gs", "market_id"]).reset_index(drop=True)
for c in ("a_elo", "a_logreg", "a_lgbm", "a_deep"):
    tab["d_" + c] = lg(tab[c]) - tab["mkt_logit"]
tab["exp_diff"] = tab["exp1"] - tab["exp2"]
tab["exp_sum"] = tab["exp1"] + tab["exp2"]
tab["period_b"] = (tab["period"] == "B").astype(float)
for t in TIERS:
    tab["tier_" + t] = (tab["tier"] == t).astype(float)
PATH = np.stack(tab["path"].map(np.asarray).to_numpy()).astype(np.float32)
MASK = np.stack(tab["path_mask"].map(np.asarray).to_numpy()).astype(np.float32)
Y = tab["y"].to_numpy()
ML = tab["mkt_logit"].to_numpy()
GS = tab["gs"]

S_MKT = [c for c in SIGNED if c != "mkt_logit"] + ["mkt_logit"]
U_MKT = UNSIGNED + ["tier_" + t for t in TIERS]
S_SPORT = ["d_a_deep", "d_a_elo", "d_a_lgbm", "exp_diff"]
U_SPORT = ["a_deep_std", "exp_sum", "period_b"]
FEATS = {
    "mb_market": (S_MKT, U_MKT, 0),
    "mb_sport": (["mkt_logit"] + S_SPORT, ["abs_mkt_logit"] + U_SPORT, 0),
    "mb_full": (S_MKT + S_SPORT, U_MKT + U_SPORT, 0),
    "mb_full_path": (S_MKT + S_SPORT, U_MKT + U_SPORT, 16),
    "mb_full_ssl": (S_MKT + S_SPORT, U_MKT + U_SPORT, 16),
    "mb_full_hpo": (S_MKT + S_SPORT, U_MKT + U_SPORT, 0),
}
HAS_K = "k_has" in tab.columns
if HAS_K:
    tab["k_diff"] = np.where(tab["k_has"] > 0, tab["k_logit"] - tab["mkt_logit"], 0.0)
    FEATS["mb_full_kalshi"] = (S_MKT + S_SPORT + ["k_diff"], U_MKT + U_SPORT + ["k_has", "k_spread", "k_vol_log"], 0)
    FEATS["mb_market_kalshi"] = (S_MKT + ["k_diff"], U_MKT + ["k_has", "k_spread", "k_vol_log"], 0)
ALL = ["market", "market_cal", "a_elo", "a_logreg", "a_lgbm", "a_deep", "blend", "lgbm_resid"] + list(FEATS) + (["kalshi_mid", "venue_blend"] if HAS_K else [])
models = a.models.split(",") if a.models and not a.holdout else ALL


def fit_predict(tr: np.ndarray, te: np.ndarray, log) -> dict:
    """tr, te are row positions (chronological). Everything is fitted on tr only."""
    fit_mask = np.zeros(len(tab), bool)
    fit_mask[tr] = True
    tab["half_spread"] = fill_half_spread(tab, fit_mask)  # tier medians from training rows only
    out = {}
    ok = tab["suspect_live"].to_numpy()[tr] == 0  # never learn from prices that may be in-play
    tr = tr[ok]
    for m in ("a_elo", "a_logreg", "a_lgbm", "a_deep"):
        out[m] = tab[m].to_numpy()[te]
    out["market"] = tab["p0"].to_numpy()[te]
    aug = lambda X: np.concatenate([X, -X])
    y2 = np.concatenate([Y[tr], 1 - Y[tr]])
    if "market_cal" in models:
        c = LogisticRegression(C=1e6, fit_intercept=False).fit(aug(ML[tr, None]), y2)
        out["market_cal"] = c.predict_proba(ML[te, None])[:, 1]
    if "blend" in models:
        X = np.column_stack([ML, lg(tab["a_deep"])])
        c = LogisticRegression(C=1e6, fit_intercept=False).fit(aug(X[tr]), y2)
        out["blend"] = c.predict_proba(X[te])[:, 1]
        log(f"blend weights market {c.coef_[0][0]:.3f} model_a {c.coef_[0][1]:.3f}")
        if a.holdout:
            json.dump({"w_market": float(c.coef_[0][0]), "w_model": float(c.coef_[0][1]), "fitted_on": "development period"},
                      open(os.path.join(a.out, "blend.json"), "w"))
    if HAS_K and "kalshi_mid" in models:
        out["kalshi_mid"] = np.where(tab["k_has"].to_numpy()[te] > 0, tab["k_mid"].fillna(0.5).to_numpy()[te], tab["p0"].to_numpy()[te])
    if HAS_K and "venue_blend" in models:
        X = np.column_stack([ML, tab["k_diff"].to_numpy()])
        c = LogisticRegression(C=1e6, fit_intercept=False).fit(aug(X[tr]), y2)
        out["venue_blend"] = c.predict_proba(X[te])[:, 1]
        log(f"venue_blend weights polymarket {c.coef_[0][0]:.3f} kalshi-minus-polymarket {c.coef_[0][1]:.3f}")
    if "lgbm_resid" in models:
        Sx, Ux = tab[S_MKT + S_SPORT].to_numpy(float), tab[U_MKT + U_SPORT].to_numpy(float)
        cut = int(len(tr) * 0.8)
        f, v = tr[:cut], tr[cut:]
        mk = lambda r: (np.concatenate([np.column_stack([Sx[r], Ux[r]]), np.column_stack([-Sx[r], Ux[r]])]),
                        np.concatenate([Y[r], 1 - Y[r]]), np.concatenate([ML[r], -ML[r]]))
        Xf, yf, bf = mk(f)
        Xv, yv, bv = mk(v)
        g = lgb.train({"objective": "binary", "learning_rate": 0.02, "num_leaves": 7, "min_data_in_leaf": 200,
                       "feature_fraction": 0.7, "bagging_fraction": 0.8, "bagging_freq": 1, "lambda_l2": 20.0, "verbose": -1},
                      lgb.Dataset(Xf, yf, init_score=bf), num_boost_round=600,
                      valid_sets=[lgb.Dataset(Xv, yv, init_score=bv)], callbacks=[lgb.early_stopping(40, verbose=False)])
        r = lambda X: g.predict(X, raw_score=True, num_iteration=g.best_iteration)
        corr = 0.5 * (r(np.column_stack([Sx[te], Ux[te]])) - r(np.column_stack([-Sx[te], Ux[te]])))
        out["lgbm_resid"] = sig(ML[te] + corr)
        log(f"lgbm_resid trees {g.best_iteration}")
    enc = None
    if "mb_full_ssl" in models:
        P, M = PATH[tr], MASK[tr]
        if a.ssl_paths:  # unlabeled paths; rows are restricted to those that ended before this fold's test start
            extra = pd.read_parquet(a.ssl_paths)
            extra = extra[extra["t0"] < int(GS.iloc[te[0]].timestamp()) - 86400 * cfg["embargo_days"]]
            if len(extra):
                P = np.concatenate([P, np.stack(extra["path"].map(np.asarray).to_numpy()).astype(np.float32)])
                M = np.concatenate([M, np.stack(extra["path_mask"].map(np.asarray).to_numpy()).astype(np.float32)])
        enc, info = pretrain_path_encoder(P, M, hidden=16, epochs=6, log=lambda s: None)
        log(f"ssl pretrain on {len(P)} paths: next-step mse {info['mse']:.5f} vs predict-zero {info['baseline_mse']:.5f}")
    for name, (sc, uc, ph) in FEATS.items():
        if name not in models:
            continue
        S, U = tab[sc].to_numpy(float), tab[uc].to_numpy(float)
        kw = dict(cfg["model_b"])
        kw["seeds"] = tuple(kw["seeds"])
        args_tr = (ML[tr], S[tr], U[tr], Y[tr], PATH[tr], MASK[tr])
        if name == "mb_full_hpo":
            best = None
            for g in cfg["hpo_grid"]:
                mb = ModelB(**{**kw, **g, "seeds": kw["seeds"][:2]}).fit(*args_tr)
                vl = float(np.mean(mb.val_losses))
                if best is None or vl < best[0]:
                    best = (vl, g)
            kw.update(best[1])
            log(f"hpo chose {best[1]} (inner val {best[0]:.4f})")
        mb = ModelB(**kw, path_hidden=ph, pretrained=enc if name == "mb_full_ssl" else None,
                    freeze_path=name == "mb_full_ssl").fit(*args_tr)
        p, sd = mb.predict(ML[te], S[te], U[te], PATH[te], MASK[te])
        out[name] = p
        out[name + "__std"] = sd
        log(f"{name}: inner val {np.mean(mb.val_losses):.4f} vs market {mb.val_market:.4f}")
    return out


def evaluate(pred: pd.DataFrame, names, label: str) -> dict:
    """pred: rows of ``tab`` plus one probability column per model."""
    clean = pred[pred["suspect_live"] == 0].reset_index(drop=True)
    week = clean["gs"].dt.strftime("%G-%V").to_numpy()
    y = clean["y"].to_numpy()
    res = {"label": label, "n_markets": int(len(pred)), "n_clean": int(len(clean)), "forecast": {}, "trading": {}, "segments": {}}
    base = pointwise_ll(clean["market"], y)
    for m in names:
        s = score(clean[m], y)
        s["vs_market"] = block_bootstrap_diff(pointwise_ll(clean[m], y), base, week)
        res["forecast"][m] = s
    seg = {"tier": clean["tier"], "period": clean["period"], "month": clean["gs"].dt.strftime("%Y-%m"),
           "prob": pd.cut(np.maximum(clean["p0"], 1 - clean["p0"]), [0.5, 0.6, 0.7, 0.8, 0.9, 1.0], include_lowest=True).astype(str),
           "liquidity": pd.cut(clean["tr_usd"], [-1, 0, 500, 5000, 1e12], labels=["no trades", "<$500", "$500-5k", ">$5k"]).astype(str)}
    for k, col in seg.items():
        res["segments"][k] = {}
        for v in sorted(col.unique()):
            mk = (col == v).to_numpy()
            if mk.sum() < 50:
                continue
            res["segments"][k][v] = {m: {"n": int(mk.sum()), "log_loss": float(pointwise_ll(clean[m], y)[mk].mean()),
                                         "vs_market": float((pointwise_ll(clean[m], y) - base)[mk].mean())} for m in names}
    if HAS_K:
        kk = clean["k_has"].to_numpy() > 0
        res["kalshi_coverage"] = {"matched": int(clean["k_matched"].sum()), "two_sided": int(kk.sum()),
                                  "median_spread": float(clean["k_spread"][kk].median()) if kk.any() else None}
        res["kalshi_subset"] = {m: {"n": int(kk.sum()), "log_loss": float(pointwise_ll(clean[m], y)[kk].mean()),
                                    "vs_market": block_bootstrap_diff(pointwise_ll(clean[m], y)[kk], base[kk], week[kk])} for m in names} if kk.sum() > 100 else {}
    for m in names:
        if m == "market" and not HAS_K:
            continue
        res["trading"][m] = {}
        for th in cfg["thetas"]:
            row = {}
            for mode in ("theoretical", "executable"):
                b = econ.simulate(pred, pred[m], th, executable=mode == "executable", stake=cfg["stake"],
                                  min_trades=cfg["min_trades"], vol_frac=cfg["vol_frac"])
                row[mode] = econ.summarize(b, len(pred))
                if mode == "executable" and len(b):
                    row["by_tier"] = {t: {"bets": int(len(g)), "roi": float(g["ret"].mean())} for t, g in b.groupby("tier")}
            if HAS_K:
                row["kalshi"] = econ.summarize(econ.simulate_kalshi(pred, pred[m], th, stake=cfg["stake"], vol_frac=cfg["vol_frac"]), len(pred))
            res["trading"][m][str(th)] = row
    return res


log = lambda s: print(s, flush=True)
if not a.holdout:
    months = sorted(m for m in GS.dt.strftime("%Y-%m").unique() if m >= (a.first_test_month or cfg["first_test_month"]))
    parts = []
    for mth in months:
        start = pd.Timestamp(mth + "-01", tz="UTC")
        tr = np.where(GS < start - pd.Timedelta(days=cfg["embargo_days"]))[0]
        te = np.where(GS.dt.strftime("%Y-%m") == mth)[0]
        if len(tr) < 1000 or not len(te):
            continue
        if a.train_cap:
            tr = tr[-a.train_cap:]
        log(f"=== fold {mth}: train {len(tr)} test {len(te)}")
        out = fit_predict(tr, te, log)
        part = tab.iloc[te].drop(columns=["path", "path_mask"]).copy()
        part["half_spread"] = tab["half_spread"].to_numpy()[te]
        for k, v in out.items():
            part[k] = v
        parts.append(part)
    pred = pd.concat(parts).reset_index(drop=True)
    pred.to_parquet(os.path.join(a.out, "dev_predictions.parquet"))
    res = evaluate(pred, [m for m in models if m in pred], "development walk-forward")
    res["models_evaluated"] = len(models)
    res["trading_cells"] = len(models) * len(cfg["thetas"])
    json.dump(res, open(os.path.join(a.out, "dev_results.json"), "w"), indent=1)
else:
    frozen = yaml.safe_load(open(a.frozen))
    models = [m for m in frozen["models"] if m in ALL]
    tr = np.where(GS < DEV_END - pd.Timedelta(days=cfg["embargo_days"]))[0]
    te = np.where(GS >= DEV_END)[0]
    json.dump({"evaluated_at": str(pd.Timestamp.utcnow()), "frozen": frozen, "n_holdout": int(len(te))}, open(stamp, "w"), indent=1)
    out = fit_predict(tr, te, log)
    pred = tab.iloc[te].drop(columns=["path", "path_mask"]).copy()
    pred["half_spread"] = tab["half_spread"].to_numpy()[te]
    for k, v in out.items():
        pred[k] = v
    pred = pred.reset_index(drop=True)
    pred.to_parquet(os.path.join(a.out, "holdout_predictions.parquet"))
    res = evaluate(pred, [m for m in models if m in pred], "locked holdout")
    res["frozen"] = frozen
    json.dump(res, open(os.path.join(a.out, "holdout_results.json"), "w"), indent=1)
print("done")
