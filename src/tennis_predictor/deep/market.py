"""Market-side features for Model B, computed strictly from data stamped at or before the
decision time t0 = scheduled start - DECISION_OFFSET.

One row per market (= one sporting event). Snapshots of the same market are never treated as
independent samples: the price path is an *input sequence* of a single training example.

Signed features flip sign when the two players are swapped (they describe player 1 relative
to player 2); unsigned features do not. Model B is built to be antisymmetric in that sense.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .polymarket import PlayerIndex, norm, tier_from_league

DECISION_OFFSET = 3600  # seconds before the scheduled start
LATENCY = 300  # execution is simulated one 5-minute bar after the decision
PATH_STEPS = 48  # 24h of 30-minute steps ending at t0
PATH_STEP = 1800


def _logit(p):
    p = np.clip(p, 0.005, 0.995)
    return np.log(p / (1 - p))


def path_features(h, gs: int) -> dict | None:
    """h = [[t, price_of_player1], ...] at ~5-minute spacing."""
    if not h:
        return None
    t = np.array([x[0] for x in h], dtype=np.int64)
    p = np.array([x[1] for x in h], dtype=float)
    o = np.argsort(t)
    t, p = t[o], p[o]
    t0 = gs - DECISION_OFFSET
    pre = t <= t0
    if pre.sum() < 3:
        return None
    tp, pp = t[pre], p[pre]
    lp = _logit(pp)

    def at(ts):
        k = np.searchsorted(tp, ts, side="right") - 1
        return (pp[k], tp[k]) if k >= 0 else (np.nan, np.nan)

    p0, tq = at(t0)
    out = {"t0": int(t0), "p0": float(p0), "quote_age_min": float((t0 - tq) / 60)}
    # Execution reference: last quote at or before t0 + LATENCY (may use bars after t0 -- this is
    # the price we would trade at, never a model input).
    k = np.searchsorted(t, t0 + LATENCY, side="right") - 1
    out["p_exec"] = float(p[k])
    for name, sec in (("1h", 3600), ("3h", 3 * 3600), ("6h", 6 * 3600), ("12h", 12 * 3600)):
        q, _ = at(t0 - sec)
        out[f"mom_{name}"] = float(_logit(p0) - _logit(q)) if np.isfinite(q) else 0.0
        out[f"has_{name}"] = float(np.isfinite(q))
    out["mom_open"] = float(_logit(p0) - lp[0])
    out["age_h"] = float((t0 - tp[0]) / 3600)
    d = np.diff(lp)
    last6 = tp[1:] > t0 - 6 * 3600
    out["vol_6h"] = float(d[last6].std()) if last6.sum() >= 5 else 0.0
    out["vol_all"] = float(d.std()) if len(d) >= 5 else 0.0
    out["range_all"] = float(lp.max() - lp.min())
    out["n_moves"] = float((np.abs(np.diff(pp)) > 1e-9).sum())
    out["n_bars"] = float(len(pp))
    last_hour = pp[tp > t0 - 3600]
    jump = float(np.abs(np.diff(last_hour)).max()) if len(last_hour) >= 2 else 0.0
    out["suspect_live"] = float(jump > 0.12 or p0 > 0.97 or p0 < 0.03)
    # 30-minute path of absolute logit prices ending at t0; mask marks real data.
    grid = t0 - PATH_STEP * np.arange(PATH_STEPS - 1, -1, -1)
    ki = np.searchsorted(tp, grid, side="right") - 1
    mask = ki >= 0
    path = np.where(mask, lp[np.clip(ki, 0, None)], 0.0)
    out["path"] = path.astype(np.float32)
    out["path_mask"] = mask.astype(np.float32)
    # Closing reference (the last pre-start quote): used ONLY to measure closing-line value.
    kc = np.searchsorted(t, gs - 300, side="right") - 1
    out["p_close"] = float(p[kc]) if kc >= 0 else np.nan
    return out


def trade_features(trades, t0: int, path_t=None, path_p=None) -> dict:
    """trades = [[t, price_p1, size, buy_p1], ...]; only trades at or before t0 are used."""
    out = {"tr_n": 0.0, "tr_usd": 0.0, "tr_usd_1h": 0.0, "tr_usd_6h": 0.0, "tr_imb": 0.0, "tr_last_age_min": 1e4,
           "tr_last_dev": 0.0, "tr_half_spread": np.nan, "tr_max_usd": 0.0}
    if not trades:
        return out
    a = np.array(trades, dtype=float)
    a = a[a[:, 0] <= t0]
    if not len(a):
        return out
    usd = a[:, 2] * np.where(a[:, 3] > 0, a[:, 1], 1 - a[:, 1])  # dollars paid by the buyer of that side
    out["tr_n"] = float(len(a))
    out["tr_usd"] = float(usd.sum())
    out["tr_usd_1h"] = float(usd[a[:, 0] > t0 - 3600].sum())
    out["tr_usd_6h"] = float(usd[a[:, 0] > t0 - 6 * 3600].sum())
    signed = np.where(a[:, 3] > 0, usd, -usd)
    out["tr_imb"] = float(signed.sum() / max(usd.sum(), 1e-9))
    out["tr_last_age_min"] = float((t0 - a[-1, 0]) / 60)
    out["tr_max_usd"] = float(usd.max())
    if path_t is not None and len(path_t):
        k = np.clip(np.searchsorted(path_t, a[:, 0], side="right") - 1, 0, len(path_t) - 1)
        dev = np.abs(a[:, 1] - path_p[k])
        recent = dev[-50:]
        out["tr_half_spread"] = float(np.median(recent))
        out["tr_last_dev"] = float(a[-1, 1] - path_p[k[-1]])
    return out


SIGNED = ["mkt_logit", "mom_1h", "mom_3h", "mom_6h", "mom_12h", "mom_open", "tr_imb", "tr_last_dev"]
UNSIGNED = ["quote_age_min", "age_h", "vol_6h", "vol_all", "range_all", "n_moves", "n_bars", "has_1h", "has_3h",
            "has_6h", "has_12h", "tr_n_log", "tr_usd_log", "tr_usd_1h_log", "tr_usd_6h_log", "tr_last_age_log",
            "half_spread", "fee_rate", "hour_sin", "hour_cos", "abs_mkt_logit"]
TIERS = ["I15", "I25", "C", "Q", "TOUR", "ITF?", "UTR"]


def build_market_table(ml_csv: str, prices_path: str, trades_path: str | None, matches: pd.DataFrame,
                       start: str = "2026-01-01") -> pd.DataFrame:
    ml = pd.read_csv(ml_csv, dtype={"market_id": str, "token1": str, "token2": str, "event_id": str})
    ml = ml[ml["winner"].isin([1, 2]) & ml["game_start"].notna() & (ml["game_start"] >= start)].copy()
    ml["tier"] = [tier_from_league(str(lg), str(t)) for lg, t in zip(ml["league"].fillna(""), ml["title"])]
    idx = PlayerIndex(matches)
    ml["id1"] = ml["player1"].map(lambda s: idx.resolve(norm(s)))
    ml["id2"] = ml["player2"].map(lambda s: idx.resolve(norm(s)))
    ml = ml[ml["id1"].notna() & ml["id2"].notna() & (ml["id1"] != ml["id2"]) & (ml["tier"] != "W_ITF")]
    ml = ml.set_index("market_id")
    trades = {}
    if trades_path:
        with open(trades_path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not r.get("error"):
                    trades[str(r["market_id"])] = r
    recs = []
    with open(prices_path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            mid = str(r["market_id"])
            if mid not in ml.index or not r.get("h"):
                continue
            pf = path_features(r["h"], r["gs"])
            if pf is None:
                continue
            h = sorted(r["h"])
            pt = np.array([x[0] for x in h])
            ppx = np.array([x[1] for x in h], dtype=float)
            tr = trades.get(mid)
            tf = trade_features(tr["trades"] if tr else None, pf["t0"], pt, ppx)
            tf["tr_known"] = float(tr is not None)
            tf["tr_truncated"] = float(bool(tr and tr.get("truncated")))
            recs.append({"market_id": mid, "gs_unix": r["gs"], **pf, **tf})
    px = pd.DataFrame(recs).drop_duplicates("market_id").set_index("market_id")
    df = ml.join(px, how="inner").reset_index()
    df["gs"] = pd.to_datetime(df["gs_unix"], unit="s", utc=True)
    df["y"] = (df["winner"] == 1).astype(float)
    df["mkt_logit"] = _logit(df["p0"])
    df["abs_mkt_logit"] = df["mkt_logit"].abs()
    for c in ("tr_n", "tr_usd", "tr_usd_1h", "tr_usd_6h"):
        df[c + "_log"] = np.log1p(df[c])
    df["tr_last_age_log"] = np.log1p(df["tr_last_age_min"].clip(0, 1e4))
    # Half-spread estimate: trade-based when there are trades, else the tier median of known ones
    # (filled later by the caller using TRAINING rows only); floor at half a tick.
    df["half_spread_raw"] = df["tr_half_spread"]
    hour = df["gs"].dt.hour + df["gs"].dt.minute / 60
    df["hour_sin"], df["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    df["fee_rate"] = df["fee_rate"].fillna(0.0).astype(float)
    df["tick"] = df["tick"].fillna(0.001).astype(float)
    # One event can list more than one moneyline; the event id groups them for clustered statistics.
    df["event_key"] = df["event_id"].astype(str)
    return df.sort_values(["gs", "market_id"]).reset_index(drop=True)


def fill_half_spread(df: pd.DataFrame, fit_mask) -> pd.Series:
    """Fill missing trade-based half-spreads with the tier median computed on ``fit_mask`` rows only."""
    ref = df[fit_mask & df["half_spread_raw"].notna()]
    med = ref.groupby("tier")["half_spread_raw"].median()
    overall = ref["half_spread_raw"].median() if len(ref) else 0.02
    filled = df["half_spread_raw"].fillna(df["tier"].map(med)).fillna(overall)
    return np.maximum(filled, df["tick"] / 2).clip(upper=0.15)
