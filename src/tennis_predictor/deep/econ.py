"""Trading simulation for binary moneyline markets, with explicit costs.

Two modes, always reported side by side:

* theoretical -- buy at the decision-time reference price, no spread, no fee, every market.
* executable  -- buy one latency bar later at reference + estimated half-spread, pay the
  per-market taker fee (rate * p * (1 - p) per share, as charged by Polymarket), and only in
  markets that had real trades before the decision time. Stake is capped by recent traded volume.

Nothing here knows the outcome before the bet is chosen: the decision uses the model probability
and the costs only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .metrics import block_bootstrap_mean, max_drawdown


def simulate_kalshi(df: pd.DataFrame, q, theta: float, stake: float = 100.0, vol_frac: float = 0.10,
                    taker: float = 0.07) -> pd.DataFrame:
    """Buy on Kalshi at the observed hourly-close ask (not an estimate) plus the quadratic taker fee."""
    q = np.asarray(q, dtype=float)
    a1, a2 = df["k_ask1_exec"].to_numpy(), df["k_ask2_exec"].to_numpy()
    mult = df["k_fee_mult"].fillna(1.0).to_numpy()
    c1 = a1 + taker * mult * a1 * (1 - a1)
    c2 = a2 + taker * mult * a2 * (1 - a2)
    e1 = np.where(np.isfinite(c1), q - c1, -np.inf)
    e2 = np.where(np.isfinite(c2), (1 - q) - c2, -np.inf)
    side1 = e1 >= e2
    edge, cost = np.where(side1, e1, e2), np.where(side1, c1, c2)
    size = np.minimum(stake, vol_frac * df["k_vol"].fillna(0.0).to_numpy())
    bet = (edge > theta) & (size > 0) & np.isfinite(q) & (df["suspect_live"].to_numpy() == 0) & (cost > 0.02) & (cost < 0.98)
    y = df["y"].to_numpy()
    win = np.where(side1, y, 1 - y)
    ret = win / cost - 1.0
    out = pd.DataFrame({"market_id": df["market_id"].to_numpy(), "gs": df["gs"].to_numpy(), "tier": df["tier"].to_numpy(),
                        "side": np.where(side1, 1, 2), "edge": edge, "cost": cost, "ret": ret, "stake": size,
                        "pnl": size * ret, "clv": np.nan, "win": win})
    return out[bet].reset_index(drop=True)


def simulate(df: pd.DataFrame, q, theta: float, executable: bool = True, stake: float = 100.0,
             min_trades: int = 3, vol_frac: float = 0.10) -> pd.DataFrame:
    """One row per bet. ``q`` = model probability that player 1 wins. Stakes are in dollars."""
    q = np.asarray(q, dtype=float)
    tick = df["tick"].to_numpy()
    if executable:
        p = df["p_exec"].to_numpy()
        hs = df["half_spread"].to_numpy()
        rate = df["fee_rate"].to_numpy()
        ok = (df["tr_n"].to_numpy() >= min_trades) & (df["suspect_live"].to_numpy() == 0)
        size = np.minimum(stake, vol_frac * df["tr_usd"].to_numpy())
    else:
        p = df["p0"].to_numpy()
        hs = np.zeros(len(df))
        rate = np.zeros(len(df))
        ok = df["suspect_live"].to_numpy() == 0
        size = np.full(len(df), stake)
    ask1 = np.clip(p + hs, tick, 1 - tick)
    ask2 = np.clip(1 - p + hs, tick, 1 - tick)
    c1 = ask1 + rate * ask1 * (1 - ask1)
    c2 = ask2 + rate * ask2 * (1 - ask2)
    e1, e2 = q - c1, (1 - q) - c2
    side1 = e1 >= e2
    edge = np.where(side1, e1, e2)
    cost = np.where(side1, c1, c2)
    bet = ok & (edge > theta) & (size > 0) & np.isfinite(q)
    y = df["y"].to_numpy()
    win = np.where(side1, y, 1 - y)
    ret = win / cost - 1.0  # return per dollar staked
    close = df["p_close"].to_numpy()
    close_side = np.where(side1, close, 1 - close)
    out = pd.DataFrame({
        "market_id": df["market_id"].to_numpy(), "gs": df["gs"].to_numpy(), "tier": df["tier"].to_numpy(),
        "side": np.where(side1, 1, 2), "edge": edge, "cost": cost, "ret": ret, "stake": size,
        "pnl": size * ret, "clv": close_side - cost, "win": win,
    })
    return out[bet].reset_index(drop=True)


def summarize(bets: pd.DataFrame, n_markets: int, n_boot: int = 2000) -> dict:
    """ROI per dollar (flat and volume-capped), week-block bootstrap CI, drawdown, CLV."""
    if len(bets) == 0:
        return {"bets": 0, "bet_rate": 0.0}
    week = pd.to_datetime(bets["gs"]).dt.strftime("%G-%V").to_numpy()
    bb = block_bootstrap_mean(bets["ret"].to_numpy(), week, n_boot)
    ordered = bets.sort_values("gs")
    return {
        "bets": int(len(bets)), "bet_rate": float(len(bets) / max(n_markets, 1)),
        "roi": float(bets["ret"].mean()), "roi_ci_low": bb["ci_low"], "roi_ci_high": bb["ci_high"],
        "p_roi_gt_0": bb["p_ge_0"], "weeks": bb["clusters"],
        "win_rate": float(bets["win"].mean()), "avg_cost": float(bets["cost"].mean()),
        "avg_edge": float(bets["edge"].mean()), "clv": float(bets["clv"].mean(skipna=True)) if bets["clv"].notna().any() else None,
        "staked": float(bets["stake"].sum()), "pnl": float(bets["pnl"].sum()),
        "roi_dollar": float(bets["pnl"].sum() / max(bets["stake"].sum(), 1e-9)),
        "max_drawdown_units": max_drawdown(ordered["ret"].to_numpy()),
        "max_drawdown_dollars": max_drawdown(ordered["pnl"].to_numpy()),
    }
