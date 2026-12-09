"""Join Kalshi match-winner markets to the Polymarket market table and derive decision-time
cross-venue features plus an executable Kalshi quote.

Kalshi lists one event per match with one YES/NO market per player. Hourly candles carry the
closing bid and ask, so (unlike the Polymarket price history) the spread is observed, not estimated.

All features use the last hourly candle that ENDED at or before the decision time t0.
"""
from __future__ import annotations

import json
from collections import defaultdict
from datetime import datetime

import numpy as np
import pandas as pd

from .polymarket import PlayerIndex, norm

KALSHI_TAKER = 0.07  # fee per contract = 0.07 * p * (1 - p) * series multiplier (API reports type "quadratic", multiplier 1)


def _ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) if s else None


def _quote(c):
    """candle -> (bid, ask) with empty sides as nan."""
    bid = c[1] if c[1] is not None and c[1] > 0 else np.nan
    ask = c[2] if c[2] is not None and c[2] < 1 else np.nan
    return bid, ask


def _best(q1, q2):
    """Combine player 1's YES quote with player 2's (buying YES-2 is selling player 1)."""
    b1, a1 = q1
    b2, a2 = q2
    bid = np.nanmax([b1, 1 - a2]) if np.isfinite(b1) or np.isfinite(a2) else np.nan
    ask = np.nanmin([a1, 1 - b2]) if np.isfinite(a1) or np.isfinite(b2) else np.nan
    return bid, ask


def _at(candles, t):
    """Last candle ending at or before t, plus the next one (or None)."""
    k = -1
    for i, c in enumerate(candles):
        if c[0] <= t:
            k = i
        else:
            break
    return (candles[k] if k >= 0 else None), (candles[k + 1] if k + 1 < len(candles) else None), k


def kalshi_columns(tab: pd.DataFrame, markets_path: str, candles_path: str, matches: pd.DataFrame) -> pd.DataFrame:
    idx = PlayerIndex(matches)
    events = defaultdict(list)
    for line in open(markets_path):
        r = json.loads(line)
        if r.get("error"):
            continue
        events[r["event_ticker"]].append(r)
    by_pair = defaultdict(list)
    for ev, ms in events.items():
        if len(ms) != 2:
            continue
        ids = [idx.resolve(norm(m.get("yes_sub_title") or "")) for m in ms]
        if None in ids or ids[0] == ids[1]:
            continue
        start = _ts(ms[0].get("start_time") or ms[0].get("occurrence_datetime") or ms[0].get("expected_expiration_time"))
        if start is None:
            continue
        by_pair[frozenset(ids)].append({"start": start, "tickers": {i: m["ticker"] for i, m in zip(ids, ms)},
                                        "mult": float(ms[0].get("fee_multiplier") or 1.0)})
    candles = {}
    for line in open(candles_path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not r.get("error") and r.get("candles"):
            candles[r["ticker"]] = sorted(r["candles"])
    cols = {k: np.full(len(tab), np.nan) for k in ("k_bid", "k_ask", "k_ask1_exec", "k_ask2_exec", "k_vol", "k_fee_mult", "k_start_gap_min")}
    matched = np.zeros(len(tab))
    for j, r in enumerate(tab.itertuples()):
        cands = by_pair.get(frozenset((r.id1, r.id2)), [])
        best = min(cands, key=lambda e: abs(e["start"] - r.gs_unix), default=None)
        if best is None or abs(best["start"] - r.gs_unix) > 36 * 3600:
            continue
        c1, c2 = candles.get(best["tickers"][r.id1]), candles.get(best["tickers"][r.id2])
        if not c1 or not c2:
            continue
        matched[j] = 1
        t0 = r.t0
        a1, n1, _ = _at(c1, t0)
        a2, n2, _ = _at(c2, t0)
        if a1 is None or a2 is None:
            continue
        bid, ask = _best(_quote(a1), _quote(a2))
        cols["k_bid"][j], cols["k_ask"][j] = bid, ask
        cols["k_vol"][j] = float(sum(c[4] or 0 for c in c1 if c[0] <= t0) + sum(c[4] or 0 for c in c2 if c[0] <= t0))
        cols["k_fee_mult"][j] = best["mult"]
        cols["k_start_gap_min"][j] = (best["start"] - r.gs_unix) / 60
        # Execution quote: the next hourly close if it is still at least 15 minutes before the start
        # (on either venue's schedule), otherwise the decision-time quote itself.
        limit = min(r.gs_unix, best["start"]) - 900
        e1 = n1 if n1 is not None and n1[0] <= limit else a1
        e2 = n2 if n2 is not None and n2[0] <= limit else a2
        xb, xa = _best(_quote(e1), _quote(e2))
        cols["k_ask1_exec"][j] = xa
        cols["k_ask2_exec"][j] = 1 - xb if np.isfinite(xb) else np.nan
    out = pd.DataFrame(cols, index=tab.index)
    out["k_matched"] = matched
    two = out["k_bid"].notna() & out["k_ask"].notna() & (out["k_ask"] > out["k_bid"] - 1e-9)
    out["k_has"] = two.astype(float)
    mid = ((out["k_bid"] + out["k_ask"]) / 2).clip(0.005, 0.995)
    out["k_mid"] = mid.where(two)
    out["k_spread"] = (out["k_ask"] - out["k_bid"]).where(two, 0.0)
    out["k_logit"] = np.log(mid / (1 - mid)).where(two, 0.0)
    out["k_vol_log"] = np.log1p(out["k_vol"].fillna(0.0))
    return out
