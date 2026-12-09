"""Polymarket tennis moneylines: pre-match prices, player identity matching, tiers, fees.

Inputs are produced by ``scripts/deep/pm_fetch_events.py`` + ``pm_extract_moneylines.py`` (event dump -> moneyline CSV) and
``scripts/deep/pm_fetch_prices.py`` (CLOB price history per market).
"""
from __future__ import annotations

import json
import re
import unicodedata

import numpy as np
import pandas as pd

# Polymarket fee schedule for sports (docs.polymarket.com/trading/fees, checked Dec 2026):
# taker fee = shares * 0.05 * p * (1 - p); makers pay no fee. Per $1 staked at price p that is
# 0.05 * (1 - p) dollars.
SPORTS_TAKER_RATE = 0.05

TOUR_WORDS = (
    "Open", "Masters", "Championship", "Wimbledon", "Roland Garros", "Classic", "Cup", "Finals",
    "Internazionali", "Qualification",
)


def norm(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).casefold()
    s = re.sub(r"[^a-z ]+", " ", s.replace("-", " "))
    return re.sub(r"\s+", " ", s).strip()


def tier_from_league(league: str, title: str) -> str:
    """Best-effort competition level from Polymarket's league/title text."""
    text = f"{league} {title}"
    m = re.search(r"\b([MW])(15|25|35|40|50|60|75|80|100)\b", text)
    if m:
        if m.group(1) == "W":
            return "W_ITF"
        return "I15" if m.group(2) == "15" else "I25"
    if re.search(r"\bITF\b", text):
        return "ITF?"
    if title.startswith("UTR"):
        return "UTR"
    if re.search(r"Qualification|Qualifying", text):
        return "Q"
    if any(w in league for w in TOUR_WORDS):
        return "TOUR"
    return "C"  # bare city names are Challengers (or WTA 125s; filtered by player match)


def prices_at(history: list, gs: int, offsets=(15 * 60, 60 * 60, 6 * 3600, 24 * 3600)) -> dict:
    """Last price at or before gs - offset for each offset, plus the first price seen."""
    out = {}
    if not history:
        return out
    t = np.array([h[0] for h in history])
    p = np.array([h[1] for h in history], dtype=float)
    order = np.argsort(t)
    t, p = t[order], p[order]
    for off in offsets:
        k = np.searchsorted(t, gs - off, side="right") - 1
        out[f"p_{off // 60}m"] = float(p[k]) if k >= 0 else np.nan
        out[f"age_{off // 60}m"] = float((gs - off - t[k]) / 60) if k >= 0 else np.nan
    out["p_first"], out["t_first"] = float(p[0]), int(t[0])
    pre = p[t <= gs - 15 * 60]
    out["n_pre"] = int(len(pre))
    out["pre_range"] = float(pre.max() - pre.min()) if len(pre) else np.nan
    return out


def load_moneylines(csv_path: str, prices_path: str) -> pd.DataFrame:
    ml = pd.read_csv(csv_path, dtype={"market_id": str, "token1": str, "token2": str})
    ml = ml[ml["winner"].isin([1, 2]) & ml["game_start"].notna()].copy()
    ml["gs"] = pd.to_datetime(ml["game_start"].str.replace(r"\+00$", "+00:00", regex=True), utc=True, errors="coerce")
    recs = []
    with open(prices_path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not r.get("h"):
                continue
            d = prices_at(r["h"], r["gs"])
            d["market_id"] = str(r["market_id"])
            recs.append(d)
    px = pd.DataFrame(recs)
    ml = ml.merge(px, on="market_id", how="inner")
    ml["tier"] = [tier_from_league(str(lg), str(t)) for lg, t in zip(ml["league"].fillna(""), ml["title"])]
    ml["y"] = (ml["winner"] == 1).astype(float)
    ml["n1"], ml["n2"] = ml["player1"].map(norm), ml["player2"].map(norm)
    return ml.sort_values("gs").reset_index(drop=True)


class PlayerIndex:
    """Map Polymarket names to Sackmann player ids: exact normalised name first, then
    'first initial + surname' if unique among players active in the last 3 years."""

    def __init__(self, matches: pd.DataFrame, active_since: str = "2023-01-01"):
        recent = matches[matches["date"] >= active_since]
        last = {}
        names = {}
        for side in ("winner", "loser"):
            for pid, nm, d in zip(recent[f"{side}_id"], recent[f"{side}_name"], recent["date"]):
                pid = str(pid)
                names[pid] = nm
                if pid not in last or d > last[pid]:
                    last[pid] = d
        self.by_name: dict[str, str] = {}
        self.by_short: dict[str, list[str]] = {}
        for pid, nm in names.items():
            n = norm(nm)
            prev = self.by_name.get(n)
            if prev is None or last[pid] > last[prev]:
                self.by_name[n] = pid
            parts = n.split()
            if len(parts) >= 2:
                self.by_short.setdefault(parts[0][0] + " " + parts[-1], []).append(pid)
        self.names = names

    def resolve(self, n: str) -> str | None:
        if n in self.by_name:
            return self.by_name[n]
        parts = n.split()
        if len(parts) >= 2:
            # Try dropping middle names / compound surnames.
            for cand in (f"{parts[0]} {parts[-1]}", f"{parts[0]} {' '.join(parts[1:])}"):
                if cand in self.by_name:
                    return self.by_name[cand]
            c = self.by_short.get(parts[0][0] + " " + parts[-1], [])
            if len(c) == 1:
                return c[0]
        return None


def taker_cost(price: np.ndarray, half_spread: float) -> tuple[np.ndarray, np.ndarray]:
    """Effective price paid and fee per $1 staked when crossing the spread as a taker."""
    paid = np.clip(price + half_spread, 0.01, 0.99)
    fee_per_dollar = SPORTS_TAKER_RATE * (1 - paid)
    return paid, fee_per_dollar
