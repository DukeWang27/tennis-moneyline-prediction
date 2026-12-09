"""Load Sackmann-format ATP results (tour, Challenger/qualifying, ITF futures).

The loader keeps the raw winner/loser layout and adds:
  * ``level``: one of G, M, A, F (finals), D (Davis), C (Challenger), Q (tour qualifying),
    I25, I15 (ITF/futures by prize tier).
  * ``date``: an estimated match date (event Monday + an offset by round). Sackmann only
    gives the event start date, so this is approximate; it is only used for ordering,
    rest-day features and joining to market data with a tolerance window.
  * ``order``: a strictly increasing integer used to process matches chronologically.
"""
from __future__ import annotations

import glob
import os
import re

import numpy as np
import pandas as pd

ROUND_ORDER = {
    "Q1": 0, "Q2": 1, "Q3": 2, "Q4": 3, "ER": 4, "RR": 5, "R128": 6, "R64": 7, "R32": 8,
    "R16": 9, "QF": 10, "SF": 11, "BR": 12, "F": 13,
}
# Approximate day offset from the event Monday. Qualifying is played on the weekend before.
ROUND_DAY = {
    "Q1": -2, "Q2": -1, "Q3": 0, "Q4": 0, "ER": 0, "RR": 2, "R128": 1, "R64": 2, "R32": 2,
    "R16": 3, "QF": 4, "SF": 5, "BR": 5, "F": 6,
}
SLAM_ROUND_DAY = {"R128": 2, "R64": 4, "R32": 6, "R16": 8, "QF": 10, "SF": 12, "F": 14}

LEVELS = ["G", "M", "A", "F", "D", "C", "Q", "I25", "I15", "O"]
SURFACES = ["Hard", "Clay", "Grass", "Carpet"]

STAT_COLS = ["ace", "df", "svpt", "1stIn", "1stWon", "2ndWon", "SvGms", "bpSaved", "bpFaced"]


def _level(kind: str, raw: str, name: str) -> str:
    raw = str(raw)
    if kind == "futures":
        # Pre-2019 futures are labelled "S"; tier is in the event name when present.
        m = re.match(r"^[MW](\d+)", str(name))
        if raw == "25" or (m and int(m.group(1)) >= 25):
            return "I25"
        return "I15"
    if kind == "qual":
        return "C" if raw == "C" else "Q"
    if raw in {"G", "M", "A", "F", "D"}:
        return raw
    return "O"


def load_atp(root: str, start_year: int = 2000) -> pd.DataFrame:
    frames = []
    for path in sorted(glob.glob(os.path.join(root, "atp_matches_*.csv"))):
        base = os.path.basename(path)
        if "doubles" in base or "amateur" in base:
            continue
        year = int(re.findall(r"(\d{4})", base)[-1])
        if year < start_year:
            continue
        kind = "futures" if "futures" in base else "qual" if "qual_chall" in base else "main"
        df = pd.read_csv(path, dtype=str, encoding="utf-8", encoding_errors="replace")
        df["kind"] = kind
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["level"] = [
        _level(k, r, n) for k, r, n in zip(df["kind"], df["tourney_level"], df["tourney_name"])
    ]
    df["event_date"] = pd.to_datetime(df["tourney_date"], format="%Y%m%d", errors="coerce")
    df = df[df["event_date"].notna() & df["winner_id"].notna() & df["loser_id"].notna()].copy()
    df["round"] = df["round"].fillna("R32")
    slam = df["level"].eq("G")
    offset = np.where(
        slam,
        df["round"].map(SLAM_ROUND_DAY).fillna(df["round"].map(ROUND_DAY)).fillna(2),
        df["round"].map(ROUND_DAY).fillna(2),
    )
    df["date"] = df["event_date"] + pd.to_timedelta(offset, unit="D")
    df["round_order"] = df["round"].map(ROUND_ORDER).fillna(8).astype(int)
    df["match_num"] = pd.to_numeric(df["match_num"], errors="coerce").fillna(0)
    df["surface"] = df["surface"].where(df["surface"].isin(SURFACES), "Hard")
    df["best_of"] = pd.to_numeric(df["best_of"], errors="coerce").fillna(3).astype(int)
    for side in ("winner", "loser"):
        for c in ("age", "ht", "rank", "rank_points"):
            df[f"{side}_{c}"] = pd.to_numeric(df[f"{side}_{c}"], errors="coerce")
    for p in ("w", "l"):
        for c in STAT_COLS:
            df[f"{p}_{c}"] = pd.to_numeric(df[f"{p}_{c}"], errors="coerce")
    score = df["score"].fillna("")
    df["walkover"] = score.str.contains(r"W/O|walkover|w/o", case=False, regex=True) | score.eq("")
    df["retired"] = score.str.contains(r"RET|DEF|Def|ret|unfinished|Abd", regex=True)
    games = score.map(parse_games)
    df["w_games"] = [g[0] for g in games]
    df["l_games"] = [g[1] for g in games]
    df["w_sets"] = [g[2] for g in games]
    df["l_sets"] = [g[3] for g in games]
    df = df.sort_values(["event_date", "tourney_id", "round_order", "match_num"]).reset_index(drop=True)
    df["order"] = np.arange(len(df))
    return df


_SET_RE = re.compile(r"(\d+)-(\d+)")


def parse_games(score: str) -> tuple[int, int, int, int]:
    """Return (winner games, loser games, winner sets, loser sets) from a score string."""
    wg = lg = ws = ls = 0
    for part in str(score).split():
        m = _SET_RE.match(part)
        if not m:
            continue
        a, b = int(m.group(1)), int(m.group(2))
        if a > 7 or b > 7:  # match tie-break like 10-8 counts as one game
            a, b = (1, 0) if a > b else (0, 1)
        wg += a
        lg += b
        hi, lo = max(a, b), min(a, b)
        complete = (hi >= 6 and hi - lo >= 2) or hi == 7 or (hi == 1 and lo == 0)
        if complete and a > b:
            ws += 1
        elif complete and b > a:
            ls += 1
    return wg, lg, ws, ls
