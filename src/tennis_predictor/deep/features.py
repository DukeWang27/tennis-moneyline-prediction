"""Streaming, leakage-safe player state for the deep model.

Every match is first *snapshotted* (features computed from state built only from earlier
matches) and only then used to *update* state. The same engine is used for historical
training rows and for live / Polymarket matches, so features are produced identically.

Outputs per match:
  * ``static``: a fixed-length vector of hand-made features (ratings, form, rest, ...),
    oriented player1 vs player2.
  * ``seq1`` / ``seq2``: each player's last ``SEQ_LEN`` matches as token vectors, newest
    last, zero-padded at the front. Tokens are relative to the match being predicted
    (for example "days before this match"), so they are recomputed at snapshot time.
"""
from __future__ import annotations

import math
from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np

from .data import LEVELS, SURFACES

SEQ_LEN = 16
LEVEL_INDEX = {lv: i for i, lv in enumerate(LEVELS)}
SURFACE_INDEX = {s: i for i, s in enumerate(SURFACES)}
# Rough level strength offsets, used only as features (the network learns its own use).
LEVEL_RANK = {"G": 1.0, "F": 1.0, "M": 0.9, "A": 0.75, "D": 0.6, "O": 0.6, "Q": 0.55, "C": 0.5, "I25": 0.25, "I15": 0.1}

TOKEN_DIM = 13 + len(SURFACES) + len(LEVELS)
STATIC_NAMES = [
    "elo_diff", "elo_surf_diff", "elo_blend_diff", "elo_p", "elo_blend_p",
    "elo1", "elo2", "games_elo_diff", "games_elo_p",
    "n1_log", "n2_log", "nsurf1_log", "nsurf2_log",
    "days_since1_log", "days_since2_log", "m7_1", "m7_2", "m30_1", "m30_2",
    "event_matches1", "event_matches2", "event_sets1", "event_sets2",
    "form10_1", "form10_2", "games_share1", "games_share2",
    "serve1", "serve2", "ret1", "ret2", "spw_net1", "spw_net2", "stat_n1_log", "stat_n2_log",
    "level_form1", "level_form2", "upset_rate1", "upset_rate2",
    "age1", "age2", "age_missing1", "age_missing2", "ht1", "ht2", "lefty1", "lefty2",
    "rank_log1", "rank_log2", "rank_missing1", "rank_missing2", "pts_log1", "pts_log2",
    "h2h_n", "h2h_diff", "retire_rate1", "retire_rate2",
    "best_of5", "round_order", "level_rank", "is_qual",
] + [f"surface_{s}" for s in SURFACES] + [f"level_{lv}" for lv in LEVELS]
STATIC_DIM = len(STATIC_NAMES)


def elo_prob(diff: float) -> float:
    return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))


@dataclass
class PlayerState:
    elo: float = 1500.0
    elo_surf: list = field(default_factory=lambda: [1500.0] * len(SURFACES))
    games_elo: float = 1500.0
    n: int = 0
    n_surf: list = field(default_factory=lambda: [0] * len(SURFACES))
    last_day: int | None = None
    days: deque = field(default_factory=lambda: deque(maxlen=40))
    results: deque = field(default_factory=lambda: deque(maxlen=10))
    games_share: float = 0.5
    serve: float = 0.62
    ret: float = 0.38
    stat_n: int = 0
    retires: float = 0.0
    upsets: float = 0.0  # EWMA of (result - elo expectation)
    level_form: float = 0.0
    age: float | None = None
    age_day: int | None = None
    ht: float | None = None
    lefty: float = 0.0
    rank: float | None = None
    pts: float | None = None
    event_key: str | None = None
    event_matches: int = 0
    event_sets: int = 0
    history: deque = field(default_factory=lambda: deque(maxlen=SEQ_LEN))


def _pair() -> list[int]:
    return [0, 0]


def _k(n: int) -> float:
    # FiveThirtyEight-style decaying K factor.
    return 250.0 / ((n + 5) ** 0.4)


class StateEngine:
    def __init__(self, surface_weight: float = 0.5):
        self.players: dict[str, PlayerState] = defaultdict(PlayerState)
        self.h2h: dict[tuple[str, str], list[int]] = defaultdict(_pair)
        self.surface_weight = surface_weight

    # ------------------------------------------------------------------ snapshot
    def snapshot(self, p1: str, p2: str, *, day: int, surface: str, level: str, round_order: int,
                 best_of: int, event_key: str, meta1: dict | None = None, meta2: dict | None = None,
                 with_seq: bool = True):
        a, b = self.players[p1], self.players[p2]
        si = SURFACE_INDEX.get(surface, 0)
        static = np.zeros(STATIC_DIM, dtype=np.float32)
        e1, e2 = a.elo, b.elo
        s1, s2 = a.elo_surf[si], b.elo_surf[si]
        w = self.surface_weight
        bl1, bl2 = (1 - w) * e1 + w * s1, (1 - w) * e2 + w * s2
        v = static
        v[0] = (e1 - e2) / 400
        v[1] = (s1 - s2) / 400
        v[2] = (bl1 - bl2) / 400
        v[3] = elo_prob(e1 - e2)
        v[4] = elo_prob(bl1 - bl2)
        v[5] = (e1 - 1500) / 400
        v[6] = (e2 - 1500) / 400
        v[7] = (a.games_elo - b.games_elo) / 400
        v[8] = elo_prob(a.games_elo - b.games_elo)
        v[9], v[10] = math.log1p(a.n), math.log1p(b.n)
        v[11], v[12] = math.log1p(a.n_surf[si]), math.log1p(b.n_surf[si])
        for j, ps in ((0, a), (1, b)):
            ds = (day - ps.last_day) if ps.last_day is not None else 365
            v[13 + j] = math.log1p(max(ds, 0))
            v[15 + j] = sum(1 for d in ps.days if day - d <= 7)
            v[17 + j] = sum(1 for d in ps.days if day - d <= 30) / 4
            same_event = ps.event_key == event_key
            v[19 + j] = ps.event_matches if same_event else 0
            v[21 + j] = ps.event_sets / 3 if same_event else 0
            v[23 + j] = (sum(ps.results) / len(ps.results)) if ps.results else 0.5
            v[25 + j] = ps.games_share
            v[27 + j] = ps.serve
            v[29 + j] = ps.ret
            v[31 + j] = ps.serve + ps.ret - 1
            v[33 + j] = math.log1p(ps.stat_n)
            v[35 + j] = ps.level_form
            v[37 + j] = ps.upsets
        meta1, meta2 = meta1 or {}, meta2 or {}
        for j, ps, meta in ((0, a, meta1), (1, b, meta2)):
            age = meta.get("age")
            if age is None or not np.isfinite(age):
                age = (ps.age + (day - ps.age_day) / 365.25) if ps.age is not None else None
            v[39 + j] = ((age - 25) / 5) if age is not None else 0
            v[41 + j] = 1.0 if age is None else 0.0
            ht = meta.get("ht") if meta.get("ht") is not None and np.isfinite(meta.get("ht")) else ps.ht
            v[43 + j] = ((ht - 185) / 10) if ht is not None else 0
            hand = meta.get("hand")
            v[45 + j] = (1.0 if hand == "L" else 0.0) if hand else ps.lefty
            rank = meta.get("rank") if meta.get("rank") is not None and np.isfinite(meta.get("rank")) else ps.rank
            pts = meta.get("pts") if meta.get("pts") is not None and np.isfinite(meta.get("pts")) else ps.pts
            v[47 + j] = math.log(rank) if rank else math.log(3000)
            v[49 + j] = 0.0 if rank else 1.0
            v[51 + j] = math.log1p(pts) if pts else 0.0
            v[55 + j] = ps.retires
        key = (p1, p2) if p1 < p2 else (p2, p1)
        h = self.h2h.get(key, [0, 0])
        w1 = h[0] if p1 < p2 else h[1]
        w2 = h[1] if p1 < p2 else h[0]
        v[53] = math.log1p(w1 + w2)
        v[54] = (w1 - w2) / max(1, w1 + w2) * min(1.0, (w1 + w2) / 3)
        v[57] = 1.0 if best_of == 5 else 0.0
        v[58] = round_order / 13
        v[59] = LEVEL_RANK.get(level, 0.5)
        v[60] = 1.0 if round_order <= 3 else 0.0
        v[61 + si] = 1.0
        v[61 + len(SURFACES) + LEVEL_INDEX.get(level, LEVEL_INDEX["O"])] = 1.0
        if not with_seq:
            return static, None, None
        return static, self._seq(a, day), self._seq(b, day)

    @staticmethod
    def _seq(ps: PlayerState, day: int) -> np.ndarray:
        out = np.zeros((SEQ_LEN, TOKEN_DIM), dtype=np.float32)
        hist = list(ps.history)
        off = SEQ_LEN - len(hist)
        for i, tok in enumerate(hist):
            t = out[off + i]
            t[: len(tok) - 1] = tok[:-1]
            t[0] = 1.0  # present flag
            t[1] = math.log1p(max(day - tok[-1], 0)) / 6  # days before the predicted match
        return out

    # ------------------------------------------------------------------ update
    def update(self, winner: str, loser: str, *, day: int, surface: str, level: str, round_order: int,
               best_of: int, event_key: str, retired: bool = False, games: tuple | None = None,
               sets: tuple | None = None, wstats: dict | None = None, lstats: dict | None = None,
               wmeta: dict | None = None, lmeta: dict | None = None):
        a, b = self.players[winner], self.players[loser]
        si = SURFACE_INDEX.get(surface, 0)
        weight = 0.5 if retired else 1.0
        pre_a, pre_b = a.elo, b.elo
        pre_sa, pre_sb = a.elo_surf[si], b.elo_surf[si]
        exp = elo_prob(pre_a - pre_b)
        exp_s = elo_prob(pre_sa - pre_sb)
        a.elo += weight * _k(a.n) * (1 - exp)
        b.elo -= weight * _k(b.n) * (1 - exp)
        a.elo_surf[si] += weight * _k(a.n_surf[si]) * (1 - exp_s)
        b.elo_surf[si] -= weight * _k(b.n_surf[si]) * (1 - exp_s)
        share = None
        if games and (games[0] + games[1]) > 0 and not retired:
            share = games[0] / (games[0] + games[1])
            gexp = elo_prob(a.games_elo - b.games_elo)
            # Games-share Elo: the target is the share of games won, not just the win.
            ga = _k(min(a.n, b.n)) * 1.5 * (share - gexp)
            a.games_elo += ga
            b.games_elo -= ga
        # Stats (serve points won / return points won), when available.
        sv = {}
        for side, st, opp in ((0, wstats, lstats), (1, lstats, wstats)):
            if st and opp and st.get("svpt") and opp.get("svpt"):
                spw = (st["1stWon"] + st["2ndWon"]) / st["svpt"]
                rpw = 1 - (opp["1stWon"] + opp["2ndWon"]) / opp["svpt"]
                if 0.2 < spw < 1 and 0 < rpw < 0.8:
                    sv[side] = (spw, rpw)
        for side, ps, res, pre_own, pre_opp in ((0, a, 1, pre_a, pre_b), (1, b, 0, pre_b, pre_a)):
            ps.results.append(res)
            ps.days.append(day)
            ps.last_day = day
            ps.n += 1
            ps.n_surf[si] += 1
            ps.retires = 0.95 * ps.retires + 0.05 * (1.0 if (retired and side == 1) else 0.0)
            ps.upsets = 0.9 * ps.upsets + 0.1 * (res - elo_prob(pre_own - pre_opp))
            ps.level_form = 0.9 * ps.level_form + 0.1 * (LEVEL_RANK.get(level, 0.5) * (1 if res else -1))
            if share is not None:
                own = share if side == 0 else 1 - share
                ps.games_share = 0.85 * ps.games_share + 0.15 * own
            if side in sv:
                ps.serve = 0.9 * ps.serve + 0.1 * sv[side][0]
                ps.ret = 0.9 * ps.ret + 0.1 * sv[side][1]
                ps.stat_n += 1
            if ps.event_key != event_key:
                ps.event_key, ps.event_matches, ps.event_sets = event_key, 0, 0
            ps.event_matches += 1
            if sets:
                ps.event_sets += sets[0] + sets[1]
            meta = (wmeta if side == 0 else lmeta) or {}
            if meta.get("age") is not None and np.isfinite(meta["age"]):
                ps.age, ps.age_day = float(meta["age"]), day
            if meta.get("ht") is not None and np.isfinite(meta["ht"]):
                ps.ht = float(meta["ht"])
            if meta.get("hand"):
                ps.lefty = 1.0 if meta["hand"] == "L" else 0.0
            if meta.get("rank") is not None and np.isfinite(meta["rank"]):
                ps.rank = float(meta["rank"])
            if meta.get("pts") is not None and np.isfinite(meta["pts"]):
                ps.pts = float(meta["pts"])
            # History token (relative fields filled at snapshot; last element = day).
            tok = np.zeros(TOKEN_DIM + 1, dtype=np.float32)
            tok[2] = 1.0 if res else -1.0
            tok[3] = (pre_opp - pre_own) / 400
            tok[4] = (pre_opp - 1500) / 400
            if share is not None:
                own = share if side == 0 else 1 - share
                tok[5] = (own - 0.5) * 4
            if sets:
                own_sets, opp_sets = (sets[0], sets[1]) if side == 0 else (sets[1], sets[0])
                tok[6] = own_sets - opp_sets
            if side in sv:
                tok[7] = (sv[side][0] - 0.62) * 10
                tok[8] = (sv[side][1] - 0.38) * 10
                tok[9] = 1.0
            tok[10] = 1.0 if retired else 0.0
            tok[11] = 1.0 if best_of == 5 else 0.0
            tok[12] = round_order / 13
            tok[13 + si] = 1.0
            tok[13 + len(SURFACES) + LEVEL_INDEX.get(level, LEVEL_INDEX["O"])] = 1.0
            tok[-1] = day
            ps.history.append(tok)
        key = (winner, loser) if winner < loser else (loser, winner)
        self.h2h[key][0 if winner < loser else 1] += 1


def _stats(row, prefix: str) -> dict | None:
    v = {c: row[f"{prefix}_{c}"] for c in ("svpt", "1stWon", "2ndWon")}
    if any(x is None or not np.isfinite(x) for x in v.values()) or v["svpt"] <= 0:
        return None
    return v


def build_dataset(df, start_output: str = "2005-01-01", engine: StateEngine | None = None, seed: int = 7):
    """Stream all matches through the engine. Returns (engine, arrays dict) for rows on or after
    ``start_output`` (earlier rows only warm up the state). Walkovers update nothing."""
    import pandas as pd

    engine = engine or StateEngine()
    rng = np.random.default_rng(seed)
    start = pd.Timestamp(start_output)
    epoch = pd.Timestamp("1970-01-01")
    days = ((df["date"] - epoch).dt.days).to_numpy()
    keep_mask = (df["date"] >= start).to_numpy() & ~df["walkover"].to_numpy()
    n_out = int(keep_mask.sum())
    static = np.zeros((n_out, STATIC_DIM), dtype=np.float32)
    seq1 = np.zeros((n_out, SEQ_LEN, TOKEN_DIM), dtype=np.float16)
    seq2 = np.zeros((n_out, SEQ_LEN, TOKEN_DIM), dtype=np.float16)
    y = np.zeros(n_out, dtype=np.float32)
    idx = np.zeros(n_out, dtype=np.int64)
    flip = rng.random(len(df)) < 0.5
    cols = df.to_dict("list")
    j = 0
    for i in range(len(df)):
        if cols["walkover"][i]:
            continue
        w, l = str(cols["winner_id"][i]), str(cols["loser_id"][i])
        ctx = dict(day=int(days[i]), surface=cols["surface"][i], level=cols["level"][i],
                   round_order=int(cols["round_order"][i]), best_of=int(cols["best_of"][i]),
                   event_key=str(cols["tourney_id"][i]))
        wmeta = {"age": cols["winner_age"][i], "ht": cols["winner_ht"][i], "hand": cols["winner_hand"][i],
                 "rank": cols["winner_rank"][i], "pts": cols["winner_rank_points"][i]}
        lmeta = {"age": cols["loser_age"][i], "ht": cols["loser_ht"][i], "hand": cols["loser_hand"][i],
                 "rank": cols["loser_rank"][i], "pts": cols["loser_rank_points"][i]}
        if keep_mask[i]:
            if flip[i]:
                s, q1, q2 = engine.snapshot(l, w, meta1=lmeta, meta2=wmeta, **ctx)
                y[j] = 0.0
            else:
                s, q1, q2 = engine.snapshot(w, l, meta1=wmeta, meta2=lmeta, **ctx)
                y[j] = 1.0
            static[j], seq1[j], seq2[j], idx[j] = s, q1, q2, i
            j += 1
        row = {k: cols[k][i] for k in ("w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon")}
        engine.update(
            w, l, retired=bool(cols["retired"][i]),
            games=(cols["w_games"][i], cols["l_games"][i]), sets=(cols["w_sets"][i], cols["l_sets"][i]),
            wstats=_stats(row, "w"), lstats=_stats(row, "l"), wmeta=wmeta, lmeta=lmeta, **ctx,
        )
    return engine, {"static": static, "seq1": seq1, "seq2": seq2, "y": y, "row": idx, "flip": flip[idx]}
