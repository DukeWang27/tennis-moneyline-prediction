"""Dataset v2: token-indexed player histories of any length.

Instead of materialising a (matches x players x L x D) tensor, every played match adds one
*token* per player to a global token store, and each sample keeps integer indices of the last
``LMAX`` tokens for each player. Models gather tokens on the fly, so history length (16/32/64)
is a model hyper-parameter rather than a dataset rebuild, and relative features ("days before
this match", "same surface as this match", "same opponent as this match") are computed at
batch time from the sample's own context.

Leakage rule (tested in tests/test_deep_v2.py): a sample's history indices are captured
*before* the sample's own tokens are appended, so every referenced token comes from a match
that was processed strictly earlier.
"""
from __future__ import annotations

import numpy as np

from .data import LEVELS, SURFACES
from .features import LEVEL_INDEX, STATIC_DIM, SURFACE_INDEX, StateEngine, _stats

LMAX = 64
TOK_NUM = [
    "res", "elo_gap", "opp_elo", "own_elo", "games_share", "set_diff", "spw", "rpw", "stat_mask",
    "retired", "best_of5", "round", "has_score",
]
TOK_NUM_DIM = len(TOK_NUM)


class TokenStore:
    def __init__(self, capacity: int = 1 << 16):
        self.n = 0
        self.num = np.zeros((capacity, TOK_NUM_DIM), dtype=np.float32)
        self.surface = np.zeros(capacity, dtype=np.int16)
        self.level = np.zeros(capacity, dtype=np.int16)
        self.opp = np.zeros(capacity, dtype=np.int32)
        self.day = np.zeros(capacity, dtype=np.int32)

    def _grow(self):
        for name in ("num", "surface", "level", "opp", "day"):
            arr = getattr(self, name)
            new = np.zeros((arr.shape[0] * 2,) + arr.shape[1:], dtype=arr.dtype)
            new[: arr.shape[0]] = arr
            setattr(self, name, new)

    def add(self, num, surface, level, opp, day) -> int:
        if self.n >= self.num.shape[0]:
            self._grow()
        i = self.n
        self.num[i] = num
        self.surface[i], self.level[i], self.opp[i], self.day[i] = surface, level, opp, day
        self.n += 1
        return i

    def arrays(self) -> dict:
        n = self.n
        return {"tok_num": self.num[:n], "tok_surface": self.surface[:n], "tok_level": self.level[:n],
                "tok_opp": self.opp[:n], "tok_day": self.day[:n]}


class SeqBuilder:
    """State engine + token store. ``snapshot`` then ``update`` for every match, in time order."""

    def __init__(self):
        self.engine = StateEngine()
        self.store = TokenStore()
        self.pid: dict[str, int] = {}  # player id -> integer index (0 is reserved for unknown/pad)
        self.hist: dict[int, list[int]] = {}

    def player(self, key: str) -> int:
        i = self.pid.get(key)
        if i is None:
            i = len(self.pid) + 1
            self.pid[key] = i
            self.hist[i] = []
        return i

    def snapshot(self, p1: str, p2: str, ctx: dict, meta1=None, meta2=None):
        static, _, _ = self.engine.snapshot(p1, p2, meta1=meta1, meta2=meta2, with_seq=False, **ctx)
        i1, i2 = self.player(p1), self.player(p2)
        h1 = np.full(LMAX, -1, dtype=np.int32)
        h2 = np.full(LMAX, -1, dtype=np.int32)
        a, b = self.hist[i1][-LMAX:], self.hist[i2][-LMAX:]
        if a:
            h1[-len(a):] = a
        if b:
            h2[-len(b):] = b
        return static, h1, h2, i1, i2

    def update(self, winner: str, loser: str, ctx: dict, *, retired=False, games=None, sets=None,
               wstats=None, lstats=None, wmeta=None, lmeta=None):
        iw, il = self.player(winner), self.player(loser)
        ew, el = self.engine.players[winner].elo, self.engine.players[loser].elo
        share = None
        if games and (games[0] + games[1]) > 0:
            share = games[0] / (games[0] + games[1])
        sv = {}
        for side, st, opp in ((0, wstats, lstats), (1, lstats, wstats)):
            if st and opp and st.get("svpt") and opp.get("svpt"):
                spw = (st["1stWon"] + st["2ndWon"]) / st["svpt"]
                rpw = 1 - (opp["1stWon"] + opp["2ndWon"]) / opp["svpt"]
                if 0.2 < spw < 1 and 0 < rpw < 0.8:
                    sv[side] = (spw, rpw)
        si = SURFACE_INDEX.get(ctx["surface"], 0)
        li = LEVEL_INDEX.get(ctx["level"], LEVEL_INDEX["O"])
        for side, own_i, opp_i, own_e, opp_e in ((0, iw, il, ew, el), (1, il, iw, el, ew)):
            t = np.zeros(TOK_NUM_DIM, dtype=np.float32)
            t[0] = 1.0 if side == 0 else -1.0
            t[1] = (opp_e - own_e) / 400
            t[2] = (opp_e - 1500) / 400
            t[3] = (own_e - 1500) / 400
            if share is not None:
                own = share if side == 0 else 1 - share
                t[4] = (own - 0.5) * 4
                t[12] = 1.0
            if sets:
                t[5] = (sets[0] - sets[1]) * (1 if side == 0 else -1)
            if side in sv:
                t[6], t[7], t[8] = (sv[side][0] - 0.62) * 10, (sv[side][1] - 0.38) * 10, 1.0
            t[9] = 1.0 if retired else 0.0
            t[10] = 1.0 if ctx["best_of"] == 5 else 0.0
            t[11] = ctx["round_order"] / 13
            self.hist[own_i].append(self.store.add(t, si, li, opp_i, ctx["day"]))
        self.engine.update(winner, loser, retired=retired, games=games, sets=sets, wstats=wstats,
                           lstats=lstats, wmeta=wmeta, lmeta=lmeta, **ctx)


def build_v2(df, start_output: str = "2005-01-01", seed: int = 7):
    """Stream Sackmann-format matches. Returns (builder, arrays) for rows on/after start_output."""
    import pandas as pd

    b = SeqBuilder()
    rng = np.random.default_rng(seed)
    epoch = pd.Timestamp("1970-01-01")
    days = ((df["date"] - epoch).dt.days).to_numpy()
    keep = (df["date"] >= pd.Timestamp(start_output)).to_numpy() & ~df["walkover"].to_numpy()
    n = int(keep.sum())
    out = {
        "static": np.zeros((n, STATIC_DIM), dtype=np.float32),
        "hist1": np.full((n, LMAX), -1, dtype=np.int32), "hist2": np.full((n, LMAX), -1, dtype=np.int32),
        "p1": np.zeros(n, dtype=np.int32), "p2": np.zeros(n, dtype=np.int32),
        "y": np.zeros(n, dtype=np.float32), "aux_sets": np.zeros(n, dtype=np.float32),
        "aux_games": np.zeros(n, dtype=np.float32), "aux_mask": np.zeros(n, dtype=np.float32),
        "day": np.zeros(n, dtype=np.int32), "surface": np.zeros(n, dtype=np.int16),
        "level": np.zeros(n, dtype=np.int16), "row": np.zeros(n, dtype=np.int64),
    }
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
        wg, lg, ws, ls = cols["w_games"][i], cols["l_games"][i], cols["w_sets"][i], cols["l_sets"][i]
        retired = bool(cols["retired"][i])
        if keep[i]:
            if flip[i]:
                s, h1, h2, i1, i2 = b.snapshot(l, w, ctx, lmeta, wmeta)
                yv, sets1, games1 = 0.0, ls, lg
            else:
                s, h1, h2, i1, i2 = b.snapshot(w, l, ctx, wmeta, lmeta)
                yv, sets1, games1 = 1.0, ws, wg
            out["static"][j], out["hist1"][j], out["hist2"][j] = s, h1, h2
            out["p1"][j], out["p2"][j], out["y"][j] = i1, i2, yv
            if not retired and (ws + ls) > 0 and (wg + lg) > 0:
                out["aux_sets"][j] = sets1 / (ws + ls)
                out["aux_games"][j] = games1 / (wg + lg)
                out["aux_mask"][j] = 1.0
            out["day"][j] = ctx["day"]
            out["surface"][j] = SURFACE_INDEX.get(ctx["surface"], 0)
            out["level"][j] = LEVEL_INDEX.get(ctx["level"], LEVEL_INDEX["O"])
            out["row"][j] = i
            j += 1
        row = {k: cols[k][i] for k in ("w_svpt", "w_1stWon", "w_2ndWon", "l_svpt", "l_1stWon", "l_2ndWon")}
        b.update(w, l, ctx, retired=retired, games=(wg, lg), sets=(ws, ls),
                 wstats=_stats(row, "w"), lstats=_stats(row, "l"), wmeta=wmeta, lmeta=lmeta)
    out["flip"] = flip[out["row"]]
    out.update(b.store.arrays())
    return b, out


N_SURFACES, N_LEVELS = len(SURFACES), len(LEVELS)
