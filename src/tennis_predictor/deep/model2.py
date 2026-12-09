"""Configurable Siamese match models over token-indexed player histories (dataset v2).

Every component can be switched on/off from a config so that ablations are controlled:

    encoder:        none | gru | lstm | transformer      (shared between both players = Siamese)
    seq_len:        how many past matches each player contributes (<= seqdata.LMAX)
    use_static:     include the hand-made feature vector (ratings, form, rest, h2h, ...)
    player_emb:     learnable per-player embedding (players with few training matches share UNK)
    opp_emb:        put the opponent's player embedding inside each history token
    attn_pool:      matchup-conditioned attention over history tokens (query built from the
                    current surface/level and the opponent's summary) in addition to the
                    encoder's own summary
    multitask:      auxiliary head predicting share of sets won (when a clean label exists)

All variants are exactly antisymmetric: logit(A,B) = g(A,B) - g(B,A) (+ elo skip term).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
from torch import nn

from .features import STATIC_DIM
from .model import ELO_BLEND_P, Standardizer, _NEGATE, _logit, swap_index, swap_static
from .seqdata import N_LEVELS, N_SURFACES, TOK_NUM_DIM


@dataclass
class ModelConfig:
    encoder: str = "gru"
    seq_len: int = 16
    d_model: int = 64
    n_layers: int = 2
    n_heads: int = 4
    use_static: bool = True
    player_emb: int = 0  # embedding dim, 0 = off
    opp_emb: bool = False
    attn_pool: bool = False
    multitask: float = 0.0  # weight of the auxiliary loss, 0 = off
    mlp: int = 128
    dropout: float = 0.15
    emb_min_matches: int = 30
    emb_dropout: float = 0.25  # probability of replacing a known player with UNK during training


class PlayerEncoder(nn.Module):
    def __init__(self, cfg: ModelConfig, emb: nn.Embedding | None):
        super().__init__()
        self.cfg = cfg
        d = cfg.d_model
        self.surf = nn.Embedding(N_SURFACES, 4)
        self.lvl = nn.Embedding(N_LEVELS, 4)
        self.emb = emb if cfg.opp_emb else None
        in_dim = TOK_NUM_DIM + 3 + 4 + 4 + (emb.embedding_dim if self.emb is not None else 0)
        self.proj = nn.Sequential(nn.Linear(in_dim, d), nn.GELU())
        if cfg.encoder in ("gru", "lstm"):
            rnn = nn.GRU if cfg.encoder == "gru" else nn.LSTM
            self.rnn = rnn(d, d, batch_first=True)
        elif cfg.encoder == "transformer":
            self.pos = nn.Embedding(cfg.seq_len + 1, d)
            self.cls = nn.Parameter(torch.zeros(1, 1, d))
            layer = nn.TransformerEncoderLayer(d, cfg.n_heads, 2 * d, dropout=cfg.dropout, batch_first=True,
                                               norm_first=True, activation="gelu")
            self.tf = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(d)
        else:
            raise ValueError(cfg.encoder)
        if cfg.attn_pool:
            self.q = nn.Sequential(nn.Linear(4 + 4 + d, d), nn.GELU(), nn.Linear(d, d))
            self.attn = nn.MultiheadAttention(d, cfg.n_heads, batch_first=True)
        self.out_dim = d * (2 if cfg.attn_pool else 1)

    def tokens(self, t):
        parts = [t["num"], t["rel"], self.surf(t["surface"]), self.lvl(t["level"])]
        if self.emb is not None:
            parts.append(self.emb(t["opp"]))
        return self.proj(torch.cat(parts, dim=-1))

    def forward(self, t):
        """Returns per-step outputs (B, L, d), summary (B, d) and padding mask (B, L; True = pad)."""
        x = self.tokens(t)
        pad = ~t["present"]
        if self.cfg.encoder in ("gru", "lstm"):
            x = x * t["present"].unsqueeze(-1)
            out, h = self.rnn(x)
            h = h[0] if isinstance(h, tuple) else h
            return out, h[-1], pad
        B, L, _ = x.shape
        pos = torch.arange(L, 0, -1, device=x.device)  # 1 = most recent match
        x = x + self.pos(pos)[None]
        x = torch.cat([self.cls.expand(B, -1, -1), x], dim=1)
        m = torch.cat([torch.zeros(B, 1, dtype=torch.bool, device=x.device), pad], dim=1)
        out = self.norm(self.tf(x, src_key_padding_mask=m))
        return out[:, 1:], out[:, 0], pad

    def pool(self, out, pad, ctx_surface, ctx_level, opp_summary):
        q = self.q(torch.cat([self.surf(ctx_surface), self.lvl(ctx_level), opp_summary], dim=-1)).unsqueeze(1)
        allpad = pad.all(dim=1)
        pad = pad.clone()
        pad[allpad, -1] = False  # avoid NaN rows; the token there is all zeros
        a, w = self.attn(q, out, out, key_padding_mask=pad, need_weights=True)
        return a.squeeze(1) * (~allpad).unsqueeze(-1), w.squeeze(1)


class MatchModel(nn.Module):
    def __init__(self, cfg: ModelConfig, n_players: int):
        super().__init__()
        self.cfg = cfg
        self.emb = nn.Embedding(n_players + 1, cfg.player_emb, padding_idx=0) if cfg.player_emb else None
        if self.emb is not None:
            nn.init.normal_(self.emb.weight, std=0.05)
        self.enc = PlayerEncoder(cfg, self.emb) if cfg.encoder != "none" else None
        dim = 0
        if cfg.use_static:
            dim += STATIC_DIM
        if self.enc is not None:
            dim += 3 * self.enc.out_dim
        if self.emb is not None:
            dim += 2 * cfg.player_emb
        self.ctx_surf = nn.Embedding(N_SURFACES, 4)
        self.ctx_lvl = nn.Embedding(N_LEVELS, 4)
        dim += 8
        self.trunk = nn.Sequential(
            nn.Linear(dim, cfg.mlp), nn.GELU(), nn.Dropout(cfg.dropout),
            nn.Linear(cfg.mlp, cfg.mlp // 2), nn.GELU(), nn.Dropout(cfg.dropout),
        )
        self.head = nn.Linear(cfg.mlp // 2, 1)
        self.aux = nn.Linear(cfg.mlp // 2, 1) if cfg.multitask > 0 else None
        self.elo_coef = nn.Parameter(torch.tensor(1.0 if cfg.use_static else 0.0), requires_grad=cfg.use_static)

    def _side(self, xs, r1, r2, e1, e2, ctx):
        parts = []
        if self.cfg.use_static:
            parts.append(xs)
        if r1 is not None:
            parts += [r1, r2, r1 - r2]
        if e1 is not None:
            parts += [e1, e2]
        parts += [self.ctx_surf(ctx["surface"]), self.ctx_lvl(ctx["level"])]
        return self.trunk(torch.cat(parts, dim=1))

    def forward(self, batch):
        r1 = r2 = e1 = e2 = None
        attn = None
        if self.enc is not None:
            o1, s1, m1 = self.enc(batch["tok1"])
            o2, s2, m2 = self.enc(batch["tok2"])
            r1, r2 = s1, s2
            if self.cfg.attn_pool:
                a1, w1 = self.enc.pool(o1, m1, batch["surface"], batch["level"], s2)
                a2, w2 = self.enc.pool(o2, m2, batch["surface"], batch["level"], s1)
                r1, r2 = torch.cat([s1, a1], 1), torch.cat([s2, a2], 1)
                attn = (w1, w2)
        if self.emb is not None:
            e1, e2 = self.emb(batch["p1"]), self.emb(batch["p2"])
        za = self._side(batch.get("xs"), r1, r2, e1, e2, batch)
        zb = self._side(batch.get("xw"), r2, r1, e2, e1, batch)
        logit = (self.head(za) - self.head(zb)).squeeze(1) + self.elo_coef * batch["elo_logit"]
        aux = (self.aux(za) - self.aux(zb)).squeeze(1) if self.aux is not None else None
        return logit, aux, attn


class Trainer2:
    """Fit/predict for MatchModel on dataset-v2 arrays (a dict as returned by seqdata.build_v2)."""

    def __init__(self, cfg: ModelConfig, data: dict, *, epochs=6, batch=2048, lr=2e-3, weight_decay=1e-4,
                 seed=0, device: str | None = None):
        self.cfg, self.epochs, self.batch, self.lr, self.wd, self.seed = cfg, epochs, batch, lr, weight_decay, seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.d = data
        dev = self.device
        self.tok_num = torch.from_numpy(np.ascontiguousarray(data["tok_num"])).to(dev)
        self.tok_surface = torch.from_numpy(data["tok_surface"].astype(np.int64)).to(dev)
        self.tok_level = torch.from_numpy(data["tok_level"].astype(np.int64)).to(dev)
        self.tok_opp = torch.from_numpy(data["tok_opp"].astype(np.int64)).to(dev)
        self.tok_day = torch.from_numpy(data["tok_day"].astype(np.int64)).to(dev)
        self.scaler = Standardizer()
        self.model: MatchModel | None = None
        self.known = None  # bool array: player index has its own embedding

    # ------------------------------------------------------------------ batches
    def _tok(self, hist, day, surface, opp_idx, train):
        L = self.cfg.seq_len
        h = torch.from_numpy(hist[:, -L:].astype(np.int64)).to(self.device)
        present = h >= 0
        hc = h.clamp(min=0)
        tday = self.tok_day[hc]
        rel = torch.stack([
            torch.log1p((day[:, None] - tday).clamp(min=0).float()) / 6,
            (self.tok_surface[hc] == surface[:, None]).float(),
            (self.tok_opp[hc] == opp_idx[:, None]).float(),
        ], dim=-1)
        pm = present.unsqueeze(-1)
        t = {"num": self.tok_num[hc] * pm, "rel": rel * pm, "surface": self.tok_surface[hc] * present,
             "level": self.tok_level[hc] * present, "present": present}
        if self.cfg.opp_emb:
            t["opp"] = self._ids(self.tok_opp[hc], train) * present
        return t

    def _ids(self, idx, train):
        idx = torch.where(idx < len(self.known), idx, torch.zeros_like(idx))  # unseen players -> UNK
        out = idx * self.known[idx]
        if train and self.cfg.emb_dropout > 0:
            out = out * (torch.rand(out.shape, device=out.device) > self.cfg.emb_dropout)
        return out

    def _batch(self, rows, train):
        d, dev = self.d, self.device
        b = {}
        static = d["static"][rows]
        if self.cfg.use_static:
            b["xs"] = torch.from_numpy(self.scaler(static).astype(np.float32)).to(dev)
            b["xw"] = torch.from_numpy(self.scaler(swap_static(static)).astype(np.float32)).to(dev)
            b["elo_logit"] = torch.from_numpy(_logit(static[:, ELO_BLEND_P]).astype(np.float32)).to(dev)
        else:
            b["elo_logit"] = torch.zeros(len(rows), device=dev)
        b["surface"] = torch.from_numpy(d["surface"][rows].astype(np.int64)).to(dev)
        b["level"] = torch.from_numpy(d["level"][rows].astype(np.int64)).to(dev)
        day = torch.from_numpy(d["day"][rows].astype(np.int64)).to(dev)
        p1 = torch.from_numpy(d["p1"][rows].astype(np.int64)).to(dev)
        p2 = torch.from_numpy(d["p2"][rows].astype(np.int64)).to(dev)
        if self.cfg.encoder != "none":
            b["tok1"] = self._tok(d["hist1"][rows], day, b["surface"], p2, train)
            b["tok2"] = self._tok(d["hist2"][rows], day, b["surface"], p1, train)
        if self.cfg.player_emb:
            b["p1"], b["p2"] = self._ids(p1, train), self._ids(p2, train)
        return b

    # ------------------------------------------------------------------ fit / predict
    def fit(self, train_rows, val_rows=None, weight=None, log=print, init_state=None):
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        d = self.d
        self.scaler.fit(d["static"][train_rows])
        n_players = int(max(d["p1"].max(), d["p2"].max(), d["tok_opp"].max()))
        counts = np.bincount(np.concatenate([d["p1"][train_rows], d["p2"][train_rows]]), minlength=n_players + 1)
        known = counts >= self.cfg.emb_min_matches
        known[0] = False
        self.known = torch.from_numpy(known).to(self.device)
        self.model = MatchModel(self.cfg, n_players).to(self.device)
        if init_state is not None:
            self.model.load_state_dict(init_state, strict=False)
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
        n = len(train_rows)
        steps = self.epochs * math.ceil(n / self.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.15)
        y = torch.from_numpy(d["y"]).to(self.device)
        w = torch.from_numpy((weight if weight is not None else np.ones(len(d["y"]))).astype(np.float32)).to(self.device)
        aux_y = torch.from_numpy(d["aux_sets"]).to(self.device)
        aux_m = torch.from_numpy(d["aux_mask"]).to(self.device)
        best, best_state, hist = float("inf"), None, []
        bce = nn.functional.binary_cross_entropy_with_logits
        for ep in range(self.epochs):
            self.model.train()
            order = rng.permutation(train_rows)
            tot = 0.0
            for s in range(0, n, self.batch):
                rows = np.sort(order[s:s + self.batch])
                rt = torch.from_numpy(rows).to(self.device)
                logit, aux, _ = self.model(self._batch(rows, True))
                loss = (bce(logit, y[rt], reduction="none") * w[rt]).mean()
                if aux is not None:
                    loss = loss + self.cfg.multitask * (bce(aux, aux_y[rt], reduction="none") * aux_m[rt]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item() * len(rows)
            rec = {"epoch": ep + 1, "train": tot / n}
            if val_rows is not None:
                p = self.predict(val_rows)
                vy = d["y"][val_rows]
                rec["val"] = float(-np.mean(vy * np.log(p) + (1 - vy) * np.log(1 - p)))
                if rec["val"] < best:
                    best = rec["val"]
                    best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            hist.append(rec)
            log(" ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()))
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.history = hist
        return self

    @torch.no_grad()
    def predict(self, rows, batch: int = 4096, return_attn: bool = False):
        self.model.eval()
        out, attn = [], []
        for s in range(0, len(rows), batch):
            r = rows[s:s + batch]
            logit, _, a = self.model(self._batch(r, False))
            out.append(torch.sigmoid(logit).cpu().numpy())
            if return_attn and a is not None:
                attn.append(a[0].cpu().numpy())
        p = np.clip(np.concatenate(out), 1e-4, 1 - 1e-4)
        return (p, np.concatenate(attn)) if return_attn else p

    def state(self) -> dict:
        return {"config": asdict(self.cfg), "model": self.model.state_dict(), "scaler_mean": self.scaler.mean,
                "scaler_std": self.scaler.std, "known": self.known.cpu().numpy(), "seed": self.seed}

    def load(self, state: dict):
        self.scaler.mean, self.scaler.std = state["scaler_mean"], state["scaler_std"]
        self.known = torch.from_numpy(state["known"]).to(self.device)
        self.model = MatchModel(self.cfg, len(state["known"]) - 1).to(self.device)
        self.model.load_state_dict(state["model"])
        return self


__all__ = ["ModelConfig", "MatchModel", "Trainer2", "swap_index", "_NEGATE"]
