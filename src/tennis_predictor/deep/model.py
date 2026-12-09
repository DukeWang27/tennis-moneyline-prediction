"""Deep match model: GRU encoders over each player's recent matches + an MLP over
hand-made features, made exactly antisymmetric so P(A beats B) = 1 - P(B beats A).

logit(A, B) = g(x_AB) - g(x_BA) + a * logit(elo_blend_p)
where x_AB is the feature view with A as player 1 and x_BA the swapped view.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from .features import STATIC_DIM, STATIC_NAMES, TOKEN_DIM

_PAIRS = [(i, i + 1) for i in (5, 9, 11, 13, 15, 17, 19, 21, 23, 25, 27, 29, 31, 33, 35, 37, 39, 41, 43, 45, 47, 49, 51, 55)]
_NEGATE = [STATIC_NAMES.index(n) for n in ("elo_diff", "elo_surf_diff", "elo_blend_diff", "games_elo_diff", "h2h_diff")]
_PROBS = [STATIC_NAMES.index(n) for n in ("elo_p", "elo_blend_p", "games_elo_p")]
ELO_BLEND_P = STATIC_NAMES.index("elo_blend_p")


def swap_index() -> np.ndarray:
    perm = np.arange(STATIC_DIM)
    for a, b in _PAIRS:
        perm[a], perm[b] = b, a
    return perm


def swap_static(x: np.ndarray) -> np.ndarray:
    out = x[..., swap_index()].copy()
    out[..., _NEGATE] *= -1
    out[..., _PROBS] = 1 - out[..., _PROBS]
    return out


class Standardizer:
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, x: np.ndarray) -> "Standardizer":
        # Fit on both orientations so the transform commutes with swapping.
        both = np.concatenate([x, swap_static(x)])
        self.mean = both.mean(0)
        self.std = both.std(0) + 1e-6
        return self

    def __call__(self, x):
        return (x - self.mean) / self.std


class DeepMatchModel(nn.Module):
    def __init__(self, hidden: int = 64, mlp: int = 128, dropout: float = 0.15):
        super().__init__()
        self.tok = nn.Sequential(nn.Linear(TOKEN_DIM, hidden), nn.GELU())
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(STATIC_DIM + 3 * hidden, mlp), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp, mlp // 2), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(mlp // 2, 1),
        )
        self.elo_coef = nn.Parameter(torch.tensor(1.0))
        perm = torch.as_tensor(swap_index())
        self.register_buffer("perm", perm)
        sign = torch.ones(STATIC_DIM)
        sign[_NEGATE] = -1
        self.register_buffer("sign", sign)

    def encode(self, seq):
        _, h = self.gru(self.tok(seq))
        return h[-1]

    def g(self, xs, h1, h2):
        return self.head(torch.cat([xs, h1, h2, h1 - h2], dim=1)).squeeze(1)

    def forward(self, xs, xs_swapped, seq1, seq2, elo_logit):
        h1, h2 = self.encode(seq1), self.encode(seq2)
        return self.g(xs, h1, h2) - self.g(xs_swapped, h2, h1) + self.elo_coef * elo_logit


def _logit(p):
    p = np.clip(p, 1e-4, 1 - 1e-4)
    return np.log(p / (1 - p))


class DeepTrainer:
    """Fit / predict wrapper. ``fit`` uses the last part of the training window for early stopping."""

    def __init__(self, epochs: int = 8, batch: int = 2048, lr: float = 2e-3, seed: int = 0, threads: int | None = None):
        self.epochs, self.batch, self.lr, self.seed = epochs, batch, lr, seed
        if threads:
            torch.set_num_threads(threads)
        self.scaler = Standardizer()
        self.model = None

    def _tensors(self, static, seq1, seq2):
        xs = self.scaler(static).astype(np.float32)
        xw = self.scaler(swap_static(static)).astype(np.float32)
        el = _logit(static[:, ELO_BLEND_P]).astype(np.float32)
        return (torch.from_numpy(xs), torch.from_numpy(xw), torch.from_numpy(seq1.astype(np.float32)),
                torch.from_numpy(seq2.astype(np.float32)), torch.from_numpy(el))

    def fit(self, static, seq1, seq2, y, weight, val=None, log=print):
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        self.scaler.fit(static)
        self.model = DeepMatchModel()
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        n = len(y)
        steps = self.epochs * math.ceil(n / self.batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps, pct_start=0.15)
        yt, wt = torch.from_numpy(y.astype(np.float32)), torch.from_numpy(weight.astype(np.float32))
        best, best_state = float("inf"), None
        for ep in range(self.epochs):
            self.model.train()
            order = np.random.permutation(n)
            tot = 0.0
            for s in range(0, n, self.batch):
                b = order[s:s + self.batch]
                xs, xw, q1, q2, el = self._tensors(static[b], seq1[b], seq2[b])
                out = self.model(xs, xw, q1, q2, el)
                loss = (nn.functional.binary_cross_entropy_with_logits(out, yt[b], reduction="none") * wt[b]).mean()
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item() * len(b)
            msg = f"epoch {ep + 1}: train {tot / n:.4f}"
            if val is not None:
                p = self.predict(*val[:3])
                vy = val[3]
                vl = -np.mean(vy * np.log(p) + (1 - vy) * np.log(1 - p))
                msg += f"  val {vl:.4f}"
                if vl < best:
                    best = vl
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            log(msg)
        if best_state is not None:
            self.model.load_state_dict(best_state)
        return self

    @torch.no_grad()
    def predict(self, static, seq1, seq2, batch: int = 8192):
        self.model.eval()
        out = []
        for s in range(0, len(static), batch):
            xs, xw, q1, q2, el = self._tensors(static[s:s + batch], seq1[s:s + batch], seq2[s:s + batch])
            out.append(torch.sigmoid(self.model(xs, xw, q1, q2, el)).numpy())
        return np.clip(np.concatenate(out), 1e-4, 1 - 1e-4)
