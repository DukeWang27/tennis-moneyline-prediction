"""Model B: a residual network that learns a correction to the market's implied log-odds.

    logit_B = logit(p_market) + h(x) - h(swap(x))

``x`` holds signed features (flip sign when players are swapped), unsigned features and,
optionally, an encoding of the recent price path. The last layer is zero-initialised, so an
untrained Model B *is* the market, and strong weight decay / early stopping pull it back
towards the market whenever the data do not support a correction.

Also contains the self-supervised price-path encoder (next-step prediction on unlabeled price
sequences) used for the transfer-learning experiments.
"""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


def rel_path(path: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Absolute logit path -> path relative to its first observed value (0 where unobserved).

    The same representation is used for self-supervised pretraining and inside Model B, and it
    is odd under a swap of the two players (the whole path changes sign)."""
    first = mask.argmax(axis=1)
    base = path[np.arange(len(path)), first][:, None]
    return ((path - base) * mask).astype(np.float32)


class PathEncoder(nn.Module):
    """GRU over a price path (logit relative to the current price) + mask channel."""

    def __init__(self, hidden: int = 16):
        super().__init__()
        self.gru = nn.GRU(2, hidden, batch_first=True)
        self.next = nn.Linear(hidden, 1)  # self-supervised head: next-step change
        self.hidden = hidden

    def forward(self, path, mask):
        out, h = self.gru(torch.stack([path, mask], dim=-1))
        return out, h[-1]


def pretrain_path_encoder(paths: np.ndarray, masks: np.ndarray, hidden=16, epochs=8, lr=3e-3, seed=0, log=print):
    """Self-supervised: predict the next 30-minute logit change from the path so far.

    ``paths`` are (n, T) absolute logit paths with ``masks`` marking observed steps. No outcome
    labels are needed, so any market — settled or not, any sport — can be used.
    """
    torch.manual_seed(seed)
    enc = PathEncoder(hidden)
    opt = torch.optim.AdamW(enc.parameters(), lr=lr, weight_decay=1e-4)
    x = torch.from_numpy(rel_path(paths, masks))
    m = torch.from_numpy(masks.astype(np.float32))
    n = len(x)
    rng = np.random.default_rng(seed)
    cut = int(n * 0.9)
    base = None
    for ep in range(epochs):
        enc.train()
        order = rng.permutation(cut)
        for s in range(0, cut, 512):
            b = order[s:s + 512]
            sign = torch.from_numpy(rng.choice([-1.0, 1.0], size=(len(b), 1)).astype(np.float32))  # swap augmentation
            xb, mb = x[b] * sign, m[b]
            out, _ = enc(xb[:, :-1], mb[:, :-1])
            target = (xb[:, 1:] - xb[:, :-1])
            w = mb[:, 1:] * mb[:, :-1]
            loss = ((enc.next(out).squeeze(-1) - target) ** 2 * w).sum() / w.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            opt.step()
        enc.eval()
        with torch.no_grad():
            xb, mb = x[cut:], m[cut:]
            out, _ = enc(xb[:, :-1], mb[:, :-1])
            target = xb[:, 1:] - xb[:, :-1]
            w = mb[:, 1:] * mb[:, :-1]
            mse = float(((enc.next(out).squeeze(-1) - target) ** 2 * w).sum() / w.sum())
            base = float((target ** 2 * w).sum() / w.sum())
        log(f"pretrain epoch {ep + 1}: held-out next-step mse {mse:.5f} (predict-zero baseline {base:.5f})")
    return enc, {"mse": mse, "baseline_mse": base}


class ResidualNet(nn.Module):
    def __init__(self, n_signed: int, n_unsigned: int, hidden: int = 32, dropout: float = 0.2, path_hidden: int = 0):
        super().__init__()
        self.path = PathEncoder(path_hidden) if path_hidden else None
        d = n_signed + n_unsigned + (path_hidden or 0)
        self.body = nn.Sequential(nn.Linear(d, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, hidden), nn.GELU())
        self.out = nn.Linear(hidden, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def h(self, s, u, path, mask):
        parts = [s, u]
        if self.path is not None:
            parts.append(self.path(path, mask)[1])
        return self.out(self.body(torch.cat(parts, dim=1))).squeeze(1)

    def forward(self, mkt_logit, s, u, path=None, mask=None):
        corr = self.h(s, u, path, mask) - self.h(-s, u, -path if path is not None else None, mask)
        return mkt_logit + corr, corr


class ModelB:
    """Small ensemble of residual nets with chronological early stopping."""

    def __init__(self, hidden=32, dropout=0.2, lr=2e-3, weight_decay=1e-2, epochs=60, patience=8, seeds=(0, 1, 2, 3, 4),
                 path_hidden=0, pretrained: PathEncoder | None = None, freeze_path=False, val_frac=0.2):
        self.kw = dict(hidden=hidden, dropout=dropout, path_hidden=path_hidden)
        self.lr, self.wd, self.epochs, self.patience, self.seeds = lr, weight_decay, epochs, patience, seeds
        self.pretrained, self.freeze_path, self.val_frac = pretrained, freeze_path, val_frac
        self.nets: list[ResidualNet] = []
        self.mu_s = self.sd_s = self.mu_u = self.sd_u = None

    def _prep(self, S, U):
        s = torch.from_numpy((S / self.sd_s).astype(np.float32))  # signed: scale only (keeps oddness)
        u = torch.from_numpy(((U - self.mu_u) / self.sd_u).astype(np.float32))
        return s, u

    def fit(self, mkt_logit, S, U, y, path=None, mask=None, log=None):
        """Rows must be in chronological order; the last ``val_frac`` is the early-stopping set."""
        n = len(y)
        cut = int(n * (1 - self.val_frac))
        self.sd_s = np.sqrt((S[:cut] ** 2).mean(0)) + 1e-6
        self.mu_u, self.sd_u = U[:cut].mean(0), U[:cut].std(0) + 1e-6
        s, u = self._prep(S, U)
        ml = torch.from_numpy(mkt_logit.astype(np.float32))
        yt = torch.from_numpy(y.astype(np.float32))
        pt = torch.from_numpy(rel_path(path, mask)) if path is not None and self.kw["path_hidden"] else None
        mt = torch.from_numpy(mask.astype(np.float32)) if pt is not None else None
        bce = nn.functional.binary_cross_entropy_with_logits
        self.nets, self.val_losses = [], []
        for seed in self.seeds:
            torch.manual_seed(seed)
            rng = np.random.default_rng(seed)
            net = ResidualNet(S.shape[1], U.shape[1], **self.kw)
            if self.pretrained is not None and net.path is not None:
                net.path.load_state_dict(self.pretrained.state_dict())
                if self.freeze_path:
                    for p in net.path.parameters():
                        p.requires_grad_(False)
            opt = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=self.lr, weight_decay=self.wd)
            best, best_state, bad = float("inf"), None, 0
            for ep in range(self.epochs):
                net.train()
                order = rng.permutation(cut)
                for b0 in range(0, cut, 256):
                    b = order[b0:b0 + 256]
                    logit, _ = net(ml[b], s[b], u[b], pt[b] if pt is not None else None, mt[b] if mt is not None else None)
                    loss = bce(logit, yt[b])
                    opt.zero_grad()
                    loss.backward()
                    opt.step()
                net.eval()
                with torch.no_grad():
                    v = slice(cut, n)
                    logit, _ = net(ml[v], s[v], u[v], pt[v] if pt is not None else None, mt[v] if mt is not None else None)
                    vl = float(bce(logit, yt[v]))
                if vl < best - 1e-5:
                    best, bad = vl, 0
                    best_state = {k: t.clone() for k, t in net.state_dict().items()}
                else:
                    bad += 1
                    if bad >= self.patience:
                        break
            net.load_state_dict(best_state)
            net.eval()
            self.nets.append(net)
            self.val_losses.append(best)
        with torch.no_grad():
            v = slice(cut, n)
            self.val_market = float(bce(ml[v], yt[v]))
        return self

    @torch.no_grad()
    def predict(self, mkt_logit, S, U, path=None, mask=None):
        s, u = self._prep(S, U)
        ml = torch.from_numpy(mkt_logit.astype(np.float32))
        pt = torch.from_numpy(rel_path(path, mask)) if path is not None and self.kw["path_hidden"] else None
        mt = torch.from_numpy(mask.astype(np.float32)) if pt is not None else None
        logits = torch.stack([net(ml, s, u, pt, mt)[0] for net in self.nets])
        p = torch.sigmoid(logits)
        return p.mean(0).numpy(), p.std(0, unbiased=False).numpy()
