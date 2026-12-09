"""Scoring utilities shared by every experiment."""
from __future__ import annotations

import numpy as np


def log_loss(p, y) -> float:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier(p, y) -> float:
    return float(np.mean((np.asarray(p, dtype=float) - np.asarray(y, dtype=float)) ** 2))


def accuracy(p, y) -> float:
    return float(np.mean((np.asarray(p) > 0.5) == (np.asarray(y) > 0.5)))


def ece(p, y, bins: int = 15) -> float:
    """Expected calibration error with equal-width bins on the predicted probability."""
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    idx = np.minimum((p * bins).astype(int), bins - 1)
    total = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            total += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(total)


def score(p, y) -> dict:
    return {"n": int(len(y)), "log_loss": log_loss(p, y), "brier": brier(p, y), "accuracy": accuracy(p, y), "ece": ece(p, y)}


def pointwise_ll(p, y):
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, dtype=float)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def block_bootstrap_diff(a, b, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) with a cluster bootstrap over ``groups`` (e.g. calendar weeks or events).

    ``a`` and ``b`` are per-row quantities (losses or profits). Returns mean, 95% CI and the
    bootstrap probability that the mean difference is >= 0.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    d = a - b
    g, inv = np.unique(np.asarray(groups), return_inverse=True)
    sums = np.bincount(inv, weights=d, minlength=len(g))
    cnts = np.bincount(inv, minlength=len(g)).astype(float)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, len(g), size=(n_boot, len(g)))
    means = sums[pick].sum(1) / cnts[pick].sum(1)
    return {"mean": float(d.mean()), "ci_low": float(np.percentile(means, 2.5)),
            "ci_high": float(np.percentile(means, 97.5)), "p_ge_0": float((means >= 0).mean()), "clusters": int(len(g))}


def block_bootstrap_mean(x, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    return block_bootstrap_diff(x, np.zeros(len(x)), groups, n_boot, seed)


def max_drawdown(pnl_in_time_order) -> float:
    c = np.cumsum(np.asarray(pnl_in_time_order, dtype=float))
    if len(c) == 0:
        return 0.0
    peak = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
    return float((peak - c).max())
