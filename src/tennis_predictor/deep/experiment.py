"""Config-driven experiment runner with checkpoints and a JSONL registry.

A config (YAML) looks like:

    name: gru16_static
    data: {train_start: "2005-01-01", train_end: "2024-07-01", val_end: "2025-01-01", test_end: "2025-10-01"}
    model: {encoder: gru, seq_len: 16, use_static: true}
    train: {epochs: 6, batch: 2048, lr: 0.002, seeds: [0]}

Splits are strictly chronological: train = [train_start, train_end), val = [train_end, val_end)
(used only for early stopping / model selection), test = [val_end, test_end).
Each run writes RUNS_DIR/<name>/ {config.json, metrics.json, pred_val.npy, pred_test.npy,
seed<k>.pt} and appends one line to the registry.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np
import pandas as pd
import torch

from .data import LEVELS
from .metrics import score
from .model2 import ModelConfig, Trainer2

SEGMENTS = {
    "all": None, "ITF": ["I15", "I25"], "Challenger": ["C"], "Tour qualifying": ["Q"], "Tour main": ["G", "M", "A", "F"],
}


def load_data(build_dir: str) -> dict:
    z = np.load(os.path.join(build_dir, "dataset_v2.npz"))
    d = {k: z[k] for k in z.files}
    m = pd.read_parquet(os.path.join(build_dir, "matches.parquet"), columns=["date", "retired"])
    d["date"] = m["date"].to_numpy()[d["row"]]
    d["weight"] = np.where(m["retired"].to_numpy()[d["row"]], 0.5, 1.0).astype(np.float32)
    d["manifest"] = json.load(open(os.path.join(build_dir, "manifest.json")))
    return d


def split_rows(d: dict, cfg: dict):
    date = d["date"]
    ts = lambda s: np.datetime64(pd.Timestamp(s))
    tr = np.where((date >= ts(cfg.get("train_start", "2005-01-01"))) & (date < ts(cfg["train_end"])))[0]
    va = np.where((date >= ts(cfg["train_end"])) & (date < ts(cfg["val_end"])))[0]
    te = np.where((date >= ts(cfg["val_end"])) & (date < ts(cfg["test_end"])))[0]
    return tr, va, te


def segment_scores(p, d, rows) -> dict:
    lv = d["level"][rows]
    y = d["y"][rows]
    out = {}
    for name, levels in SEGMENTS.items():
        mask = np.ones(len(rows), bool) if levels is None else np.isin(lv, [LEVELS.index(x) for x in levels])
        if mask.sum():
            out[name] = score(p[mask], y[mask])
    return out


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True,
                                       cwd=os.path.dirname(__file__)).strip()
    except Exception:
        return None


def run_config(cfg: dict, d: dict, runs_dir: str, registry: str | None = None, log=print) -> dict:
    name = cfg["name"]
    out = os.path.join(runs_dir, name)
    os.makedirs(out, exist_ok=True)
    torch.set_num_threads(int(cfg.get("threads", os.cpu_count() or 1)))
    mc = ModelConfig(**cfg.get("model", {}))
    tc = dict(epochs=6, batch=2048, lr=2e-3, seeds=[0])
    tc.update(cfg.get("train", {}))
    tr, va, te = split_rows(d, cfg["data"])
    t0 = time.time()
    pv, pt, hists = [], [], []
    for seed in tc["seeds"]:
        ck = os.path.join(out, f"seed{seed}.pt")
        t = Trainer2(mc, d, epochs=tc["epochs"], batch=tc["batch"], lr=tc["lr"], seed=seed)
        if os.path.exists(ck) and not cfg.get("force"):
            t.load(torch.load(ck, weights_only=False))
            hists.append(None)
        else:
            t.fit(tr, va, weight=d["weight"], log=lambda m, s=seed: log(f"[{name} seed {s}] {m}"))
            torch.save(t.state(), ck)
            hists.append(t.history)
        pv.append(t.predict(va))
        pt.append(t.predict(te))
    pv, pt = np.mean(pv, axis=0), np.mean(pt, axis=0)
    np.save(os.path.join(out, "pred_val.npy"), pv)
    np.save(os.path.join(out, "pred_test.npy"), pt)
    n_params = sum(p.numel() for p in t.model.parameters())
    rec = {
        "name": name, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "git": git_commit(),
        "dataset_sha": d["manifest"]["content_sha256"][:12], "data": cfg["data"], "model": cfg.get("model", {}),
        "train": tc, "n_train": int(len(tr)), "n_val": int(len(va)), "n_test": int(len(te)), "params": int(n_params),
        "minutes": round((time.time() - t0) / 60, 1),
        "val": segment_scores(pv, d, va), "test": segment_scores(pt, d, te), "history": hists,
    }
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=2)
    json.dump(rec, open(os.path.join(out, "metrics.json"), "w"), indent=2)
    if registry:
        os.makedirs(os.path.dirname(registry) or ".", exist_ok=True)
        slim = {k: v for k, v in rec.items() if k != "history"}
        with open(registry, "a") as f:
            f.write(json.dumps(slim) + "\n")
    log(f"[{name}] val {rec['val']['all']['log_loss']:.4f} test {rec['test']['all']['log_loss']:.4f} "
        f"({rec['minutes']} min, {n_params} params)")
    return rec
