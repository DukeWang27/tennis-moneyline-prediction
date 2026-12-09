"""Run one or more experiment configs.

usage: python scripts/deep/run_experiments.py BUILD_DIR RUNS_DIR configs/experiments/a.yaml [b.yaml ...]
       [--registry experiments/registry.jsonl]

A YAML file may hold a single config or a list under `experiments:` with shared `defaults:`.
Finished runs (metrics.json present) are skipped, so the command is resumable.
"""
import argparse
import copy
import os

import yaml

from tennis_predictor.deep.experiment import load_data, run_config

ap = argparse.ArgumentParser()
ap.add_argument("build")
ap.add_argument("runs")
ap.add_argument("configs", nargs="+")
ap.add_argument("--registry", default="experiments/registry.jsonl")
ap.add_argument("--only", default=None, help="comma-separated experiment names")
a = ap.parse_args()


def merge(base, over):
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


todo = []
for path in a.configs:
    doc = yaml.safe_load(open(path))
    if "experiments" in doc:
        todo += [merge(doc.get("defaults", {}), e) for e in doc["experiments"]]
    else:
        todo.append(doc)
if a.only:
    keep = set(a.only.split(","))
    todo = [c for c in todo if c["name"] in keep]
d = load_data(a.build)
for cfg in todo:
    if os.path.exists(os.path.join(a.runs, cfg["name"], "metrics.json")) and not cfg.get("force"):
        print(f"[{cfg['name']}] already done, skipping", flush=True)
        continue
    run_config(cfg, d, a.runs, a.registry, log=lambda m: print(m, flush=True))
