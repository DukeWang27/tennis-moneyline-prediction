"""Build dataset v2 (token-indexed histories) and a version manifest.

usage: python scripts/deep/build_dataset_v2.py ATP_DATA_DIR OUT_DIR
Writes matches.parquet, dataset_v2.npz, builder.pkl (state after the last match), manifest.json.
"""
import hashlib
import json
import os
import pickle
import subprocess
import sys

import numpy as np

from tennis_predictor.deep.data import load_atp
from tennis_predictor.deep.seqdata import build_v2

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
df = load_atp(src, start_year=2000)
df.to_parquet(os.path.join(out, "matches.parquet"))
builder, arrays = build_v2(df, start_output="2005-01-01")
np.savez(os.path.join(out, "dataset_v2.npz"), **arrays)
with open(os.path.join(out, "builder.pkl"), "wb") as f:
    pickle.dump(builder, f)


def git_head(path):
    try:
        return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return None


h = hashlib.sha256()
for k in sorted(arrays):
    h.update(k.encode())
    h.update(np.ascontiguousarray(arrays[k]).tobytes()[:50_000_000])
manifest = {
    "dataset": "v2", "source_dir": src, "source_git_commit": git_head(src),
    "code_git_commit": git_head(os.path.dirname(os.path.abspath(__file__))),
    "matches": int(len(df)), "samples": int(len(arrays["y"])), "tokens": int(len(arrays["tok_day"])),
    "players": int(len(builder.pid)), "first_date": str(df["date"].min().date()), "last_date": str(df["date"].max().date()),
    "content_sha256": h.hexdigest(),
}
json.dump(manifest, open(os.path.join(out, "manifest.json"), "w"), indent=2)
print(json.dumps(manifest, indent=2))
