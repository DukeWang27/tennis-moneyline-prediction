"""Build the deep-model dataset from Sackmann-format ATP files.

usage: python scripts/deep/build_dataset.py ATP_DATA_DIR OUT_DIR
Writes OUT_DIR/matches.parquet, OUT_DIR/dataset.npz, OUT_DIR/engine.pkl (state after the last match).
"""
import os
import pickle
import sys

import numpy as np

from tennis_predictor.deep.data import load_atp
from tennis_predictor.deep.features import build_dataset

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
df = load_atp(src, start_year=2000)
df.to_parquet(os.path.join(out, "matches.parquet"))
engine, arrays = build_dataset(df, start_output="2005-01-01")
np.savez(os.path.join(out, "dataset.npz"), **arrays)
with open(os.path.join(out, "engine.pkl"), "wb") as f:
    pickle.dump(engine, f)
print("matches", len(df), "rows", len(arrays["y"]), "last date", df["date"].max().date())
