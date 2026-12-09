"""Build the one-row-per-market table of decision-time features.

usage: python scripts/deep/pm_build_market_table.py MONEYLINES_CSV PRICES_JSONL TRADES_JSONL MATCHES_PARQUET OUT_PARQUET
"""
import sys

import numpy as np
import pandas as pd

from tennis_predictor.deep.market import build_market_table

ml, prices, trades, matches, out = sys.argv[1:6]
m = pd.read_parquet(matches)
df = build_market_table(ml, prices, trades if trades != "-" else None, m)
df["path"] = df["path"].map(lambda a: np.asarray(a, dtype=np.float32).tolist())
df["path_mask"] = df["path_mask"].map(lambda a: np.asarray(a, dtype=np.float32).tolist())
df.to_parquet(out)
print("markets:", len(df), "| span", df["gs"].min(), "->", df["gs"].max())
print("with trade data:", int(df["tr_known"].sum()), "| with >=3 pre-decision trades:", int((df["tr_n"] >= 3).sum()))
print("suspect in-play at decision time:", int(df["suspect_live"].sum()))
print(df.groupby("tier").size().to_string())
