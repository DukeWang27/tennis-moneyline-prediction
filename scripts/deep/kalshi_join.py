"""Add Kalshi cross-venue columns to the market table.

usage: python scripts/deep/kalshi_join.py TABLE.parquet KALSHI_MARKETS.jsonl KALSHI_CANDLES.jsonl MATCHES.parquet OUT.parquet
"""
import sys

import pandas as pd

from tennis_predictor.deep.kalshi import kalshi_columns

table, markets, candles, matches, out = sys.argv[1:6]
t = pd.read_parquet(table)
k = kalshi_columns(t, markets, candles, pd.read_parquet(matches))
pd.concat([t, k], axis=1).to_parquet(out)
print("rows", len(t), "| matched to Kalshi", int(k["k_matched"].sum()), "| two-sided quote at decision time", int(k["k_has"].sum()))
