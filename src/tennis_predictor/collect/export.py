"""Flatten the database into one row per (market, snapshot) for modelling.

Rows are NOT independent samples: many snapshots belong to one market and several markets
to one sporting event.  Always split / bootstrap / cluster by ``event_key``.
"""
from __future__ import annotations

import csv
from typing import Any, Dict, Iterator, List, Optional

from .db import Store
from .util import jload

_COMMON = """
  m.venue, m.event_key, m.market_id, m.contract_ids, m.event_title, m.title AS market_title, m.league, m.series,
  m.market_type, m.outcomes, m.game_start, m.game_start_first, m.tick_size, m.fee, m.status,
  s.winner_index, s.settlement_value, s.result AS settlement_result, s.resolved_at
"""

BOOKS_SQL = "SELECT b.ts, b.outcome_index, b.best_bid, b.best_ask, b.bid_size, b.ask_size, b.bid_depth_2c," \
    " b.ask_depth_2c, b.bid_depth_5c, b.ask_depth_5c, b.imbalance_5c, b.n_bids, b.n_asks," \
    " (SELECT q.last FROM quotes q WHERE q.venue=b.venue AND q.market_id=b.market_id AND q.ts<=b.ts" \
    "   ORDER BY q.ts DESC LIMIT 1) AS last," \
    " (SELECT q.volume FROM quotes q WHERE q.venue=b.venue AND q.market_id=b.market_id AND q.ts<=b.ts" \
    "   ORDER BY q.ts DESC LIMIT 1) AS volume," \
    " (SELECT q.open_interest FROM quotes q WHERE q.venue=b.venue AND q.market_id=b.market_id AND q.ts<=b.ts" \
    "   ORDER BY q.ts DESC LIMIT 1) AS open_interest," \
    " (SELECT q.liquidity FROM quotes q WHERE q.venue=b.venue AND q.market_id=b.market_id AND q.ts<=b.ts" \
    "   ORDER BY q.ts DESC LIMIT 1) AS liquidity," + _COMMON + \
    " FROM book_snapshots b JOIN markets m ON m.venue=b.venue AND m.market_id=b.market_id" \
    " LEFT JOIN settlements s ON s.venue=m.venue AND s.market_id=m.market_id" \
    " WHERE b.outcome_index=0"  # reference outcome only

QUOTES_SQL = "SELECT q.ts, 0 AS outcome_index, q.best_bid, q.best_ask, q.bid_size, q.ask_size," \
    " NULL AS bid_depth_2c, NULL AS ask_depth_2c, NULL AS bid_depth_5c, NULL AS ask_depth_5c," \
    " NULL AS imbalance_5c, NULL AS n_bids, NULL AS n_asks, q.last, q.volume, q.open_interest, q.liquidity," \
    + _COMMON + \
    " FROM quotes q JOIN markets m ON m.venue=q.venue AND m.market_id=q.market_id" \
    " LEFT JOIN settlements s ON s.venue=m.venue AND s.market_id=m.market_id WHERE 1=1"

COLUMNS = ["venue", "event_key", "market_id", "contract_id", "snapshot_ts", "source", "market_type", "league",
           "series", "event_title", "market_title", "outcome_0", "outcome_1", "game_start", "game_start_first",
           "secs_to_start", "best_bid", "best_ask", "mid", "spread", "bid_size", "ask_size", "bid_depth_2c",
           "ask_depth_2c", "bid_depth_5c", "ask_depth_5c", "imbalance_5c", "n_bids", "n_asks", "last", "volume",
           "open_interest", "liquidity", "tick_size", "fee", "status", "winner_index", "settlement_value",
           "settlement_result", "resolved_at", "y"]


def iter_rows(store: Store, source: str = "books", venue: Optional[str] = None,
              market_types: Optional[List[str]] = None, since: Optional[str] = None,
              settled_only: bool = False) -> Iterator[Dict[str, Any]]:
    from .util import from_iso

    sql = BOOKS_SQL if source == "books" else QUOTES_SQL
    alias = "b" if source == "books" else "q"
    args: List[Any] = []
    if venue:
        sql += " AND m.venue=?"
        args.append(venue)
    if market_types:
        sql += " AND m.market_type IN (" + ",".join("?" * len(market_types)) + ")"
        args += market_types
    if since:
        sql += f" AND {alias}.ts>=?"
        args.append(since)
    if settled_only:
        sql += " AND s.market_id IS NOT NULL"
    sql += f" ORDER BY m.venue, m.event_key, m.market_id, {alias}.ts"
    for r in store.con.execute(sql, args):
        outcomes, contracts = jload(r["outcomes"], []), jload(r["contract_ids"], [])
        bid, ask = r["best_bid"], r["best_ask"]
        gs = r["game_start"]
        y = None  # 1 if the reference outcome (index 0 / YES) won, 0 if it lost, None if void or open
        if r["winner_index"] is not None:
            y = 1 if r["winner_index"] == 0 else 0
        yield {
            "venue": r["venue"], "event_key": r["event_key"], "market_id": r["market_id"],
            "contract_id": contracts[0] if contracts else None, "snapshot_ts": r["ts"], "source": source,
            "market_type": r["market_type"], "league": r["league"], "series": r["series"],
            "event_title": r["event_title"], "market_title": r["market_title"],
            "outcome_0": outcomes[0] if outcomes else None, "outcome_1": outcomes[1] if len(outcomes) > 1 else None,
            "game_start": gs, "game_start_first": r["game_start_first"],
            "secs_to_start": (from_iso(gs) - from_iso(r["ts"])).total_seconds() if gs else None,
            "best_bid": bid, "best_ask": ask,
            "mid": round((bid + ask) / 2, 6) if bid is not None and ask is not None else None,
            "spread": round(ask - bid, 6) if bid is not None and ask is not None else None,
            "bid_size": r["bid_size"], "ask_size": r["ask_size"],
            "bid_depth_2c": r["bid_depth_2c"], "ask_depth_2c": r["ask_depth_2c"],
            "bid_depth_5c": r["bid_depth_5c"], "ask_depth_5c": r["ask_depth_5c"],
            "imbalance_5c": r["imbalance_5c"], "n_bids": r["n_bids"], "n_asks": r["n_asks"],
            "last": r["last"], "volume": r["volume"], "open_interest": r["open_interest"],
            "liquidity": r["liquidity"], "tick_size": r["tick_size"], "fee": r["fee"], "status": r["status"],
            "winner_index": r["winner_index"], "settlement_value": r["settlement_value"],
            "settlement_result": r["settlement_result"], "resolved_at": r["resolved_at"], "y": y,
        }


def export(store: Store, out_path: str, fmt: Optional[str] = None, **filters: Any) -> int:
    fmt = fmt or ("parquet" if out_path.endswith(".parquet") else "csv")
    if fmt == "csv":
        n = 0
        with open(out_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=COLUMNS)
            w.writeheader()
            for row in iter_rows(store, **filters):
                w.writerow(row)
                n += 1
        return n
    if fmt != "parquet":
        raise ValueError(f"unknown format {fmt!r}")
    try:
        import pandas as pd
    except ImportError as e:  # pragma: no cover
        raise SystemExit("parquet export needs pandas + pyarrow (pip install pandas pyarrow); use --format csv") from e
    df = pd.DataFrame(list(iter_rows(store, **filters)), columns=COLUMNS)
    for c in ("winner_index", "y", "n_bids", "n_asks"):
        df[c] = df[c].astype("Int64")
    df.to_parquet(out_path, index=False)
    return len(df)
