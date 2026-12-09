"""Schema, de-duplication, resume and privacy guarantees of the collector store."""
import sqlite3

import pytest

from tennis_predictor.collect.books import decode_levels, summarize
from tennis_predictor.collect.db import FORBIDDEN_TRADE_FIELDS, SCHEMA_VERSION, Store
from tennis_predictor.collect.util import parse_ts, price_or_none

T0, T1, T2 = "2026-12-09T12:00:00Z", "2026-12-09T12:05:00Z", "2026-12-09T12:40:00Z"
QUOTE = {"best_bid": 0.59, "best_ask": 0.61, "last": 0.6, "volume": 10.0, "liquidity": 5.0, "accepting": True}


def market(mid="m1", **over):
    m = {"venue": "polymarket", "market_id": mid, "event_id": "e1", "title": "A vs B", "market_type": "moneyline",
         "outcomes": ["A", "B"], "contract_ids": ["t1", "t2"], "condition_id": "0xc1",
         "game_start": "2026-12-09T15:00:00Z", "rules": "Winner takes all.", "fee": {"rate": 0.05},
         "tick_size": 0.01, "status": "open"}
    m.update(over)
    return m


def trade(i=0, **over):
    t = {"venue": "polymarket", "trade_id": f"id{i}", "market_id": "m1", "ts": T0,
         "side": "BUY", "price": 0.6, "size": 5.0, "outcome_index": 0, "tx_hash": "0xabc"}
    t.update(over)
    return t


def test_schema_creation_and_wal(tmp_path):
    path = str(tmp_path / "sub" / "db.sqlite")
    s = Store(path)
    tables = {r["name"] for r in s.q("SELECT name FROM sqlite_master WHERE type='table'")}
    assert {"venues", "markets", "rules", "quotes", "book_snapshots", "trades", "settlements",
            "market_state", "collector_runs", "heartbeats", "event_schedule", "meta"} <= tables
    assert s.q("PRAGMA journal_mode")[0][0] == "wal"
    assert s.q("SELECT value FROM meta WHERE key='schema_version'")[0][0] == str(SCHEMA_VERSION)
    s.close()
    Store(path).close()  # idempotent on an existing database


def test_no_identity_columns_in_schema():
    s = Store(":memory:")
    for table in ("trades", "quotes", "book_snapshots", "markets", "settlements"):
        cols = {r["name"].lower() for r in s.q(f"PRAGMA table_info({table})")}
        assert not cols & {f.lower() for f in FORBIDDEN_TRADE_FIELDS}, table
        assert not any("wallet" in c or "pseudonym" in c for c in cols)


def test_market_upsert_keeps_history_and_event_key():
    s = Store(":memory:")
    assert s.upsert_market(market(), T0) is True
    assert s.upsert_market(market(game_start="2026-12-09T16:00:00Z", title=None), T1) is False
    r = s.q("SELECT * FROM markets")[0]
    assert (r["first_seen"], r["last_seen"]) == (T0, T1)
    assert r["event_key"] == "polymarket:e1"
    assert (r["game_start"], r["game_start_first"]) == ("2026-12-09T16:00:00Z", "2026-12-09T15:00:00Z")
    assert r["title"] == "A vs B"  # missing fields never erase known metadata
    assert s.q("SELECT text FROM rules WHERE rules_hash=?", (r["rules_hash"],))[0][0] == "Winner takes all."
    s.upsert_market(market("m2"), T0)
    assert len(s.q("SELECT * FROM rules")) == 1  # identical rule text stored once


def test_settled_status_is_never_downgraded():
    s = Store(":memory:")
    s.upsert_market(market(), T0)
    assert s.record_settlement("polymarket", "m1", 0, "A", "resolved", 1.0, T1, T1) is True
    assert s.record_settlement("polymarket", "m1", 1, "B", "resolved", 0.0, T2, T2) is False  # first one wins
    s.upsert_market(market(status="open"), T2)
    s.set_status("polymarket", "m1", "closed")
    assert s.q("SELECT status FROM markets")[0][0] == "settled"
    assert s.q("SELECT winner_index FROM settlements")[0][0] == 0


def test_quotes_written_on_change_or_max_interval():
    s = Store(":memory:")
    assert s.record_quote("polymarket", "m1", T0, QUOTE, 1800) is True
    assert s.record_quote("polymarket", "m1", T0, QUOTE, 1800) is False           # same timestamp
    assert s.record_quote("polymarket", "m1", T1, QUOTE, 1800) is False           # unchanged, 5 min later
    assert s.record_quote("polymarket", "m1", T1, {**QUOTE, "best_bid": 0.6}, 1800) is True   # changed
    assert s.record_quote("polymarket", "m1", T2, {**QUOTE, "best_bid": 0.6}, 1800) is True   # 35 min: keep-alive row
    assert s.record_quote("polymarket", "m1", T0, {**QUOTE, "best_bid": 0.1}, 1800) is False  # never go back in time
    assert s.q("SELECT COUNT(*) FROM quotes")[0][0] == 3


def test_book_dedup_by_content_hash():
    s = Store(":memory:")
    bids, asks = [{"price": "0.59", "size": "100"}], [{"price": "0.61", "size": "50"}]
    bids2 = bids + [{"price": "0.50", "size": "1"}]
    assert s.record_book("polymarket", "m1", 0, T0, bids2, asks, 900) is True
    assert s.record_book("polymarket", "m1", 0, T0, bids, asks, 900) is False                    # same timestamp
    assert s.record_book("polymarket", "m1", 0, T1, list(reversed(bids2)), asks, 900) is False   # unchanged
    assert s.record_book("polymarket", "m1", 0, T2, bids2, asks, 900) is True                    # max interval
    assert s.record_book("polymarket", "m1", 1, T2, bids2, asks, 900) is True                    # other outcome
    assert s.record_book("polymarket", "m1", 0, "2026-12-09T12:41:00Z", bids, asks, 900) is True  # changed
    assert s.q("SELECT COUNT(*) FROM book_snapshots")[0][0] == 4
    assert len({r[0] for r in s.q("SELECT content_hash FROM book_snapshots")}) == 2
    r = s.q("SELECT * FROM book_snapshots ORDER BY ts")[0]
    assert (r["best_bid"], r["best_ask"], r["n_bids"], r["n_asks"]) == (0.59, 0.61, 2, 1)
    assert decode_levels(r["levels"]) == ([[0.59, 100.0], [0.5, 1.0]], [[0.61, 50.0]])           # best first
    with pytest.raises(sqlite3.IntegrityError):                                                    # hard guarantee
        s.con.execute("INSERT INTO book_snapshots(venue, market_id, outcome_index, ts, content_hash, levels)"
                      " VALUES ('polymarket','m1',0,?, 'x', x'00')", (T0,))


def test_book_metrics():
    b = summarize([{"price": "0.50", "size": "10"}, {"price": "0.59", "size": "100"}, {"price": "0.57", "size": "20"},
                   {"price": "0.54", "size": "30"}, {"price": "0.59", "size": "1"}, {"price": "0.3", "size": "0"}],
                  [["0.61", "50"], ["0.70", "5"], ["0.63", "7"], ["0.66", "4"]])
    assert b["bids"][0] == (0.59, 101.0) and b["asks"][0] == (0.61, 50.0)
    assert (b["bid_depth_2c"], b["ask_depth_2c"]) == (121.0, 57.0)
    assert (b["bid_depth_5c"], b["ask_depth_5c"]) == (151.0, 61.0)
    assert b["imbalance_5c"] == pytest.approx((151 - 61) / 212, abs=1e-6)
    assert b["n_bids"] == 4
    empty = summarize([], [])
    assert empty["best_bid"] is None and empty["imbalance_5c"] is None


def test_trade_dedup_and_privacy_guard():
    s = Store(":memory:")
    assert s.insert_trades([trade(0), trade(1)]) == 2
    assert s.insert_trades([trade(0), trade(1), trade(2)]) == 1
    assert s.q("SELECT COUNT(*) FROM trades")[0][0] == 3
    with pytest.raises(sqlite3.IntegrityError):
        s.con.execute("INSERT INTO trades(venue, trade_id, market_id, ts) VALUES ('polymarket','id0','m1',?)", (T0,))
    assert s.insert_trades([trade(0, market_id="m2")]) == 1      # ids are scoped to a market
    for field in ("proxy_wallet", "name", "pseudonym", "bio", "profile_image"):
        with pytest.raises(ValueError):
            s.insert_trades([trade(9, **{field: "secret"})])
    assert s.q("SELECT COUNT(*) FROM trades")[0][0] == 4


def test_resume_after_restart_uses_database_state(tmp_path):
    path = str(tmp_path / "db.sqlite")
    s = Store(path)
    s.upsert_market(market(), T0)
    s.record_quote("polymarket", "m1", T0, QUOTE, 1800)
    s.record_book("polymarket", "m1", 0, T0, [[0.59, 100]], [[0.61, 50]], 900)
    s.insert_trades([trade(0)])
    s.set_trade_state("polymarket", "m1", T0, 10.0, "cursor-x")
    s.close()

    s = Store(path)  # new process: caches are empty, decisions must come from the DB
    assert s.record_quote("polymarket", "m1", T1, QUOTE, 1800) is False
    assert s.record_book("polymarket", "m1", 0, T1, [[0.59, 100]], [[0.61, 50]], 900) is False
    assert s.insert_trades([trade(0)]) == 0
    assert s.upsert_market(market(), T1) is False
    st = s.trade_state("polymarket", "m1")
    assert (st["last_trade_volume"], st["trade_backfill_cursor"]) == (10.0, "cursor-x")
    counts = [s.q(f"SELECT COUNT(*) FROM {t}")[0][0] for t in ("markets", "quotes", "book_snapshots", "trades")]
    assert counts == [1, 1, 1, 1]


def test_timestamp_and_price_normalisation():
    assert parse_ts("2026-06-30 21:00:00+00") == "2026-06-30T21:00:00Z"
    assert parse_ts("2026-11-25 11:53:27.26408+00") == "2026-11-25T11:53:27Z"
    assert parse_ts("2026-07-23T17:13:18.601018Z") == "2026-07-23T17:13:18Z"
    assert parse_ts("2026-12-09T03:00:00+02:00") == "2026-12-09T01:00:00Z"
    assert parse_ts(1796666514) == parse_ts("1796666514000") == "2026-12-07T18:01:54Z"
    assert parse_ts("garbage") is None and parse_ts(None) is None and parse_ts("") is None
    assert [price_or_none(x) for x in (0, 1, "0.0000", "1.0000", None, "x", 0.5, "0.9900")] == \
        [None, None, None, None, None, None, 0.5, 0.99]
