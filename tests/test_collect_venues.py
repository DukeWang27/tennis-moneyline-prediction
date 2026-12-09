"""End-to-end collection cycles for both venues against canned payloads (no network)."""
import json
from datetime import timedelta

from collect_fakes import (NOW, PSEUDONYM, TRADER_NAME, WALLET, client, config, k_market, kalshi_transport,
                           pm_trade, polymarket_transport)
from tennis_predictor.collect import kalshi, polymarket
from tennis_predictor.collect.books import decode_levels
from tennis_predictor.collect.db import Store
from tennis_predictor.collect.kalshi import KalshiCollector
from tennis_predictor.collect.polymarket import PolymarketCollector


def pm_collector(store, transport, **over):
    return PolymarketCollector(config(polymarket=over).venues["polymarket"], store, client(transport))


def k_collector(store, transport, **over):
    return KalshiCollector(config(kalshi=over).venues["kalshi"], store, client(transport))


def cycle(col, now=NOW):
    return {t: col.run_task(t, now) for t in col.tasks}


def count(store, table, venue):
    return store.q(f"SELECT COUNT(*) FROM {table} WHERE venue=?", (venue,))[0][0]


# ----------------------------------------------------------------------------- Polymarket
def test_polymarket_cycle_stores_markets_quotes_books_trades():
    s, t = Store(":memory:"), polymarket_transport()
    res = cycle(pm_collector(s, t))
    assert res["listing"] == (3, 3)            # untyped future is filtered out; both pages were read
    assert t.count("/events/keyset") == 2
    m = {r["market_id"]: r for r in s.q("SELECT * FROM markets")}
    assert set(m) == {"101", "102", "301"}
    r = m["101"]
    assert r["event_key"] == "polymarket:1" == m["102"]["event_key"]     # same sporting event
    assert json.loads(r["outcomes"]) == ["Ann A", "Bea B"] and json.loads(r["contract_ids"]) == ["101001", "101002"]
    assert (r["game_start"], r["league"], r["market_type"]) == ("2026-12-09T12:30:00Z", "M15 Testville", "moneyline")
    assert r["tick_size"] == 0.01 and r["condition_id"] == "0xc101"
    assert json.loads(r["fee"])["feeSchedule"]["rate"] == 0.05
    assert "resolves to the winner" in s.q("SELECT text FROM rules WHERE rules_hash=?", (r["rules_hash"],))[0][0]
    q = s.q("SELECT * FROM quotes WHERE market_id='101'")[0]
    assert (q["best_bid"], q["best_ask"], q["last"], q["volume"], q["accepting"]) == (0.59, 0.61, 0.6, 500.0, 1)
    # books: one batched POST, moneylines only (totals market is not in book_market_types)
    assert res["books"] == (2, 2) and t.count("/books") == 1
    b = s.q("SELECT * FROM book_snapshots WHERE market_id='101'")[0]
    assert (b["best_bid"], b["best_ask"], b["outcome_index"]) == (0.59, 0.61, 0)
    assert decode_levels(b["levels"])[0] == [[0.59, 100.0], [0.55, 10.0]]  # best first
    assert b["source_ts"] is not None
    # trades: only the market with volume is polled
    assert res["trades"] == (1, 5) and count(s, "trades", "polymarket") == 5


def test_polymarket_second_cycle_writes_no_duplicates_and_resumes(tmp_path):
    path = str(tmp_path / "db.sqlite")
    t = polymarket_transport()
    s = Store(path)
    cycle(pm_collector(s, t))
    before = {x: count(s, x, "polymarket") for x in ("markets", "quotes", "book_snapshots", "trades")}
    s.close()

    s = Store(path)                                     # restart: fresh process state
    res = cycle(pm_collector(s, t), NOW + timedelta(minutes=5))
    assert res["listing"] == (3, 0) and res["books"][1] == 0
    assert res["trades"] == (0, 0)                      # volume unchanged -> no request at all
    assert {x: count(s, x, "polymarket") for x in before} == before
    assert s.q("SELECT MIN(last_seen) FROM markets")[0][0] == "2026-12-09T12:05:00Z"

    # new prints + changed book + new volume are picked up incrementally
    t.state["trades"]["0xc101"].insert(0, pm_trade("0xnew", "101001", "0xc101", 1796817900, size=1.0))
    t.state["page1"][0]["markets"][0]["volumeNum"] = 501.0
    t.state["books"]["101001"]["bids"].append({"price": "0.60", "size": "3"})
    res = cycle(pm_collector(s, t), NOW + timedelta(minutes=10))
    assert res["trades"] == (1, 1) and res["books"][1] == 1 and res["listing"][1] == 1
    assert count(s, "trades", "polymarket") == 6


def test_polymarket_trade_pagination_and_backfill_cursor():
    s, t = Store(":memory:"), polymarket_transport()
    t.state["trades"]["0xc101"] = [pm_trade(f"0x{i:03d}", "101001", "0xc101", 1796817600 - i) for i in range(23)]
    col = pm_collector(s, t, trade_page_size=5, max_trade_pages=2)
    cycle(col)
    assert count(s, "trades", "polymarket") == 10       # 2 pages now ...
    assert s.trade_state("polymarket", "101")["trade_backfill_cursor"] == "c10"
    t.state["page1"][0]["markets"][0]["volumeNum"] = 777.0   # ... backlog continues even with no new prints
    col.run_task("listing", NOW + timedelta(minutes=5))
    col.run_task("trades", NOW + timedelta(minutes=5))
    col.run_task("trades", NOW + timedelta(minutes=10))
    col.run_task("trades", NOW + timedelta(minutes=15))
    assert count(s, "trades", "polymarket") == 23
    assert s.trade_state("polymarket", "101")["trade_backfill_cursor"] is None


def test_polymarket_trade_outcome_index_falls_back_to_token_position():
    row = pm_trade("0xt", "101002", "0xc101", 1796817600)
    del row["outcome_index"]
    assert polymarket.normalize_trades([row], "101", ["101001", "101002"])[0]["outcome_index"] == 1
    assert polymarket.normalize_trades([row], "101")[0]["outcome_index"] is None


def test_polymarket_identical_fills_in_one_transaction_are_kept():
    rows = [pm_trade("0xsame", "101001", "0xc101", 1796817600, size=2.0) for _ in range(3)]
    out = polymarket.normalize_trades(rows, "101")
    assert len({t["trade_id"] for t in out}) == 3
    assert polymarket.normalize_trades(rows, "101") == out          # deterministic -> idempotent inserts


def test_privacy_no_wallets_or_names_reach_the_database(tmp_path):
    path = str(tmp_path / "db.sqlite")
    s, t = Store(path), polymarket_transport()
    cycle(pm_collector(s, t))
    assert count(s, "trades", "polymarket") == 5
    for trade in polymarket.normalize_trades(t.state["trades"]["0xc101"], "101"):
        assert set(trade) == {"venue", "trade_id", "market_id", "ts", "side", "price", "size",
                              "outcome_index", "tx_hash"}
    s.con.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    dump = "\n".join(s.con.iterdump())
    s.close()
    raw = open(path, "rb").read().decode("latin-1")
    for secret in (WALLET, WALLET[2:], PSEUDONYM, TRADER_NAME, "my private bio", "me.png", "me-small.png",
                   "0xF43d55F3A8B7484Ed4B6931f93CB6F9eF5Dd369D"):
        assert secret.lower() not in dump.lower()
        assert secret.lower() not in raw.lower()
    assert "0xaaa" in dump                                # the transaction hash is kept for de-duplication


def test_polymarket_settlement_parsing():
    base = {"id": "1", "outcomes": '["A", "B"]', "closed": True, "closedTime": "2026-11-25 11:53:27.26408+00"}
    r = polymarket.parse_settlement({**base, "umaResolutionStatus": "resolved", "outcomePrices": '["0", "1"]'})
    assert (r["state"], r["winner_index"], r["winner_label"], r["settlement_value"]) == ("settled", 1, "B", 0.0)
    assert r["resolved_at"] == "2026-11-25T11:53:27Z"
    r = polymarket.parse_settlement({**base, "outcomePrices": '["1", "0"]'})     # auto-resolved, no UMA status
    assert (r["state"], r["winner_index"], r["winner_label"]) == ("settled", 0, "A")
    r = polymarket.parse_settlement({**base, "umaResolutionStatus": "resolved", "outcomePrices": '["0.5", "0.5"]'})
    assert (r["state"], r["winner_index"], r["result"], r["settlement_value"]) == ("settled", None, "void", 0.5)
    r = polymarket.parse_settlement({**base, "umaResolutionStatus": "proposed", "outcomePrices": '["1", "0"]'})
    assert (r["state"], r["winner_index"]) == ("closed", None)                   # not final yet
    r = polymarket.parse_settlement({**base, "outcomePrices": '["0.62", "0.38"]'})
    assert r["state"] == "closed"
    assert polymarket.parse_settlement({**base, "closed": False, "outcomePrices": '["1", "0"]'}) is None
    assert polymarket.parse_settlement({**base, "outcomePrices": "not json"})["state"] == "closed"


def test_polymarket_resolve_records_settlement_and_final_trades():
    s, t = Store(":memory:"), polymarket_transport()
    col = pm_collector(s, t)
    cycle(col)
    later = NOW + timedelta(hours=3)
    t.state["closed"]["101"] = {**t.state["page1"][0]["markets"][0], "closed": True, "outcomePrices": '["1", "0"]',
                                "umaResolutionStatus": "resolved", "closedTime": "2026-12-09 14:10:00+00"}
    t.state["trades"]["0xc101"].insert(0, pm_trade("0xlast", "101001", "0xc101", 1796824000))
    t.state["page1"][0]["markets"] = t.state["page1"][0]["markets"][1:]           # left the open listing
    col.run_task("listing", later)
    n, settled = col.run_task("resolve", later)
    assert settled == 1
    st = s.q("SELECT * FROM settlements")[0]
    assert (st["market_id"], st["winner_index"], st["winner_label"], st["resolved_at"]) == \
        ("101", 0, "Ann A", "2026-12-09T14:10:00Z")
    assert s.q("SELECT status FROM markets WHERE market_id='101'")[0][0] == "settled"
    assert count(s, "trades", "polymarket") == 6          # the tape was completed before closing the market
    assert col.run_task("resolve", later + timedelta(minutes=30))[1] == 0         # idempotent
    assert count(s, "settlements", "polymarket") == 1


def test_legacy_moneylines_helper_skips_doubles():
    ev = polymarket_transport().state["page1"][0]
    got = list(polymarket.moneylines(ev))
    assert len(got) == 1 and got[0][3] == ["Ann A", "Bea B"] and got[0][4] == ["101001", "101002"]
    assert list(polymarket.moneylines({**ev, "title": "X (Doubles): a/b vs c/d"})) == []


# ---------------------------------------------------------------------------------- Kalshi
def test_kalshi_cycle():
    s, t = Store(":memory:"), kalshi_transport()
    res = cycle(k_collector(s, t))
    assert res["listing"] == (2, 2)
    a, b = t.event + "-AAA", t.event + "-BBB"
    m = {r["market_id"]: r for r in s.q("SELECT * FROM markets")}
    assert m[a]["event_key"] == m[b]["event_key"] == "kalshi:" + t.event
    assert (m[a]["series"], m[a]["league"], m[a]["market_type"]) == ("KXATPMATCH", "ATP Test Open", "moneyline")
    # start time comes from the milestones schedule feed, not occurrence_datetime
    assert (m[a]["game_start"], m[a]["game_start_source"]) == ("2026-12-09T12:40:00Z", "schedule")
    assert json.loads(m[a]["extra"])["occurrence_datetime"] == "2026-12-09T15:30:00Z"
    assert json.loads(m[a]["extra"])["yes_sub_title"] == "Alan Aaa"
    assert json.loads(m[a]["fee"]) == {"fee_multiplier": 1, "fee_type": "quadratic_with_maker_fees"}
    assert m[a]["tick_size"] == 0.01 and json.loads(m[a]["contract_ids"]) == [a]
    assert t.count("/series/") == 1                         # series metadata fetched once, then cached
    qa = s.q("SELECT * FROM quotes WHERE market_id=?", (a,))[0]
    assert (qa["best_bid"], qa["best_ask"], qa["bid_size"], qa["open_interest"]) == (0.27, 0.28, 730.0, 77.73)
    qb = s.q("SELECT * FROM quotes WHERE market_id=?", (b,))[0]
    assert (qb["best_bid"], qb["best_ask"], qb["last"]) == (None, None, None)   # 0 / 1 mean "no quote"
    assert res["books"] == (2, 2)
    bk = s.q("SELECT * FROM book_snapshots WHERE market_id=?", (a,))[0]
    assert (bk["best_bid"], bk["best_ask"]) == (0.27, 0.28)                    # NO bid 0.72 -> YES ask 0.28
    assert decode_levels(bk["levels"])[1] == [[0.28, 260.01], [0.5, 9.0]]
    assert res["trades"] == (1, 3)
    tr = s.q("SELECT * FROM trades ORDER BY ts")[0]
    assert (tr["trade_id"], tr["price"], tr["size"], tr["side"], tr["ts"]) == ("t0", 0.28, 3.5, "yes", "2026-12-09T11:00:00Z")
    # second cycle: nothing new
    res = cycle(k_collector(s, t), NOW + timedelta(minutes=5))
    assert res["listing"][1] == 0 and res["books"][1] == 0 and res["trades"] == (0, 0)
    assert count(s, "trades", "kalshi") == 3


def test_kalshi_schedule_change_updates_start_but_keeps_first():
    s, t = Store(":memory:"), kalshi_transport()
    col = k_collector(s, t)
    col.run_task("listing", NOW)
    t.state["milestones"][0]["start_date"] = "2026-12-09T13:25:00Z"
    col.run_task("listing", NOW + timedelta(minutes=5))
    r = s.q("SELECT game_start, game_start_first FROM markets")[0]
    assert (r[0], r[1]) == ("2026-12-09T13:25:00Z", "2026-12-09T12:40:00Z")


def test_kalshi_settlement_parsing():
    base = k_market("T-AAA", "T", "Alan Aaa", settlement_ts="2026-12-08T22:32:35.962223Z")
    r = kalshi.parse_settlement({**base, "status": "finalized", "result": "yes", "settlement_value_dollars": "1.0000"})
    assert (r["state"], r["winner_index"], r["settlement_value"], r["resolved_at"]) == \
        ("settled", 0, 1.0, "2026-12-08T22:32:35Z")
    r = kalshi.parse_settlement({**base, "status": "settled", "result": "no"})
    assert (r["state"], r["winner_index"], r["settlement_value"]) == ("settled", 1, 0.0)
    r = kalshi.parse_settlement({**base, "status": "finalized", "result": "scalar", "settlement_value_dollars": "0.8000"})
    assert (r["state"], r["winner_index"], r["result"], r["settlement_value"]) == ("settled", None, "scalar", 0.8)
    assert kalshi.parse_settlement({**base, "status": "closed", "result": ""})["state"] == "closed"
    assert kalshi.parse_settlement({**base, "status": "active"}) is None


def test_kalshi_resolve():
    s, t = Store(":memory:"), kalshi_transport()
    col = k_collector(s, t)
    cycle(col)
    a, b = t.event + "-AAA", t.event + "-BBB"
    later = NOW + timedelta(hours=4)
    t.state["markets"][a] = k_market(a, t.event, "Alan Aaa", status="finalized", result="yes",
                                     settlement_value_dollars="1.0000", settlement_ts="2026-12-09T14:00:00Z")
    t.state["markets"][b] = k_market(b, t.event, "Bob Bbb", status="closed", result="")
    t.state["events"] = []
    col.run_task("listing", later)
    assert col.run_task("resolve", later) == (2, 1)
    assert {r["market_id"]: r["status"] for r in s.q("SELECT * FROM markets")} == {a: "settled", b: "closed"}
    t.state["markets"][b] = k_market(b, t.event, "Bob Bbb", status="finalized", result="no",
                                     settlement_ts="2026-12-09T14:00:00Z")
    assert col.run_task("resolve", later + timedelta(minutes=30)) == (1, 1)
    assert {r["market_id"]: r["winner_index"] for r in s.q("SELECT * FROM settlements")} == {a: 0, b: 1}


def test_book_tiering_near_markets_polled_faster():
    s, t = Store(":memory:"), polymarket_transport()
    col = pm_collector(s, t)
    col.run_task("listing", NOW)
    assert [r["market_id"] for r in col.due_book_markets(NOW)] == ["101", "301"]
    col.run_task("books", NOW)
    assert col.due_book_markets(NOW + timedelta(seconds=30)) == []
    # 101 starts in 30 min (near tier, 60 s); 301 starts in 3 h (300 s)
    assert [r["market_id"] for r in col.due_book_markets(NOW + timedelta(seconds=60))] == ["101"]
    col.run_task("books", NOW + timedelta(seconds=60))
    assert [r["market_id"] for r in col.due_book_markets(NOW + timedelta(seconds=300))] == ["101", "301"]
    # outside the window: 8 h after start nothing is polled any more
    assert col.due_book_markets(NOW + timedelta(hours=8)) == []


def test_no_write_transaction_is_held_during_network_calls():
    """Two venue threads share one SQLite file: a request made inside a write transaction
    would block the other venue for the duration of the HTTP call."""
    for make, transport in ((pm_collector, polymarket_transport()), (k_collector, kalshi_transport())):
        s = Store(":memory:")
        seen = []

        def guarded(*a, _t=transport, _s=s, _seen=seen):
            _seen.append(_s.con.in_transaction)
            return _t(*a)

        col = make(s, transport)
        col.http.transport = guarded
        cycle(col)
        assert len(seen) >= 4 and not any(seen)
