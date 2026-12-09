"""Gap detection, book sanity checks, runner resilience, export and CLI (offline)."""
import csv
import logging
import threading
from datetime import timedelta

import pytest

from collect_fakes import NOW, FakeTransport, config, kalshi_transport, polymarket_transport
from tennis_predictor.collect import cli, integrity, runner
from tennis_predictor.collect import config as config_mod
from tennis_predictor.collect.db import Store
from tennis_predictor.collect.export import COLUMNS, export
from tennis_predictor.collect.util import iso


def by_code(findings):
    return {f.code: f for f in findings}


def beat(store, minutes, ok=True, task="listing", interval=300.0, venue="polymarket"):
    store.heartbeat(venue, task, iso(NOW + timedelta(minutes=minutes)), ok, interval, 1.0)


def add_market(store, mid, start, first_seen, venue="polymarket", mtype="moneyline", cond=None):
    store.upsert_market({"venue": venue, "market_id": mid, "event_id": "e" + mid, "market_type": mtype,
                         "outcomes": ["A", "B"], "contract_ids": ["t" + mid, "u" + mid], "game_start": start,
                         "condition_id": cond or "0x" + mid}, first_seen)


def test_clean_database_passes():
    s = Store(":memory:")
    for m in range(0, 30, 5):
        beat(s, m)
    f = integrity.run_checks(s, NOW + timedelta(minutes=30))
    assert integrity.exit_code(f) == 0 and all(x.level == "INFO" for x in f)


def test_heartbeat_gap_detection():
    s = Store(":memory:")
    for m in (0, 5, 10, 31, 36):            # 21 minute hole > 2 x 5 min
        beat(s, m)
    for m in (0, 1, 2, 3):                  # other task, 60 s interval, no gap
        beat(s, m, task="books", interval=60.0)
    gaps = integrity.heartbeat_gaps(s)
    assert len(gaps) == 1
    assert (gaps[0]["task"], gaps[0]["from"], gaps[0]["to"], gaps[0]["seconds"]) == \
        ("listing", "2026-12-09T12:10:00Z", "2026-12-09T12:31:00Z", 1260.0)
    f = by_code(integrity.run_checks(s, NOW + timedelta(minutes=37)))
    assert f["heartbeat_gaps"].level == "WARN" and f["heartbeat_gaps"].count == 1


def test_failed_heartbeats_do_not_count_as_coverage():
    s = Store(":memory:")
    for m in (0, 5, 10, 15, 20):
        beat(s, m, ok=m not in (5, 10, 15))  # alive but failing for 15 minutes
    assert len(integrity.heartbeat_gaps(s)) == 1
    assert by_code(integrity.run_checks(s, NOW))["failed_tasks"].count == 3


def test_expect_running_fails_when_stale():
    s = Store(":memory:")
    beat(s, 0)
    ok = integrity.run_checks(s, NOW + timedelta(minutes=6), expect_running=True)
    assert integrity.exit_code(ok) == 0
    stale = integrity.run_checks(s, NOW + timedelta(minutes=45), expect_running=True)
    assert by_code(stale)["collector_stale"].level == "FAIL" and integrity.exit_code(stale) == 1


def test_crossed_and_locked_books():
    s = Store(":memory:")
    add_market(s, "1", "2026-12-09T13:00:00Z", iso(NOW))
    s.record_book("polymarket", "1", "t1", iso(NOW), [[0.60, 10]], [[0.62, 10]], 900)
    assert integrity.exit_code(integrity.run_checks(s, NOW)) == 0
    s.record_book("polymarket", "1", "t1", iso(NOW + timedelta(minutes=1)), [[0.61, 10]], [[0.61, 10]], 900)
    f = by_code(integrity.run_checks(s, NOW))
    assert f["locked_books"].level == "WARN" and f["crossed_books"].count == 0
    assert integrity.exit_code(list(f.values())) == 0 and integrity.exit_code(list(f.values()), strict=True) == 2
    s.record_book("polymarket", "1", "t1", iso(NOW + timedelta(minutes=2)), [[0.65, 10]], [[0.61, 10]], 900)
    f = integrity.run_checks(s, NOW)
    assert by_code(f)["crossed_books"].level == "FAIL" and by_code(f)["crossed_books"].count == 1
    assert integrity.exit_code(f) == 1


def test_prices_out_of_range_and_duplicates_are_hard_failures():
    s = Store(":memory:")
    s.record_quote("polymarket", "1", iso(NOW), {"best_bid": 0.4, "best_ask": 0.6}, 1800)
    assert integrity.exit_code(integrity.run_checks(s, NOW)) == 0
    s.record_quote("polymarket", "2", iso(NOW), {"best_bid": 0.0, "best_ask": 1.0, "last": 1.2}, 1800)
    f = integrity.run_checks(s, NOW)
    assert by_code(f)["prices_out_of_range"].count == 3 and integrity.exit_code(f) == 1

    s = Store(":memory:")
    add_market(s, "1", None, iso(NOW), cond="0xsame")
    add_market(s, "2", None, iso(NOW), cond="0xsame")
    f = integrity.run_checks(s, NOW)
    assert by_code(f)["duplicate_markets"].level == "FAIL" and integrity.exit_code(f) == 1


def test_missing_final_hour_book_and_unsettled_markets():
    s = Store(":memory:")
    seen = iso(NOW - timedelta(hours=10))
    start = iso(NOW - timedelta(hours=2))
    add_market(s, "covered", start, seen)
    add_market(s, "early_only", start, seen)
    add_market(s, "none", start, seen)
    add_market(s, "late_listing", start, iso(NOW - timedelta(hours=2, minutes=20)))   # listed 20 min before start
    add_market(s, "totals", start, seen, mtype="tennis_match_totals")                 # books not collected
    add_market(s, "future", iso(NOW + timedelta(hours=2)), seen)
    s.record_book("polymarket", "covered", "tcovered", iso(NOW - timedelta(hours=2, minutes=10)), [[0.5, 1]], [], 900)
    s.record_book("polymarket", "early_only", "tearly_only", iso(NOW - timedelta(hours=5)), [[0.5, 1]], [], 900)
    f = by_code(integrity.run_checks(s, NOW, book_market_types=["moneyline"]))
    assert f["no_book_in_final_hour"].count == 2 and f["no_book_in_final_hour"].level == "WARN"
    assert all(("early_only" in e) or ("none" in e) for e in f["no_book_in_final_hour"].examples)

    add_market(s, "old_open", iso(NOW - timedelta(days=5)), iso(NOW - timedelta(days=6)))
    add_market(s, "old_done", iso(NOW - timedelta(days=5)), iso(NOW - timedelta(days=6)))
    s.record_settlement("polymarket", "old_done", 0, "A", "resolved", 1.0, iso(NOW - timedelta(days=4)), iso(NOW))
    f = by_code(integrity.run_checks(s, NOW, settle_days=3))
    assert f["unsettled_after_start"].count == 1 and "old_open" in f["unsettled_after_start"].examples[0]
    assert by_code(integrity.run_checks(s, NOW, settle_days=10))["unsettled_after_start"].count == 0


# ------------------------------------------------------------------------------ runner
def file_config(tmp_path, **over):
    cfg = config(**over)
    cfg.data_dir = str(tmp_path)
    return cfg


@pytest.fixture(autouse=True)
def frozen_clock(monkeypatch):
    """The canned markets start around NOW; pin the runner's wall clock (advancing 1 s per call)."""
    state = {"n": 0}

    def fake_now():
        state["n"] += 1
        return NOW + timedelta(seconds=state["n"])

    monkeypatch.setattr(runner, "utcnow", fake_now)


def both_transport():
    pm, k = polymarket_transport(), kalshi_transport()
    t = FakeTransport()
    t.routes = pm.routes + k.routes
    return t


def test_run_once_both_venues_then_check_stats_export(tmp_path):
    cfg = file_config(tmp_path)
    assert runner.run_once(cfg, transport=both_transport()) == 0
    s = Store(cfg.db_path)
    hb = s.q("SELECT venue, task, ok, n_requests, bytes, interval_s FROM heartbeats")
    assert len(hb) == 8 and all(r["ok"] for r in hb)
    assert s.q("SELECT command, exit_reason, ended_at IS NOT NULL e FROM collector_runs")[0][:] == ("once", "completed", 1)
    st = integrity.stats(s)
    assert st["venues"]["polymarket"]["markets"]["rows"] == 3 and st["venues"]["kalshi"]["trades"]["rows"] == 3
    assert st["venues"]["kalshi"]["tasks"]["listing"]["ok"] == 1 and st["db_bytes"] > 0

    out = str(tmp_path / "snap.csv")
    assert export(s, out) == 4               # 2 polymarket moneyline books + 2 kalshi books
    rows = list(csv.DictReader(open(out)))
    assert list(rows[0]) == COLUMNS
    keys = {r["event_key"] for r in rows}
    assert keys == {"polymarket:1", "polymarket:3", "kalshi:KXATPMATCH-26DEC09AAABBB"}
    k = [r for r in rows if r["venue"] == "kalshi"]
    assert len(k) == 2 and len({r["event_key"] for r in k}) == 1     # two markets, one sporting event
    r = next(r for r in rows if r["market_id"] == "101")
    assert (r["best_bid"], r["best_ask"], r["mid"], r["secs_to_start"], r["outcome_0"]) == \
        ("0.59", "0.61", "0.6", r["secs_to_start"], "Ann A")
    assert r["last"] == "0.6" and r["y"] == ""
    assert export(s, str(tmp_path / "q.csv"), source="quotes", venue="polymarket", market_types=["moneyline"]) == 2
    pytest.importorskip("pyarrow")
    pd = pytest.importorskip("pandas")
    assert export(s, str(tmp_path / "snap.parquet")) == 4
    assert pd.read_parquet(str(tmp_path / "snap.parquet"))["event_key"].nunique() == 3
    s.close()


def test_task_failure_is_recorded_and_does_not_raise(tmp_path, caplog):
    cfg = file_config(tmp_path)
    cfg.max_retries = 0
    t = both_transport()
    t.routes.insert(0, ("/events/keyset", (500, {}, b"boom")))         # Polymarket listing is down
    with caplog.at_level(logging.CRITICAL, logger="collect"):
        assert runner.run_once(cfg, transport=t) == 1
    s = Store(cfg.db_path)
    bad = s.q("SELECT venue, task, note FROM heartbeats WHERE ok=0")
    assert [(r["venue"], r["task"]) for r in bad] == [("polymarket", "listing")] and "HTTP 500" in bad[0]["note"]
    assert s.q("SELECT COUNT(*) FROM heartbeats WHERE venue='kalshi' AND ok=1")[0][0] == 4   # other venue unaffected
    assert "task(s) failed" in s.q("SELECT exit_reason FROM collector_runs")[0][0]
    # next cycle succeeds and resumes normally
    t.routes.pop(0)
    assert runner.run_once(cfg, transport=t) == 0
    assert s.q("SELECT COUNT(*) FROM markets WHERE venue='polymarket'")[0][0] == 3
    s.close()


def test_run_forever_stops_gracefully_and_records_run(tmp_path):
    cfg = file_config(tmp_path)
    stop = threading.Event()
    t = both_transport()
    timer = threading.Timer(1.5, stop.set)
    timer.start()
    assert runner.run_forever(cfg, transport=t, stop=stop, install_signals=False) == 0
    timer.cancel()
    s = Store(cfg.db_path)
    run = s.q("SELECT * FROM collector_runs")[0]
    assert run["command"] == "run" and run["ended_at"] is not None and run["exit_reason"] == "stopped"
    assert s.q("SELECT COUNT(*) FROM heartbeats WHERE ok=1")[0][0] >= 2
    assert s.q("SELECT COUNT(*) FROM markets")[0][0] == 5
    s.close()
    assert runner.run_once(cfg, transport=t) == 0          # lock was released


def test_single_instance_lock(tmp_path):
    a, b = runner.SingleInstance(str(tmp_path / "l.lock")), runner.SingleInstance(str(tmp_path / "l.lock"))
    assert a.acquire() is True
    assert b.acquire() is False
    a.release()
    assert b.acquire() is True
    b.release()


def test_config_file_and_cli(tmp_path, capsys):
    import os

    repo_cfg = os.path.join(os.path.dirname(__file__), "..", "configs", "collect.yaml")
    cfg = config_mod.load(repo_cfg)
    assert set(cfg.venues) == {"polymarket", "kalshi"}
    assert cfg.venues["polymarket"].tag_slugs == ["tennis"] and cfg.venues["polymarket"].requests_per_second <= 4
    assert cfg.venues["kalshi"].requests_per_second <= 4
    assert {"KXATPMATCH", "KXWTAMATCH", "KXATPCHALLENGERMATCH", "KXITFMATCH", "KXITFWMATCH"} <= \
        {e["ticker"] for e in cfg.venues["kalshi"].series}
    assert cfg.venues["kalshi"].near_book_interval_s < cfg.venues["kalshi"].book_interval_s
    with pytest.raises(ValueError):
        config_mod.from_dict({"venues": {"polymarket": {"no_such_option": 1}}})
    with pytest.raises(ValueError):
        config_mod.from_dict({"venues": {"polymarket": {"requests_per_second": 50}}})

    assert cli.main(["check", "--config", repo_cfg, "--data-dir", str(tmp_path / "empty")]) == 2   # no DB yet
    data = file_config(tmp_path / "d")
    runner.run_once(data, transport=both_transport())
    s = Store(data.db_path)
    s.record_book("kalshi", "X", "X", iso(NOW), [[0.7, 1]], [[0.6, 1]], 900)         # inject a crossed book
    s.close()
    capsys.readouterr()
    assert cli.main(["check", "--config", repo_cfg, "--data-dir", data.data_dir]) == 1
    assert "[FAIL] crossed_books: 1" in capsys.readouterr().out
    assert cli.main(["stats", "--config", repo_cfg, "--data-dir", data.data_dir]) == 0
    assert "[polymarket]" in capsys.readouterr().out
