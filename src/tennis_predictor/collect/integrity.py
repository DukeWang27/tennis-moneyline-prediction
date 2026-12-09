"""Integrity checks and summary statistics over a collector database."""
from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional

from .db import Store
from .util import from_iso, iso, utcnow

FAIL, WARN, INFO = "FAIL", "WARN", "INFO"


@dataclass
class Finding:
    level: str
    code: str
    count: int
    message: str
    examples: List[str]

    def line(self) -> str:
        ex = f"  e.g. {'; '.join(self.examples[:3])}" if self.examples else ""
        return f"[{self.level}] {self.code}: {self.count} - {self.message}{ex}"


def heartbeat_gaps(store: Store, factor: float = 2.0, floor_s: float = 60.0) -> List[Dict[str, Any]]:
    """Consecutive heartbeats of one (venue, task) further apart than ``factor`` x the task's
    interval.  Failed heartbeats do not count as coverage, so a run of failures is a gap too."""
    gaps = []
    rows = store.q("SELECT venue, task, ts, interval_s, ok FROM heartbeats ORDER BY venue, task, ts")
    prev: Dict[tuple, str] = {}
    for r in rows:
        key = (r["venue"], r["task"])
        if not r["ok"]:
            continue
        p = prev.get(key)
        if p is not None:
            gap = (from_iso(r["ts"]) - from_iso(p)).total_seconds()
            limit = max(floor_s, factor * (r["interval_s"] or 0))
            if gap > limit:
                gaps.append({"venue": r["venue"], "task": r["task"], "from": p, "to": r["ts"],
                             "seconds": gap, "limit": limit})
        prev[key] = r["ts"]
    return gaps


def run_checks(store: Store, now: Optional[datetime] = None, settle_days: float = 3.0,
               gap_factor: float = 2.0, expect_running: bool = False,
               book_market_types: Optional[List[str]] = None) -> List[Finding]:
    now = now or utcnow()
    ts = iso(now)
    out: List[Finding] = []

    def add(level, code, rows_or_count, message, fmt=None):
        if isinstance(rows_or_count, int):
            count, ex = rows_or_count, []
        else:
            count, ex = len(rows_or_count), [fmt(r) for r in rows_or_count[:3]] if fmt else []
        out.append(Finding(level if count else INFO, code, count, message, ex))

    # 1. coverage gaps
    gaps = heartbeat_gaps(store, gap_factor)
    add(WARN, "heartbeat_gaps", gaps, f"gaps between successful heartbeats longer than {gap_factor:g}x the interval",
        lambda g: f"{g['venue']}/{g['task']} {g['from']}..{g['to']} ({g['seconds'] / 60:.0f} min)")
    failed = store.q("SELECT venue, task, COUNT(*) n, MAX(ts) last, MAX(note) note FROM heartbeats WHERE ok=0"
                     " GROUP BY venue, task")
    out.append(Finding(WARN if failed else INFO, "failed_tasks", sum(r["n"] for r in failed),
                       "task executions that ended in an error",
                       [f"{r['venue']}/{r['task']} x{r['n']} last {r['last']}: {r['note']}" for r in failed]))
    crashed = store.q("SELECT run_id, started_at FROM collector_runs WHERE ended_at IS NULL ORDER BY run_id")
    add(WARN, "unclean_runs", crashed,
        "runs without a recorded end (crash/kill, or a collector that is running right now)",
        lambda r: f"run {r['run_id']} started {r['started_at']}")
    if expect_running:
        stale = []
        for r in store.q("SELECT venue, task, MAX(ts) ts, MAX(interval_s) interval_s FROM heartbeats WHERE ok=1"
                         " GROUP BY venue, task"):
            age = (now - from_iso(r["ts"])).total_seconds()
            if age > max(120.0, gap_factor * (r["interval_s"] or 0)):
                stale.append(f"{r['venue']}/{r['task']} last ok {r['ts']} ({age / 60:.0f} min ago)")
        if not store.q("SELECT 1 FROM heartbeats LIMIT 1"):
            stale.append("no heartbeats at all")
        out.append(Finding(FAIL if stale else INFO, "collector_stale", len(stale),
                           "tasks without a recent successful heartbeat (--expect-running)", stale))

    # 2. markets that started without depth in the final hour (only those we knew about in time)
    type_filter, args = "", []
    if book_market_types and "*" not in book_market_types:
        type_filter = " AND m.market_type IN (" + ",".join("?" * len(book_market_types)) + ")"
        args = list(book_market_types)
    rows = store.q(
        "SELECT m.venue, m.market_id, m.game_start FROM markets m"
        " WHERE m.game_start IS NOT NULL AND m.game_start <= ?"
        " AND strftime('%s', m.game_start) - strftime('%s', m.first_seen) >= 3600" + type_filter +
        " AND NOT EXISTS (SELECT 1 FROM book_snapshots b WHERE b.venue=m.venue AND b.market_id=m.market_id"
        "   AND b.ts <= m.game_start AND b.ts >= strftime('%Y-%m-%dT%H:%M:%SZ', m.game_start, '-1 hour'))"
        " ORDER BY m.game_start DESC", [ts] + args)
    add(WARN, "no_book_in_final_hour", rows, "markets that started with no book snapshot in the last hour before start",
        lambda r: f"{r['venue']}:{r['market_id']} start {r['game_start']}")

    # 3. unsettled long after start
    cutoff = iso(now - timedelta(days=settle_days))
    rows = store.q(
        "SELECT m.venue, m.market_id, m.game_start, m.status FROM markets m"
        " LEFT JOIN settlements s ON s.venue=m.venue AND s.market_id=m.market_id"
        " WHERE s.market_id IS NULL AND m.game_start IS NOT NULL AND m.game_start < ? ORDER BY m.game_start",
        (cutoff,))
    add(WARN, "unsettled_after_start", rows, f"markets more than {settle_days:g} days past start with no settlement",
        lambda r: f"{r['venue']}:{r['market_id']} start {r['game_start']} status {r['status']}")

    # 4. book sanity
    rows = store.q("SELECT venue, contract_id, ts, best_bid, best_ask FROM book_snapshots"
                   " WHERE best_bid IS NOT NULL AND best_ask IS NOT NULL AND best_bid > best_ask + 1e-9")
    add(FAIL, "crossed_books", rows, "book snapshots with best bid above best ask",
        lambda r: f"{r['venue']}:{r['contract_id'][:24]} {r['ts']} {r['best_bid']}>{r['best_ask']}")
    n = store.q("SELECT COUNT(*) n FROM book_snapshots WHERE best_bid IS NOT NULL AND best_ask IS NOT NULL"
                " AND ABS(best_bid - best_ask) <= 1e-9")[0]["n"]
    add(WARN, "locked_books", n, "book snapshots with best bid equal to best ask")
    rows = store.q("SELECT venue, market_id, ts, best_bid, best_ask FROM quotes"
                   " WHERE best_bid IS NOT NULL AND best_ask IS NOT NULL AND best_bid > best_ask + 1e-9")
    add(WARN, "crossed_quotes", rows, "listing quotes with bid above ask (listing fields can lag the book)",
        lambda r: f"{r['venue']}:{r['market_id']} {r['ts']} {r['best_bid']}>{r['best_ask']}")

    # 5. prices outside (0, 1)
    bad = 0
    ex: List[str] = []
    for table, cols in (("quotes", ("best_bid", "best_ask", "last")), ("book_snapshots", ("best_bid", "best_ask")),
                        ("trades", ("price",))):
        for c in cols:
            edge = "<= 0 OR {c} >= 1" if table != "trades" else "< 0 OR {c} > 1"
            k = store.q(f"SELECT COUNT(*) n FROM {table} WHERE {c} IS NOT NULL AND ({c} " + edge.format(c=c) + ")")[0]["n"]
            if k:
                bad += k
                ex.append(f"{table}.{c} x{k}")
    out.append(Finding(FAIL if bad else INFO, "prices_out_of_range", bad,
                       "stored prices outside (0,1) (trades: outside [0,1])", ex))
    n = store.q("SELECT COUNT(*) n FROM trades WHERE size IS NULL OR size <= 0")[0]["n"]
    add(FAIL, "bad_trade_size", n, "trades with missing or non-positive size")

    # 6. duplicates (primary keys make exact duplicates impossible; these catch logical ones)
    rows = store.q("SELECT venue, condition_id, COUNT(*) n FROM markets WHERE condition_id IS NOT NULL"
                   " GROUP BY venue, condition_id HAVING n > 1")
    add(FAIL, "duplicate_markets", rows, "one contract (conditionId) stored under several market ids",
        lambda r: f"{r['venue']}:{r['condition_id']} x{r['n']}")
    rows = store.q("SELECT venue, market_id, ts, COUNT(*) n FROM trades GROUP BY venue, market_id, contract_id, ts,"
                   " side, price, size, tx_hash HAVING n > 1")
    add(INFO, "identical_trade_rows", sum(r["n"] - 1 for r in rows),
        "trades identical in every stored field (legitimate multi-fills, kept as separate rows)")
    rows = store.q("SELECT s.venue, s.market_id FROM settlements s LEFT JOIN markets m"
                   " ON m.venue=s.venue AND m.market_id=s.market_id WHERE m.market_id IS NULL")
    add(FAIL, "orphan_settlements", rows, "settlements without a market row", lambda r: f"{r['venue']}:{r['market_id']}")
    n = store.q("SELECT COUNT(*) n FROM book_snapshots b LEFT JOIN book_levels l ON l.content_hash=b.content_hash"
                " WHERE l.content_hash IS NULL")[0]["n"]
    add(FAIL, "missing_book_levels", n, "book snapshots whose depth content is missing")
    ic = store.q("PRAGMA quick_check")[0][0]
    out.append(Finding(FAIL if ic != "ok" else INFO, "sqlite_quick_check", int(ic != "ok"), f"PRAGMA quick_check: {ic}", []))
    return out


def exit_code(findings: List[Finding], strict: bool = False) -> int:
    if any(f.level == FAIL for f in findings):
        return 1
    if strict and any(f.level == WARN for f in findings):
        return 2
    return 0


def stats(store: Store) -> Dict[str, Any]:
    d: Dict[str, Any] = {"db_path": store.path}
    size = 0
    for suffix in ("", "-wal"):
        try:
            size += os.path.getsize(store.path + suffix)
        except OSError:
            pass
    d["db_bytes"] = size
    venues: Dict[str, Dict[str, Any]] = {}
    for table, tcol in (("markets", "first_seen"), ("quotes", "ts"), ("book_snapshots", "ts"), ("trades", "ts"),
                        ("settlements", "recorded_at")):
        for r in store.q(f"SELECT venue, COUNT(*) n, MIN({tcol}) lo, MAX({tcol}) hi FROM {table} GROUP BY venue"):
            venues.setdefault(r["venue"], {})[table] = {"rows": r["n"], "first": r["lo"], "last": r["hi"]}
    for r in store.q("SELECT venue, status, COUNT(*) n FROM markets GROUP BY venue, status"):
        venues.setdefault(r["venue"], {}).setdefault("market_status", {})[r["status"]] = r["n"]
    for r in store.q("SELECT venue, market_type, COUNT(*) n FROM markets GROUP BY venue, market_type"):
        venues.setdefault(r["venue"], {}).setdefault("market_types", {})[r["market_type"] or "(untyped)"] = r["n"]
    for r in store.q("SELECT venue, COUNT(DISTINCT event_key) n FROM markets GROUP BY venue"):
        venues.setdefault(r["venue"], {})["events"] = r["n"]
    for r in store.q("SELECT venue, task, COUNT(*) n, SUM(ok) ok, MAX(ts) last, SUM(bytes) bytes, SUM(n_requests) req,"
                     " AVG(duration_s) dur FROM heartbeats GROUP BY venue, task"):
        venues.setdefault(r["venue"], {}).setdefault("tasks", {})[r["task"]] = {
            "runs": r["n"], "ok": r["ok"], "last": r["last"], "download_bytes": r["bytes"],
            "requests": r["req"], "avg_secs": round(r["dur"] or 0, 2)}
    d["venues"] = venues
    d["book_levels"] = store.q("SELECT COUNT(*) n FROM book_levels")[0]["n"]
    d["runs"] = [dict(r) for r in store.q("SELECT run_id, started_at, ended_at, command, exit_reason FROM collector_runs"
                                          " ORDER BY run_id DESC LIMIT 5")]
    try:
        d["table_bytes"] = {r["name"]: r["b"] for r in store.q(
            "SELECT name, SUM(pgsize) b FROM dbstat GROUP BY name ORDER BY b DESC")}
    except Exception:  # dbstat is a compile-time option
        pass
    return d
