"""SQLite storage for the collector.  All collector state lives here, so a restart resumes.

Conventions
-----------
* Every timestamp column is UTC text ``YYYY-MM-DDTHH:MM:SSZ`` (sortable, SQLite date
  functions understand it).
* Prices are probabilities in (0, 1) of the market's *reference outcome*: outcome index 0
  on Polymarket (first entry of ``outcomes`` / ``contract_ids``) and YES on Kalshi.
  ``NULL`` means "no quote on that side", never 0 or 1.
* Sizes are in venue contracts/shares ($1 payout each on both venues).
"""
from __future__ import annotations

import os
import socket
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .books import summarize
from .util import from_iso, jdump, sha1

SCHEMA_VERSION = 1

# Fields that must never be persisted (personal data of traders).  Enforced in
# ``Store.insert_trades`` and asserted by tests.
FORBIDDEN_TRADE_FIELDS = frozenset({
    "proxy_wallet", "proxyWallet", "name", "pseudonym", "bio", "profile_image",
    "profile_image_optimized", "profileImage", "profileImageOptimized", "user", "maker", "taker",
    "maker_address", "taker_address", "owner",
})
TRADE_COLUMNS = ("venue", "trade_id", "market_id", "contract_id", "ts", "side", "price", "size",
                 "outcome_index", "tx_hash")

SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);

CREATE TABLE IF NOT EXISTS venues (
  venue TEXT PRIMARY KEY, base_urls TEXT, first_seen TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS rules (            -- settlement-rule text, shared by many markets
  rules_hash TEXT PRIMARY KEY, text TEXT NOT NULL);

CREATE TABLE IF NOT EXISTS markets (
  venue TEXT NOT NULL,
  market_id TEXT NOT NULL,            -- Polymarket gamma market id / Kalshi market ticker
  event_id TEXT,                      -- Polymarket event id / Kalshi event_ticker
  event_key TEXT NOT NULL,            -- '<venue>:<event_id>': groups every market of one sporting event
  event_title TEXT,
  title TEXT,                         -- market question / title
  league TEXT,                        -- tournament or competition label from the venue
  series TEXT,                        -- Polymarket seriesSlug / Kalshi series_ticker
  market_type TEXT,                   -- e.g. moneyline, tennis_first_set_winner
  outcomes TEXT,                      -- JSON list; index 0 is the reference outcome
  contract_ids TEXT,                  -- JSON list aligned with outcomes (CLOB token ids / [ticker])
  condition_id TEXT,                  -- Polymarket conditionId (NULL on Kalshi)
  game_start TEXT,                    -- latest known official start time
  game_start_first TEXT,              -- start time when first seen (detects reschedules)
  game_start_source TEXT,
  open_time TEXT, close_time TEXT,
  rules_hash TEXT REFERENCES rules(rules_hash),
  resolution_source TEXT,
  fee TEXT,                           -- JSON fee schedule as published by the venue
  tick_size REAL, min_size REAL, neg_risk INTEGER,
  status TEXT NOT NULL DEFAULT 'open',-- open | closed | settled
  extra TEXT,                         -- JSON, venue specific extras
  first_seen TEXT NOT NULL, last_seen TEXT NOT NULL,
  PRIMARY KEY (venue, market_id)
);
CREATE INDEX IF NOT EXISTS markets_event ON markets(event_key);
CREATE INDEX IF NOT EXISTS markets_start ON markets(venue, status, game_start);

CREATE TABLE IF NOT EXISTS event_schedule (   -- venue schedule feed (Kalshi milestones)
  venue TEXT NOT NULL, event_id TEXT NOT NULL, start_time TEXT, status TEXT, league TEXT,
  details TEXT, updated_at TEXT NOT NULL, PRIMARY KEY (venue, event_id)) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS quotes (           -- top of book from the listing endpoints
  venue TEXT NOT NULL, market_id TEXT NOT NULL, ts TEXT NOT NULL,
  best_bid REAL, best_ask REAL, bid_size REAL, ask_size REAL, last REAL,
  volume REAL, volume_24h REAL, liquidity REAL, open_interest REAL, accepting INTEGER,
  PRIMARY KEY (venue, market_id, ts)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS book_levels (      -- full depth, stored once per distinct content
  content_hash TEXT PRIMARY KEY, bids TEXT NOT NULL, asks TEXT NOT NULL) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS book_snapshots (
  venue TEXT NOT NULL, contract_id TEXT NOT NULL, ts TEXT NOT NULL, market_id TEXT NOT NULL,
  source_ts TEXT,                     -- venue-side book timestamp when provided
  best_bid REAL, best_ask REAL, bid_size REAL, ask_size REAL,
  bid_depth_2c REAL, ask_depth_2c REAL, bid_depth_5c REAL, ask_depth_5c REAL,
  imbalance_5c REAL, n_bids INTEGER, n_asks INTEGER,
  content_hash TEXT NOT NULL REFERENCES book_levels(content_hash),
  PRIMARY KEY (venue, contract_id, ts)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS book_snapshots_market ON book_snapshots(venue, market_id, ts);

CREATE TABLE IF NOT EXISTS trades (           -- public prints only; no trader identities
  venue TEXT NOT NULL, trade_id TEXT NOT NULL, market_id TEXT NOT NULL, contract_id TEXT,
  ts TEXT NOT NULL, side TEXT, price REAL, size REAL, outcome_index INTEGER, tx_hash TEXT,
  PRIMARY KEY (venue, trade_id)
) WITHOUT ROWID;
CREATE INDEX IF NOT EXISTS trades_market ON trades(venue, market_id, ts);

CREATE TABLE IF NOT EXISTS settlements (
  venue TEXT NOT NULL, market_id TEXT NOT NULL,
  winner_index INTEGER,               -- index into markets.outcomes; NULL = void / split / scalar
  winner_label TEXT, result TEXT,     -- raw venue result string
  settlement_value REAL,              -- payout of the reference outcome (1, 0, or a fair price)
  resolved_at TEXT, recorded_at TEXT NOT NULL,
  PRIMARY KEY (venue, market_id)
) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS market_state (     -- polling bookkeeping (resume after restart)
  venue TEXT NOT NULL, market_id TEXT NOT NULL,
  last_trade_poll TEXT, last_trade_volume REAL, trade_backfill_cursor TEXT,
  PRIMARY KEY (venue, market_id)) WITHOUT ROWID;

CREATE TABLE IF NOT EXISTS collector_runs (
  run_id INTEGER PRIMARY KEY AUTOINCREMENT, started_at TEXT NOT NULL, ended_at TEXT,
  command TEXT, pid INTEGER, host TEXT, config_hash TEXT, exit_reason TEXT);

CREATE TABLE IF NOT EXISTS heartbeats (       -- one row per task execution, success or not
  venue TEXT NOT NULL, task TEXT NOT NULL, ts TEXT NOT NULL, run_id INTEGER,
  ok INTEGER NOT NULL, interval_s REAL, duration_s REAL,
  n_items INTEGER, n_written INTEGER, n_requests INTEGER, n_retries INTEGER, bytes INTEGER,
  note TEXT,
  PRIMARY KEY (venue, task, ts)
) WITHOUT ROWID;
"""

_QUOTE_FIELDS = ("best_bid", "best_ask", "bid_size", "ask_size", "last", "volume", "volume_24h",
                 "liquidity", "open_interest", "accepting")
_MARKET_UPDATE_FIELDS = ("event_id", "event_key", "event_title", "title", "league", "series",
                         "market_type", "outcomes", "contract_ids", "condition_id", "open_time",
                         "close_time", "rules_hash", "resolution_source", "fee", "tick_size",
                         "min_size", "neg_risk", "extra")


def _secs_between(a: str, b: str) -> float:
    return (from_iso(b) - from_iso(a)).total_seconds()


class Store:
    def __init__(self, path: str):
        self.path = path
        if path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.con = sqlite3.connect(path, timeout=60, isolation_level=None)  # autocommit; explicit BEGIN
        self.con.row_factory = sqlite3.Row
        self.con.execute("PRAGMA journal_mode=WAL")
        self.con.execute("PRAGMA synchronous=NORMAL")
        self.con.execute("PRAGMA busy_timeout=60000")
        self.con.execute("PRAGMA foreign_keys=ON")
        self.con.executescript(SCHEMA)
        self.con.execute("INSERT OR IGNORE INTO meta VALUES ('schema_version', ?)", (str(SCHEMA_VERSION),))
        self._last_quote: Dict[Tuple[str, str], Tuple[str, tuple]] = {}
        self._last_book: Dict[Tuple[str, str], Tuple[str, str]] = {}

    def close(self) -> None:
        try:
            self.con.close()
        except sqlite3.Error:
            pass

    # -- transactions --------------------------------------------------------------------
    def begin(self) -> None:
        if not self.con.in_transaction:
            self.con.execute("BEGIN IMMEDIATE")

    def commit(self) -> None:
        if self.con.in_transaction:
            self.con.execute("COMMIT")

    def rollback(self) -> None:
        if self.con.in_transaction:
            self.con.execute("ROLLBACK")
        # caches may now be ahead of the database
        self._last_quote.clear()
        self._last_book.clear()

    def q(self, sql: str, args: Sequence[Any] = ()) -> List[sqlite3.Row]:
        return self.con.execute(sql, args).fetchall()

    # -- runs / heartbeats ---------------------------------------------------------------
    def register_venue(self, venue: str, base_urls: Any, ts: str) -> None:
        self.con.execute("INSERT OR IGNORE INTO venues VALUES (?,?,?)", (venue, jdump(base_urls), ts))

    def start_run(self, command: str, config_hash: str, ts: str) -> int:
        cur = self.con.execute(
            "INSERT INTO collector_runs(started_at, command, pid, host, config_hash) VALUES (?,?,?,?,?)",
            (ts, command, os.getpid(), socket.gethostname(), config_hash))
        return int(cur.lastrowid)

    def end_run(self, run_id: int, ts: str, reason: str) -> None:
        self.con.execute("UPDATE collector_runs SET ended_at=?, exit_reason=? WHERE run_id=?",
                         (ts, reason, run_id))

    def heartbeat(self, venue: str, task: str, ts: str, ok: bool, interval_s: Optional[float] = None,
                  duration_s: Optional[float] = None, n_items: int = 0, n_written: int = 0,
                  n_requests: int = 0, n_retries: int = 0, nbytes: int = 0, note: str = "",
                  run_id: Optional[int] = None) -> None:
        self.con.execute(
            "INSERT OR REPLACE INTO heartbeats VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (venue, task, ts, run_id, int(bool(ok)), interval_s, duration_s, n_items, n_written,
             n_requests, n_retries, nbytes, (note or "")[:500]))

    # -- markets -------------------------------------------------------------------------
    def upsert_market(self, m: Dict[str, Any], ts: str) -> bool:
        """Insert a market or refresh its mutable metadata.  Returns True when it is new."""
        venue, mid = m["venue"], str(m["market_id"])
        rules = m.get("rules")
        rules_hash = None
        if rules:
            rules_hash = sha1(rules)
            self.con.execute("INSERT OR IGNORE INTO rules VALUES (?,?)", (rules_hash, rules))
        row = {
            "event_id": m.get("event_id"),
            "event_key": f"{venue}:{m.get('event_id') or mid}",
            "event_title": m.get("event_title"), "title": m.get("title"), "league": m.get("league"),
            "series": m.get("series"), "market_type": m.get("market_type"),
            "outcomes": jdump(m.get("outcomes") or []), "contract_ids": jdump(m.get("contract_ids") or []),
            "condition_id": m.get("condition_id"), "open_time": m.get("open_time"),
            "close_time": m.get("close_time"), "rules_hash": rules_hash,
            "resolution_source": m.get("resolution_source"),
            "fee": jdump(m["fee"]) if m.get("fee") is not None else None,
            "tick_size": m.get("tick_size"), "min_size": m.get("min_size"),
            "neg_risk": None if m.get("neg_risk") is None else int(bool(m.get("neg_risk"))),
            "extra": jdump(m["extra"]) if m.get("extra") else None,
        }
        status = m.get("status") or "open"
        gs, src = m.get("game_start"), m.get("game_start_source")
        cur = self.con.execute(
            "INSERT OR IGNORE INTO markets (venue, market_id, " + ", ".join(_MARKET_UPDATE_FIELDS) +
            ", game_start, game_start_first, game_start_source, status, first_seen, last_seen) VALUES (" +
            ",".join("?" * (len(_MARKET_UPDATE_FIELDS) + 8)) + ")",
            (venue, mid, *[row[f] for f in _MARKET_UPDATE_FIELDS], gs, gs, src, status, ts, ts))
        if cur.rowcount:
            return True
        # Existing row: refresh metadata, never downgrade a settled market, keep the first start time.
        self.con.execute(
            "UPDATE markets SET " + ", ".join(f"{f}=COALESCE(?, {f})" for f in _MARKET_UPDATE_FIELDS) +
            ", game_start=COALESCE(?, game_start), game_start_first=COALESCE(game_start_first, ?),"
            " game_start_source=CASE WHEN ? IS NULL THEN game_start_source ELSE ? END,"
            " status=CASE WHEN status='settled' THEN status ELSE ? END, last_seen=?"
            " WHERE venue=? AND market_id=?",
            (*[row[f] for f in _MARKET_UPDATE_FIELDS], gs, gs, gs, src, status, ts, venue, mid))
        return False

    def set_status(self, venue: str, market_id: str, status: str) -> None:
        self.con.execute("UPDATE markets SET status=? WHERE venue=? AND market_id=? AND status!='settled'",
                         (status, venue, market_id))

    def upsert_schedule(self, venue: str, event_id: str, start_time: Optional[str], status: Optional[str],
                        league: Optional[str], details: Any, ts: str) -> None:
        self.con.execute("INSERT OR REPLACE INTO event_schedule VALUES (?,?,?,?,?,?,?)",
                         (venue, event_id, start_time, status, league, jdump(details) if details else None, ts))
        if start_time:
            self.con.execute(
                "UPDATE markets SET game_start=?, game_start_source='schedule',"
                " game_start_first=COALESCE(game_start_first, ?)"
                " WHERE venue=? AND event_id=? AND status!='settled'"
                " AND (game_start IS NULL OR game_start!=? OR game_start_source IS NOT 'schedule')",
                (start_time, start_time, venue, event_id, start_time))

    def schedule_map(self, venue: str) -> Dict[str, str]:
        return {r["event_id"]: r["start_time"] for r in
                self.q("SELECT event_id, start_time FROM event_schedule WHERE venue=? AND start_time IS NOT NULL",
                       (venue,))}

    # -- quotes --------------------------------------------------------------------------
    def _load_last_quote(self, venue: str, market_id: str) -> Optional[Tuple[str, tuple]]:
        key = (venue, market_id)
        if key not in self._last_quote:
            r = self.con.execute(
                "SELECT ts, " + ", ".join(_QUOTE_FIELDS) + " FROM quotes WHERE venue=? AND market_id=?"
                " ORDER BY ts DESC LIMIT 1", key).fetchone()
            if r is None:
                return None
            self._last_quote[key] = (r["ts"], tuple(r[f] for f in _QUOTE_FIELDS))
        return self._last_quote[key]

    def record_quote(self, venue: str, market_id: str, ts: str, quote: Dict[str, Any],
                     max_interval_s: float) -> bool:
        """Write a quote row when anything changed, or when the last stored row is older than
        ``max_interval_s``.  So "no rows for a while" + healthy heartbeats = unchanged market,
        and the periodic row bounds how long such a silence can legitimately be."""
        market_id = str(market_id)
        vals = tuple(quote.get(f) for f in _QUOTE_FIELDS)
        vals = vals[:-1] + (None if vals[-1] is None else int(bool(vals[-1])),)
        last = self._load_last_quote(venue, market_id)
        if last is not None:
            if last[0] >= ts:
                return False
            if last[1] == vals and _secs_between(last[0], ts) < max_interval_s:
                return False
        cur = self.con.execute("INSERT OR IGNORE INTO quotes VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                               (venue, market_id, ts, *vals))
        self._last_quote[(venue, market_id)] = (ts, vals)
        return bool(cur.rowcount)

    # -- books ---------------------------------------------------------------------------
    def record_book(self, venue: str, market_id: str, contract_id: str, ts: str, bids: Iterable[Any],
                    asks: Iterable[Any], max_interval_s: float, source_ts: Optional[str] = None) -> bool:
        """Store a snapshot unless the book is identical to the last stored one for this contract
        and that one is younger than ``max_interval_s``.  Depth itself is stored once per
        distinct content (``book_levels``)."""
        market_id, contract_id = str(market_id), str(contract_id)
        s = summarize(bids, asks)
        key = (venue, contract_id)
        last = self._last_book.get(key)
        if last is None:
            r = self.con.execute("SELECT ts, content_hash FROM book_snapshots WHERE venue=? AND contract_id=?"
                                 " ORDER BY ts DESC LIMIT 1", key).fetchone()
            last = (r["ts"], r["content_hash"]) if r else None
        if last is not None:
            if last[0] >= ts:
                return False
            if last[1] == s["content_hash"] and _secs_between(last[0], ts) < max_interval_s:
                self._last_book[key] = last
                return False
        self.con.execute("INSERT OR IGNORE INTO book_levels VALUES (?,?,?)",
                         (s["content_hash"], s["bids_json"], s["asks_json"]))
        cur = self.con.execute(
            "INSERT OR IGNORE INTO book_snapshots VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (venue, contract_id, ts, market_id, source_ts, s["best_bid"], s["best_ask"], s["bid_size"],
             s["ask_size"], s["bid_depth_2c"], s["ask_depth_2c"], s["bid_depth_5c"], s["ask_depth_5c"],
             s["imbalance_5c"], s["n_bids"], s["n_asks"], s["content_hash"]))
        self._last_book[key] = (ts, s["content_hash"])
        return bool(cur.rowcount)

    # -- trades --------------------------------------------------------------------------
    def insert_trades(self, trades: Iterable[Dict[str, Any]]) -> int:
        """INSERT OR IGNORE; only whitelisted columns are ever written."""
        n = 0
        for t in trades:
            bad = FORBIDDEN_TRADE_FIELDS.intersection(t)
            if bad:
                raise ValueError(f"refusing to store personal trade fields: {sorted(bad)}")
            cur = self.con.execute("INSERT OR IGNORE INTO trades VALUES (?,?,?,?,?,?,?,?,?,?)",
                                   tuple(t.get(c) for c in TRADE_COLUMNS))
            n += cur.rowcount
        return n

    def trade_state(self, venue: str, market_id: str) -> Optional[sqlite3.Row]:
        return self.con.execute("SELECT * FROM market_state WHERE venue=? AND market_id=?",
                                (venue, str(market_id))).fetchone()

    def set_trade_state(self, venue: str, market_id: str, ts: str, volume: Optional[float],
                        backfill_cursor: Optional[str]) -> None:
        self.con.execute("INSERT OR REPLACE INTO market_state VALUES (?,?,?,?,?)",
                         (venue, str(market_id), ts, volume, backfill_cursor))

    # -- settlements ---------------------------------------------------------------------
    def record_settlement(self, venue: str, market_id: str, winner_index: Optional[int],
                          winner_label: Optional[str], result: Optional[str],
                          settlement_value: Optional[float], resolved_at: Optional[str], ts: str) -> bool:
        cur = self.con.execute("INSERT OR IGNORE INTO settlements VALUES (?,?,?,?,?,?,?,?)",
                               (venue, str(market_id), winner_index, winner_label, result,
                                settlement_value, resolved_at, ts))
        self.con.execute("UPDATE markets SET status='settled' WHERE venue=? AND market_id=?",
                         (venue, str(market_id)))
        return bool(cur.rowcount)
