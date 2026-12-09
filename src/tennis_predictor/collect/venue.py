"""Venue-independent collection logic.  Venue adapters only fetch and normalise."""
from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional, Tuple

from .config import VenueConfig
from .db import Store
from .http import HttpClient, HttpError
from .util import from_iso, iso


class VenueCollector:
    """Tasks: ``listing`` (markets + quotes), ``books``, ``trades``, ``resolve``.

    Each task returns ``(n_items, n_written)``.  Network requests are made outside write
    transactions; an exception leaves the database at the last committed batch.
    """

    name = "venue"
    base_urls: Dict[str, str] = {}
    tasks = ("listing", "books", "trades", "resolve")

    def __init__(self, cfg: VenueConfig, store: Store, http: HttpClient, log: Optional[logging.Logger] = None):
        self.cfg, self.store, self.http = cfg, store, http
        self.log = log or logging.getLogger(f"collect.{self.name}")
        self._volume: Dict[str, Optional[float]] = {}   # latest listing volume per market
        self._book_polled: Dict[str, datetime] = {}     # market_id -> last depth poll (this process)
        self._last_listing: Optional[str] = None
        # Set by the scheduler: called between markets of the slow per-market tasks (trades,
        # resolve) so that the time-critical depth polling keeps its cadence.
        self.between_items: Optional[Callable[[], None]] = None

    def _yield(self) -> None:
        if self.between_items is not None:
            self.between_items()

    def interval(self, task: str) -> float:
        c = self.cfg
        return {"listing": c.listing_interval_s, "books": min(c.near_book_interval_s, c.book_interval_s),
                "trades": c.trades_interval_s, "resolve": c.resolve_interval_s}[task]

    def run_task(self, task: str, now: datetime) -> Tuple[int, int]:
        return getattr(self, "task_" + task)(now)

    # -- adapter interface ---------------------------------------------------------------
    def fetch_listing(self, now: datetime) -> Iterator[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
        """Yield ``(market, quote_or_None)`` for every market currently listed as open."""
        raise NotImplementedError

    def fetch_books(self, markets: List[Any]) -> Iterator[Tuple[str, str, Any, Any, Optional[str]]]:
        """Yield ``(market_id, outcome_index, bids, asks, source_ts)``."""
        raise NotImplementedError

    def fetch_trades_page(self, market: Any, cursor: Optional[str]) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Newest-first page of normalised trades and the cursor of the next (older) page."""
        raise NotImplementedError

    def fetch_resolutions(self, markets: List[Any]) -> Iterator[Dict[str, Any]]:
        """Yield ``{market_id, state: 'settled'|'closed', winner_index, winner_label, result,
        settlement_value, resolved_at}`` for markets that are no longer open."""
        raise NotImplementedError

    def before_listing(self, now: datetime) -> None:  # optional hook (schedule feeds)
        return None

    # -- tasks ---------------------------------------------------------------------------
    def task_listing(self, now: datetime) -> Tuple[int, int]:
        ts = iso(now)
        self.store.register_venue(self.name, self.base_urls, ts)
        self.before_listing(now)
        # Fetch everything first: a write transaction is never held across network I/O, so the
        # other venue's thread (and readers running check/export) are not blocked.
        items = list(self.fetch_listing(now))
        n = written = 0
        self.store.begin()
        try:
            for market, quote in items:
                self.store.upsert_market(market, ts)
                n += 1
                if quote is not None:
                    self._volume[str(market["market_id"])] = quote.get("volume")
                    written += self.store.record_quote(self.name, market["market_id"], ts, quote,
                                                       self.cfg.quote_max_interval_s)
        finally:
            self.store.commit()
        self._last_listing = ts
        return n, written

    def due_book_markets(self, now: datetime) -> List[Any]:
        c = self.cfg
        lo = iso(now - timedelta(hours=c.live_hours_after_start))
        hi = iso(now + timedelta(hours=c.depth_window_hours))
        rows = self.store.q(
            "SELECT * FROM markets WHERE venue=? AND status='open' AND game_start BETWEEN ? AND ?"
            " ORDER BY game_start", (self.name, lo, hi))
        near_edge = now + timedelta(hours=c.near_hours)
        due = []
        for r in rows:
            if not c.wants_book(r["market_type"]):
                continue
            near = from_iso(r["game_start"]) <= near_edge
            every = c.near_book_interval_s if near else c.book_interval_s
            last = self._book_polled.get(r["market_id"])
            # 2 s tolerance so a poll that ran slightly late does not skip a whole cycle
            if last is None or (now - last).total_seconds() >= every - 2:
                due.append(r)
        return due

    def task_books(self, now: datetime) -> Tuple[int, int]:
        due = self.due_book_markets(now)
        if not due:
            return 0, 0
        ts = iso(now)
        n = written = 0
        books = list(self.fetch_books(due))   # network first, then one short write transaction
        self.store.begin()
        try:
            for market_id, outcome_index, bids, asks, source_ts in books:
                n += 1
                written += self.store.record_book(self.name, market_id, outcome_index, ts, bids, asks,
                                                  self.cfg.book_max_interval_s, source_ts)
                self._book_polled[str(market_id)] = now
        finally:
            self.store.commit()
        return n, written

    def _insert_trades(self, trades: List[Dict[str, Any]]) -> int:
        self.store.begin()
        try:
            return self.store.insert_trades(trades)
        finally:
            self.store.commit()

    def poll_trades_for(self, market: Any, now: datetime, volume: Optional[float] = None,
                        max_pages: Optional[int] = None) -> int:
        """Head-poll until a page brings nothing new, then continue an unfinished backfill."""
        c, mid = self.cfg, market["market_id"]
        max_pages = max_pages or c.max_trade_pages
        state = self.store.trade_state(self.name, mid)
        backfill = state["trade_backfill_cursor"] if state else None
        first_time = state is None
        new_total, cursor, pages = 0, None, 0
        while pages < max_pages:
            trades, nxt = self.fetch_trades_page(market, cursor)
            pages += 1
            new = self._insert_trades(trades)
            new_total += new
            if not nxt or not trades:
                cursor = None
                break
            if new == 0 and not first_time:
                cursor = None
                break
            cursor = nxt
        if cursor is not None and first_time:
            backfill = cursor          # history deeper than max pages: resume next poll
        elif cursor is not None and backfill is None:
            backfill = cursor          # burst larger than max pages between polls
        elif backfill and pages < max_pages:
            cursor = backfill
            while pages < max_pages and cursor:
                try:
                    trades, nxt = self.fetch_trades_page(market, cursor)
                except HttpError as e:
                    if e.status == 400:  # expired cursor: give up the backfill, keep going forward
                        self.log.warning("trade backfill cursor expired market=%s", mid)
                        cursor = None
                        break
                    raise
                pages += 1
                new_total += self._insert_trades(trades)
                cursor = nxt if trades else None
            backfill = cursor
        self.store.set_trade_state(self.name, mid, iso(now), volume, backfill)
        return new_total

    def task_trades(self, now: datetime) -> Tuple[int, int]:
        rows = self.store.q(
            "SELECT m.*, s.last_trade_poll, s.last_trade_volume, s.trade_backfill_cursor FROM markets m"
            " LEFT JOIN market_state s ON s.venue=m.venue AND s.market_id=m.market_id"
            " WHERE m.venue=? AND m.status='open' ORDER BY s.last_trade_poll IS NOT NULL, s.last_trade_poll",
            (self.name,))
        n = written = 0
        for r in rows:
            if n >= self.cfg.max_trade_markets_per_cycle:
                break
            if not self.cfg.wants_trades(r["market_type"]):
                continue
            vol = self._volume.get(r["market_id"])
            if vol is None:
                continue  # not seen in a listing by this process yet
            unchanged = r["last_trade_poll"] is not None and r["last_trade_volume"] == vol
            if (unchanged and not r["trade_backfill_cursor"]) or (r["last_trade_poll"] is None and not vol):
                continue
            written += self.poll_trades_for(r, now, vol)
            n += 1
            self._yield()
        return n, written

    def task_resolve(self, now: datetime) -> Tuple[int, int]:
        """Check markets that left the open listing or whose start time has passed."""
        ts = iso(now)
        stale = self._last_listing or ts
        rows = self.store.q(
            "SELECT * FROM markets WHERE venue=? AND status!='settled'"
            " AND (game_start < ? OR last_seen < ? OR status='closed') ORDER BY game_start",
            (self.name, ts, stale))
        n = settled = 0
        size = max(1, self.cfg.resolve_batch_size)
        by_id = {r["market_id"]: r for r in rows}
        for i in range(0, len(rows), size):
            chunk = rows[i:i + size]
            for res in list(self.fetch_resolutions(chunk)):
                n += 1
                mid = str(res["market_id"])
                if res.get("state") != "settled":
                    self.store.set_status(self.name, mid, "closed")
                    continue
                market = by_id.get(mid)
                if market is not None and self.cfg.wants_trades(market["market_type"]):
                    try:  # last chance to complete the tape before we stop looking at this market
                        self.poll_trades_for(market, now, self._volume.get(mid),
                                             max_pages=10 * self.cfg.max_trade_pages)
                    except HttpError as e:
                        self.log.warning("final trade poll failed market=%s err=%s", mid, e)
                self.store.begin()
                try:
                    settled += self.store.record_settlement(
                        self.name, mid, res.get("winner_index"), res.get("winner_label"), res.get("result"),
                        res.get("settlement_value"), res.get("resolved_at"), ts)
                finally:
                    self.store.commit()
                self._volume.pop(mid, None)
                self._book_polled.pop(mid, None)
                self._yield()
        return n, settled


def chunks(seq: List[Any], size: int) -> Iterable[List[Any]]:
    for i in range(0, len(seq), max(1, size)):
        yield seq[i:i + size]
