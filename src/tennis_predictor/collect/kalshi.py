"""Kalshi adapter (public market-data endpoints of trade-api v2, no authentication).

Kalshi lists one binary market per competitor: a two-player match is an event with two
markets (``...-GOM`` and ``...-CIG``).  Prices stored are YES prices of each market.
"""
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .http import HttpError
from .util import iso, parse_ts, price_or_none, to_float
from .venue import VenueCollector, chunks

BASE = "https://api.elections.kalshi.com/trade-api/v2"
SETTLED_STATUSES = {"determined", "settled", "finalized"}
OPEN_STATUSES = {"initialized", "unopened", "active", "open", "inactive", "paused"}


def book_from_orderbook(ob: Dict[str, Any]) -> Tuple[List[List[float]], List[List[float]]]:
    """Kalshi publishes resting YES bids and NO bids.  A NO bid at p is a YES ask at 1 - p."""
    fp = ob.get("orderbook_fp") or ob.get("orderbook") or ob or {}
    yes = fp.get("yes_dollars") or []
    no = fp.get("no_dollars") or []
    bids = [[to_float(p), to_float(s)] for p, s in yes]
    asks = [[round(1.0 - to_float(p), 6), to_float(s)] for p, s in no if to_float(p) is not None]
    return bids, asks


def parse_settlement(m: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """``None`` while the market is tradable.  ``result`` is ``yes`` / ``no`` or ``scalar``
    (settled at a fair price, e.g. a walkover: see ``settlement_value``)."""
    status = (m.get("status") or "").lower()
    if status in OPEN_STATUSES:
        return None
    result = (m.get("result") or "").lower()
    out = {"market_id": m.get("ticker"), "state": "closed", "winner_index": None, "winner_label": None,
           "result": result or status, "settlement_value": to_float(m.get("settlement_value_dollars")),
           "resolved_at": parse_ts(m.get("settlement_ts")) or parse_ts(m.get("close_time"))}
    if status not in SETTLED_STATUSES or not result:
        return out
    out["state"] = "settled"
    if result == "yes":
        out["winner_index"], out["winner_label"] = 0, "yes"
        if out["settlement_value"] is None:
            out["settlement_value"] = 1.0
    elif result == "no":
        out["winner_index"], out["winner_label"] = 1, "no"
        if out["settlement_value"] is None:
            out["settlement_value"] = 0.0
    return out


def normalize_trades(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = []
    for t in rows or []:
        ts, price = parse_ts(t.get("created_time")), to_float(t.get("yes_price_dollars"))
        if price is None and t.get("yes_price") is not None:
            price = to_float(t.get("yes_price")) / 100.0
        size = to_float(t.get("count_fp"))
        if size is None:
            size = to_float(t.get("count"))
        if not t.get("trade_id") or ts is None or price is None or size is None:
            continue
        out.append({"venue": "kalshi", "trade_id": str(t["trade_id"]), "market_id": t.get("ticker"),
                    "contract_id": t.get("ticker"), "ts": ts, "side": t.get("taker_side"),
                    "price": price, "size": size, "outcome_index": 0, "tx_hash": None})
    return out


class KalshiCollector(VenueCollector):
    name = "kalshi"
    base_urls = {"api": BASE}

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self._series_info: Dict[str, Dict[str, Any]] = {}
        self._schedule: Dict[str, str] = {}

    # -- schedule feed -------------------------------------------------------------------
    def before_listing(self, now: datetime) -> None:
        """``occurrence_datetime`` on a market is only an estimate; the milestones feed carries
        the scheduled (and, once live, actual) start per event."""
        ts = iso(now)
        for mtype in self.cfg.milestone_types:
            cursor = None
            try:
                while True:
                    d = self.http.get_json(BASE + "/milestones", {
                        "limit": 500, "category": "Sports", "type": mtype,
                        "minimum_start_date": iso(now - timedelta(days=1)), "cursor": cursor}) or {}
                    self.store.begin()
                    for ms in d.get("milestones") or []:
                        det = ms.get("details") or {}
                        keep = {k: det.get(k) for k in ("status", "tour", "league", "tournament_name", "round",
                                                        "gender") if det.get(k) is not None}
                        keep["title"] = ms.get("title")
                        for ev in ms.get("primary_event_tickers") or ms.get("related_event_tickers") or []:
                            self.store.upsert_schedule(self.name, ev, parse_ts(ms.get("start_date")),
                                                       det.get("status"), det.get("tour") or det.get("league"),
                                                       keep, ts)
                    self.store.commit()
                    cursor = d.get("cursor")
                    if not cursor or not d.get("milestones"):
                        break
            except HttpError as e:  # the schedule is an enrichment; never block the listing on it
                self.store.commit()
                self.log.warning("milestones fetch failed type=%s err=%s", mtype, e)
        self._schedule = self.store.schedule_map(self.name)

    def series_info(self, ticker: str) -> Dict[str, Any]:
        if ticker not in self._series_info:
            try:
                s = (self.http.get_json(f"{BASE}/series/{ticker}") or {}).get("series") or {}
            except HttpError as e:
                self.log.warning("series lookup failed series=%s err=%s", ticker, e)
                return {}
            self._series_info[ticker] = {
                "fee_type": s.get("fee_type"), "fee_multiplier": s.get("fee_multiplier"),
                "title": s.get("title"), "contract_terms_url": s.get("contract_terms_url"),
                "settlement_sources": s.get("settlement_sources")}
        return self._series_info[ticker]

    # -- listing -------------------------------------------------------------------------
    def normalize(self, ev: Dict[str, Any], m: Dict[str, Any], market_type: str) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
        series = ev.get("series_ticker") or (m.get("event_ticker") or "").split("-")[0]
        info = self.series_info(series) if series else {}
        event_id = ev.get("event_ticker") or m.get("event_ticker")
        status = (m.get("status") or "").lower()
        sched = self._schedule.get(event_id)
        occ = parse_ts(m.get("occurrence_datetime"))
        step = None
        ranges = m.get("price_ranges") or []
        if ranges:
            step = to_float(ranges[0].get("step"))
        rules = "\n\n".join(x for x in (m.get("rules_primary"), m.get("rules_secondary")) if x) or None
        sources = ev.get("settlement_sources") or info.get("settlement_sources") or []
        market = {
            "venue": self.name, "market_id": m["ticker"], "event_id": event_id,
            "event_title": ev.get("title"), "title": m.get("title"),
            "league": (ev.get("product_metadata") or {}).get("competition"),
            "series": series, "market_type": market_type,
            "outcomes": ["yes", "no"], "contract_ids": [m["ticker"]], "condition_id": None,
            "game_start": sched or occ,
            "game_start_source": "schedule" if sched else ("occurrence_datetime" if occ else None),
            "open_time": parse_ts(m.get("open_time")), "close_time": parse_ts(m.get("close_time")),
            "rules": rules,
            "resolution_source": ", ".join(s.get("url") or s.get("name") or "" for s in sources) or None,
            "fee": {"fee_type": info.get("fee_type"), "fee_multiplier": info.get("fee_multiplier")},
            "tick_size": step, "min_size": None, "neg_risk": None,
            "status": "open" if status in OPEN_STATUSES else "closed",
            "extra": {k: v for k, v in {
                "yes_sub_title": m.get("yes_sub_title"), "no_sub_title": m.get("no_sub_title"),
                "event_sub_title": ev.get("sub_title"), "occurrence_datetime": occ,
                "expected_expiration_time": parse_ts(m.get("expected_expiration_time")),
                "latest_expiration_time": parse_ts(m.get("latest_expiration_time")),
                "can_close_early": m.get("can_close_early"), "market_kind": m.get("market_type"),
                "custom_strike": m.get("custom_strike"),
                "price_ranges": ranges if len(ranges) > 1 else None,
                "contract_terms_url": info.get("contract_terms_url"),
                "mutually_exclusive": ev.get("mutually_exclusive")}.items() if v not in (None, "", [])},
        }
        if market["status"] != "open":
            return market, None
        ask_size = to_float(m.get("yes_ask_size_fp"))
        bid_size = to_float(m.get("yes_bid_size_fp"))
        bid, ask = price_or_none(m.get("yes_bid_dollars")), price_or_none(m.get("yes_ask_dollars"))
        quote = {
            "best_bid": bid, "best_ask": ask,
            "bid_size": bid_size if bid is not None else None,
            "ask_size": ask_size if ask is not None else None,
            "last": price_or_none(m.get("last_price_dollars")),
            "volume": to_float(m.get("volume_fp")), "volume_24h": to_float(m.get("volume_24h_fp")),
            "liquidity": None, "open_interest": to_float(m.get("open_interest_fp")),
            "accepting": status == "active",
        }
        return market, quote

    def fetch_listing(self, now: datetime):
        for entry in self.cfg.series:
            ticker, mtype = entry["ticker"], entry.get("market_type", "moneyline")
            if not self.cfg.keeps(mtype):
                continue
            cursor = None
            while True:
                d = self.http.get_json(BASE + "/events", {
                    "status": "open", "limit": 200, "with_nested_markets": True,
                    "series_ticker": ticker, "cursor": cursor}) or {}
                events = d.get("events") or []
                for ev in events:
                    for m in ev.get("markets") or []:
                        if m.get("ticker"):
                            yield self.normalize(ev, m, mtype)
                cursor = d.get("cursor")
                if not cursor or not events:
                    break

    # -- books / trades / settlements ------------------------------------------------------
    def fetch_books(self, markets: List[Any]):
        tickers = [r["market_id"] for r in markets]
        for chunk in chunks(tickers, min(100, self.cfg.book_batch_size)):  # API maximum is 100
            d = self.http.get_json(BASE + "/markets/orderbooks", [("tickers", t) for t in chunk]) or {}
            for ob in d.get("orderbooks") or []:
                ticker = ob.get("ticker")
                if ticker:
                    bids, asks = book_from_orderbook(ob)
                    yield ticker, ticker, bids, asks, None

    def fetch_trades_page(self, market: Any, cursor: Optional[str]):
        d = self.http.get_json(BASE + "/markets/trades", {
            "ticker": market["market_id"], "limit": min(1000, self.cfg.trade_page_size), "cursor": cursor}) or {}
        return normalize_trades(d.get("trades") or []), (d.get("cursor") or None)

    def fetch_resolutions(self, markets: List[Any]):
        tickers = [r["market_id"] for r in markets]
        for chunk in chunks(tickers, 100):
            d = self.http.get_json(BASE + "/markets", {"tickers": ",".join(chunk), "limit": 1000}) or {}
            for m in d.get("markets") or []:
                res = parse_settlement(m)
                if res is not None:
                    yield res


def discover_series(http, tags: List[str], category: str = "Sports") -> List[Dict[str, Any]]:
    """List Kalshi series for the given tags (helper for the ``discover`` command)."""
    out = []
    for tag in tags:
        d = http.get_json(BASE + "/series", {"category": category, "tags": tag}) or {}
        for s in d.get("series") or []:
            out.append({"ticker": s.get("ticker"), "title": s.get("title"), "tags": s.get("tags"),
                        "frequency": s.get("frequency"), "fee_type": s.get("fee_type"),
                        "fee_multiplier": s.get("fee_multiplier")})
    return out
