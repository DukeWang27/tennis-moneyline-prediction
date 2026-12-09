"""Polymarket adapter (public Gamma / CLOB / Data APIs, no authentication)."""
from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, Iterator, List, Optional, Tuple

from .util import jload, parse_ts, price_or_none, sha1, to_float
from .venue import VenueCollector, chunks

GAMMA = "https://gamma-api.polymarket.com"
CLOB = "https://clob.polymarket.com"
DATA = "https://data-api.polymarket.com"


def iter_events(http, tag_slug: str, closed: bool = False, limit: int = 100) -> Iterator[Dict[str, Any]]:
    """Keyset-paginated event listing (plain ``/events?offset=`` stops past offset 2000)."""
    cursor = None
    while True:
        d = http.get_json(GAMMA + "/events/keyset", {"tag_slug": tag_slug, "closed": closed,
                                                     "limit": limit, "after_cursor": cursor}) or {}
        events = d.get("events") or []
        yield from events
        cursor = d.get("next_cursor")
        if not events or not cursor:
            return


def moneylines(ev: Dict[str, Any], include_doubles: bool = False):
    """Yield ``(market, title, league, outcomes, token_ids)`` for two-way moneylines of an event."""
    title = ev.get("title", "") or ""
    if "(Doubles)" in title and not include_doubles:
        return
    league = (ev.get("eventMetadata") or {}).get("league", "")
    for m in ev.get("markets", []) or []:
        if m.get("sportsMarketType") != "moneyline":
            continue
        outs, toks = jload(m.get("outcomes"), []), jload(m.get("clobTokenIds"), [])
        if len(outs) == 2 and len(toks) == 2:
            yield m, title, league, outs, toks


def parse_settlement(m: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Interpret a Gamma market object.  ``None`` while the market is still open.

    Sports markets settle either through UMA (``umaResolutionStatus == 'resolved'``) or
    automatically with no UMA status at all; both end ``closed`` with ``outcomePrices`` of
    0/1 (winner) or 0.5/0.5 (void).  A closed market whose UMA status is still
    proposed/disputed is reported as ``closed`` (not final yet).
    """
    if not m.get("closed"):
        return None
    out = {"market_id": str(m.get("id")), "state": "closed", "winner_index": None, "winner_label": None,
           "result": m.get("umaResolutionStatus") or "closed", "settlement_value": None,
           "resolved_at": parse_ts(m.get("closedTime")) or parse_ts(m.get("umaEndDate"))}
    uma = m.get("umaResolutionStatus")
    if uma not in (None, "", "resolved"):
        return out
    prices = [to_float(p) for p in jload(m.get("outcomePrices"), [])]
    if len(prices) < 2 or any(p is None for p in prices) or abs(sum(prices) - 1.0) > 1e-6:
        return out
    outcomes = jload(m.get("outcomes"), [])
    winners = [i for i, p in enumerate(prices) if p > 0.99]
    is_void = all(abs(p - prices[0]) < 1e-9 for p in prices)
    if len(winners) == 1:
        out["winner_index"] = winners[0]
        out["winner_label"] = outcomes[winners[0]] if winners[0] < len(outcomes) else None
        out["result"] = "resolved"
    elif is_void:
        out["result"] = "void"      # e.g. 0.5 / 0.5 after a cancelled match
    else:
        return out                  # closed but prices are not final payouts yet
    out["state"] = "settled"
    out["settlement_value"] = prices[0]
    return out


def normalize_trades(rows: List[Dict[str, Any]], market_id: str,
                     tokens: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    """Whitelist-copy public trade prints.  Wallets, names, pseudonyms, bios and profile
    images are never read.  There is no venue trade id: the id is a hash of the public
    fields plus an occurrence counter for identical fills inside one transaction."""
    seen: Dict[str, int] = {}
    out = []
    for t in rows or []:
        tx, token = t.get("transaction_hash"), t.get("token_id")
        ts = parse_ts(t.get("timestamp"))
        price, size = to_float(t.get("price")), to_float(t.get("size"))
        if not tx or ts is None or price is None or size is None:
            continue
        side = (t.get("side") or "").upper() or None
        oi = t.get("outcome_index")
        if not isinstance(oi, int) or isinstance(oi, bool):
            oi = tokens.index(str(token)) if tokens and str(token) in tokens else None
        key = sha1(f"{tx}|{token}|{side}|{price}|{size}|{t.get('timestamp')}|{oi}")[:24]
        k = seen.get(key, 0)
        seen[key] = k + 1
        out.append({"venue": "polymarket", "market_id": str(market_id), "trade_id": f"{key}:{k}", "ts": ts,
                    "side": side, "price": price, "size": size, "outcome_index": oi, "tx_hash": tx})
    return out


class PolymarketCollector(VenueCollector):
    name = "polymarket"
    base_urls = {"gamma": GAMMA, "clob": CLOB, "data": DATA}

    def normalize(self, ev: Dict[str, Any], m: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
        mtype = m.get("sportsMarketType") or None
        if not self.cfg.keeps(mtype):
            return None
        title = ev.get("title") or ""
        rx = self.cfg.exclude_title_regex
        if rx and (re.search(rx, title) or re.search(rx, m.get("question") or "")):
            return None
        outcomes, tokens = jload(m.get("outcomes"), []), jload(m.get("clobTokenIds"), [])
        if not outcomes or len(outcomes) != len(tokens):
            return None
        closed = bool(m.get("closed"))
        market = {
            "venue": self.name, "market_id": str(m["id"]), "event_id": str(ev.get("id")),
            "event_title": title, "title": m.get("question"),
            "league": (ev.get("eventMetadata") or {}).get("league") or None,
            "series": ev.get("seriesSlug"), "market_type": mtype,
            "outcomes": outcomes, "contract_ids": [str(t) for t in tokens],
            "condition_id": m.get("conditionId"),
            "game_start": parse_ts(m.get("gameStartTime")),
            "game_start_source": "gameStartTime" if m.get("gameStartTime") else None,
            "open_time": parse_ts(m.get("acceptingOrdersTimestamp")) or parse_ts(m.get("createdAt")),
            "close_time": parse_ts(m.get("endDate")),
            "rules": m.get("description") or ev.get("description"),
            "resolution_source": m.get("resolutionSource") or None,
            "fee": {"feesEnabled": m.get("feesEnabled"), "feeType": m.get("feeType"),
                    "feeSchedule": m.get("feeSchedule"), "makerBaseFee": m.get("makerBaseFee"),
                    "takerBaseFee": m.get("takerBaseFee")},
            "tick_size": to_float(m.get("orderPriceMinTickSize")),
            "min_size": to_float(m.get("orderMinSize")), "neg_risk": m.get("negRisk"),
            "status": "closed" if closed else "open",
            "extra": {k: v for k, v in {
                "slug": m.get("slug"), "event_slug": ev.get("slug"), "line": m.get("line"),
                "created_at": parse_ts(m.get("createdAt")), "event_start": parse_ts(ev.get("startTime")),
                "group_item": m.get("groupItemTitle"), "rewards_min_size": m.get("rewardsMinSize"),
                "rewards_max_spread": m.get("rewardsMaxSpread")}.items() if v not in (None, "")},
        }
        if closed:
            return market, None
        quote = {
            "best_bid": price_or_none(m.get("bestBid")), "best_ask": price_or_none(m.get("bestAsk")),
            "bid_size": None, "ask_size": None, "last": price_or_none(m.get("lastTradePrice")),
            "volume": to_float(m.get("volumeNum")), "volume_24h": to_float(m.get("volume24hr")),
            "liquidity": to_float(m.get("liquidityNum")),
            "open_interest": None,  # Gamma only publishes open interest per event
            "accepting": m.get("acceptingOrders"),
        }
        return market, quote

    def fetch_listing(self, now: datetime):
        seen = set()
        for tag in self.cfg.tag_slugs:
            for ev in iter_events(self.http, tag, closed=False):
                for m in ev.get("markets") or []:
                    if m.get("id") is None or str(m["id"]) in seen:
                        continue
                    norm = self.normalize(ev, m)
                    if norm is not None:
                        seen.add(str(m["id"]))
                        yield norm

    def fetch_books(self, markets: List[Any]):
        token_market: Dict[str, Tuple[str, int]] = {}
        for r in markets:
            tokens = jload(r["contract_ids"], [])
            for i, tok in enumerate(tokens if self.cfg.book_all_outcomes else tokens[:1]):
                token_market[str(tok)] = (r["market_id"], i)
        for chunk in chunks(list(token_market), self.cfg.book_batch_size):
            books = self.http.post_json(CLOB + "/books", [{"token_id": t} for t in chunk]) or []
            for b in books:  # tokens without a live book are simply absent from the response
                tok = str(b.get("asset_id"))
                if tok in token_market:
                    mid, i = token_market[tok]
                    yield mid, i, b.get("bids"), b.get("asks"), parse_ts(b.get("timestamp"))

    def fetch_trades_page(self, market: Any, cursor: Optional[str]):
        d = self.http.get_json(DATA + "/v2/trades", {"condition": market["condition_id"],
                                                     "limit": self.cfg.trade_page_size, "cursor": cursor}) or {}
        page = d.get("pagination") or {}
        nxt = page.get("next_cursor") if page.get("has_more") else None
        tokens = [str(x) for x in jload(market["contract_ids"], [])]
        return normalize_trades(d.get("data") or [], market["market_id"], tokens), nxt

    def fetch_resolutions(self, markets: List[Any]):
        ids = [r["market_id"] for r in markets]
        if not ids:
            return
        # closed=true is required: without it Gamma only returns markets that are still open
        rows = self.http.get_json(GAMMA + "/markets", [("closed", True), ("limit", 100)] +
                                  [("id", i) for i in ids]) or []
        for m in rows:
            res = parse_settlement(m)
            if res is not None:
                yield res
