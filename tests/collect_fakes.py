"""Offline fixtures for the collector tests: canned venue payloads and a fake transport."""
from __future__ import annotations

import gzip
import json
import urllib.parse
from datetime import datetime, timezone

from tennis_predictor.collect.config import from_dict
from tennis_predictor.collect.http import HttpClient

NOW = datetime(2026, 12, 9, 12, 0, 0, tzinfo=timezone.utc)
WALLET = "0xe8d63b4e591493095d3de4f733d9acdcb6596fff"
PSEUDONYM = "Sneaky-Pseudonym"
TRADER_NAME = "JaneTraderRealName"


class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.sleeps = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


class FakeTransport:
    """Routes by URL substring to a handler ``(method, url, query, body) -> payload | (status, headers, payload)``."""

    def __init__(self):
        self.routes = []
        self.calls = []

    def add(self, fragment, handler):
        self.routes.append((fragment, handler))

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url, dict(headers), body))
        parsed = urllib.parse.urlparse(url)
        query = urllib.parse.parse_qs(parsed.query)
        for fragment, handler in self.routes:
            if fragment in url:
                res = handler(method, url, query, json.loads(body) if body else None) if callable(handler) else handler
                if isinstance(res, tuple):
                    status, rh, payload = res
                else:
                    status, rh, payload = 200, {}, res
                data = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
                return status, rh, data
        return 404, {}, b'{"error":"no route"}'

    def count(self, fragment):
        return sum(1 for c in self.calls if fragment in c[1])


def client(transport, name="test", rps=1000.0, **kw):
    clock = FakeClock()
    http = HttpClient(name, requests_per_second=rps, transport=transport, sleep=clock.sleep, clock=clock, **kw)
    http.fake_clock = clock
    return http


def gz(payload):
    return 200, {"content-encoding": "gzip"}, gzip.compress(json.dumps(payload).encode())


def config(**venue_overrides):
    return from_dict({
        "data_dir": "unused",
        "defaults": {"near_book_interval_s": 60, "book_interval_s": 300, "listing_interval_s": 300},
        "venues": {
            "polymarket": {"tag_slugs": ["tennis"], "requests_per_second": 10, **venue_overrides.get("polymarket", {})},
            "kalshi": {"requests_per_second": 10, "milestone_types": ["tennis_tournament_singles"],
                       "series": [{"ticker": "KXATPMATCH", "market_type": "moneyline"}],
                       **venue_overrides.get("kalshi", {})},
        },
    })


# ----------------------------------------------------------------------------- Polymarket
def pm_market(mid, cond, start, outcomes=("Ann A", "Bea B"), mtype="moneyline", **over):
    m = {
        "id": str(mid), "conditionId": cond, "question": f"Open: {outcomes[0]} vs {outcomes[1]}",
        "sportsMarketType": mtype, "outcomes": json.dumps(list(outcomes)),
        "outcomePrices": '["0.6", "0.4"]', "clobTokenIds": json.dumps([f"{mid}001", f"{mid}002"]),
        "gameStartTime": start, "bestBid": 0.59, "bestAsk": 0.61, "lastTradePrice": 0.6, "spread": 0.02,
        "liquidityNum": 1234.5, "volumeNum": 500.0, "acceptingOrders": True, "closed": False,
        "createdAt": "2026-12-08T10:00:00.123456Z", "endDate": "2026-12-16T15:00:00Z",
        "feesEnabled": True, "feeType": "sports_fees_v3",
        "feeSchedule": {"exponent": 1, "rate": 0.05, "rebateRate": 0.15, "takerOnly": True},
        "orderPriceMinTickSize": 0.01, "orderMinSize": 5, "negRisk": False,
        "description": f"This market resolves to the winner of {outcomes[0]} vs {outcomes[1]}.",
        "resolutionSource": "https://www.atptour.com/",
        "submitted_by": "0xF43d55F3A8B7484Ed4B6931f93CB6F9eF5Dd369D",
    }
    m.update(over)
    return m


def pm_event(eid, title, markets, league="M15 Testville"):
    return {"id": str(eid), "title": title, "slug": f"ev-{eid}", "seriesSlug": "itf",
            "eventMetadata": {"league": league}, "startTime": "2026-12-09T15:00:00Z", "markets": markets}


def pm_trade(tx, token, cond, ts, price=0.6, size=10.0, side="BUY", oi=0):
    return {"proxy_wallet": WALLET, "side": side, "token_id": token, "condition_id": cond, "size": size,
            "price": price, "timestamp": ts, "title": "x", "slug": "x", "icon": "http://img", "event_slug": "x",
            "outcome": "Ann A", "outcome_index": oi, "name": TRADER_NAME, "pseudonym": PSEUDONYM,
            "bio": "my private bio", "profile_image": "http://img/me.png",
            "profile_image_optimized": "http://img/me-small.png", "transaction_hash": tx}


def polymarket_transport():
    """Two open moneylines (one starting in 30 min, one in 3 h), one totals market, one untyped
    future, one doubles event; listing split over two keyset pages."""
    t = FakeTransport()
    state = {
        "page1": [pm_event(1, "M15 Testville: Ann A vs Bea B", [
                      pm_market(101, "0xc101", "2026-12-09 12:30:00+00"),
                      pm_market(102, "0xc102", "2026-12-09 12:30:00+00", ("Over", "Under"), "tennis_match_totals")]),
                  pm_event(2, "Will X retire?", [pm_market(201, "0xc201", None, ("Yes", "No"), None)])],
        "page2": [pm_event(3, "M15 Testville: Cy C vs Di D", [pm_market(301, "0xc301", "2026-12-09 15:00:00+00",
                                                                      ("Cy C", "Di D"), volumeNum=0.0)])],
        "books": {"101001": {"bids": [{"price": "0.55", "size": "10"}, {"price": "0.59", "size": "100"}],
                             "asks": [{"price": "0.61", "size": "50"}, {"price": "0.70", "size": "5"}]},
                  "301001": {"bids": [{"price": "0.40", "size": "7"}], "asks": []}},
        "trades": {"0xc101": [pm_trade("0xaaa", "101001", "0xc101", 1796817600 - i, size=10.0 + i) for i in range(5)]},
        "closed": {},
    }
    t.state = state

    def listing(method, url, q, body):
        assert q["tag_slug"] == ["tennis"] and q["closed"] == ["false"]
        if "after_cursor" in q:
            assert q["after_cursor"] == ["CUR 1/+="]
            return gz({"events": state["page2"], "next_cursor": None})
        return gz({"events": state["page1"], "next_cursor": "CUR 1/+="})

    def books(method, url, q, body):
        assert method == "POST"
        out = []
        for item in body:
            b = state["books"].get(item["token_id"])
            if b is not None:
                out.append({"market": "0x", "asset_id": item["token_id"], "timestamp": "1796817600123",
                            "hash": "h", **b})
        return out

    def trades(method, url, q, body):
        assert "offset" not in q
        rows = state["trades"].get(q["condition"][0], [])
        limit = int(q["limit"][0])
        start = int(q["cursor"][0][1:]) if "cursor" in q else 0
        page = rows[start:start + limit]
        more = start + limit < len(rows)
        return {"data": page, "pagination": {"limit": limit, "has_more": more,
                                              "next_cursor": f"c{start + limit}" if more else None}}

    def markets(method, url, q, body):
        assert q.get("closed") == ["true"]
        return [state["closed"][i] for i in q.get("id", []) if i in state["closed"]]

    t.add("/events/keyset", listing)
    t.add("clob.polymarket.com/books", books)
    t.add("/v2/trades", trades)
    t.add("gamma-api.polymarket.com/markets", markets)
    return t


# ---------------------------------------------------------------------------------- Kalshi
def k_market(ticker, event, name, **over):
    m = {"ticker": ticker, "event_ticker": event, "title": f"{name} wins", "yes_sub_title": name,
         "no_sub_title": name, "status": "active", "market_type": "binary", "result": "",
         "yes_bid_dollars": "0.2700", "yes_ask_dollars": "0.2800", "yes_bid_size_fp": "730.00",
         "yes_ask_size_fp": "260.01", "no_bid_dollars": "0.7200", "no_ask_dollars": "0.7300",
         "last_price_dollars": "0.2800", "volume_fp": "105.58", "volume_24h_fp": "105.58",
         "open_interest_fp": "77.73", "open_time": "2026-12-08T06:11:00Z", "close_time": "2026-12-16T13:00:00Z",
         "occurrence_datetime": "2026-12-09T15:30:00Z", "expected_expiration_time": "2026-12-09T15:30:00Z",
         "rules_primary": f"If {name} wins the match, then the market resolves to Yes.",
         "rules_secondary": "Walkovers resolve to a fair price.", "can_close_early": True,
         "price_ranges": [{"start": "0.0000", "end": "1.0000", "step": "0.0100"}],
         "custom_strike": {"tennis_competitor": "uuid"}}
    m.update(over)
    return m


def kalshi_transport():
    t = FakeTransport()
    ev = "KXATPMATCH-26DEC09AAABBB"
    state = {
        "events": [{"event_ticker": ev, "series_ticker": "KXATPMATCH", "title": "Aaa vs Bbb",
                    "sub_title": "Aaa vs Bbb (Dec 9)", "product_metadata": {"competition": "ATP Test Open"},
                    "settlement_sources": [{"name": "ATP", "url": "https://www.atptour.com/"}],
                    "mutually_exclusive": True,
                    "markets": [k_market(ev + "-AAA", ev, "Alan Aaa"),
                                k_market(ev + "-BBB", ev, "Bob Bbb", yes_bid_dollars="0.0000",
                                         yes_ask_dollars="1.0000", yes_bid_size_fp="0.00",
                                         yes_ask_size_fp="0.00", last_price_dollars="0.0000",
                                         volume_fp="0.00")]}],
        "milestones": [{"id": "m1", "type": "tennis_tournament_singles", "start_date": "2026-12-09T12:40:00Z",
                        "title": "Aaa vs Bbb", "primary_event_tickers": [ev], "related_event_tickers": [ev],
                        "details": {"status": "SCH", "tour": "ATP", "round": "Final"}}],
        "books": {ev + "-AAA": {"yes_dollars": [["0.0100", "5.00"], ["0.2700", "730.00"]],
                                "no_dollars": [["0.5000", "9.00"], ["0.7200", "260.01"]]},
                  ev + "-BBB": {"yes_dollars": [], "no_dollars": []}},
        "trades": {ev + "-AAA": [{"trade_id": f"t{i}", "ticker": ev + "-AAA", "count_fp": "3.50",
                                  "created_time": f"2026-12-09T11:00:0{i}.426818Z", "yes_price_dollars": "0.2800",
                                  "no_price_dollars": "0.7200", "taker_side": "yes", "taker_book_side": "ask",
                                  "is_block_trade": False} for i in range(3)]},
        "markets": {},
    }
    t.state, t.event = state, ev

    def events(method, url, q, body):
        assert q["status"] == ["open"] and q["with_nested_markets"] == ["true"]
        return {"events": state["events"] if q["series_ticker"] == ["KXATPMATCH"] else [], "cursor": ""}

    def orderbooks(method, url, q, body):
        assert len(q["tickers"]) <= 100
        return {"orderbooks": [{"ticker": k, "orderbook_fp": state["books"][k]} for k in q["tickers"]
                               if k in state["books"]]}

    def trades(method, url, q, body):
        return {"trades": state["trades"].get(q["ticker"][0], []), "cursor": ""}

    def markets(method, url, q, body):
        return {"markets": [state["markets"][k] for k in q["tickers"][0].split(",") if k in state["markets"]],
                "cursor": ""}

    t.add("/milestones", lambda *a: {"milestones": state["milestones"], "cursor": ""})
    t.add("/series/", {"series": {"ticker": "KXATPMATCH", "fee_type": "quadratic_with_maker_fees",
                                  "fee_multiplier": 1, "title": "ATP Singles Match",
                                  "contract_terms_url": "https://example/terms.pdf"}})
    t.add("/events", events)
    t.add("/markets/orderbooks", orderbooks)
    t.add("/markets/trades", trades)
    t.add("/trade-api/v2/markets", markets)
    return t
