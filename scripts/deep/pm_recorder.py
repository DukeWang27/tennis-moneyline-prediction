"""Record Polymarket tennis order books over time into SQLite.

Run it continuously on an always-on machine (laptop that stays awake, a $5 VPS, a Raspberry Pi):

    python scripts/deep/pm_recorder.py --db data/polymarket/books.sqlite --every 300 --depth-window-hours 6

Every --every seconds it stores, for every open tennis moneyline: best bid/ask, last trade,
liquidity and volume (one cheap listing call). For markets starting within
--depth-window-hours it also stores the full order book of player 1's token, which is what you
need later to study fills, spreads and price moves before the match. Results are recorded once
markets resolve (run with --resolve-only once a day, or leave the loop running).

Uses only public read endpoints. No keys, no trading.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sqlite3
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

UA = {"User-Agent": "tennis-research-recorder/1.0", "Accept-Encoding": "gzip"}
GAMMA = "https://gamma-api.polymarket.com/events/keyset?tag_slug=tennis&limit=100"
CLOB_BOOK = "https://clob.polymarket.com/book?token_id={}"

SCHEMA = """
CREATE TABLE IF NOT EXISTS markets (market_id TEXT PRIMARY KEY, event_id TEXT, title TEXT, league TEXT,
  player1 TEXT, player2 TEXT, token1 TEXT, token2 TEXT, game_start TEXT, first_seen TEXT,
  winner INTEGER, resolved_at TEXT);
CREATE TABLE IF NOT EXISTS quotes (ts TEXT, market_id TEXT, best_bid REAL, best_ask REAL, last REAL,
  liquidity REAL, volume REAL, accepting INTEGER);
CREATE INDEX IF NOT EXISTS quotes_m ON quotes(market_id, ts);
CREATE TABLE IF NOT EXISTS books (ts TEXT, market_id TEXT, token TEXT, bids TEXT, asks TEXT);
CREATE INDEX IF NOT EXISTS books_m ON books(market_id, ts);
"""


def get(url: str):
    for attempt in range(5):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                data = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
                return json.loads(data)
        except Exception as e:  # network hiccups, 429s
            time.sleep(3 * (attempt + 1))
            last = e
    raise RuntimeError(f"failed {url}: {last}")


def events(closed: bool):
    cursor = None
    while True:
        url = GAMMA + f"&closed={'true' if closed else 'false'}"
        if cursor:
            url += "&after_cursor=" + urllib.parse.quote(cursor)
        d = get(url)
        ev = d.get("events") or []
        yield from ev
        cursor = d.get("next_cursor")
        if not ev or not cursor:
            return


def moneylines(ev):
    title = ev.get("title", "")
    if "(Doubles)" in title:
        return
    league = (ev.get("eventMetadata") or {}).get("league", "")
    for m in ev.get("markets", []):
        if m.get("sportsMarketType") != "moneyline":
            continue
        try:
            outs, toks = json.loads(m["outcomes"]), json.loads(m["clobTokenIds"])
        except Exception:
            continue
        if len(outs) == 2 and len(toks) == 2:
            yield m, title, league, outs, toks


def snapshot(con, depth_hours: float):
    now = datetime.now(timezone.utc)
    ts = now.isoformat(timespec="seconds")
    n = nb = 0
    for ev in events(closed=False):
        for m, title, league, outs, toks in moneylines(ev):
            con.execute("INSERT OR IGNORE INTO markets VALUES (?,?,?,?,?,?,?,?,?,?,NULL,NULL)",
                        (m["id"], ev.get("id"), title, league, outs[0], outs[1], toks[0], toks[1],
                         m.get("gameStartTime"), ts))
            con.execute("INSERT INTO quotes VALUES (?,?,?,?,?,?,?,?)",
                        (ts, m["id"], m.get("bestBid"), m.get("bestAsk"), m.get("lastTradePrice"),
                         m.get("liquidityNum"), m.get("volumeNum"), int(bool(m.get("acceptingOrders")))))
            n += 1
            gs = m.get("gameStartTime")
            if gs:
                try:
                    start = datetime.fromisoformat(gs.replace(" ", "T").replace("+00", "+00:00").replace("Z", "+00:00"))
                except ValueError:
                    continue
                hours = (start - now).total_seconds() / 3600
                if -0.25 <= hours <= depth_hours:
                    try:
                        book = get(CLOB_BOOK.format(toks[0]))
                    except RuntimeError:
                        continue
                    con.execute("INSERT INTO books VALUES (?,?,?,?,?)",
                                (ts, m["id"], toks[0], json.dumps(book.get("bids", [])), json.dumps(book.get("asks", []))))
                    nb += 1
    con.commit()
    return n, nb


def resolve(con):
    """Look up unresolved markets that have started, 50 ids per request (closed markets only)."""
    now = datetime.now(timezone.utc).isoformat()
    pending = [r[0] for r in con.execute(
        "SELECT market_id FROM markets WHERE winner IS NULL AND (game_start IS NULL OR game_start < ?)", (now,))]
    done = 0
    for i in range(0, len(pending), 50):
        ids = "&id=".join(pending[i:i + 50])
        for m in get(f"https://gamma-api.polymarket.com/markets?closed=true&limit=100&id={ids}"):
            px = json.loads(m.get("outcomePrices") or "[]")
            if len(px) == 2 and m.get("umaResolutionStatus") == "resolved":
                w = 1 if float(px[0]) > 0.99 else 2 if float(px[1]) > 0.99 else 0
                con.execute("UPDATE markets SET winner=?, resolved_at=? WHERE market_id=?",
                            (w, m.get("closedTime"), m["id"]))
                done += 1
    con.commit()
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="data/polymarket/books.sqlite")
    ap.add_argument("--every", type=int, default=300)
    ap.add_argument("--depth-window-hours", type=float, default=6.0)
    ap.add_argument("--resolve-every", type=int, default=6, help="resolve results every N snapshots")
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--resolve-only", action="store_true")
    a = ap.parse_args()
    import os

    os.makedirs(os.path.dirname(a.db) or ".", exist_ok=True)
    con = sqlite3.connect(a.db)
    con.executescript(SCHEMA)
    if a.resolve_only:
        print("resolved", resolve(con))
        return
    i = 0
    while True:
        t0 = time.time()
        try:
            n, nb = snapshot(con, a.depth_window_hours)
            print(datetime.now().isoformat(timespec="seconds"), "quotes", n, "books", nb, flush=True)
            if i % a.resolve_every == 0:
                print("resolved", resolve(con), flush=True)
        except Exception as e:
            print("snapshot failed:", e, flush=True)
        i += 1
        if a.once:
            break
        time.sleep(max(5, a.every - (time.time() - t0)))


if __name__ == "__main__":
    main()
