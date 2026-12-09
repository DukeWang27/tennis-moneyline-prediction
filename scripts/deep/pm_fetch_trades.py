"""Fetch executed pre-match trades for Polymarket moneylines (data-api v2).

usage: python scripts/deep/pm_fetch_trades.py MONEYLINES_CSV OUT_JSONL [--max-pages 30]

The API returns newest trades first and ignores time filters, so we page until we pass the
scheduled start. Only trades up to 10 minutes after the scheduled start are kept. Prices are
converted to player-1 terms. PRIVACY: wallet addresses, names and pseudonyms are discarded;
only time, price, size and side are stored. Resumable.
"""
import argparse
import concurrent.futures as cf
import csv
import json
import os
import time
import urllib.parse
import urllib.request
from datetime import datetime

ap = argparse.ArgumentParser()
ap.add_argument("src")
ap.add_argument("out")
ap.add_argument("--max-pages", type=int, default=30)
ap.add_argument("--workers", type=int, default=5)
a = ap.parse_args()
UA = {"User-Agent": "tennis-research/1.0"}
done = set()
if os.path.exists(a.out):
    for line in open(a.out):
        try:
            done.add(json.loads(line)["market_id"])
        except Exception:
            pass
rows = [r for r in csv.DictReader(open(a.src)) if r["market_id"] not in done and r["game_start"]]
print("todo", len(rows), "done", len(done), flush=True)


def ts(s):
    s = s.replace(" ", "T")
    if s.endswith("+00"):
        s += ":00"
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())


def fetch(r):
    gs = ts(r["game_start"])
    keep, cursor, pages, total, truncated = [], None, 0, 0, False
    while True:
        url = f"https://data-api.polymarket.com/v2/trades?condition={r['condition_id']}&limit=1000"
        if cursor:
            url += "&cursor=" + urllib.parse.quote(cursor)
        data = None
        for attempt in range(6):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as resp:
                    data = json.load(resp)
                break
            except Exception as e:
                time.sleep(6 * (attempt + 1) if getattr(e, "code", None) == 429 else 1 + attempt)
        if data is None:
            return {"market_id": r["market_id"], "gs": gs, "error": True}
        tr = data.get("data", [])
        total += len(tr)
        for t in tr:
            if t["timestamp"] <= gs + 600:
                first = str(t.get("token_id")) == r["token1"] or t.get("outcome_index") == 0
                price = float(t["price"]) if first else 1 - float(t["price"])
                buy1 = (t.get("side") == "BUY") == first
                keep.append([int(t["timestamp"]), round(price, 4), round(float(t["size"]), 2), int(buy1)])
        pages += 1
        pg = data.get("pagination", {})
        cursor = pg.get("next_cursor")
        if not pg.get("has_more") or not cursor:
            break
        if pages >= a.max_pages:
            truncated = True
            break
    return {"market_id": r["market_id"], "gs": gs, "n_total": total, "truncated": truncated, "trades": keep[::-1]}


t0, n = time.time(), 0
with open(a.out, "a") as f, cf.ThreadPoolExecutor(a.workers) as ex:
    for res in ex.map(fetch, rows):
        f.write(json.dumps(res) + "\n")
        n += 1
        if n % 1000 == 0:
            print(n, round(time.time() - t0), "s", flush=True)
print("finished", n, flush=True)
