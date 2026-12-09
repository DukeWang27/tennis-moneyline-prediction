"""Fetch historical Kalshi men's tennis match-winner markets (2026) + hourly bid/ask candles.

Public market data only (no auth, no trading endpoints). Honest UA, global rate limit,
<=4 threads, exponential backoff on 429. Resumable: tickers already present in the
output files are skipped.

Usage:
    nice python scripts/deep/kalshi_fetch_history.py [--out DIR] [--series A,B,...]
    nice python scripts/deep/kalshi_fetch_history.py --summary     # stats only, no HTTP

Outputs (in --out, default: scratchpad tml/kalshi/):
    kalshi_series.json    series metadata incl. fee_type / fee_multiplier / fee_changes
    kalshi_markets.jsonl  one line per settled market (start_time = milestone start_date)
    kalshi_candles.jsonl  {ticker, candles:[[end_period_ts, yes_bid_close, yes_ask_close,
                          last_price_close, volume, open_interest], ...]}  prices in dollars
"""
import argparse, collections, json, os, statistics, sys, threading, time
import urllib.error, urllib.parse, urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

BASE = "https://api.elections.kalshi.com/trade-api/v2"
UA = "tennis-research/1.0"
OUT = "/tmp/claude-0/-home-user/3b466325-d3fb-588e-a169-56fe963ea25f/scratchpad/tml/kalshi"
SERIES = ["KXATPMATCH", "KXATPCHALLENGERMATCH", "KXITFMATCH", "KXDAVISCUPMATCH", "KXUNITEDCUPMATCH"]
MIN_CLOSE = "2026-01-01"
RATE = 3.7            # max requests / second, all threads combined
_lock, _next, _wlock = threading.Lock(), [0.0], threading.Lock()
NREQ = collections.Counter()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def get(path, **params):
    url = BASE + path + ("?" + urllib.parse.urlencode({k: v for k, v in params.items() if v not in (None, "")}) if params else "")
    for attempt in range(9):
        with _lock:
            wait = _next[0] - time.time()
            _next[0] = max(time.time(), _next[0]) + 1.0 / RATE
        if wait > 0:
            time.sleep(wait)
        NREQ["req"] += 1
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": UA}), timeout=60) as r:
                if float(r.headers.get("x-ratelimit-remaining") or 999) < 2 * float(r.headers.get("x-ratelimit-cost") or 0):
                    with _lock:  # token bucket nearly empty -> pause everyone briefly
                        _next[0] = max(_next[0], time.time()) + 0.3
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            if e.code == 429 or e.code >= 500:
                NREQ[str(e.code)] += 1
                time.sleep(min(60, 1.0 * 2 ** attempt))
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError):
            NREQ["neterr"] += 1
            time.sleep(min(60, 2.0 * 2 ** attempt))
    raise RuntimeError("gave up: " + url)


def paged(path, key, **params):
    cursor = ""
    while True:
        d = get(path, cursor=cursor, **params)
        items = d.get(key) or []
        yield items
        cursor = d.get("cursor") or ""
        if not cursor or not items:
            return


def ts(s):
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp()) if s else None


def num(x):
    return None if x in (None, "") else float(x)


def load_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    for line in open(path):
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out


def fetch_milestones():
    """event_ticker -> scheduled start (milestone start_date) for tennis singles."""
    starts = {}
    for page in paged("/milestones", "milestones", limit=500, type="tennis_tournament_singles",
                      minimum_start_date=MIN_CLOSE + "T00:00:00Z"):
        for m in page:
            det = m.get("details") or {}
            for ev in set((m.get("primary_event_tickers") or []) + (m.get("related_event_tickers") or [])):
                starts[ev] = {"start_time": m.get("start_date"), "tour": det.get("tour"), "round": det.get("round"),
                              "tournament": det.get("tournament_name"), "gender": det.get("gender"),
                              "best_of": det.get("best_of"), "milestone_end": m.get("end_date")}
    return starts


def fetch_markets(series_list, out):
    path = os.path.join(out, "kalshi_markets.jsonl")
    seen = {m["ticker"] for m in load_jsonl(path)}
    log("markets already saved:", len(seen))
    starts = fetch_milestones()
    log("milestone event->start entries:", len(starts))
    meta = {}
    with open(path, "a") as f:
        for s in series_list:
            ser = get("/series/" + s).get("series", {})
            try:
                ser["fee_changes"] = get("/series/fee_changes", series_ticker=s, show_historical="true").get("series_fee_change_arr")
            except Exception as e:  # noqa: BLE001
                ser["fee_changes"] = "error: %r" % e
            ser.pop("additional_prohibitions", None)
            meta[s] = ser
            n = 0
            # /historical/markets = settled before the historical cutoff; /markets = after it.
            for src, extra in (("/historical/markets", {}), ("/markets", {"status": "settled"})):
                for page in paged(src, "markets", series_ticker=s, limit=1000, **extra):
                    for m in page:
                        if m["ticker"] in seen or (m.get("close_time") or "") < MIN_CLOSE:
                            continue
                        seen.add(m["ticker"])
                        ms = starts.get(m["event_ticker"], {})
                        rec = {"ticker": m["ticker"], "event_ticker": m["event_ticker"], "series": s, "source": src,
                               "title": m.get("title"), "yes_sub_title": m.get("yes_sub_title"),
                               "no_sub_title": m.get("no_sub_title"), "open_time": m.get("open_time"),
                               "close_time": m.get("close_time"), "created_time": m.get("created_time"),
                               "expected_expiration_time": m.get("expected_expiration_time"),
                               "occurrence_datetime": m.get("occurrence_datetime"), "settlement_ts": m.get("settlement_ts"),
                               "status": m.get("status"), "result": m.get("result"),
                               "settlement_value": num(m.get("settlement_value_dollars")),
                               "volume": num(m.get("volume_fp", m.get("volume"))),
                               "open_interest": num(m.get("open_interest_fp", m.get("open_interest"))),
                               "liquidity": num(m.get("liquidity_dollars", m.get("liquidity"))),
                               "rules_primary": (m.get("rules_primary") or "")[:500],
                               "fee_type": ser.get("fee_type"), "fee_multiplier": ser.get("fee_multiplier"),
                               "market_fee_fields": {k: v for k, v in m.items() if "fee" in k.lower()}, **ms}
                        f.write(json.dumps(rec) + "\n")
                        n += 1
                    f.flush()
            log("series", s, "new markets:", n)
    json.dump(meta, open(os.path.join(out, "kalshi_series.json"), "w"), indent=1)


def parse_candles(cs):
    def px(d, k="close"):
        d = d or {}
        return num(d.get(k + "_dollars", d.get(k)))
    return [[c["end_period_ts"], px(c.get("yes_bid")), px(c.get("yes_ask")), px(c.get("price")),
             num(c.get("volume_fp", c.get("volume"))), num(c.get("open_interest_fp", c.get("open_interest")))] for c in cs]


def fetch_candles(out, interval=60):
    path = os.path.join(out, "kalshi_candles.jsonl")
    done = {c["ticker"] for c in load_jsonl(path) if not c.get("error")}
    todo = [m for m in load_jsonl(os.path.join(out, "kalshi_markets.jsonl")) if m["ticker"] not in done and m.get("open_time")]
    # cheap batched post-cutoff markets first; the huge ITF pre-cutoff backlog last
    todo.sort(key=lambda m: (m["source"] != "/markets", m["series"] == "KXITFMATCH", m["series"], m["open_time"]))
    log("candles: done", len(done), "todo", len(todo))
    # Post-cutoff ("live") markets: batch endpoint, <=100 tickers / <=10000 candles, one shared window.
    # Pre-cutoff markets: only /historical/markets/{ticker}/candlesticks works (one call per market).
    jobs, cur, lo, hi = [], [], None, None
    for m in todo:
        if m["source"] != "/markets":
            jobs.append(m)
            continue
        a, b = ts(m["open_time"]) - 3600, ts(m["close_time"]) + 3600
        nlo, nhi = (a, b) if not cur else (min(lo, a), max(hi, b))
        if cur and (len(cur) >= 100 or m["series"] != cur[0]["series"] or (len(cur) + 1) * ((nhi - nlo) / 60 / interval + 1) > 9000):
            jobs.append((cur, lo, hi))
            cur, nlo, nhi = [], a, b
        cur.append(m)
        lo, hi = nlo, nhi
    if cur:
        jobs.append((cur, lo, hi))
    f, count = open(path, "a"), [0]

    def one(m):
        a, b = ts(m["open_time"]) - 3600, ts(m["close_time"]) + 3600
        paths = ["/historical/markets/%s/candlesticks" % m["ticker"], "/series/%s/markets/%s/candlesticks" % (m["series"], m["ticker"])]
        err = None
        for p in (paths if m["source"] != "/markets" else paths[::-1]):
            try:
                cs, s0 = [], a
                while s0 < b:  # <=5000 candles per call
                    e0 = min(b, s0 + 4500 * 60 * interval)
                    cs += get(p, period_interval=interval, start_ts=s0, end_ts=e0).get("candlesticks") or []
                    s0 = e0
                return {"ticker": m["ticker"], "candles": parse_candles(cs)}
            except Exception as e:  # noqa: BLE001
                err = repr(e)[:200]
        return {"ticker": m["ticker"], "error": True, "msg": err}

    def work(job):
        if isinstance(job, dict):
            rows = [one(job)]
        else:
            ms, a, b = job
            try:
                d = get("/markets/candlesticks", market_tickers=",".join(m["ticker"] for m in ms),
                        start_ts=a, end_ts=b, period_interval=interval)
                got = {x["market_ticker"]: x.get("candlesticks") or [] for x in d.get("markets") or []}
            except Exception:  # noqa: BLE001  (batch failed -> per-market calls)
                got = {}
            rows = [{"ticker": m["ticker"], "candles": parse_candles(got[m["ticker"]])} if m["ticker"] in got else one(m) for m in ms]
        with _wlock:
            for r in rows:
                f.write(json.dumps(r) + "\n")
            before = count[0]
            count[0] += len(rows)
            if before // 500 != count[0] // 500:
                f.flush()
                log("candles progress", count[0], "/", len(todo), dict(NREQ))

    with ThreadPoolExecutor(4) as ex:
        list(ex.map(work, jobs))
    f.close()
    log("candles finished", count[0], dict(NREQ))


def summary(out):
    mk = load_jsonl(os.path.join(out, "kalshi_markets.jsonl"))
    cd = {}
    for c in load_jsonl(os.path.join(out, "kalshi_candles.jsonl")):
        if not c.get("error") or c["ticker"] not in cd:
            cd[c["ticker"]] = c
    by = collections.defaultdict(list)
    for m in mk:
        by[m["series"]].append(m)
    med = lambda v: round(statistics.median(v), 4) if v else None  # noqa: E731
    for s, ms in by.items():
        months = collections.defaultdict(lambda: [set(), 0])
        st = collections.Counter()
        spreads = []
        for m in ms:
            mo = months[m["close_time"][:7]]
            mo[0].add(m["event_ticker"]); mo[1] += 1
            c = cd.get(m["ticker"])
            st["candle_error" if c and c.get("error") else "no_candle_row" if not c else "has_candles" if c["candles"] else "empty_candles"] += 1
            st["result_" + str(m.get("result"))] += 1
            if not m.get("start_time"):
                st["no_milestone_start"] += 1
                continue
            st["with_start"] += 1
            t0 = ts(m["start_time"]) - 3600
            pre = [k for k in (c or {}).get("candles", []) if k[0] <= t0]
            if pre and t0 - pre[-1][0] <= 7200:
                st["candle_at_T-60"] += 1
                bid, ask = pre[-1][1], pre[-1][2]
                if bid and ask and 0 < bid <= ask < 1:
                    st["two_sided_T-60"] += 1
                    spreads.append(ask - bid)
        print("\n==", s, "markets", len(ms), "events", len({m["event_ticker"] for m in ms}))
        print(" per month (events, markets):", {k: (len(v[0]), v[1]) for k, v in sorted(months.items())})
        print(" counts:", dict(st))
        print(" frac two-sided at T-60 (of markets with milestone start): %.3f | of all: %.3f"
              % (st["two_sided_T-60"] / max(1, st["with_start"]), st["two_sided_T-60"] / len(ms)))
        print(" median spread T-60:", med(spreads), "| mean:", round(statistics.fmean(spreads), 4) if spreads else None,
              "| median volume/market:", med([m["volume"] for m in ms if m.get("volume") is not None]))
        print(" fee:", ms[0].get("fee_type"), ms[0].get("fee_multiplier"), "| market fee fields:", ms[0].get("market_fee_fields"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--series", default=",".join(SERIES))
    ap.add_argument("--summary", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if not a.summary:
        fetch_markets(a.series.split(","), a.out)
        fetch_candles(a.out)
    summary(a.out)
    sys.exit(0)
