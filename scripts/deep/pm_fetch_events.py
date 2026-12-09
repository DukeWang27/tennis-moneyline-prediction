"""Download all closed Polymarket tennis events (gamma keyset API) into JSONL."""
import json, sys, time, gzip, urllib.request, urllib.parse
out = sys.argv[1]
base = "https://gamma-api.polymarket.com/events/keyset?tag_slug=tennis&closed=true&limit=100"
def get(url):
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={"Accept-Encoding": "gzip"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                if r.headers.get("Content-Encoding") == "gzip": data = gzip.decompress(data)
            return json.loads(data)
        except Exception as e:
            print("retry", e, file=sys.stderr); time.sleep(2 * (attempt + 1))
    raise SystemExit("failed " + url)
n = 0; cursor = None
with open(out, "w") as f:
    while True:
        d = get(base + ("&after_cursor=" + urllib.parse.quote(cursor) if cursor else ""))
        ev = d.get("events") or []
        for e in ev: f.write(json.dumps(e) + "\n")
        n += len(ev)
        if n % 2000 < 100: print(n, ev[-1].get("endDate") if ev else None, file=sys.stderr, flush=True)
        cursor = d.get("next_cursor")
        if not ev or not cursor: break
print("events", n)
