"""Fetch pre-match price history (token1 = player1) for each Polymarket moneyline.
Window: 48h before scheduled start to 3h after, 5-minute fidelity. Resumable; output JSONL."""
import csv, gzip, json, os, sys, time, urllib.request, concurrent.futures as cf
from datetime import datetime
src, out = sys.argv[1], sys.argv[2]
UA = {"User-Agent": "tennis-research/1.0"}
done = set()
if os.path.exists(out):
    with open(out) as f:
        for line in f:
            try: done.add(json.loads(line)["market_id"])
            except Exception: pass
rows = [r for r in csv.DictReader(open(src)) if r["market_id"] not in done and r["game_start"]]
print("todo", len(rows), "done", len(done), flush=True)
def ts(s):
    s = s.replace(" ", "T").replace("+00", "+00:00") if s.endswith("+00") else s.replace(" ", "T")
    return int(datetime.fromisoformat(s.replace("Z", "+00:00")).timestamp())
def fetch(r):
    gs = ts(r["game_start"])
    url = f"https://clob.polymarket.com/prices-history?market={r['token1']}&startTs={gs-172800}&endTs={gs+10800}&fidelity=5"
    for a in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=40) as resp:
                h = json.load(resp).get("history", [])
            return {"market_id": r["market_id"], "gs": gs, "h": [[p["t"], p["p"]] for p in h]}
        except Exception as e:
            code = getattr(e, "code", None)
            time.sleep(5 * (a + 1) if code == 429 else 1 + a)
    return {"market_id": r["market_id"], "gs": gs, "h": None, "error": True}
t0 = time.time(); n = 0
with open(out, "a") as f, cf.ThreadPoolExecutor(6) as ex:
    for res in ex.map(fetch, rows):
        f.write(json.dumps(res) + "\n"); n += 1
        if n % 500 == 0: print(n, round(time.time() - t0), "s", flush=True)
print("finished", n, flush=True)
