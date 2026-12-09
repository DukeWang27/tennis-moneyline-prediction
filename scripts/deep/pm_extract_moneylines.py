"""Extract resolved singles moneyline markets from the Polymarket tennis event dump."""
import json, sys, csv
src, out = sys.argv[1], sys.argv[2]
cols = ["event_id","market_id","condition_id","title","league","question","player1","player2","token1","token2",
        "price1_final","price2_final","winner","game_start","end_date","created_at","volume","liquidity","neg_risk","fees_enabled","fee_type","fee_rate","tick"]
n = 0
with open(out, "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols)
    for line in open(src):
        e = json.loads(line)
        title = e.get("title", "")
        if "(Doubles)" in title or "/" in title.split(":")[-1]: continue
        league = (e.get("eventMetadata") or {}).get("league", "")
        for m in e.get("markets", []):
            if m.get("sportsMarketType") != "moneyline": continue
            try:
                outs = json.loads(m.get("outcomes") or "[]"); px = json.loads(m.get("outcomePrices") or "[]"); tok = json.loads(m.get("clobTokenIds") or "[]")
            except Exception: continue
            if len(outs) != 2 or len(px) != 2 or len(tok) != 2: continue
            p1, p2 = float(px[0]), float(px[1])
            winner = 1 if p1 > 0.99 else 2 if p2 > 0.99 else 0
            w.writerow([e.get("id"), m.get("id"), m.get("conditionId"), title, league, m.get("question"), outs[0], outs[1], tok[0], tok[1],
                        p1, p2, winner, m.get("gameStartTime"), m.get("endDate"), m.get("createdAt"), m.get("volumeNum"), m.get("liquidityNum"),
                        m.get("negRisk"), m.get("feesEnabled"), m.get("feeType"),
                        ((m.get("feeSchedule") or {}).get("rate", 0.0) if m.get("feesEnabled") else 0.0),
                        m.get("orderPriceMinTickSize")])
            n += 1
print("moneylines", n)
