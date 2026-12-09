"""Turn mb_run.py results into a Markdown report.

usage: python scripts/deep/mb_report.py RESULTS.json OUT.md
"""
import json
import sys

r = json.load(open(sys.argv[1]))
L = []
w = L.append
w(f"# Model B results - {r['label']}\n")
w(f"Markets: {r['n_markets']:,} (one row per market); {r['n_clean']:,} after removing prices that may already be in-play.\n")
w("## Forecast quality at the decision time (60 minutes before the scheduled start)\n")
w("Difference vs market = model log loss minus market log loss (negative is better), with a 95% interval from a "
  "bootstrap over calendar weeks.\n")
w("| model | log loss | Brier | accuracy | calibration error | vs market | 95% interval | P(better than market) |")
w("|---|---|---|---|---|---|---|---|")
for m, s in sorted(r["forecast"].items(), key=lambda kv: kv[1]["log_loss"]):
    v = s["vs_market"]
    w(f"| {m} | {s['log_loss']:.4f} | {s['brier']:.4f} | {s['accuracy']:.3f} | {s['ece']:.3f} | {v['mean']:+.4f} | "
      f"{v['ci_low']:+.4f} to {v['ci_high']:+.4f} | {1 - v['p_ge_0']:.2f} |")
w("\n## Trading simulation\n")
w("Theoretical = buy at the decision-time price with no costs. Executable = buy five minutes later at price + estimated "
  "half-spread + the market's own taker fee, only where at least 3 real trades happened before the decision, stake "
  "capped at 10% of pre-decision traded volume. ROI is per dollar staked; interval is a bootstrap over calendar weeks.\n")
w("| model | min edge | theoretical bets | theoretical ROI | executable bets | executable ROI | 95% interval | closing-line value | max drawdown (stakes) | $ staked | $ profit |")
w("|---|---|---|---|---|---|---|---|---|---|---|")
for m, by in r["trading"].items():
    if m == "market":
        continue
    for th, row in by.items():
        t, e = row["theoretical"], row["executable"]
        tr = f"{t['roi']:+.1%}" if t["bets"] else "-"
        if e["bets"]:
            w(f"| {m} | {float(th):.2f} | {t['bets']} | {tr} | {e['bets']} | {e['roi']:+.1%} | {e['roi_ci_low']:+.1%} to "
              f"{e['roi_ci_high']:+.1%} | {e['clv']:+.3f} | {e['max_drawdown_units']:.1f} | {e['staked']:,.0f} | {e['pnl']:+,.0f} |")
        else:
            w(f"| {m} | {float(th):.2f} | {t['bets']} | {tr} | 0 | - | - | - | - | - | - |")
if any("kalshi" in row for by in r["trading"].values() for row in by.values()):
    kc = r.get("kalshi_coverage", {})
    w(f"\n## Trading simulation on Kalshi (observed ask, not an estimate)\n")
    w(f"Markets matched to a Kalshi event: {kc.get('matched')}; with a two-sided quote at the decision time: {kc.get('two_sided')}; "
      f"median quoted spread {kc.get('median_spread')}. Buy at the hourly-close ask after the decision plus the quadratic taker fee "
      "(0.07 x p x (1-p) per contract); stake capped at 10% of pre-decision volume. 'market' here means: trade Kalshi using the Polymarket price as the forecast.\n")
    w("| model | min edge | bets | ROI | 95% interval | P(ROI>0) | max drawdown (stakes) | $ staked | $ profit |")
    w("|---|---|---|---|---|---|---|---|---|")
    for m, by in r["trading"].items():
        for th, row in by.items():
            e = row.get("kalshi") or {"bets": 0}
            if e["bets"]:
                w(f"| {m} | {float(th):.2f} | {e['bets']} | {e['roi']:+.1%} | {e['roi_ci_low']:+.1%} to {e['roi_ci_high']:+.1%} | {e['p_roi_gt_0']:.2f} | "
                  f"{e['max_drawdown_units']:.1f} | {e['staked']:,.0f} | {e['pnl']:+,.0f} |")
            else:
                w(f"| {m} | {float(th):.2f} | 0 | - | - | - | - | - | - |")
    if r.get("kalshi_subset"):
        w("\n### Forecast quality on markets quoted on both venues\n")
        w("| model | markets | log loss | vs Polymarket price | 95% interval |")
        w("|---|---|---|---|---|")
        for m, d in sorted(r["kalshi_subset"].items(), key=lambda kv: kv[1]["log_loss"]):
            v = d["vs_market"]
            w(f"| {m} | {d['n']} | {d['log_loss']:.4f} | {v['mean']:+.4f} | {v['ci_low']:+.4f} to {v['ci_high']:+.4f} |")
cells = sum(len(v) * (2 if any("kalshi" in x for x in v.values()) else 1) for v in r["trading"].values())
w(f"\n{cells} model x threshold cells are shown. With that many comparisons a few will look good by chance: an interval "
  "that only just excludes zero is not evidence of an edge.\n")
for k, seg in r["segments"].items():
    w(f"\n## Log loss minus market, by {k}\n")
    names = list(next(iter(seg.values())).keys()) if seg else []
    names = [n for n in names if n != "market"]
    w("| " + k + " | markets | market log loss | " + " | ".join(names) + " |")
    w("|---|---|---|" + "---|" * len(names))
    for v, d in seg.items():
        w(f"| {v} | {d['market']['n']} | {d['market']['log_loss']:.4f} | " + " | ".join(f"{d[n]['vs_market']:+.4f}" for n in names) + " |")
open(sys.argv[2], "w").write("\n".join(L) + "\n")
print("wrote", sys.argv[2])
