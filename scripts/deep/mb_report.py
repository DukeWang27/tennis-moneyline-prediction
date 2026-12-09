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
    for th, row in by.items():
        t, e = row["theoretical"], row["executable"]
        tr = f"{t['roi']:+.1%}" if t["bets"] else "-"
        if e["bets"]:
            w(f"| {m} | {float(th):.2f} | {t['bets']} | {tr} | {e['bets']} | {e['roi']:+.1%} | {e['roi_ci_low']:+.1%} to "
              f"{e['roi_ci_high']:+.1%} | {e['clv']:+.3f} | {e['max_drawdown_units']:.1f} | {e['staked']:,.0f} | {e['pnl']:+,.0f} |")
        else:
            w(f"| {m} | {float(th):.2f} | {t['bets']} | {tr} | 0 | - | - | - | - | - | - |")
cells = sum(len(v) for v in r["trading"].values())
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
