# How many settled markets does a mispricing model need?

Test period: August and September 2026 (6,285 clean markets), walk-forward by month. Each row keeps
only the most recent N settled markets for training. Numbers are log loss minus the Polymarket
price's log loss (negative is better), interval from a bootstrap over calendar weeks.

| training markets | 2-parameter blend (market + Model A) | 95% interval | residual network (40 inputs) | 95% interval |
|---|---|---|---|---|
| 1,000 | -0.0010 | -0.0024 to +0.0004 | +0.0011 | -0.0004 to +0.0027 |
| 2,000 | -0.0029 | -0.0050 to -0.0008 | -0.0004 | -0.0006 to -0.0002 |
| 4,000 | -0.0030 | -0.0048 to -0.0012 | -0.0004 | -0.0007 to -0.0002 |
| 8,000 | -0.0025 | -0.0038 to -0.0011 | -0.0022 | -0.0038 to -0.0008 |
| all (8,654 to 11,544) | -0.0028 | -0.0043 to -0.0012 | -0.0026 | -0.0047 to -0.0006 |

Reading: with 2,000 settled markets a two-parameter blend already extracts everything the network
finds with 8,000+. Below about 8,000 markets the network is no better than the market itself. For a
niche sport with a few hundred settled events, a neural mispricing model cannot be trained on that
sport alone; the usable signal has to come from an independent sport-only model (trained on results,
which are plentiful) combined with the price through one or two fitted weights.

Reproduce: `mb_run.py TABLE OUT --models market,blend,mb_full --first-test-month 2026-08 --train-cap N`.
