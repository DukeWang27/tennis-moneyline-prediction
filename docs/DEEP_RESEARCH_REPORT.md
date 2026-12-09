# Deep learning for lower-tier tennis prediction markets: research report

Branch `claude/deep-learning-polymarket`. Paper trading only; no orders were placed. Every number
below comes from a run in this branch; files with the full tables are linked in each section.

## Verdict

**No tradeable edge was found.** The combined market + sport model forecasts better than the
Polymarket price, and that survived the locked holdout, but the improvement lives in markets where
the displayed price is a stale mid-point with nobody trading. Where real quotes exist (Kalshi, median
spread 1 cent) every pre-specified strategy lost money or was indistinguishable from zero.

| Pre-specified claim (frozen in `configs/model_b_frozen.yaml` before the holdout) | Holdout result, 1 Oct to 9 Dec 2026, 7,883 markets | Outcome |
|---|---|---|
| Model forecasts better than the Polymarket price | log loss 0.5658 vs 0.5705, difference -0.0047 (95% interval -0.0084 to -0.0016) | Confirmed |
| Primary strategy makes money on Polymarket after costs | 545 bets, +2.6% per dollar (interval -4.8% to +11.3%); with stakes capped by traded volume: -$11 on $18,217 | Not established |
| Blend strategy on Polymarket | 316 bets, -3.0% (-12.9% to +6.5%) | Not established |
| Blend strategy on Kalshi at the quoted ask | 584 bets, -8.4% (-18.8% to +2.9%) | Not established |
| Primary strategy on Kalshi at the quoted ask | 981 bets, -6.4% (-14.2% to +2.6%) | Not established |

Full tables: `experiments/model_b_holdout.md` (holdout), `experiments/model_b_dev.md` (development).

## What was tested

**Model A (sport only).** 584,740 men's matches 2005 to June 2026 (tour, Challenger, ITF). A Siamese
network encodes each player's last N matches and combines that with 75 engineered features; the output
is antisymmetric by construction. Sixteen controlled variants, same data and budget
(`experiments/model_a_ablation.md`): GRU, LSTM, Transformer; histories of 16, 32, 64; player and
opponent embeddings; attention pooling; a multi-task head for sets and games.

* Chosen on validation: GRU over 32 matches with attention and multi-task. Test log loss 0.5675 vs
  LightGBM 0.5689 (difference -0.0015, interval -0.0029 to -0.0001), logistic regression 0.5748, Elo 0.5909.
* Against the network design that existed before, the gain is 0.0008 and not distinguishable from zero.
* The Transformer was slightly worse than the GRU at five times the compute. Embeddings did not help.
  Sequences alone and engineered features alone were each clearly worse than both together.
* Not run to completion: the two 32-match Transformer variants (time limit on a 4-core CPU).

**Model B (market mispricing).** A residual network on the market's log-odds, zero-initialised so an
untrained model equals the market. Inputs at 60 minutes before the scheduled start: price, momentum
over 1/3/6/12 hours, volatility, range, trade counts and dollar volume, order-flow imbalance,
estimated spread, fee rate, time of day, tier, Model A's disagreement with the price, and optionally
a GRU over the 24-hour price path (from scratch, or pretrained by self-supervision on unlabeled paths).
Benchmarks on identical folds: raw price, recalibrated price, Model A and its three benchmarks, a
two-weight blend, a LightGBM residual model.

| Ablation (holdout, log loss minus Polymarket price) | Result |
|---|---|
| Market features only | +0.0004 (no value) |
| Sport model only (Model A alone) | +0.0201 (far worse than the price) |
| Price + Model A disagreement | -0.0049 |
| Price + market features + Model A | -0.0042 |
| + price-path encoder | -0.0046 |
| + self-supervised pretrained encoder | -0.0047 |
| Two-weight blend of price and Model A | -0.0038 |
| Kalshi mid-price in place of Polymarket's | -0.0006 |

Reading: all of the value comes from adding an independent sport model to the price. Momentum,
volatility, trade flow and the price-path encoder add nothing measurable. Self-supervised pretraining
predicted the next price step about 3% better than "no change" and made no difference downstream.

## Where the forecast gain is, and why it is not money

| Segment (holdout) | Markets | Model minus price |
|---|---|---|
| No trades before the decision | 1,626 | -0.0191 |
| Under $500 traded | 4,487 | -0.0015 |
| $500 to $5,000 traded | 1,280 | +0.0004 |
| Over $5,000 traded | 490 | +0.0002 |
| ITF $15k | 3,130 | -0.0088 |
| ITF $25k | 1,625 | -0.0070 |
| Challenger | 2,560 | +0.0005 |
| Tour main draw | 345 | +0.0031 |
| Quoted on both venues | 6,062 | -0.0005 (interval -0.0028 to +0.0016) |

* ITF is softer than Challenger and tour on Polymarket in the forecasting sense. That part of the
  original hypothesis holds.
* It does not convert. The soft prices are mid-points in books with no trades. When the Polymarket
  price itself is used as a forecast to trade Kalshi, it loses 20.6% (interval -32.7% to -7.5%): where
  the two venues disagree, Kalshi's quote is the accurate one and Polymarket's is stale.
* Flat-stake results on Polymarket look mildly positive while volume-capped dollars are negative,
  which says the apparent winners are the bets with the least available size.
* Polymarket execution here is an estimate (price history plus a half-spread inferred from trades).
  Kalshi execution uses the recorded ask, and is the more trustworthy of the two.

## Other findings

* **Data needed.** A residual network needs about 8,000 settled markets before it beats the price at
  all; a two-weight blend gets there with 2,000 (`experiments/model_b_learning_curve.md`). For a niche
  sport with a few hundred settled events, price history alone cannot train a model. An independent
  results-based model plus one or two fitted weights is the only workable shape.
* **Costs.** Polymarket tennis taker fee read from each market: none before March 2026, rate 0.03 to
  July, 0.05 since. Kalshi reports fee type "quadratic", multiplier 1; the 0.07 coefficient is Kalshi's
  published general schedule and was not returned by the API, so confirm it before relying on it.
* **Cross-venue.** A fitted blend puts weight 0.004 on the Kalshi-minus-Polymarket difference.

## Limits of this study

* Results data ends 8 June 2026. After that, player state is updated from Polymarket settlements only
  (winner, no score or statistics), so Model A is weaker than it would be with a live results feed.
* Kalshi history for ITF between April and September was not downloaded in time (rate limits), so
  Kalshi-feature networks were excluded from the holdout by the frozen configuration.
* No order-book history exists for either venue. Depth, imbalance and true Polymarket spreads could
  not be tested; the collector now records them.
* Women's tennis was excluded (no results source past 2024).
* Single seed for the Model A ablations; differences under about 0.001 are within seed noise.
* The locked holdout has now been used once (`experiments/HOLDOUT_USED.json`). It cannot be reused
  for model choice. Further evidence has to come from the paper-trading ledger.

## Next directions, in order of expected value

1. Run the collector for the four months. The untested inputs (book depth, imbalance, real spreads on
   thin ITF markets) are exactly where the forecast gain sits. The open question is whether those
   stale quotes can be hit for size, or whether resting limit orders get filled there.
2. Test making rather than taking: posting quotes in untraded ITF markets around the blended
   probability. The study only simulated taking.
3. Get a current results feed so Model A is not degraded after June 2026.
4. Run `paper_trade.py` prospectively. At roughly 550 bets per ten weeks, proving a 3% edge needs
   about 4,300 bets (roughly a year and a half); a 10% edge about 400 bets (roughly two months).
5. Apply the same blend design to Kalshi darts and table tennis once the collector has history.

## Reproduce

```
python scripts/deep/build_dataset_v2.py <sackmann_dir> BUILD
python scripts/deep/run_experiments.py BUILD RUNS configs/experiments/model_a_ablation.yaml
python scripts/deep/ablation_report.py BUILD RUNS configs/experiments/model_a_ablation.yaml experiments/model_a_ablation.md
python scripts/deep/pm_fetch_events.py ... ; pm_extract_moneylines.py ; pm_fetch_prices.py ; pm_fetch_trades.py
python scripts/deep/pm_build_market_table.py MONEYLINES PRICES TRADES BUILD/matches.parquet table.parquet
python scripts/deep/ma_predict_markets.py BUILD table.parquet table_a.parquet --model '{"encoder":"gru","seq_len":32,"use_static":true,"attn_pool":true,"multitask":0.3}'
python scripts/deep/kalshi_fetch_history.py ; python scripts/deep/kalshi_join.py table_a.parquet ... table_ak.parquet
python scripts/deep/mb_run.py table_ak.parquet OUT            # development walk-forward
python scripts/deep/paper_trade.py signal|settle|report ...   # prospective holdout
```

Datasets and checkpoints are not in git (size); the scripts regenerate them. Leakage controls and the
audit of the original repository are in `docs/DEEP_AUDIT.md`; the collector in `docs/COLLECTOR.md`.
