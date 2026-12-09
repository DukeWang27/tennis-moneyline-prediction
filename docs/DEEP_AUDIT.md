# Audit of the repository and leakage controls (deep-learning research branch)

Scope: what was found in the repository before the deep-learning work, what is wrong with it, and
the rules every new experiment follows. Numbers are from runs in this branch; nothing is estimated.

## 1. State of the repository as found

| Finding | Evidence | Consequence |
|---|---|---|
| Eight modules are imported but absent (`kaggle_adapters`, `kaggle_sync`, `match_consolidation`, `api_tennis`, `itf_women_sync`, `tennis_data`, `historical_backfill`, `surface_audit`) | `import tennis_predictor` failed; two partial copies exist under `recovery/20260718-184949/` | The original pipeline cannot be re-run from a clean checkout. The package `__init__` now imports lazily so the new `tennis_predictor.deep` and `tennis_predictor.collect` packages work on their own. The originals were not reconstructed. |
| The stored paper-trading history loses money | 15,390 settled bets, ROI -9.7% (95% interval -11.5% to -7.6%); the Elo baseline on the same bets -8.9% | The existing model has no edge. |
| The stored "opening" and "closing" prices are the same number | closing-line value is exactly 0 on every stored bet | The old data cannot measure whether a bet beat the close, and gives no information about price movement. |
| Bets were only placed on main-tour matches | level breakdown of the stored bets | The hypothesis "lower tiers are softer" had never been tested. |
| The selection rule bets where model and price disagree most | by construction | With a model weaker than the market this selects the model's own errors. |

## 2. Leakage review of the new pipeline

| Risk | Status | Control |
|---|---|---|
| Player features built from the match being predicted | Controlled | `StateEngine.snapshot` is called before `update`; test `test_features_do_not_depend_on_the_match_result`. |
| History tokens from the future | Controlled, one quantified caveat | History is defined by processing order (event week, tournament, round). On the real dataset 11,986 of 62,439,742 history-token references (0.02%) carry an *estimated* date later than the match, and 22,813 the same day. Cause: the source gives only the tournament's start week, so two tournaments listed in the same week are processed one after the other while their estimated days overlap. The "days ago" input is clipped at zero. Not fixed, because the true order is unknown; reported here instead. |
| Match dates | Limitation | Sackmann-format files carry the tournament start date only. Match days are estimated as start + round offset. Joins to markets therefore allow +/- 8 days and also require the same two players and the same winner. |
| Rank and age | Controlled | They are the pre-tournament values from the source row. |
| Blank scores | Data loss, not leakage | Treated as walkovers and excluded from training targets. |
| Random splits | Not used anywhere | Every split is by date. Model A: train < 2024-07, validation 2024-07..12 (model choice), test 2025-01..09 (reported only). |
| Several markets or price snapshots of one match counted as independent | Controlled | One row per market. The price path is an input sequence of that one row. Statistics are bootstrapped over calendar weeks. |
| Market inputs stamped after the decision | Controlled | Decision time is 60 minutes before the scheduled start. `path_features` and `trade_features` read only bars and trades at or before it; test `test_market_features_ignore_everything_after_the_decision_time`. The final traded volume reported by the venue is never used as an input. |
| Price already reflects live play | Mitigated | Scheduled start times can be wrong. Share of price paths that look in-play (a jump above 12 cents in the last hour or a price beyond 97/3): 3.8% at 15 minutes before the start, 3.0% at 60, 2.2% at 120. Decision time is 60 minutes; flagged rows are excluded from training, scoring and betting. |
| Closing price or settlement as a feature | Controlled | `p_close` is used only to measure closing-line value after a bet is chosen; `price*_final` and `winner` are labels only. |
| Model A predictions that saw the market's period | Controlled | `ma_predict_markets.py` trains two folds; no market is predicted by a model trained on its date. Model B is trained on those out-of-sample predictions. |
| Preprocessing / calibration fitted on test data | Controlled | Standardisation, half-spread fill-in, calibration, blend weights, early stopping and hyperparameter choice use training rows only (inner chronological slice). |
| Results already influencing development | Controlled by design | See section 3. |
| Period after the results file ends (8 June 2026) | Limitation | Player state is carried forward using Polymarket settlements only (winner known; no score, statistics, rank or round). Model A's inputs are thinner there. Reported separately as "period B". |

## 3. Holdout protocol

Fixed before any 2026 market-outcome result was looked at:

* Development period: markets starting before 2026-10-01. Walk-forward by calendar month.
* Locked holdout: 2026-10-01 to 2026-12-09. Evaluated once, with a frozen configuration written to
  `configs/model_b_frozen.yaml`. `mb_run.py --holdout` writes a stamp and refuses to run twice.
* Prospective holdout: everything after 2026-12-09, through the recorder and the paper-trading ledger.

The earlier v1 scripts (`pm_evaluate.py`, `pm_report.py`) report over all of 2026 and must not be
run again; their job was stopped before it produced a report.

## 4. Costs verified from the venue, not assumed

Polymarket publishes the fee schedule on each market. Observed on tennis markets: no taker fee
before March 2026; `sports_fees_v2`, rate 0.03 from March to July 2026; `sports_fees_v3`, rate 0.05
from July 2026. Fee per share = rate x price x (1 - price), taker only. Every simulated bet uses the
rate stored on its own market.
