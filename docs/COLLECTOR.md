# Market-data collector (Polymarket + Kalshi)

`src/tennis_predictor/collect/` records sports prediction markets from **public, read-only**
endpoints into one SQLite database: market metadata, top-of-book quotes, full order-book
snapshots, the public trade tape and settlements. No API keys, no trading. It is built to run
unattended for months and to be restarted at any time (all state is in the database).

```bash
export PYTHONPATH=src            # or `pip install -e .`
python -m tennis_predictor.collect run     --config configs/collect.yaml   # loop until SIGINT/SIGTERM
python -m tennis_predictor.collect once    --config configs/collect.yaml   # one pass of every task (cron)
python -m tennis_predictor.collect resolve --config configs/collect.yaml   # settlements only
python -m tennis_predictor.collect check   --config configs/collect.yaml   # integrity report, exit 1 on hard failures
python -m tennis_predictor.collect stats   --config configs/collect.yaml   # counts, coverage, disk
python -m tennis_predictor.collect export  --config configs/collect.yaml --out snapshots.parquet
python -m tennis_predictor.collect discover --config configs/collect.yaml --tag Tennis --with-open-counts
```

Every command accepts `--data-dir DIR` (or the `COLLECT_DATA_DIR` environment variable) to
override `data_dir`; `run`/`once`/`resolve` accept `--venue polymarket|kalshi`.
Dependencies: Python >= 3.11 (project requirement) standard library + PyYAML. `export --format parquet` additionally
needs pandas + pyarrow; `--format csv` does not.

`scripts/deep/pm_recorder.py` is now a thin wrapper (it still exports `events` and `moneylines`
for `pm_live_signals.py`). Its old `books.sqlite` layout is not migrated.

## What is collected, and when

| task | default cadence | what it does |
|---|---|---|
| `listing` | 300 s | Lists open events, upserts `markets`, writes one `quotes` row per market **if anything changed or 30 min passed**. Kalshi: refreshes the schedule feed first. |
| `books` | 300 s; **60 s** for markets starting within 1 h or already started | Full depth for markets whose start time is within `depth_window_hours` (6 h) and up to `live_hours_after_start` (4 h) after it. Batched: `POST clob/books` (Polymarket), `GET markets/orderbooks` (Kalshi, <= 100 tickers). |
| `trades` | 600 s | Public trade prints, only for markets whose volume changed since the last poll; newest-first until a page contains nothing new. Deep histories continue from a saved cursor. |
| `resolve` | 1800 s | Looks up markets that left the open listing or whose start has passed; writes `settlements`, takes a last trade poll, marks the market `settled`. |

Rate limits are per venue (`requests_per_second`, default 3 for Polymarket and 1 for Kalshi,
config ceiling 10). Every request retries on 408/425/429/5xx and network errors with
exponential backoff and jitter (`backoff_base_s * 2^attempt * U(0.5, 1.5)`, capped at
`backoff_max_s`), honours `Retry-After`, and gives up after `max_retries`; the task is then
recorded as failed in `heartbeats` and tried again at its next slot. One venue failing never
stops the other (one thread and one SQLite connection per venue). No write transaction is held
while a request is in flight.

### Configuration (`configs/collect.yaml`)

* `venues.<name>.enabled`, `requests_per_second`.
* Polymarket: `tag_slugs` (Gamma tag slugs, e.g. `tennis`), `market_types`
  (`sportsMarketType` values or `"*"`), `include_untyped` (futures/props), `exclude_title_regex`,
  `book_all_outcomes`.
* Kalshi: `series` (list of `{ticker, market_type}`; `market_type` is your own label),
  `milestone_types` (schedule feed types used for start times).
* `book_market_types` / `trade_market_types`: which kept market types get depth / trades.
* Intervals and windows: `listing_interval_s`, `book_interval_s`, `near_book_interval_s`,
  `near_hours`, `depth_window_hours`, `live_hours_after_start`, `trades_interval_s`,
  `resolve_interval_s`, `quote_max_interval_s`, `book_max_interval_s`.
* `defaults:` applies to both venues; a key under `venues.<name>` overrides it. Unknown keys
  are rejected at start-up.

To add another sport: add its Polymarket tag slug to `tag_slugs`, and its Kalshi series tickers
(find them with `discover --tag <Tag>`) plus the matching milestone type.

## Database

`<data_dir>/market_data.sqlite`, WAL mode. All timestamps are UTC text
`YYYY-MM-DDTHH:MM:SSZ`. Prices are probabilities in (0, 1) of the market's **reference
outcome**: outcome index 0 on Polymarket (first entry of `outcomes` / `contract_ids`), YES on
Kalshi. `NULL` means "no quote on that side" (the venues' 0 and 1 placeholders are never stored).
Sizes are contracts/shares paying $1.

| table | key | content |
|---|---|---|
| `venues` | `venue` | base URLs |
| `markets` | `(venue, market_id)` | `event_id`, **`event_key`**, titles, `league`, `series`, `market_type`, `outcomes` + `contract_ids` (JSON; CLOB token ids / Kalshi ticker), `condition_id`, `game_start` (latest), `game_start_first` (as first seen), `game_start_source`, `open_time`, `close_time`, `rules_hash`, `resolution_source`, `fee` (JSON as published), `tick_size`, `min_size`, `neg_risk`, `status` (`open`/`closed`/`settled`), `extra` (JSON), `first_seen`, `last_seen` |
| `rules` | `rules_hash` | settlement-rule text (stored once per distinct text) |
| `event_schedule` | `(venue, event_id)` | Kalshi milestones: start time, status, tour/round |
| `quotes` | `(venue, market_id, ts)` | best bid/ask (+ sizes on Kalshi), last, volume, 24 h volume, liquidity (Polymarket), open interest (Kalshi), accepting |
| `book_snapshots` | `(venue, market_id, outcome_index, ts)` | best bid/ask and sizes, depth within 2c and 5c of the best price per side, `imbalance_5c` = (bid - ask)/(bid + ask) of the 5c depths, level counts, `content_hash`, venue book timestamp, and `levels`: the full book as zlib-compressed compact JSON `[[[price, size], ...bids], [...asks]]`, best first |
| `trades` | `(venue, market_id, trade_id)` | `ts`, `side`, `price`, `size`, `outcome_index` (which outcome's contract traded), `tx_hash` |
| `settlements` | `(venue, market_id)` | `winner_index` (into `outcomes`; `NULL` = void/fair-price), `winner_label`, raw `result`, `settlement_value` (payout of the reference outcome), `resolved_at` |
| `market_state` | `(venue, market_id)` | trade-poll bookkeeping (last poll, last volume, backfill cursor) |
| `collector_runs` | `run_id` | start/end, command, pid, host, config hash, exit reason (`ended_at IS NULL` = crash or still running) |
| `heartbeats` | `(venue, task, ts)` | one row per task execution: ok, interval, duration, items, rows written, requests, retries, bytes downloaded, error note |

Duplicate prevention: primary keys + `INSERT OR IGNORE` everywhere. A quote row is written only
when a field changed or the previous row is older than `quote_max_interval_s`; a book snapshot
only when its content hash changed or the previous one is older than `book_max_interval_s`.
So "no new rows" together with successful heartbeats means *unchanged*, while missing
heartbeats mean *not observed*. Never interpolate across a heartbeat gap.

Reading the depth blob:

```python
import sqlite3
from tennis_predictor.collect.books import decode_levels
con = sqlite3.connect("data/collect/market_data.sqlite")
ts, blob = con.execute("SELECT ts, levels FROM book_snapshots WHERE venue='kalshi' ORDER BY ts DESC LIMIT 1").fetchone()
bids, asks = decode_levels(blob)        # [[price, size], ...] best first
# without the package: json.loads(zlib.decompress(blob))
```

Trade ids: Kalshi publishes `trade_id`. Polymarket does not, so the id is a hash of
(transaction hash, token, side, price, size, timestamp, outcome index) plus a counter for
identical fills inside one transaction.

**Privacy.** Polymarket's trade feed includes `proxy_wallet`, `name`, `pseudonym`, `bio` and
profile images. None of these is read or stored: trades are whitelist-copied, the store refuses
rows carrying such fields, and a test greps the database file for them. The transaction hash is
kept (needed for de-duplication); it is public on-chain and does identify the transaction.

## Using the data for modelling

`export` writes one row per (market, snapshot) with market metadata, the as-of quote fields,
`secs_to_start`, and the settlement (`winner_index`, `settlement_value`, `y` = 1 if the
reference outcome won). `--source books` (default; reference contract only) or `--source quotes`.

**Snapshots are not independent samples.** One match produces hundreds of rows, several markets
(moneyline, set winner, totals; on Kalshi one market per player) and possibly both venues. Group
by the `event_key` column for train/test splits, cross-validation folds, bootstraps and standard
errors; never split at row level. `event_key` is `<venue>:<event id>` and is venue-specific:
linking the same match across venues (player names + start time) is left to downstream code, and
after linking you should cluster on the linked key.

Other things to know before modelling:

* `game_start` can move (rain, schedule changes). `game_start_first` keeps the first value;
  `secs_to_start` uses the latest known one, which may have been learned *after* the snapshot.
* Voids exist: Polymarket 0.5/0.5 (`result = void`), Kalshi `result = scalar` with a fair-price
  `settlement_value`. They have `winner_index = NULL`; decide explicitly how to treat them.
* Quotes come from the listing endpoints, which can lag the book by seconds to minutes; use
  `book_snapshots` for execution questions.
* Fees are stored as published (`markets.fee`), not applied.

## Integrity

`check` reports (and `--json` prints machine-readable findings):

| code | level | meaning |
|---|---|---|
| `heartbeat_gaps` | WARN | consecutive successful heartbeats of a task more than `--gap-factor` (2) x its interval apart |
| `failed_tasks`, `unclean_runs` | WARN | task executions that errored; runs with no recorded end |
| `collector_stale` | **FAIL** (with `--expect-running`) | no recent successful heartbeat: use this for monitoring |
| `no_book_in_final_hour` | WARN | markets (of the book market types, known >= 1 h ahead) that started with no book snapshot in the last hour before start |
| `unsettled_after_start` | WARN | more than `--settle-days` (3) past start and no settlement |
| `crossed_books` | **FAIL** | best bid above best ask in a stored book |
| `locked_books`, `crossed_quotes` | WARN | bid = ask in a book; listing bid above ask |
| `prices_out_of_range`, `bad_trade_size` | **FAIL** | stored price outside (0,1) (trades: [0,1]); size <= 0 |
| `duplicate_markets`, `orphan_settlements`, `orphan_books`, `sqlite_quick_check` | **FAIL** | logical duplicates / referential holes / corruption |
| `identical_trade_rows` | INFO | prints identical in every stored field (legitimate multi-fills) |

Exit code: 0 ok or warnings only, 1 any FAIL, 2 warnings with `--strict`.

## Running it for months

The collector takes an exclusive lock on `<data_dir>/collector.lock`, so a second instance on the
same data dir exits immediately with code 3 (safe to combine a service with a cron watchdog).
Logs: stdout (key=value) and `<data_dir>/logs/collector.log` (JSON lines, rotating
20 MB x 5).

### systemd (Linux) -- recommended

`/etc/systemd/system/market-collector.service`:

```ini
[Unit]
Description=Prediction-market data collector
After=network-online.target
Wants=network-online.target

[Service]
User=collector
WorkingDirectory=/opt/tennis-moneyline-prediction
Environment=PYTHONPATH=/opt/tennis-moneyline-prediction/src
ExecStart=/opt/tennis-moneyline-prediction/.venv/bin/python -m tennis_predictor.collect run --config configs/collect.yaml --data-dir /var/lib/market-collector
Restart=always
RestartSec=30
TimeoutStopSec=120
KillSignal=SIGTERM
Nice=5

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl daemon-reload && sudo systemctl enable --now market-collector
journalctl -u market-collector -f
```

Daily health check and backup (`crontab -e` of the same user):

```cron
*/30 * * * * cd /opt/tennis-moneyline-prediction && PYTHONPATH=src .venv/bin/python -m tennis_predictor.collect check --config configs/collect.yaml --data-dir /var/lib/market-collector --expect-running >/dev/null || echo "collector check failed" | mail -s collector you@example.com
15 4 * * *   sqlite3 /var/lib/market-collector/market_data.sqlite ".backup '/backup/market_data-$(date +\%u).sqlite'"
```

### cron only (no service manager)

```cron
*/5 * * * * cd /opt/tennis-moneyline-prediction && PYTHONPATH=src .venv/bin/python -m tennis_predictor.collect once --config configs/collect.yaml >> data/collect/logs/cron.out 2>&1
```

`once` runs every task one time, so the cadence is the cron period: the 60-second near-start
tier is lost and gap checks compare against the configured intervals. Prefer `run`; if you must
use cron, a `@reboot ... collect run ...` line plus the `--expect-running` check above is better.

### macOS (launchd)

`~/Library/LaunchAgents/com.research.market-collector.plist` with `ProgramArguments` =
`[/path/.venv/bin/python, -m, tennis_predictor.collect, run, --config, configs/collect.yaml]`,
`WorkingDirectory`, `EnvironmentVariables` `{PYTHONPATH: src}`, `RunAtLoad` true and
`KeepAlive` true; load with `launchctl load -w <plist>`. Laptops must not sleep
(`caffeinate -s` or Energy settings), otherwise expect `heartbeat_gaps`.

### Backup

The database is in WAL mode: **do not copy the `.sqlite` file alone while the collector runs**.
Use SQLite's online backup, which is consistent and does not stop the collector:

```bash
sqlite3 data/collect/market_data.sqlite ".backup 'backup/market_data-$(date +%F).sqlite'"
# or without the sqlite3 CLI:
python -c "import sqlite3,sys; s=sqlite3.connect(sys.argv[1]); d=sqlite3.connect(sys.argv[2]); s.backup(d); d.close()" data/collect/market_data.sqlite backup/market_data.sqlite
```

Then copy the backup off the machine (rsync/rclone). `VACUUM INTO 'file'` also works and
compacts. Verify a backup with `check --data-dir <dir containing the copy>`.

### Disk usage

Measured on 2026-12-09 (tennis off-season: 1,346 Polymarket markets / 699 moneylines and 638
Kalshi markets listed; about 120 Polymarket and 140 Kalshi books inside the depth window, of
which 30-50 per venue on the 60-second tier).

First cycle on an empty database (`once`):

| venue | wall time | requests | downloaded | markets | quotes | books | trades | settlements | DB growth |
|---|---|---|---|---|---|---|---|---|---|
| Polymarket | 27 s | 82 | 1.23 MB | 1,346 | 1,300 | 121 | 2,642 (60 markets) | 46 | 7.9 MB (4.9 MB rule texts, 1.8 MB market rows) |
| Kalshi | 181 s | 169 (27 retried after 429) | 1.40 MB | 638 | 638 | 142 | 30,112 (60 markets) | 0 | 7.2 MB (5.1 MB trade backlog) |

Steady state, both venues, from a 6 min 40 s `run` directly afterwards:

| table | growth | rows | per row | extrapolated per day |
|---|---|---|---|---|
| `book_snapshots` (+ index) | 377 KB | 732 | ~515 B | ~81 MB |
| `quotes` | 143 KB | 1,299 | ~110 B | ~31 MB |
| `trades` | 311 KB | 1,815 | ~170 B | 5-20 MB (31k Kalshi + 3k Polymarket prints in the last 24 h for the ~245 markets polled so far) |
| `markets` + `rules` | one-off | | ~4.3 KB per Polymarket market, ~2.4 KB per Kalshi market | 1-3 MB |
| `heartbeats` | | | ~120 B | ~0.4 MB |

That is roughly **0.12-0.14 GB per day, i.e. about 15-17 GB for four months at off-season
volume**. These are extrapolations from under seven minutes of data, at the quietest time of the
tennis year: from January (tour events, more markets in play) plan for a multiple of this.
Budget **50-100 GB** of free disk and look at `stats` after the first week (it prints the
database size and bytes per table). Download volume was about 0.45 GB per day (Polymarket
listing pages are 0.78 MB per cycle).

If disk becomes a problem, in order of effect: raise `near_book_interval_s` (60 -> 120 halves the
largest table), lower `live_hours_after_start` or `depth_window_hours`, drop Kalshi series you
do not need (set-winner, doubles), narrow `book_market_types`. Deleted rows are not returned to
the file system until `VACUUM`.


## Venue notes (verified 2026-12-09 from this machine)

### Polymarket

* Listing `gamma-api.polymarket.com/events/keyset?tag_slug=&closed=&limit=100` with
  `after_cursor`; responses with `limit > 50` are gzip-only (the client always sends
  `Accept-Encoding: gzip`). The CLOB host rejects python-urllib's default User-Agent.
* Order books: batch `POST clob.polymarket.com/books` with `[{"token_id": ...}]` works (tested
  with 200 tokens per request). Tokens without a live book are simply missing from the
  response. Bids arrive ascending; the collector stores best-first.
* Trades: `data-api.polymarket.com/v2/trades?condition=<conditionId>&limit=` returns
  `{"data": [...], "pagination": {"has_more", "next_cursor"}}`, newest first. Pagination is
  **cursor-only** (`&cursor=<next_cursor>`); `offset` is rejected with HTTP 400, and
  `after`/`start`/`end` are silently ignored. `limit=1000` is accepted. Responses are cached
  for 5 minutes (`cache-control: max-age=300`), so polling faster than that is pointless. The
  v1 path (`/trades`) is retired.
* Settlement: many closed sports markets have **no** `umaResolutionStatus` at all and are final
  with `outcomePrices` `["1","0"]`/`["0","1"]`; others carry `umaResolutionStatus = "resolved"`.
  The collector accepts both, treats equal prices (0.5/0.5) as void, and leaves markets whose
  UMA status is `proposed`/`disputed` as `closed` until final. `closedTime` is used as the
  resolution time. Batch lookup `gamma/markets?closed=true&id=..&id=..` (50 ids per request).
* Open interest is only published per event, not per market (`quotes.open_interest` is NULL).
* On 2026-12-09 (off-season) the `tennis` tag listed 1,348 typed markets in 710 events:
  700 moneyline, 192 match totals, 123 set handicap, 84 set winner, 70 exact score,
  64 first-set winner, 64 set totals, 44 game handicap and a few others; leagues were ITF
  M15/M25/W15/W50, UTR and tour doubles.
* The websocket host is not reachable from the development machine; there is no websocket
  client. REST polling is the only path.

### Kalshi

Base `https://api.elections.kalshi.com/trade-api/v2`, no authentication for market data.

* Prices are strings in dollars (`yes_bid_dollars`, `last_price_dollars`, ...) and quantities
  fixed-point strings (`volume_fp`, `open_interest_fp`, `yes_bid_size_fp`). `0.0000` bid /
  `1.0000` ask mean an empty side.
* One event per match, **one binary market per player** (`...-GOM`, `...-CIG`); both are stored,
  with the same `event_key`.
* Order book: `GET /markets/orderbooks?tickers=A&tickers=B` (repeated parameter, max 100; a
  comma-joined list is rejected). `orderbook_fp.yes_dollars` / `no_dollars` are resting bids,
  ascending. A NO bid at p is stored as a YES ask at 1 - p.
* Trades: `GET /markets/trades?ticker=&limit=1000&cursor=`; fields `trade_id`, `created_time`,
  `yes_price_dollars`, `count_fp`, `taker_side`. `price` in the database is the YES price and `side` is the taker side
  (`yes` = taker bought YES).
* Settlement: `GET /markets?tickers=a,b,...` (comma-joined works here). `status` goes
  `active` -> `closed` -> `determined`/`finalized`; `result` is `yes`, `no` or **`scalar`** with
  `settlement_value_dollars` (e.g. `0.8000`): a fair-price settlement, used for walkovers per
  the rules text. Stored with `winner_index = NULL`.
* Start times: `occurrence_datetime` on a market is not reliable as a start time (for a darts
  match it was exactly 3 h after the start in the schedule feed; for a live tennis match it was
  35 min before it). The collector uses `GET /milestones?category=Sports&type=<type>&minimum_start_date=`
  (`start_date`, `details.status`, `primary_event_tickers`), stores it in `event_schedule`, and
  sets `markets.game_start_source = 'schedule'`; `occurrence_datetime` is the fallback and is
  kept in `markets.extra`.
* Fees are per series (`GET /series/{ticker}`: `fee_type`, `fee_multiplier`). The singles tour
  series use `quadratic_with_maker_fees`; Challenger and ITF use `quadratic`.
* Rate limit: HTTP 429 `too_many_requests` came back for roughly 10-18% of `/markets/trades`
  requests and a few `/events` requests, at 2 req/s and equally at 1 request per 2 s, while the
  response still said `x-ratelimit-remaining: 26-39`. So from this machine it does not look
  like our own budget being exhausted (requests leave through a shared proxy here); it may be
  different on your machine. There is no `Retry-After`; the client waits for
  `x-ratelimit-reset` (about 3 s) and every retry succeeded. The default is 1 req/s.

**Tennis series** (`GET /series?category=Sports&tags=Tennis` returns 150 series; most are
tournament-winner futures and one-off props). Match-level series, with what the API returned on
2026-12-09 (`open` = open events; `settled` = events returned by one `status=settled` page of 200,
`200+` meaning there are more pages):

| series | covers | open | settled |
|---|---|---|---|
| `KXATPMATCH` | ATP tour singles match winner | 12 (Next Gen ATP Finals) | 200+ |
| `KXWTAMATCH` | WTA tour singles match winner | 0 (off-season) | 200+ |
| `KXATPCHALLENGERMATCH` | **ATP Challenger** singles match winner | 23 | 200+ |
| `KXWTACHALLENGERMATCH` | WTA 125 ("WTA Challenger") singles | 0 | 200+ |
| `KXITFMATCH` | **ITF men's** singles (M15/M25...) | 89 | 200+ |
| `KXITFWMATCH` | **ITF women's** singles | 95 | 200+ |
| `KXATPDOUBLES`, `KXWTADOUBLES` | tour doubles | 0 / 0 | 200+ / 200+ |
| `KXATPCHALLENGERDOUBLES` | Challenger doubles | 13 | 200+ |
| `KXITFDOUBLES`, `KXITFWDOUBLES` | ITF doubles | 13 / 11 | 200+ / 200+ |
| `KXATPSETWINNER`, `KXWTASETWINNER` | set N winner, tour | 0 / 0 | 200+ / 200+ |
| `KXATPCHALLENGERSETWINNER`, `KXWTACHALLENGERSETWINNER` | set winner, Challenger / WTA 125 | 44 / 0 | 200+ / 164 |
| `KXATPGTOTAL`, `KXWTAGTOTAL` | total games | 0 / 0 | 200+ / 200+ |
| `KXATPGSPREAD` | game spread | 0 | 200+ |
| `KXATPEXACTMATCH`, `KXWTAEXACTMATCH` | exact set score | 0 / 0 | 200+ / 200+ |
| `KXATPTOTALSETS`, `KXATPSSPREAD`, `KXATPACES` | total sets, set spread, aces | 0 | 175 / 103 / 55 |
| `KXDAVISCUPMATCH`, `KXUNITEDCUPMATCH` | team-event rubbers | 0 / 0 | 115 / 52 |
| `KXTENNISEXHIBITION`, `KXMIXEDDOUBLESMATCH` | exhibitions (UTS), mixed doubles | 3 / 0 | 35 / 22 |

So yes: **Challenger and ITF (men and women) both exist on Kalshi** and were the bulk of the
open tennis markets in December. Empty or dead tickers (0 open, 0 settled): `KXCHALLENGERMATCH`,
`KXATPGAME`, `KXWTAGAME`, `KXATPGAMESPREAD`, `KXATPANYSET`, `KXATPTIEBREAK`; `KXATPGAMETOTAL`
had 62 settled and appears superseded by `KXATPGTOTAL`.

**Other niche sports on Kalshi** (same probe; candidates for `series`):

| sport | match series | open | settled | milestone type |
|---|---|---|---|---|
| Darts | `KXDARTSMATCH` (Modus Super Series, PDC Worlds) | 35 | 200+ | `darts_match` |
| Table tennis | `KXTTELITEMATCH`, `KXTABLETENNISMATCH`, `KXTTMATCH`, `KXLIGAPROMATCH`, `KXTTSTARMATCH` | 0 at probe time | 200+ each | not checked |
| Table tennis (ITTF teams) | `KXITTFMENMATCH` | 0 | 47 | not checked |
| Squash | `KXSQUASHMATCH` | 0 | 170 | not checked |
| Padel | `KXPPLMATCH` | 0 | 34 | not checked |
| Volleyball / lacrosse / pickleball | `KXVOLLEYBALLMATCH`, `KXNLLGAME`, `KXPICKLEBALLMATCH` | 0 | 14 / 7 / 1 | `volleyball_match`, `lacrosse_match` |

Series tags with match markets also include Cricket (59 series), Rugby (21), Esports (146),
MMA (56), Chess (39). The milestone feed for one upcoming day additionally showed
`esports_match`, `cricket_match`, `hockey_match`, `basketball_game`.

## Not verified / limits

* Websocket feeds (unreachable here): not implemented.
* Behaviour over weeks (schedule changes, postponed matches, API changes) is only covered by
  unit tests with canned payloads and a short live run.
* Polymarket: if a group of identical fills of one transaction is split across two trade pages,
  one of them can be dropped as a duplicate (ids are a hash plus an in-page counter).
* Kalshi `occurrence_datetime` semantics are inferred from two examples; markets that have no
  milestone fall back to it (`game_start_source = 'occurrence_datetime'`).
* Trade polling handles `max_trade_markets_per_cycle` (60) markets per pass, least recently
  polled first; right after a first start the tape backlog takes several passes to fill, and a
  final poll runs at settlement.
* Kalshi candlesticks and Polymarket `prices-history` are not collected (they can be backfilled
  later from the stored ids).
