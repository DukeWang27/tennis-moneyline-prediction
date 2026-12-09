"""``python -m tennis_predictor.collect <command> --config configs/collect.yaml``"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

from . import config as config_mod


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default="configs/collect.yaml")
    p.add_argument("--data-dir", default=None, help="override data_dir from the config")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m tennis_predictor.collect", description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, help_ in (("run", "collect continuously until SIGINT/SIGTERM"),
                        ("once", "one pass of every task (cron friendly)"),
                        ("resolve", "only look up settlements")):
        p = sub.add_parser(name, help=help_)
        _add_common(p)
        p.add_argument("--venue", action="append", choices=["polymarket", "kalshi"],
                       help="restrict to a venue (repeatable)")
        if name == "once":
            p.add_argument("--tasks", default=None, help="comma list of listing,books,trades,resolve")
    p = sub.add_parser("check", help="integrity report; exit 1 on hard failures")
    _add_common(p)
    p.add_argument("--settle-days", type=float, default=3.0)
    p.add_argument("--gap-factor", type=float, default=2.0)
    p.add_argument("--expect-running", action="store_true",
                   help="fail if no task has a recent successful heartbeat (for monitoring)")
    p.add_argument("--strict", action="store_true", help="exit 2 when there are warnings")
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("stats", help="row counts, coverage and disk usage")
    _add_common(p)
    p.add_argument("--json", action="store_true")
    p = sub.add_parser("export", help="one row per (market, snapshot) for modelling")
    _add_common(p)
    p.add_argument("--out", required=True, help="output file (.parquet or .csv)")
    p.add_argument("--format", choices=["parquet", "csv"], default=None)
    p.add_argument("--source", choices=["books", "quotes"], default="books")
    p.add_argument("--venue", choices=["polymarket", "kalshi"], default=None)
    p.add_argument("--market-type", action="append", default=None)
    p.add_argument("--since", default=None, help="UTC ISO timestamp, e.g. 2026-12-01T00:00:00Z")
    p.add_argument("--settled-only", action="store_true")
    p = sub.add_parser("discover", help="list Kalshi series for tags (to extend the config)")
    _add_common(p)
    p.add_argument("--tag", action="append", default=None, help="Kalshi series tag, e.g. Tennis, Darts")
    p.add_argument("--with-open-counts", action="store_true", help="also count open events (1 request/series)")
    return ap


def _print_stats(d: dict) -> None:
    print(f"db: {d['db_path']}  size: {d['db_bytes'] / 1e6:.2f} MB  distinct book contents: {d['book_levels']}")
    for venue, v in sorted(d["venues"].items()):
        print(f"\n[{venue}] events={v.get('events', 0)} status={v.get('market_status', {})}")
        print(f"  market types: {v.get('market_types', {})}")
        for t in ("markets", "quotes", "book_snapshots", "trades", "settlements"):
            x = v.get(t)
            if x:
                print(f"  {t:<15}{x['rows']:>10}  {x['first']} .. {x['last']}")
        for task, x in sorted((v.get("tasks") or {}).items()):
            print(f"  task {task:<8} runs={x['runs']} ok={x['ok']} last={x['last']} avg={x['avg_secs']}s "
                  f"requests={x['requests']} download={(x['download_bytes'] or 0) / 1e6:.2f}MB")
    if d.get("table_bytes"):
        print("\nbytes by table/index: " + ", ".join(f"{k}={v}" for k, v in d["table_bytes"].items()))
    print("\nrecent runs:")
    for r in d["runs"]:
        print(f"  #{r['run_id']} {r['command']} {r['started_at']} -> {r['ended_at']} ({r['exit_reason']})")


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = config_mod.load(args.config, args.data_dir)

    if args.command in ("run", "once", "resolve"):
        from . import runner

        runner.setup_logging(cfg)
        if args.command == "run":
            return runner.run_forever(cfg, args.venue)
        tasks = ["resolve"] if args.command == "resolve" else (args.tasks.split(",") if args.tasks else None)
        return runner.run_once(cfg, args.venue, tasks, command=args.command)

    if args.command == "discover":
        from .http import HttpClient
        from .kalshi import BASE, discover_series

        http = HttpClient("kalshi", requests_per_second=1.0, user_agent=cfg.user_agent)
        for s in discover_series(http, args.tag or ["Tennis"]):
            extra = ""
            if args.with_open_counts:
                d = http.get_json(BASE + "/events", {"status": "open", "limit": 200, "series_ticker": s["ticker"]})
                extra = f"\topen_events={len((d or {}).get('events') or [])}"
            print(f"{s['ticker']}\t{s['title']}\t{s['fee_type']}{extra}")
        return 0

    if not os.path.exists(cfg.db_path):
        print(f"no database at {cfg.db_path}", file=sys.stderr)
        return 2
    from .db import Store

    store = Store(cfg.db_path)
    try:
        if args.command == "check":
            from . import integrity

            types = sorted({t for v in cfg.venues.values() for t in v.book_market_types})
            findings = integrity.run_checks(store, settle_days=args.settle_days, gap_factor=args.gap_factor,
                                            expect_running=args.expect_running, book_market_types=types)
            code = integrity.exit_code(findings, args.strict)
            if args.json:
                print(json.dumps({"exit_code": code, "findings": [f.__dict__ for f in findings]}, indent=1))
            else:
                for f in findings:
                    print(f.line())
                print("RESULT:", "FAIL" if code == 1 else "WARNINGS" if any(f.level == "WARN" for f in findings) else "OK")
            return code
        if args.command == "stats":
            from . import integrity

            d = integrity.stats(store)
            print(json.dumps(d, indent=1)) if args.json else _print_stats(d)
            return 0
        if args.command == "export":
            from . import export as export_mod

            n = export_mod.export(store, args.out, args.format, source=args.source, venue=args.venue,
                                  market_types=args.market_type, since=args.since, settled_only=args.settled_only)
            print(f"wrote {n} rows to {args.out}")
            return 0
    finally:
        store.close()
    return 2
