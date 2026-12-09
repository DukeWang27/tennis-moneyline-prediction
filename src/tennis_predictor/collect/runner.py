"""Scheduler: one thread per venue, each with its own SQLite connection and HTTP client."""
from __future__ import annotations

import json
import logging
import logging.handlers
import os
import signal
import sys
import threading
import time
from typing import Callable, Dict, List, Optional

from .config import CollectConfig, VenueConfig
from .db import Store
from .http import HttpClient, Shutdown
from .kalshi import KalshiCollector
from .polymarket import PolymarketCollector
from .util import iso, utcnow
from .venue import VenueCollector

ADAPTERS = {"polymarket": PolymarketCollector, "kalshi": KalshiCollector}
log = logging.getLogger("collect")


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        d = {"ts": self.formatTime(record, "%Y-%m-%dT%H:%M:%S"), "level": record.levelname,
             "logger": record.name, "msg": record.getMessage()}
        if isinstance(getattr(record, "fields", None), dict):
            d.update(record.fields)
        if record.exc_info:
            d["exc"] = self.formatException(record.exc_info)
        return json.dumps(d, default=str)


class KvFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        base = super().format(record)
        f = getattr(record, "fields", None)
        return base + (" " + " ".join(f"{k}={v}" for k, v in f.items()) if isinstance(f, dict) else "")


def setup_logging(cfg: CollectConfig, to_file: bool = True) -> None:
    root = logging.getLogger("collect")
    root.setLevel(getattr(logging, str(cfg.log_level).upper(), logging.INFO))
    root.handlers.clear()
    root.propagate = False
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(KvFormatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
    root.addHandler(sh)
    if to_file:
        os.makedirs(os.path.dirname(cfg.log_path), exist_ok=True)
        fh = logging.handlers.RotatingFileHandler(cfg.log_path, maxBytes=cfg.log_max_bytes,
                                                  backupCount=cfg.log_backups, encoding="utf-8")
        fh.setFormatter(JsonFormatter())  # one JSON object per line
        root.addHandler(fh)


class SingleInstance:
    """Advisory lock so two collectors never write the same data dir (cron + systemd overlap)."""

    def __init__(self, path: str):
        self.path, self.fh = path, None

    def acquire(self) -> bool:
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.fh = open(self.path, "a+")
        try:
            import fcntl

            fcntl.flock(self.fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except ImportError:  # non-POSIX: no locking available
            return True
        except OSError:
            self.fh.close()
            self.fh = None
            return False
        self.fh.seek(0)
        self.fh.truncate()
        self.fh.write(str(os.getpid()))
        self.fh.flush()
        return True

    def release(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def make_collector(cfg: CollectConfig, vcfg: VenueConfig, store: Store,
                   stop: Optional[threading.Event] = None, transport=None) -> VenueCollector:
    http = HttpClient(vcfg.name, requests_per_second=vcfg.requests_per_second, max_retries=cfg.max_retries,
                      backoff_base_s=cfg.backoff_base_s, backoff_max_s=cfg.backoff_max_s,
                      timeout_s=cfg.timeout_s, user_agent=cfg.user_agent, stop_event=stop, transport=transport)
    return ADAPTERS[vcfg.name](vcfg, store, http, logging.getLogger(f"collect.{vcfg.name}"))


def execute_task(col: VenueCollector, task: str, run_id: Optional[int]) -> bool:
    """Run one task; always leave a heartbeat row.  Returns success.  Never raises except Shutdown."""
    now = utcnow()
    before = col.http.counters()
    t0 = time.monotonic()
    ok, n, written, note = True, 0, 0, ""
    shutdown = False
    try:
        n, written = col.run_task(task, now)
    except Shutdown:
        ok, note, shutdown = False, "interrupted by shutdown", True
    except Exception as e:  # noqa: BLE001 - the loop must survive anything
        ok, note = False, f"{type(e).__name__}: {e}"
        log.exception("task failed", extra={"fields": {"venue": col.name, "task": task}})
    try:
        col.store.rollback() if col.store.con.in_transaction else None
        after = col.http.counters()
        dur = round(time.monotonic() - t0, 3)
        col.store.heartbeat(col.name, task, iso(now), ok, col.interval(task), dur, n, written,
                            after["requests"] - before["requests"], after["retries"] - before["retries"],
                            after["bytes"] - before["bytes"], note, run_id)
        if ok:
            log.info("task ok", extra={"fields": {
                "venue": col.name, "task": task, "items": n, "written": written, "secs": dur,
                "requests": after["requests"] - before["requests"], "bytes": after["bytes"] - before["bytes"]}})
    except Exception:  # noqa: BLE001 - e.g. disk full / locked DB; try again next tick
        log.exception("heartbeat write failed", extra={"fields": {"venue": col.name, "task": task}})
        ok = False
    if shutdown:
        raise Shutdown()
    return ok


def venue_loop(cfg: CollectConfig, vcfg: VenueConfig, stop: threading.Event, run_id: int, transport=None) -> None:
    """Runs until ``stop`` is set.  Any failure is logged and the loop carries on."""
    while not stop.is_set():
        store = None
        try:
            store = Store(cfg.db_path)
            col = make_collector(cfg, vcfg, store, stop, transport)
            next_due: Dict[str, float] = {t: 0.0 for t in col.tasks}

            def books_if_due(col=col, next_due=next_due) -> None:
                if next_due["books"] <= time.monotonic() and not stop.is_set():
                    start = time.monotonic()
                    execute_task(col, "books", run_id)
                    next_due["books"] = max(start + col.interval("books"), time.monotonic())

            col.between_items = books_if_due
            while not stop.is_set():
                now = time.monotonic()
                ran = False
                for task in col.tasks:  # listing first so books/trades see fresh markets
                    if next_due[task] <= now and not stop.is_set():
                        start = time.monotonic()
                        execute_task(col, task, run_id)
                        # fixed cadence anchored at the start; never schedule into the past
                        next_due[task] = max(start + col.interval(task), time.monotonic())
                        ran = True
                if not ran:
                    stop.wait(min(1.0, max(0.05, min(next_due.values()) - time.monotonic())))
        except Shutdown:
            break
        except Exception:  # noqa: BLE001
            log.exception("venue loop crashed; restarting in 30s", extra={"fields": {"venue": vcfg.name}})
            stop.wait(30)
        finally:
            if store is not None:
                store.close()


def run_forever(cfg: CollectConfig, only: Optional[List[str]] = None, transport=None,
                stop: Optional[threading.Event] = None, install_signals: bool = True) -> int:
    venues = cfg.enabled_venues(only)
    if not venues:
        log.error("no venues enabled")
        return 2
    lock = SingleInstance(os.path.join(cfg.data_dir, "collector.lock"))
    if not lock.acquire():
        log.error("another collector already holds %s", lock.path)
        return 3
    stop = stop or threading.Event()
    reason = {"v": "stopped"}

    def on_signal(signum, _frame):
        reason["v"] = f"signal {signal.Signals(signum).name}"
        log.info("shutdown requested", extra={"fields": {"signal": signal.Signals(signum).name}})
        stop.set()

    if install_signals:
        signal.signal(signal.SIGINT, on_signal)
        signal.signal(signal.SIGTERM, on_signal)
    store = Store(cfg.db_path)
    run_id = store.start_run("run", cfg.config_hash, iso(utcnow()))
    log.info("collector started", extra={"fields": {"run_id": run_id, "db": cfg.db_path,
                                                    "venues": ",".join(v.name for v in venues)}})
    threads = [threading.Thread(target=venue_loop, args=(cfg, v, stop, run_id, transport),
                                name=f"collect-{v.name}", daemon=True) for v in venues]
    for t in threads:
        t.start()
    try:
        while not stop.is_set():
            stop.wait(1.0)
            if not any(t.is_alive() for t in threads):
                reason["v"] = "all venue threads exited"
                break
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=90)
        store.end_run(run_id, iso(utcnow()), reason["v"])
        store.close()
        lock.release()
        log.info("collector stopped", extra={"fields": {"run_id": run_id, "reason": reason["v"]}})
    return 0


def run_once(cfg: CollectConfig, only: Optional[List[str]] = None, tasks: Optional[List[str]] = None,
             transport=None, command: str = "once") -> int:
    """One pass of every task for every enabled venue (cron-friendly).  Exit 1 if any task failed."""
    venues = cfg.enabled_venues(only)
    if not venues:
        log.error("no venues enabled")
        return 2
    lock = SingleInstance(os.path.join(cfg.data_dir, "collector.lock"))
    if not lock.acquire():
        log.error("another collector already holds %s", lock.path)
        return 3
    store = Store(cfg.db_path)
    run_id = store.start_run(command, cfg.config_hash, iso(utcnow()))
    failed = 0
    reason = "completed"
    try:
        for v in venues:
            col = make_collector(cfg, v, store, None, transport)
            for task in (tasks or col.tasks):
                failed += not execute_task(col, task, run_id)
    except KeyboardInterrupt:
        reason = "interrupted"
        failed += 1
    finally:
        store.end_run(run_id, iso(utcnow()), reason if not failed else f"{reason}; {failed} task(s) failed")
        store.close()
        lock.release()
    return 1 if failed else 0
