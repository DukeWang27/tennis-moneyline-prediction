"""YAML configuration for the collector."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from typing import Any, Dict, List, Optional

from .util import jdump, sha1


@dataclass
class VenueConfig:
    name: str = ""
    enabled: bool = True
    requests_per_second: float = 2.0
    # --- what to collect ---------------------------------------------------------------
    tag_slugs: List[str] = field(default_factory=list)        # Polymarket event tags
    series: List[Dict[str, Any]] = field(default_factory=list)  # Kalshi [{ticker, market_type}]
    milestone_types: List[str] = field(default_factory=list)  # Kalshi schedule feed types
    market_types: List[str] = field(default_factory=lambda: ["*"])
    include_untyped: bool = False            # Polymarket markets without sportsMarketType (futures/props)
    exclude_title_regex: Optional[str] = None
    book_market_types: List[str] = field(default_factory=lambda: ["moneyline"])
    trade_market_types: List[str] = field(default_factory=lambda: ["moneyline"])
    book_all_outcomes: bool = False          # Polymarket: also store the complementary token's book
    # --- cadence -----------------------------------------------------------------------
    listing_interval_s: float = 300.0        # market discovery + top-of-book quotes
    book_interval_s: float = 300.0           # full depth, markets inside the depth window
    near_book_interval_s: float = 60.0       # full depth, markets starting within near_hours / in play
    trades_interval_s: float = 600.0
    resolve_interval_s: float = 1800.0
    depth_window_hours: float = 6.0
    near_hours: float = 1.0
    live_hours_after_start: float = 4.0      # keep polling depth this long after the start time
    quote_max_interval_s: float = 1800.0     # write an unchanged quote at least this often
    book_max_interval_s: float = 900.0       # write an unchanged book at least this often
    # --- limits ------------------------------------------------------------------------
    book_batch_size: int = 100
    max_trade_markets_per_cycle: int = 60
    max_trade_pages: int = 10
    trade_page_size: int = 500
    resolve_batch_size: int = 50

    def keeps(self, market_type: Optional[str]) -> bool:
        if market_type is None:
            return self.include_untyped
        return "*" in self.market_types or market_type in self.market_types

    def wants_book(self, market_type: Optional[str]) -> bool:
        return "*" in self.book_market_types or market_type in self.book_market_types

    def wants_trades(self, market_type: Optional[str]) -> bool:
        return "*" in self.trade_market_types or market_type in self.trade_market_types


@dataclass
class CollectConfig:
    data_dir: str = "data/collect"
    db_name: str = "market_data.sqlite"
    log_level: str = "INFO"
    log_max_bytes: int = 20_000_000
    log_backups: int = 5
    user_agent: str = "tennis-research/1.0"
    timeout_s: float = 30.0
    max_retries: int = 6
    backoff_base_s: float = 1.0
    backoff_max_s: float = 120.0
    venues: Dict[str, VenueConfig] = field(default_factory=dict)
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def db_path(self) -> str:
        return os.path.join(self.data_dir, self.db_name)

    @property
    def log_path(self) -> str:
        return os.path.join(self.data_dir, "logs", "collector.log")

    @property
    def config_hash(self) -> str:
        return sha1(jdump(self.raw))[:12]

    def enabled_venues(self, only: Optional[List[str]] = None) -> List[VenueConfig]:
        return [v for k, v in self.venues.items() if v.enabled and (not only or k in only)]


_VENUE_FIELDS = {f.name for f in fields(VenueConfig)}
_TOP_FIELDS = {f.name for f in fields(CollectConfig)} - {"venues", "raw"}


def _series(entries: Any) -> List[Dict[str, Any]]:
    out = []
    for e in entries or []:
        if isinstance(e, str):
            e = {"ticker": e}
        if not isinstance(e, dict) or not e.get("ticker"):
            raise ValueError(f"bad series entry: {e!r}")
        e = dict(e)
        e.setdefault("market_type", "moneyline")
        out.append(e)
    return out


def from_dict(d: Dict[str, Any]) -> CollectConfig:
    d = d or {}
    unknown = set(d) - _TOP_FIELDS - {"venues", "defaults"}
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    cfg = CollectConfig(**{k: v for k, v in d.items() if k in _TOP_FIELDS})
    cfg.raw = d
    defaults = d.get("defaults") or {}
    for name, v in (d.get("venues") or {}).items():
        if name not in ("polymarket", "kalshi"):
            raise ValueError(f"unknown venue {name!r} (supported: polymarket, kalshi)")
        merged = {**defaults, **(v or {})}
        unknown = set(merged) - _VENUE_FIELDS
        if unknown:
            raise ValueError(f"unknown keys for venue {name}: {sorted(unknown)}")
        if "series" in merged:
            merged["series"] = _series(merged["series"])
        vc = VenueConfig(**merged)
        vc.name = name
        if vc.requests_per_second <= 0 or vc.requests_per_second > 10:
            raise ValueError(f"{name}: requests_per_second must be in (0, 10]")
        for f in ("listing_interval_s", "book_interval_s", "near_book_interval_s", "trades_interval_s",
                  "resolve_interval_s"):
            if getattr(vc, f) < 5:
                raise ValueError(f"{name}: {f} must be >= 5 seconds")
        cfg.venues[name] = vc
    return cfg


def load(path: str, data_dir: Optional[str] = None) -> CollectConfig:
    import yaml

    with open(path, "r", encoding="utf-8") as fh:
        cfg = from_dict(yaml.safe_load(fh) or {})
    if data_dir:
        cfg.data_dir = data_dir
    env = os.environ.get("COLLECT_DATA_DIR")
    if env and not data_dir:
        cfg.data_dir = env
    return cfg
