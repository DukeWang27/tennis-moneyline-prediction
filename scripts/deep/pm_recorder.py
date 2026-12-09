"""Thin compatibility wrapper around the market-data collector package.

The recorder now lives in ``src/tennis_predictor/collect`` (Polymarket + Kalshi, SQLite,
restartable, integrity checks).  Use it directly:

    python -m tennis_predictor.collect run --config configs/collect.yaml

See docs/COLLECTOR.md.  This file only keeps ``events`` and ``moneylines`` importable for
``pm_live_signals.py`` and forwards command-line use to the new CLI.
"""
from __future__ import annotations

import os
import sys

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "src")
if os.path.isdir(_SRC) and os.path.abspath(_SRC) not in [os.path.abspath(p) for p in sys.path]:
    sys.path.insert(0, _SRC)

from tennis_predictor.collect.http import HttpClient  # noqa: E402
from tennis_predictor.collect.polymarket import iter_events, moneylines  # noqa: E402,F401

_http = None


def events(closed: bool, tag_slug: str = "tennis"):
    """Yield Polymarket events for a tag (keyset pagination, polite rate limit, retries)."""
    global _http
    if _http is None:
        _http = HttpClient("polymarket", requests_per_second=3)
    yield from iter_events(_http, tag_slug, closed=closed)


def main() -> int:
    from tennis_predictor.collect.cli import main as cli_main

    argv = sys.argv[1:] or ["run"]
    if argv[0].startswith("-"):
        print("pm_recorder.py flags were replaced by the collector CLI; see docs/COLLECTOR.md\n"
              "  python -m tennis_predictor.collect run --config configs/collect.yaml", file=sys.stderr)
        return 2
    return cli_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
