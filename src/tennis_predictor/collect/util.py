"""Small time/number helpers shared by the collector modules."""
from __future__ import annotations

import hashlib
import json
import re
from datetime import datetime, timezone
from typing import Any, Optional

ISO_FMT = "%Y-%m-%dT%H:%M:%SZ"


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def iso(dt: datetime) -> str:
    """Canonical storage format: UTC, second resolution, lexicographically sortable."""
    return dt.astimezone(timezone.utc).strftime(ISO_FMT)


def from_iso(s: str) -> datetime:
    return datetime.strptime(s, ISO_FMT).replace(tzinfo=timezone.utc)


_TZ_SHORT = re.compile(r"([+-]\d{2})$")
_FRAC = re.compile(r"\.(\d+)")


def parse_ts(value: Any) -> Optional[str]:
    """Normalise the timestamp spellings both venues use into the canonical ISO string.

    Accepts ``2026-06-30 21:00:00+00``, ``2026-11-25 11:53:27.26408+00``,
    ``2026-12-08T21:00:00Z``, ``2026-07-23T17:13:18.601018Z``, epoch seconds and epoch
    milliseconds.  Returns ``None`` for anything unparseable (never raises).
    """
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        if v > 1e11:  # milliseconds
            v /= 1000.0
        try:
            return iso(datetime.fromtimestamp(v, timezone.utc))
        except (OverflowError, OSError, ValueError):
            return None
    s = str(value).strip()
    if s.isdigit():
        return parse_ts(int(s))
    s = s.replace(" ", "T", 1)
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    s = _TZ_SHORT.sub(r"\1:00", s)
    # datetime.fromisoformat on older Pythons needs exactly 3 or 6 fractional digits
    s = _FRAC.sub(lambda m: "." + (m.group(1) + "000000")[:6], s, count=1)
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return iso(dt)


def to_float(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if f != f or f in (float("inf"), float("-inf")):
        return None
    return f


def price_or_none(value: Any) -> Optional[float]:
    """A tradable price lies strictly inside (0, 1); venues use 0 / 1 to mean "no quote"."""
    f = to_float(value)
    if f is None or f <= 0.0 or f >= 1.0:
        return None
    return round(f, 6)


def jdump(obj: Any) -> str:
    return json.dumps(obj, separators=(",", ":"), sort_keys=True, ensure_ascii=False)


def jload(text: Any, default: Any = None) -> Any:
    if text is None:
        return default
    if isinstance(text, (list, dict)):
        return text
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return default


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()
