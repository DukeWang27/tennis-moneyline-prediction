"""Polite HTTP client: per-venue rate limit, retries with exponential backoff + jitter.

The network call itself is a replaceable ``transport`` callable so tests run offline.
"""
from __future__ import annotations

import email.utils
import gzip
import json
import random
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any, Callable, Dict, Iterable, Optional, Tuple, Union

Params = Union[Dict[str, Any], Iterable[Tuple[str, Any]], None]
Transport = Callable[[str, str, Dict[str, str], Optional[bytes], float], Tuple[int, Dict[str, str], bytes]]

RETRY_STATUS = {408, 425, 429, 500, 502, 503, 504, 520, 521, 522, 523, 524}


class HttpError(Exception):
    def __init__(self, status: int, url: str, body: str = ""):
        super().__init__(f"HTTP {status} for {url}: {body[:200]}")
        self.status, self.url, self.body = status, url, body


class Shutdown(Exception):
    """Raised when a stop was requested while waiting; unwinds the current task cleanly."""


def urllib_transport(method: str, url: str, headers: Dict[str, str], body: Optional[bytes], timeout: float):
    req = urllib.request.Request(url, data=body, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
    except urllib.error.HTTPError as e:
        try:
            data = e.read()
        except Exception:
            data = b""
        return e.code, {k.lower(): v for k, v in (e.headers or {}).items()}, data


def build_url(url: str, params: Params) -> str:
    if not params:
        return url
    items = list(params.items()) if isinstance(params, dict) else list(params)
    flat = []
    for k, v in items:
        if v is None:
            continue
        if isinstance(v, bool):
            v = "true" if v else "false"
        if isinstance(v, (list, tuple)):
            flat.extend((k, x) for x in v)
        else:
            flat.append((k, v))
    return url + ("&" if "?" in url else "?") + urllib.parse.urlencode(flat)


def parse_retry_after(value: Optional[str], now: Optional[float] = None) -> Optional[float]:
    if not value:
        return None
    value = value.strip()
    try:
        return max(0.0, float(value))
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(value)
        return max(0.0, dt.timestamp() - (now if now is not None else time.time()))
    except (TypeError, ValueError):
        return None


class HttpClient:
    def __init__(self, name: str, requests_per_second: float = 2.0, max_retries: int = 6,
                 backoff_base_s: float = 1.0, backoff_max_s: float = 120.0, timeout_s: float = 30.0,
                 user_agent: str = "tennis-research/1.0", transport: Optional[Transport] = None,
                 sleep: Callable[[float], None] = time.sleep, clock: Callable[[], float] = time.monotonic,
                 stop_event: Optional[threading.Event] = None, rng: Optional[random.Random] = None):
        self.name = name
        self.min_interval = 1.0 / max(requests_per_second, 1e-6)
        self.max_retries = max_retries
        self.backoff_base_s, self.backoff_max_s, self.timeout_s = backoff_base_s, backoff_max_s, timeout_s
        self.headers = {"User-Agent": user_agent, "Accept": "application/json", "Accept-Encoding": "gzip"}
        self.transport = transport or urllib_transport
        self._sleep, self._clock = sleep, clock
        self.stop_event = stop_event
        self._rng = rng or random.Random()
        self._next_ok = 0.0
        self.n_requests = self.n_retries = self.n_failures = self.bytes_in = 0

    # -- helpers -------------------------------------------------------------------------
    def counters(self) -> Dict[str, int]:
        return {"requests": self.n_requests, "retries": self.n_retries,
                "failures": self.n_failures, "bytes": self.bytes_in}

    def wait(self, seconds: float) -> None:
        """Sleep in small slices so SIGTERM is honoured within about a second."""
        end = self._clock() + seconds
        while True:
            if self.stop_event is not None and self.stop_event.is_set():
                raise Shutdown()
            left = end - self._clock()
            if left <= 0:
                return
            self._sleep(min(left, 0.5))

    def _throttle(self) -> None:
        now = self._clock()
        if now < self._next_ok:
            self.wait(self._next_ok - now)
        self._next_ok = max(self._clock(), self._next_ok) + self.min_interval

    def backoff_delay(self, attempt: int, retry_after: Optional[float] = None) -> float:
        base = min(self.backoff_max_s, self.backoff_base_s * (2 ** attempt))
        delay = base * self._rng.uniform(0.5, 1.5)
        if retry_after is not None:  # the server's request wins, plus a little jitter, capped at 15 min
            delay = max(delay, min(retry_after, 900.0) + self._rng.uniform(0.0, 1.0))
        return delay

    # -- requests ------------------------------------------------------------------------
    def get_json(self, url: str, params: Params = None) -> Any:
        return self._request("GET", build_url(url, params), None)

    def post_json(self, url: str, payload: Any, params: Params = None) -> Any:
        return self._request("POST", build_url(url, params), json.dumps(payload).encode("utf-8"))

    def _request(self, method: str, url: str, body: Optional[bytes]) -> Any:
        headers = dict(self.headers)
        if body is not None:
            headers["Content-Type"] = "application/json"
        last: Exception = RuntimeError("no attempt made")
        for attempt in range(self.max_retries + 1):
            self._throttle()
            self.n_requests += 1
            retry_after = None
            try:
                status, rh, data = self.transport(method, url, headers, body, self.timeout_s)
                self.bytes_in += len(data)
                if (rh.get("content-encoding") or "").lower() == "gzip" and data[:2] == b"\x1f\x8b":
                    data = gzip.decompress(data)
                if 200 <= status < 300:
                    return json.loads(data.decode("utf-8")) if data else None
                text = data[:500].decode("utf-8", "replace")
                last = HttpError(status, url, text)
                if status not in RETRY_STATUS:
                    self.n_failures += 1
                    raise last
                # Kalshi sends no Retry-After, only "x-ratelimit-reset: <seconds>"
                retry_after = parse_retry_after(rh.get("retry-after"))
                if retry_after is None and status == 429:
                    retry_after = parse_retry_after(rh.get("x-ratelimit-reset"))
            except HttpError:
                if last.status not in RETRY_STATUS:  # type: ignore[attr-defined]
                    raise
            except Shutdown:
                raise
            except (OSError, ValueError, EOFError) as e:  # URLError/timeouts/resets/bad gzip/bad JSON
                last = e
            if attempt >= self.max_retries:
                break
            self.n_retries += 1
            self.wait(self.backoff_delay(attempt, retry_after))
        self.n_failures += 1
        raise last
