"""Retry / backoff / rate-limit behaviour of the collector HTTP client (no network)."""
import random
import threading

import pytest

from collect_fakes import FakeTransport, client, gz
from tennis_predictor.collect.http import HttpError, Shutdown, build_url, parse_retry_after


def sequence(*responses):
    it = iter(responses)
    return lambda *a: next(it)


def test_headers_and_gzip():
    t = FakeTransport()
    t.add("/x", lambda *a: gz({"ok": 1}))
    http = client(t, user_agent="tennis-research/1.0")
    assert http.get_json("https://h/x", {"a": 1, "b": None, "flag": True, "id": ["1", "2"]}) == {"ok": 1}
    method, url, headers, body = t.calls[0]
    assert url == "https://h/x?a=1&flag=true&id=1&id=2"
    assert headers["User-Agent"] == "tennis-research/1.0" and headers["Accept-Encoding"] == "gzip"
    assert http.bytes_in > 0 and http.n_requests == 1


def test_retries_429_and_honours_retry_after():
    t = FakeTransport()
    t.add("/x", sequence((429, {"retry-after": "7"}, {"error": "slow down"}), (503, {}, b"oops"), {"ok": True}))
    http = client(t, rng=random.Random(1))
    assert http.get_json("https://h/x") == {"ok": True}
    assert http.n_requests == 3 and http.n_retries == 2 and http.n_failures == 0
    waited = http.fake_clock.t - 1000.0
    assert waited >= 7.0            # Retry-After respected
    assert waited < 7.0 + 1.0 + 1.5 + 2 * 1.5 + 1   # plus bounded jittered backoff


def test_kalshi_style_ratelimit_reset_header_is_honoured():
    t = FakeTransport()
    t.add("/x", sequence((429, {"x-ratelimit-reset": "9.5", "x-ratelimit-remaining": "30"}, {"error": "x"}), {"ok": 1}))
    http = client(t, rng=random.Random(2))
    assert http.get_json("https://h/x") == {"ok": 1}
    assert http.fake_clock.t - 1000.0 >= 9.5


def test_backoff_grows_exponentially_with_jitter_and_cap():
    http = client(FakeTransport(), backoff_base_s=1.0, backoff_max_s=30.0, rng=random.Random(0))
    for attempt in range(8):
        d = http.backoff_delay(attempt)
        base = min(30.0, 2 ** attempt)
        assert 0.5 * base <= d <= 1.5 * base
    assert http.backoff_delay(0, retry_after=10_000) <= 901.0   # absurd Retry-After is capped
    assert len({round(http.backoff_delay(3), 6) for _ in range(5)}) > 1   # jitter


def test_client_errors_are_not_retried():
    t = FakeTransport()
    t.add("/x", (400, {}, {"error": "invalid cursor"}))
    http = client(t)
    with pytest.raises(HttpError) as e:
        http.get_json("https://h/x")
    assert e.value.status == 400 and http.n_requests == 1 and http.n_failures == 1


def test_gives_up_after_max_retries_on_network_errors():
    def boom(*a):
        raise TimeoutError("timed out")

    http = client(boom, max_retries=3)
    with pytest.raises(TimeoutError):
        http.get_json("https://h/x")
    assert http.n_requests == 4 and http.n_failures == 1


def test_rate_limit_spacing():
    t = FakeTransport()
    t.add("/x", {"ok": 1})
    http = client(t, rps=4.0)
    for _ in range(9):
        http.get_json("https://h/x")
    assert http.fake_clock.t - 1000.0 >= 8 * 0.25 - 1e-6   # 9 requests need at least 2 s at 4 req/s


def test_stop_event_aborts_waiting():
    stop = threading.Event()
    t = FakeTransport()
    t.add("/x", (500, {}, b""))
    http = client(t, stop_event=stop)
    stop.set()
    with pytest.raises(Shutdown):
        http.get_json("https://h/x")
    assert http.n_requests <= 1


def test_helpers():
    assert parse_retry_after("12") == 12.0 and parse_retry_after(None) is None and parse_retry_after("soon") is None
    assert parse_retry_after("Wed, 09 Dec 2026 12:00:30 GMT", now=1796817600.0) == pytest.approx(30.0)
    assert build_url("https://h/x?a=1", [("id", "1"), ("id", "2")]) == "https://h/x?a=1&id=1&id=2"
