"""Order-book normalisation and derived liquidity metrics (venue independent)."""
from __future__ import annotations

import json
import zlib
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .util import jdump, sha1, to_float

Level = Tuple[float, float]
EPS = 1e-9


def clean_levels(levels: Iterable[Any], descending: bool) -> List[Level]:
    """Accept ``[{"price":..,"size":..}]`` or ``[[price, size]]``; drop empty/invalid levels,
    merge duplicate prices and sort best-first (bids descending, asks ascending)."""
    agg: Dict[float, float] = {}
    for lv in levels or []:
        if isinstance(lv, dict):
            p, s = to_float(lv.get("price")), to_float(lv.get("size"))
        else:
            try:
                p, s = to_float(lv[0]), to_float(lv[1])
            except (IndexError, TypeError):
                continue
        if p is None or s is None or s <= 0:
            continue
        p = round(p, 6)
        agg[p] = round(agg.get(p, 0.0) + s, 4)
    return sorted(agg.items(), key=lambda x: x[0], reverse=descending)


def encode_levels(bids: List[Level], asks: List[Level]) -> bytes:
    """zlib-compressed compact JSON ``[[[price, size], ...bids best first], [...asks best first]]``."""
    return zlib.compress(jdump([[list(x) for x in bids], [list(x) for x in asks]]).encode("ascii"), 6)


def decode_levels(blob: Optional[bytes]) -> Tuple[List[List[float]], List[List[float]]]:
    """Inverse of :func:`encode_levels`: ``(bids, asks)`` as lists of ``[price, size]``."""
    if not blob:
        return [], []
    bids, asks = json.loads(zlib.decompress(blob).decode("ascii"))
    return bids, asks


def depth_within(levels: List[Level], window: float, is_bid: bool) -> float:
    if not levels:
        return 0.0
    best = levels[0][0]
    if is_bid:
        return round(sum(s for p, s in levels if p >= best - window - EPS), 4)
    return round(sum(s for p, s in levels if p <= best + window + EPS), 4)


def summarize(bids: Iterable[Any], asks: Iterable[Any]) -> Dict[str, Any]:
    """Return the normalised book plus the derived columns stored with every snapshot."""
    b, a = clean_levels(bids, True), clean_levels(asks, False)
    best_bid: Optional[float] = b[0][0] if b else None
    best_ask: Optional[float] = a[0][0] if a else None
    bd2, ad2 = depth_within(b, 0.02, True), depth_within(a, 0.02, False)
    bd5, ad5 = depth_within(b, 0.05, True), depth_within(a, 0.05, False)
    tot = bd5 + ad5
    blob = encode_levels(b, a)
    return {
        "bids": b, "asks": a, "levels": blob,
        "content_hash": sha1(jdump([b, a]))[:16],
        "best_bid": best_bid, "best_ask": best_ask,
        "bid_size": b[0][1] if b else None, "ask_size": a[0][1] if a else None,
        "bid_depth_2c": bd2, "ask_depth_2c": ad2, "bid_depth_5c": bd5, "ask_depth_5c": ad5,
        "imbalance_5c": round((bd5 - ad5) / tot, 6) if tot > 0 else None,
        "n_bids": len(b), "n_asks": len(a),
    }
