"""Market-data collection for prediction-market venues (Polymarket, Kalshi).

Self-contained: depends only on the standard library and PyYAML (pandas/pyarrow are
optional and only used by ``export --format parquet``).  Public read-only endpoints only.

    python -m tennis_predictor.collect run --config configs/collect.yaml

See ``docs/COLLECTOR.md``.
"""

__all__ = ["SCHEMA_VERSION"]

from .db import SCHEMA_VERSION  # noqa: E402
