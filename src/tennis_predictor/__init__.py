"""Tennis moneyline prediction package.

Top-level names are imported lazily so that self-contained subpackages (for example
``tennis_predictor.deep``) can be used even when optional legacy modules are missing.
"""

__all__ = ["AppConfig", "TennisPredictionSystem"]
__version__ = "0.3.0"


def __getattr__(name):
    if name == "AppConfig":
        from .config import AppConfig

        return AppConfig
    if name == "TennisPredictionSystem":
        from .pipeline import TennisPredictionSystem

        return TennisPredictionSystem
    raise AttributeError(name)
