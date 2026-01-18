"""Vision AI package."""

from __future__ import annotations

from .models import Detection, Track, Zone
from .rules.engine import RuleEngine, RuleEngineConfig, evaluate

__all__ = [
    "__version__",
    "Detection",
    "Track",
    "Zone",
    "RuleEngine",
    "RuleEngineConfig",
    "evaluate",
]

__version__ = "0.1.0"
