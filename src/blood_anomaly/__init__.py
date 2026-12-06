"""Blood Test Anomaly Detection — Modular Research & Inference Package.

NON-DIAGNOSTIC DISCLAIMER:
    This software is strictly for educational and machine-learning research
    purposes. It is NOT a medical device, clinical decision-support tool, or
    diagnostic system, and must NOT be used to diagnose, treat, cure, or
    prevent any disease.
"""

from __future__ import annotations

__version__ = "2.0.0"

from .config import (
    ARTIFACT_SCHEMA_VERSION,
    BIOCHEMICAL_FEATURES,
    DISEASED_CATEGORIES,
    FEATURES,
    HEALTHY_CATEGORY,
    NON_DIAGNOSTIC_DISCLAIMER,
    SEX_MAP,
    SUSPECT_CATEGORY,
)

__all__ = [
    "__version__",
    "ARTIFACT_SCHEMA_VERSION",
    "BIOCHEMICAL_FEATURES",
    "DISEASED_CATEGORIES",
    "FEATURES",
    "HEALTHY_CATEGORY",
    "NON_DIAGNOSTIC_DISCLAIMER",
    "SEX_MAP",
    "SUSPECT_CATEGORY",
]
