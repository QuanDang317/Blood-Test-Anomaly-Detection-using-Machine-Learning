"""Central configuration, schema constants, and evaluation hyperparameters."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

ARTIFACT_SCHEMA_VERSION = "2.0.0"

NON_DIAGNOSTIC_DISCLAIMER = (
    "NON-DIAGNOSTIC RESEARCH TOOL ONLY: This software detects statistical "
    "deviations relative to a small healthy blood-donor cohort (UCI HCV dataset, "
    "n=615). It is NOT a medical device, has NO external clinical validation, "
    "and must NOT be used for clinical diagnosis, triage, or treatment decisions."
)

HEALTHY_CATEGORY = "0=Blood Donor"
SUSPECT_CATEGORY = "0s=suspect Blood Donor"
DISEASED_CATEGORIES = ("1=Hepatitis", "2=Fibrosis", "3=Cirrhosis")

# Exact 10 serum biochemical markers in data.csv.
BIOCHEMICAL_FEATURES: tuple[str, ...] = (
    "ALB",
    "ALP",
    "ALT",
    "AST",
    "BIL",
    "CHE",
    "CHOL",
    "CREA",
    "GGT",
    "PROT",
)

# Exact 11 model input features (preserving baseline schema; Age is excluded from
# unsupervised model inputs to avoid exploiting donor age-eligibility bias where
# all 533 healthy donors are aged >= 32 while 7 diseased patients are aged 19-31).
FEATURES: list[str] = [*BIOCHEMICAL_FEATURES, "Sex"]
FEATURES_WITH_AGE: list[str] = [*BIOCHEMICAL_FEATURES, "Sex", "Age"]

SEX_MAP: dict[str, int] = {"m": 1, "f": 0}
SEX_NUMERIC_VALID: set[int] = {0, 1}

# Reasonable broad physiological/numerical sanity bounds for input validation
# (rejects negative lab concentrations and extreme numeric corruption, while
# remaining wide enough not to reject severe pathological values).
FEATURE_BOUNDS: dict[str, tuple[float, float]] = {
    "ALB": (0.0, 200.0),
    "ALP": (0.0, 5000.0),
    "ALT": (0.0, 10000.0),
    "AST": (0.0, 10000.0),
    "BIL": (0.0, 1000.0),
    "CHE": (0.0, 100.0),
    "CHOL": (0.0, 50.0),
    "CREA": (0.0, 5000.0),
    "GGT": (0.0, 5000.0),
    "PROT": (0.0, 200.0),
}

# Inference safety limits
MAX_MISSING_BIOCHEMICAL_FEATURES = 3
MAX_BATCH_SIZE = 100
MAX_API_PAYLOAD_BYTES = 128 * 1024  # 128 KiB

# Low-sample-size warning threshold for subgroup evaluations
MIN_SUBGROUP_POSITIVES_RELIABLE = 30


@dataclass(frozen=True)
class EvaluationConfig:
    """Configuration for Repeated Stratified Nested Cross-Validation."""

    n_outer_splits: int = 5
    n_repeats: int = 3
    n_inner_splits: int = 3
    calibration_healthy_fraction: float = 0.25
    random_state: int = 42
    max_fpr_constraint: float = 0.10
    parsimony_tolerance_pr_auc: float = 0.015
    permutation_repeats: int = 10
    n_bootstrap: int = 500
    sensitivity_seeds: tuple[int, ...] = (42, 7, 123, 2024, 999)
    missingness_rates: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20)
    noise_levels: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20, 0.50)
    feature_names: tuple[str, ...] = field(default_factory=lambda: tuple(FEATURES))
    unsupervised_grids: dict[str, list[dict[str, Any]]] | None = None
    supervised_grids: dict[str, list[dict[str, Any]]] | None = None


# Compact, disciplined hyperparameter grids tuned strictly inside inner CV.
UNSUPERVISED_PARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "pca_reconstruction": [
        {"n_components": 3},
        {"n_components": 5},
        {"n_components": 7},
    ],
    "isolation_forest": [
        {"n_estimators": 100, "max_samples": "auto", "max_features": 1.0},
        {"n_estimators": 100, "max_samples": 128, "max_features": 0.8},
    ],
    "lof_novelty": [
        {"n_neighbors": 15, "metric": "euclidean"},
        {"n_neighbors": 25, "metric": "euclidean"},
        {"n_neighbors": 35, "metric": "manhattan"},
    ],
    "one_class_svm": [
        {"nu": 0.05, "gamma": "scale"},
        {"nu": 0.10, "gamma": "scale"},
        {"nu": 0.05, "gamma": 0.05},
        {"nu": 0.10, "gamma": 0.05},
    ],
}

# Parsimony ranking: lower index = simpler, more interpretable/transparent model.
UNSUPERVISED_SIMPLICITY_ORDER: tuple[str, ...] = (
    "pca_reconstruction",
    "isolation_forest",
    "one_class_svm",
    "lof_novelty",
)

SUPERVISED_PARAM_GRIDS: dict[str, list[dict[str, Any]]] = {
    "logistic_regression": [
        {"C": 0.1},
        {"C": 1.0},
        {"C": 5.0},
    ],
    "random_forest": [
        {"n_estimators": 60, "max_depth": 4, "min_samples_leaf": 3},
        {"n_estimators": 60, "max_depth": None, "min_samples_leaf": 2},
    ],
}
