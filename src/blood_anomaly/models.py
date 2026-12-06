"""Unsupervised novelty-detection models and clearly separated supervised reference baselines."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.svm import OneClassSVM

from .config import FEATURES
from .preprocessing import make_preprocessing_steps


class PCAReconstructionDetector(BaseEstimator):
    """Simple linear baseline: PCA reconstruction error trained on healthy donors only.

    Samples that deviate from the low-dimensional healthy biochemical subspace
    produce larger mean squared reconstruction errors.
    """

    def __init__(self, n_components: int = 5) -> None:
        self.n_components = n_components

    def fit(self, X: np.ndarray, y: np.ndarray | None = None) -> "PCAReconstructionDetector":
        n_features = X.shape[1]
        effective_components = min(int(self.n_components), max(1, n_features - 1))
        self.pca_ = PCA(n_components=effective_components, svd_solver="full")
        self.pca_.fit(X)
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        """Follow sklearn outlier convention: HIGHER = more normal, LOWER = more anomalous."""
        projected = self.pca_.transform(X)
        reconstructed = self.pca_.inverse_transform(projected)
        mse = np.mean((X - reconstructed) ** 2, axis=1)
        return -mse

    def score_samples(self, X: np.ndarray) -> np.ndarray:
        return self.decision_function(X)


def build_unsupervised_pipeline(
    model_name: str,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Build a leak-free unsupervised novelty-detection Pipeline (fit on healthy data only)."""
    cfg = dict(params or {})

    if model_name == "isolation_forest":
        estimator: Any = IsolationForest(
            n_estimators=int(cfg.get("n_estimators", 200)),
            max_samples=cfg.get("max_samples", "auto"),
            max_features=float(cfg.get("max_features", 1.0)),
            contamination="auto",
            random_state=random_state,
        )
    elif model_name == "lof_novelty":
        estimator = LocalOutlierFactor(
            n_neighbors=int(cfg.get("n_neighbors", 20)),
            metric=str(cfg.get("metric", "euclidean")),
            novelty=True,
            contamination="auto",
        )
    elif model_name == "one_class_svm":
        estimator = OneClassSVM(
            kernel="rbf",
            nu=float(cfg.get("nu", 0.05)),
            gamma=cfg.get("gamma", "scale"),
        )
    elif model_name == "pca_reconstruction":
        estimator = PCAReconstructionDetector(
            n_components=int(cfg.get("n_components", 5)),
        )
    else:
        raise ValueError(f"Unknown unsupervised model_name: {model_name!r}")

    return Pipeline(steps=[*make_preprocessing_steps(), ("model", estimator)])


def build_supervised_pipeline(
    model_name: str,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> Pipeline:
    """Build a leak-free supervised reference baseline (fit on labeled healthy + diseased data).

    IMPORTANT: Supervised models use disease labels during training and therefore
    must ALWAYS be reported separately from unsupervised novelty detectors.
    """
    cfg = dict(params or {})

    if model_name == "logistic_regression":
        estimator: Any = LogisticRegression(
            C=float(cfg.get("C", 1.0)),
            class_weight="balanced",
            max_iter=1000,
            random_state=random_state,
        )
    elif model_name == "random_forest":
        estimator = RandomForestClassifier(
            n_estimators=int(cfg.get("n_estimators", 200)),
            max_depth=cfg.get("max_depth", 8),
            min_samples_leaf=int(cfg.get("min_samples_leaf", 2)),
            class_weight="balanced",
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unknown supervised model_name: {model_name!r}")

    return Pipeline(steps=[*make_preprocessing_steps(), ("model", estimator)])


def compute_anomaly_scores(
    pipeline: Pipeline,
    data: pd.DataFrame | np.ndarray,
    feature_names: list[str] | tuple[str, ...] = FEATURES,
    is_supervised: bool = False,
) -> np.ndarray:
    """Return standardized anomaly scores where HIGHER ALWAYS MEANS MORE ANOMALOUS.

    - Unsupervised models (IsolationForest, LOF novelty, OneClassSVM, PCA):
      ``-pipeline.decision_function(X)``
    - Supervised reference baselines (LogisticRegression, RandomForest):
      ``pipeline.predict_proba(X)[:, 1]``
    """
    X = data[list(feature_names)] if isinstance(data, pd.DataFrame) else data
    if is_supervised:
        scores = pipeline.predict_proba(X)[:, 1]
    else:
        scores = -pipeline.decision_function(X)
    return np.asarray(scores, dtype=float)
