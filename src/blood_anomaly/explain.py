"""Technical model-behavior explainability (XAI) for unsupervised anomaly detection.

IMPORTANT:
    All attributions produced by this module describe mathematical sensitivity of
    the anomaly scoring model relative to the healthy blood-donor training
    distribution. They do NOT imply disease causality or clinical diagnosis.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import Pipeline

from .config import BIOCHEMICAL_FEATURES, FEATURES, NON_DIAGNOSTIC_DISCLAIMER
from .models import compute_anomaly_scores

XAI_METHODOLOGY_NOTE = (
    "Technical attribution only: quantifies how much each input feature shifts the "
    "model's mathematical anomaly score relative to healthy-donor training reference "
    "statistics. This is NOT a clinical finding or disease-causality statement."
)


def compute_healthy_reference_stats(
    healthy_train_df: pd.DataFrame,
    feature_names: Sequence[str] = FEATURES,
) -> dict[str, dict[str, float]]:
    """Compute reference summary stats strictly on the healthy training split."""
    stats_out: dict[str, dict[str, float]] = {}
    for feat in feature_names:
        col = pd.to_numeric(healthy_train_df[feat], errors="coerce").dropna()
        median = float(col.median()) if not col.empty else 0.0
        mean = float(col.mean()) if not col.empty else 0.0
        std = float(col.std(ddof=1)) if len(col) > 1 else 1.0
        if std <= 1e-12:
            std = 1.0
        q25 = float(col.quantile(0.25)) if not col.empty else median
        q75 = float(col.quantile(0.75)) if not col.empty else median
        stats_out[feat] = {
            "median": round(median, 6),
            "mean": round(mean, 6),
            "std": round(std, 6),
            "q25": round(q25, 6),
            "q75": round(q75, 6),
        }
    return stats_out


def compute_global_permutation_importance(
    fold_bundles: list[tuple[Pipeline, pd.DataFrame, np.ndarray]],
    feature_names: Sequence[str] = FEATURES,
    n_repeats: int = 10,
    random_state: int = 42,
) -> dict[str, Any]:
    """Compute out-of-fold permutation importance on outer-test folds (zero training leakage).

    For each feature j, randomly permutes feature j in each outer-test fold and
    records the drop in PR-AUC and ROC-AUC relative to the unpermuted baseline.
    """
    feat_list = list(feature_names)
    rng = np.random.default_rng(random_state)

    pr_drops: dict[str, list[float]] = {f: [] for f in feat_list}
    roc_drops: dict[str, list[float]] = {f: [] for f in feat_list}

    for pipe, test_df, y_test in fold_bundles:
        base_scores = compute_anomaly_scores(pipe, test_df, feature_names=feat_list, is_supervised=False)
        base_pr = float(average_precision_score(y_test, base_scores))
        base_roc = float(roc_auc_score(y_test, base_scores))

        for feat in feat_list:
            for _ in range(n_repeats):
                permuted = test_df[feat_list].copy()
                permuted[feat] = rng.permutation(permuted[feat].to_numpy())
                perm_scores = compute_anomaly_scores(
                    pipe, permuted, feature_names=feat_list, is_supervised=False
                )
                pr_drops[feat].append(base_pr - float(average_precision_score(y_test, perm_scores)))
                roc_drops[feat].append(base_roc - float(roc_auc_score(y_test, perm_scores)))

    ranked: list[dict[str, Any]] = []
    for feat in feat_list:
        pr_arr = np.asarray(pr_drops[feat], dtype=float)
        roc_arr = np.asarray(roc_drops[feat], dtype=float)
        ranked.append(
            {
                "feature": feat,
                "pr_auc_drop_mean": round(float(np.mean(pr_arr)), 5),
                "pr_auc_drop_std": round(float(np.std(pr_arr, ddof=1)), 5) if len(pr_arr) > 1 else 0.0,
                "roc_auc_drop_mean": round(float(np.mean(roc_arr)), 5),
                "roc_auc_drop_std": round(float(np.std(roc_arr, ddof=1)), 5) if len(roc_arr) > 1 else 0.0,
            }
        )

    ranked.sort(key=lambda item: item["pr_auc_drop_mean"], reverse=True)
    return {
        "method": "outer_test_permutation_importance",
        "n_folds": len(fold_bundles),
        "n_repeats_per_fold": int(n_repeats),
        "features_ranked": ranked,
        "methodology_note": XAI_METHODOLOGY_NOTE,
    }


def explain_single_sample(
    pipeline: Pipeline,
    sample_df: pd.DataFrame,
    threshold: float,
    healthy_reference_stats: dict[str, dict[str, float]],
    feature_names: Sequence[str] = FEATURES,
    top_k: int = 5,
) -> dict[str, Any]:
    """Compute Leave-One-Feature-Out (LOFO) technical score attribution for one validated row.

    For each feature j, replaces x_j with the healthy-training reference median and
    computes:
        delta_score_j = score(x) - score(x with x_j replaced by healthy median)
    A positive ``delta_score`` means the observed value of feature j increased the
    model's anomaly score relative to a typical healthy blood-donor value.
    """
    if len(sample_df) != 1:
        raise ValueError(f"explain_single_sample expects exactly 1 row, got {len(sample_df)}.")

    feat_list = list(feature_names)
    row_df = sample_df[feat_list].reset_index(drop=True).astype(float)
    base_score = float(
        compute_anomaly_scores(pipeline, row_df, feature_names=feat_list, is_supervised=False)[0]
    )
    margin = base_score - float(threshold)
    flagged = bool(base_score >= threshold)

    contributions: list[dict[str, Any]] = []
    for feat in feat_list:
        raw_val = row_df.loc[0, feat]
        was_missing = bool(pd.isna(raw_val))
        ref = healthy_reference_stats[feat]
        ref_median = float(ref["median"])
        ref_mean = float(ref["mean"])
        ref_std = float(ref["std"])

        effective_val = ref_median if was_missing else float(raw_val)
        perturbed = row_df.copy()
        perturbed.loc[0, feat] = ref_median
        perturbed_score = float(
            compute_anomaly_scores(pipeline, perturbed, feature_names=feat_list, is_supervised=False)[0]
        )
        delta_score = base_score - perturbed_score

        z_score = (
            round((effective_val - ref_mean) / ref_std, 3)
            if feat in BIOCHEMICAL_FEATURES
            else None
        )
        direction = "imputed_at_healthy_median"
        if not was_missing and feat in BIOCHEMICAL_FEATURES:
            if effective_val > ref["q75"]:
                direction = "above_healthy_iqr"
            elif effective_val < ref["q25"]:
                direction = "below_healthy_iqr"
            else:
                direction = "within_healthy_iqr"
        elif feat == "Sex":
            direction = "categorical_indicator"

        contributions.append(
            {
                "feature": feat,
                "observed_value": None if was_missing else round(effective_val, 4),
                "was_missing": was_missing,
                "healthy_reference_median": round(ref_median, 4),
                "z_score_vs_healthy_train": z_score,
                "lofo_score_delta": round(delta_score, 6),
                "relative_position": direction,
            }
        )

    contributions.sort(key=lambda item: item["lofo_score_delta"], reverse=True)
    top_contributors = contributions[:top_k]

    positive_drivers = [c for c in top_contributors if c["lofo_score_delta"] > 0]
    if flagged and positive_drivers:
        driver_text = ", ".join(
            f"{c['feature']} (delta=+{c['lofo_score_delta']:.4f}, z={c['z_score_vs_healthy_train']})"
            if c["z_score_vs_healthy_train"] is not None
            else f"{c['feature']} (delta=+{c['lofo_score_delta']:.4f})"
            for c in positive_drivers[:3]
        )
        technical_summary = (
            f"Sample exceeded the calibrated anomaly threshold ({base_score:.4f} >= {threshold:.4f}; "
            f"margin=+{margin:.4f}). Largest positive mathematical score shifts relative to "
            f"healthy-donor medians: {driver_text}."
        )
    elif flagged:
        technical_summary = (
            f"Sample exceeded the calibrated anomaly threshold ({base_score:.4f} >= {threshold:.4f}) "
            "due to combined multi-feature deviation rather than a single isolated feature."
        )
    else:
        technical_summary = (
            f"Sample remained below the calibrated anomaly threshold ({base_score:.4f} < "
            f"{threshold:.4f}; margin={margin:.4f}), consistent with the healthy-donor reference distribution."
        )

    return {
        "method": "leave_one_feature_out_and_healthy_zscore",
        "anomaly_score": round(base_score, 6),
        "threshold": round(float(threshold), 6),
        "score_margin": round(margin, 6),
        "is_anomaly": flagged,
        "top_contributors": top_contributors,
        "all_contributions": contributions,
        "technical_summary": technical_summary,
        "methodology_note": XAI_METHODOLOGY_NOTE,
        "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }
