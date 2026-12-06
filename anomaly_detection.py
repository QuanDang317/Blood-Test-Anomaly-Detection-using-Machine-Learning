"""Backwards-compatible entrypoint & legacy holdout facade for Blood Test Anomaly Detection.

MEDICAL / NON-DIAGNOSTIC DISCLAIMER:
    This software is for educational and exploratory research purposes only.
    It is NOT a medical device, clinical decision-support system, or diagnostic
    tool, and must NOT be used to diagnose, treat, cure, or prevent any disease.

Note:
    Modular ML components live under ``src/blood_anomaly/``.
    Run the upgraded Repeated Stratified Nested CV benchmark and CLI via:
        python -m blood_anomaly.cli benchmark
    This file preserves the baseline ``56ac0ea`` single-holdout interface and
    all 5 baseline regression tests.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Allow running directly without editable pip install
_SRC_DIR = Path(__file__).resolve().parent / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.pipeline import Pipeline

from blood_anomaly.config import (
    DISEASED_CATEGORIES,
    FEATURES,
    HEALTHY_CATEGORY,
    SEX_MAP,
    SUSPECT_CATEGORY,
)
from blood_anomaly.evaluation import calibrate_threshold, evaluate_predictions
from blood_anomaly.models import build_unsupervised_pipeline, compute_anomaly_scores as _compute_scores
from blood_anomaly.preprocessing import (
    DatasetSplits,
    load_and_prepare_dataframe,
    split_dataset,
)

__all__ = [
    "HEALTHY_CATEGORY",
    "SUSPECT_CATEGORY",
    "DISEASED_CATEGORIES",
    "FEATURES",
    "SEX_MAP",
    "DatasetSplits",
    "load_and_prepare_dataframe",
    "split_dataset",
    "build_pipeline",
    "compute_anomaly_scores",
    "calibrate_threshold",
    "predict_iforest_labels",
    "ordered_label_counts",
    "evaluate_predictions",
    "generate_charts",
    "run_pipeline",
]


def build_pipeline(random_state: int = 42, n_estimators: int = 200) -> Pipeline:
    """Build a leak-free IsolationForest Pipeline fit exclusively on healthy training samples."""
    return build_unsupervised_pipeline(
        "isolation_forest",
        params={"n_estimators": n_estimators},
        random_state=random_state,
    )


def compute_anomaly_scores(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Return anomaly scores where larger values indicate stronger anomaly signals."""
    return _compute_scores(pipeline, df, feature_names=FEATURES, is_supervised=False)


def predict_iforest_labels(scores: np.ndarray, threshold: float) -> pd.Series:
    """Map anomaly scores to IsolationForest label convention (-1=Anomaly, 1=Normal)."""
    labels = np.where(scores >= threshold, -1, 1)
    return pd.Series(labels, dtype=int)


def ordered_label_counts(pred_labels: pd.Series) -> pd.Series:
    """Return prediction counts strictly ordered as [-1 (Anomaly), 1 (Normal)]."""
    return pred_labels.value_counts().reindex([-1, 1], fill_value=0)


def _combine_eval_frame(
    healthy_df: pd.DataFrame,
    diseased_df: pd.DataFrame,
) -> tuple[pd.DataFrame, np.ndarray]:
    eval_df = pd.concat([healthy_df, diseased_df], ignore_index=True)
    y_true = np.r_[
        np.zeros(len(healthy_df), dtype=int),
        np.ones(len(diseased_df), dtype=int),
    ]
    return eval_df, y_true


def generate_charts(
    y_test: np.ndarray,
    test_scores: np.ndarray,
    pred_labels: pd.Series,
    threshold: float,
    test_metrics: dict[str, Any],
    output_dir: str | Path,
) -> list[Path]:
    """Generate baseline single-holdout headless English charts in output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    counts = ordered_label_counts(pred_labels)
    total = int(counts.sum())
    fig, ax = plt.subplots(figsize=(7, 4.6), dpi=200)
    bar_labels = ["Anomaly (-1)", "Normal (1)"]
    bar_colors = ["#d62728", "#2ca02c"]
    bar_values = [int(counts.loc[-1]), int(counts.loc[1])]
    bars = ax.bar(bar_labels, bar_values, color=bar_colors, width=0.52, edgecolor="#222222", linewidth=0.6)
    for bar, val in zip(bars, bar_values):
        pct = (val / total * 100.0) if total > 0 else 0.0
        ax.text(
            bar.get_x() + bar.get_width() / 2.0,
            val + max(total * 0.02, 1.0),
            f"{val} ({pct:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=10,
            fontweight="bold",
        )
    ax.set_ylim(0, max(bar_values) * 1.18 if bar_values else 1)
    ax.set_ylabel("Number of Samples (count)", fontsize=10)
    ax.set_title(
        f"Held-Out Test Predictions at Calibrated Threshold (n={total})\n"
        f"True Mix: {test_metrics['support_abnormal']} Confirmed Disease, "
        f"{test_metrics['support_normal']} Healthy Donors",
        fontsize=11,
        pad=10,
    )
    ax.grid(axis="y", linestyle="--", alpha=0.45)
    ax.set_axisbelow(True)
    fig.tight_layout()
    counts_path = out_dir / "anomaly_vs_normal_counts.png"
    fig.savefig(counts_path, dpi=200)
    plt.close(fig)
    generated.append(counts_path)

    fpr_arr, tpr_arr, _ = roc_curve(y_test, test_scores)
    prec_arr, rec_arr, _ = precision_recall_curve(y_test, test_scores)
    prevalence = float(y_test.mean())

    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 4.6), dpi=200)
    ax_roc.plot(fpr_arr, tpr_arr, color="#1f77b4", lw=2.2, label=f"Isolation Forest (ROC-AUC = {test_metrics['roc_auc']:.3f})")
    ax_roc.plot([0, 1], [0, 1], color="#7f7f7f", lw=1.2, linestyle="--", label="Random Baseline (AUC = 0.500)")
    ax_roc.scatter(
        [test_metrics["fpr"]],
        [test_metrics["recall"]],
        color="#d62728",
        s=55,
        zorder=5,
        label=f"Calibrated Threshold ({threshold:.4f})",
    )
    ax_roc.set_xlabel("False Positive Rate (1 - Specificity)")
    ax_roc.set_ylabel("True Positive Rate (Recall)")
    ax_roc.set_title("ROC Curve (Held-Out Test)")
    ax_roc.set_xlim(-0.02, 1.02)
    ax_roc.set_ylim(-0.02, 1.04)
    ax_roc.grid(True, linestyle="--", alpha=0.45)
    ax_roc.legend(loc="lower right", fontsize=8.5)

    ax_pr.plot(rec_arr, prec_arr, color="#2ca02c", lw=2.2, label=f"Isolation Forest (PR-AUC = {test_metrics['pr_auc']:.3f})")
    ax_pr.axhline(prevalence, color="#7f7f7f", lw=1.2, linestyle="--", label=f"Positive Prevalence ({prevalence:.3f})")
    ax_pr.scatter(
        [test_metrics["recall"]],
        [test_metrics["precision"]],
        color="#d62728",
        s=55,
        zorder=5,
        label=f"Operating Point (F1 = {test_metrics['f1']:.3f})",
    )
    ax_pr.set_xlabel("Recall (Sensitivity)")
    ax_pr.set_ylabel("Precision (Positive Predictive Value)")
    ax_pr.set_title("Precision-Recall Curve (Held-Out Test)")
    ax_pr.set_xlim(-0.02, 1.02)
    ax_pr.set_ylim(-0.02, 1.05)
    ax_pr.grid(True, linestyle="--", alpha=0.45)
    ax_pr.legend(loc="lower left", fontsize=8.5)

    fig.suptitle("Held-Out Discrimination Performance (Zero Training Leakage)", fontsize=12, y=1.01)
    fig.tight_layout()
    curves_path = out_dir / "roc_pr_curves.png"
    fig.savefig(curves_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    generated.append(curves_path)

    healthy_scores = test_scores[y_test == 0]
    diseased_scores = test_scores[y_test == 1]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
    bins = np.linspace(float(test_scores.min()) - 0.01, float(test_scores.max()) + 0.01, 28)
    ax.hist(healthy_scores, bins=bins, alpha=0.68, color="#2ca02c", edgecolor="#1b5e20", label=f"Healthy Donors (n={len(healthy_scores)})")
    ax.hist(diseased_scores, bins=bins, alpha=0.72, color="#d62728", edgecolor="#7f0000", label=f"Confirmed Liver Disease (n={len(diseased_scores)})")
    ax.axvline(threshold, color="#111111", linestyle="--", linewidth=2.0, label=f"Calibrated Threshold = {threshold:.4f}")
    ax.set_xlabel("Anomaly Score (-IsolationForest.decision_function; higher = more anomalous)")
    ax.set_ylabel("Number of Samples (count)")
    ax.set_title("Held-Out Anomaly Score Distribution vs. Validation-Calibrated Threshold")
    ax.grid(True, linestyle="--", alpha=0.45)
    ax.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    dist_path = out_dir / "score_distribution_and_threshold.png"
    fig.savefig(dist_path, dpi=200)
    plt.close(fig)
    generated.append(dist_path)

    return generated


def run_pipeline(
    data_path: str | Path = "data.csv",
    output_dir: str | Path = "images",
    random_state: int = 42,
    n_estimators: int = 200,
    model_out: str | Path | None = None,
    metrics_out: str | Path | None = None,
) -> dict[str, Any]:
    """Legacy single-holdout pipeline (baseline 56ac0ea). Use blood_anomaly.cli for Nested CV."""
    df = load_and_prepare_dataframe(data_path)
    splits = split_dataset(df, random_state=random_state)

    pipeline = build_pipeline(random_state=random_state, n_estimators=n_estimators)
    pipeline.fit(splits.train_healthy[FEATURES])

    val_df, y_val = _combine_eval_frame(splits.val_healthy, splits.val_diseased)
    val_scores = compute_anomaly_scores(pipeline, val_df)
    threshold = calibrate_threshold(y_val, val_scores)
    val_metrics = evaluate_predictions(y_val, val_scores, threshold)

    test_df, y_test = _combine_eval_frame(splits.test_healthy, splits.test_diseased)
    test_scores = compute_anomaly_scores(pipeline, test_df)
    test_metrics = evaluate_predictions(y_test, test_scores, threshold)
    test_pred_labels = predict_iforest_labels(test_scores, threshold)

    suspect_summary: dict[str, Any] = {"count": int(len(splits.suspect)), "flagged": 0, "scores": []}
    if not splits.suspect.empty:
        suspect_scores = compute_anomaly_scores(pipeline, splits.suspect)
        suspect_summary = {
            "count": int(len(splits.suspect)),
            "flagged": int((suspect_scores >= threshold).sum()),
            "scores": [round(float(s), 4) for s in suspect_scores],
        }

    chart_paths = generate_charts(
        y_test=y_test,
        test_scores=test_scores,
        pred_labels=test_pred_labels,
        threshold=threshold,
        test_metrics=test_metrics,
        output_dir=output_dir,
    )

    report = {
        "features": FEATURES,
        "random_state": random_state,
        "splits": {
            "train_healthy": int(len(splits.train_healthy)),
            "val_healthy": int(len(splits.val_healthy)),
            "val_diseased": int(len(splits.val_diseased)),
            "test_healthy": int(len(splits.test_healthy)),
            "test_diseased": int(len(splits.test_diseased)),
            "suspect_blood_donor": int(len(splits.suspect)),
        },
        "validation_metrics": val_metrics,
        "test_metrics": test_metrics,
        "suspect_cohort": suspect_summary,
        "charts": [str(p) for p in chart_paths],
    }

    if model_out is not None:
        model_path = Path(model_out)
        model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"pipeline": pipeline, "threshold": threshold, "features": FEATURES}, model_path)

    if metrics_out is not None:
        metrics_path = Path(metrics_out)
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run legacy single-holdout IsolationForest pipeline (use blood_anomaly.cli for v2 Nested CV)."
    )
    parser.add_argument("--data-path", default="data.csv")
    parser.add_argument("--output-dir", default="images")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-estimators", type=int, default=200)
    parser.add_argument("--model-out", default=None)
    parser.add_argument("--metrics-out", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    summary = run_pipeline(
        data_path=args.data_path,
        output_dir=args.output_dir,
        random_state=args.seed,
        n_estimators=args.n_estimators,
        model_out=args.model_out,
        metrics_out=args.metrics_out,
    )
    print(json.dumps(summary["test_metrics"], indent=2))
