"""Liver Blood Test Anomaly Detection Pipeline (Isolation Forest).

MEDICAL / NON-DIAGNOSTIC DISCLAIMER:
    This software is for educational and exploratory research purposes only.
    It is NOT a medical device, clinical decision-support system, or diagnostic
    tool, and must NOT be used to diagnose, treat, cure, or prevent any disease.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HEALTHY_CATEGORY = "0=Blood Donor"
SUSPECT_CATEGORY = "0s=suspect Blood Donor"
DISEASED_CATEGORIES = ("1=Hepatitis", "2=Fibrosis", "3=Cirrhosis")

# Exact 11 model input features from data.csv (10 biochemical markers + Sex).
# Note: data.csv also contains Age and Category; Age is retained as metadata only.
FEATURES = [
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
    "Sex",
]
SEX_MAP = {"m": 1, "f": 0}


@dataclass(frozen=True)
class DatasetSplits:
    """Disjoint dataset splits preventing train/validation/test leakage."""

    train_healthy: pd.DataFrame
    val_healthy: pd.DataFrame
    test_healthy: pd.DataFrame
    val_diseased: pd.DataFrame
    test_diseased: pd.DataFrame
    suspect: pd.DataFrame


def load_and_prepare_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Load blood-test CSV and encode categorical fields without global imputation."""
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    required_cols = {"Category", *FEATURES}
    missing_cols = required_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Missing required columns in dataset: {sorted(missing_cols)}")

    df = df.copy()
    df["Category"] = df["Category"].astype(str).str.strip()
    sex_clean = df["Sex"].astype(str).str.strip().str.lower()
    unknown_sex = set(sex_clean.unique()) - set(SEX_MAP.keys())
    if unknown_sex:
        raise ValueError(f"Unexpected Sex values found: {sorted(unknown_sex)}")
    df["Sex"] = sex_clean.map(SEX_MAP).astype(int)
    return df


def split_dataset(df: pd.DataFrame, random_state: int = 42) -> DatasetSplits:
    """Split healthy donors (60/20/20) and confirmed disease cases (50/50) without leakage.

    - ``0=Blood Donor`` is split 60% train / 20% validation / 20% test, stratified by Sex.
    - ``1=Hepatitis``, ``2=Fibrosis``, ``3=Cirrhosis`` are split 50% validation / 50% test,
      stratified by Category.
    - ``0s=suspect Blood Donor`` is isolated for separate borderline sensitivity evaluation
      and is never used during training or threshold calibration.
    """
    healthy = df[df["Category"] == HEALTHY_CATEGORY].copy()
    diseased = df[df["Category"].isin(DISEASED_CATEGORIES)].copy()
    suspect = df[df["Category"] == SUSPECT_CATEGORY].copy()

    if healthy.empty or diseased.empty:
        raise ValueError("Dataset must contain both healthy and confirmed diseased samples.")

    train_healthy, temp_healthy = train_test_split(
        healthy,
        test_size=0.4,
        random_state=random_state,
        stratify=healthy["Sex"],
    )
    val_healthy, test_healthy = train_test_split(
        temp_healthy,
        test_size=0.5,
        random_state=random_state,
        stratify=temp_healthy["Sex"],
    )
    val_diseased, test_diseased = train_test_split(
        diseased,
        test_size=0.5,
        random_state=random_state,
        stratify=diseased["Category"],
    )

    splits = DatasetSplits(
        train_healthy=train_healthy,
        val_healthy=val_healthy,
        test_healthy=test_healthy,
        val_diseased=val_diseased,
        test_diseased=test_diseased,
        suspect=suspect,
    )
    _assert_disjoint_splits(splits)
    return splits


def _assert_disjoint_splits(splits: DatasetSplits) -> None:
    parts = [
        ("train_healthy", set(splits.train_healthy.index)),
        ("val_healthy", set(splits.val_healthy.index)),
        ("test_healthy", set(splits.test_healthy.index)),
        ("val_diseased", set(splits.val_diseased.index)),
        ("test_diseased", set(splits.test_diseased.index)),
        ("suspect", set(splits.suspect.index)),
    ]
    seen: set[int] = set()
    for name, idx_set in parts:
        overlap = seen & idx_set
        if overlap:
            raise AssertionError(f"Index leakage detected in split '{name}': {sorted(overlap)}")
        seen |= idx_set


def build_pipeline(random_state: int = 42, n_estimators: int = 200) -> Pipeline:
    """Build a leak-free Pipeline fit exclusively on healthy training samples."""
    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "model",
                IsolationForest(
                    n_estimators=n_estimators,
                    contamination="auto",
                    random_state=random_state,
                ),
            ),
        ]
    )


def compute_anomaly_scores(pipeline: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Return anomaly scores where larger values indicate stronger anomaly signals."""
    return -pipeline.decision_function(df[FEATURES])


def calibrate_threshold(y_true: np.ndarray, scores: np.ndarray) -> float:
    """Select the score threshold maximizing F1 on the validation set."""
    candidates = np.unique(scores)
    best_threshold = float(candidates[0])
    best_f1 = -1.0
    for threshold in candidates:
        preds = (scores >= threshold).astype(int)
        score_f1 = float(f1_score(y_true, preds, zero_division=0))
        if score_f1 > best_f1:
            best_f1 = score_f1
            best_threshold = float(threshold)
    return best_threshold


def predict_iforest_labels(scores: np.ndarray, threshold: float) -> pd.Series:
    """Map anomaly scores to IsolationForest label convention (-1=Anomaly, 1=Normal)."""
    labels = np.where(scores >= threshold, -1, 1)
    return pd.Series(labels, dtype=int)


def ordered_label_counts(pred_labels: pd.Series) -> pd.Series:
    """Return prediction counts strictly ordered as [-1 (Anomaly), 1 (Normal)]."""
    return pred_labels.value_counts().reindex([-1, 1], fill_value=0)


def evaluate_predictions(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, Precision, Recall, F1, FPR, and confusion matrix."""
    y_pred = (scores >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "threshold": float(threshold),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "fpr": float(fpr),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "support_normal": int((y_true == 0).sum()),
        "support_abnormal": int((y_true == 1).sum()),
    }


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
    """Generate clean, headless English evaluation charts in output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    # 1. Anomaly (-1) vs Normal (1) prediction counts with explicit [-1, 1] alignment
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

    # 2. ROC and Precision-Recall curves on held-out test set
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

    # 3. Anomaly score distribution + validation-calibrated threshold
    healthy_scores = test_scores[y_test == 0]
    diseased_scores = test_scores[y_test == 1]

    fig, ax = plt.subplots(figsize=(8.2, 4.8), dpi=200)
    bins = np.linspace(float(test_scores.min()) - 0.01, float(test_scores.max()) + 0.01, 28)
    ax.hist(
        healthy_scores,
        bins=bins,
        alpha=0.68,
        color="#2ca02c",
        edgecolor="#1b5e20",
        label=f"Healthy Donors (n={len(healthy_scores)})",
    )
    ax.hist(
        diseased_scores,
        bins=bins,
        alpha=0.72,
        color="#d62728",
        edgecolor="#7f0000",
        label=f"Confirmed Liver Disease (n={len(diseased_scores)})",
    )
    ax.axvline(
        threshold,
        color="#111111",
        linestyle="--",
        linewidth=2.0,
        label=f"Calibrated Threshold = {threshold:.4f}",
    )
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
    """Train on healthy-only split, calibrate on validation, evaluate on holdout test."""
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


def _print_report(report: dict[str, Any]) -> None:
    splits = report["splits"]
    val = report["validation_metrics"]
    test = report["test_metrics"]
    suspect = report["suspect_cohort"]

    print("=== Blood Test Anomaly Detection (Non-Diagnostic Research Pipeline) ===")
    print(
        f"Splits -> train_healthy={splits['train_healthy']}, "
        f"val={splits['val_healthy']}H+{splits['val_diseased']}D, "
        f"test={splits['test_healthy']}H+{splits['test_diseased']}D, "
        f"suspect={splits['suspect_blood_donor']}"
    )
    print(
        f"Validation (threshold={val['threshold']:.4f}): "
        f"ROC-AUC={val['roc_auc']:.4f}, PR-AUC={val['pr_auc']:.4f}, "
        f"P={val['precision']:.4f}, R={val['recall']:.4f}, F1={val['f1']:.4f}"
    )
    print(
        f"Held-Out Test: "
        f"ROC-AUC={test['roc_auc']:.4f}, PR-AUC={test['pr_auc']:.4f}, "
        f"P={test['precision']:.4f}, R={test['recall']:.4f}, F1={test['f1']:.4f}, "
        f"FPR={test['fpr']:.4f}, CM={test['confusion_matrix']}"
    )
    print(
        f"Suspect Blood Donors (0s=suspect Blood Donor): "
        f"{suspect['flagged']}/{suspect['count']} flagged above calibrated threshold"
    )
    print("Generated charts:", ", ".join(report["charts"]))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a leak-free Isolation Forest blood test anomaly detector."
    )
    parser.add_argument("--data-path", default="data.csv", help="Path to input CSV dataset.")
    parser.add_argument("--output-dir", default="images", help="Directory for output PNG charts.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for splits and model.")
    parser.add_argument("--n-estimators", type=int, default=200, help="Number of Isolation Forest trees.")
    parser.add_argument("--model-out", default=None, help="Optional path to save joblib model bundle.")
    parser.add_argument("--metrics-out", default=None, help="Optional path to save JSON evaluation report.")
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
    _print_report(summary)
