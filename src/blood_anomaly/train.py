"""End-to-end benchmark orchestration and verified final model training."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .charts import generate_benchmark_charts
from .config import (
    BIOCHEMICAL_FEATURES,
    FEATURES,
    NON_DIAGNOSTIC_DISCLAIMER,
    UNSUPERVISED_PARAM_GRIDS,
    EvaluationConfig,
)
from .evaluation import (
    fit_and_calibrate_model,
    run_repeated_nested_cv,
    select_best_params_inner_cv,
)
from .explain import (
    compute_global_permutation_importance,
    compute_healthy_reference_stats,
    explain_single_sample,
)
from .persistence import save_model_artifact
from .preprocessing import (
    audit_dataset,
    extract_confirmed_and_suspect,
    load_and_prepare_dataframe,
)


def make_synthetic_demo_sample(
    healthy_stats: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Create one purely synthetic elevated-marker sample for illustrative LOFO chart."""
    row: dict[str, float | int] = {}
    for feat in FEATURES:
        if feat == "Sex":
            row[feat] = 1
        else:
            med = healthy_stats[feat]["median"]
            std = healthy_stats[feat]["std"]
            # Synthetically elevate liver transaminases/bilirubin and reduce ALB/CHE
            if feat in ("AST", "ALT", "GGT", "BIL"):
                row[feat] = round(med + 4.0 * std, 2)
            elif feat in ("ALB", "CHE"):
                row[feat] = round(max(1.0, med - 2.5 * std), 2)
            else:
                row[feat] = round(med, 2)
    return pd.DataFrame([row], columns=FEATURES)


def train_final_artifact(
    df: pd.DataFrame,
    model_name: str,
    model_params: dict[str, Any] | None = None,
    model_out: str | Path = "artifacts/blood_anomaly_v2.joblib",
    calibration_healthy_fraction: float = 0.20,
    random_state: int = 42,
    cv_summary: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Train final unsupervised model with exact-distribution disjoint calibration and save artifact.

    Threshold validity:
        Fits the final pipeline on ``1 - calibration_healthy_fraction`` (default 80%) of
        healthy blood donors and calibrates the operating threshold directly on the
        disjoint remaining healthy donors + confirmed disease cases WITHOUT refitting.
        This ensures exact score-distribution alignment between the serialized model and
        its threshold while never touching the isolated suspect cohort.
    """
    confirmed_df, y_confirmed, _ = extract_confirmed_and_suspect(df)

    if model_params is None:
        if model_name not in UNSUPERVISED_PARAM_GRIDS:
            raise ValueError(f"Unsupported unsupervised model_name: {model_name!r}")
        model_params, _ = select_best_params_inner_cv(
            outer_train_df=confirmed_df,
            outer_train_y=y_confirmed,
            model_name=model_name,
            param_grid=UNSUPERVISED_PARAM_GRIDS[model_name],
            is_supervised=False,
            feature_names=tuple(FEATURES),
            n_inner_splits=5,
            random_state=random_state,
        )

    pipeline, threshold, fit_meta = fit_and_calibrate_model(
        train_df=confirmed_df,
        train_y=y_confirmed,
        model_name=model_name,
        params=model_params,
        is_supervised=False,
        feature_names=tuple(FEATURES),
        calibration_healthy_fraction=calibration_healthy_fraction,
        random_state=random_state,
    )
    fit_healthy_df = fit_meta["fit_healthy_df"]
    healthy_stats = compute_healthy_reference_stats(fit_healthy_df, feature_names=FEATURES)

    saved_model_path, saved_meta_path, metadata = save_model_artifact(
        pipeline=pipeline,
        model_name=model_name,
        model_params=model_params,
        threshold=threshold,
        healthy_reference_stats=healthy_stats,
        calibration_metadata=fit_meta,
        model_path=model_out,
        feature_names=FEATURES,
        cv_summary=cv_summary,
    )

    return {
        "pipeline": pipeline,
        "threshold": threshold,
        "healthy_reference_stats": healthy_stats,
        "model_path": str(saved_model_path),
        "metadata_path": str(saved_meta_path),
        "metadata": metadata,
    }


def run_full_benchmark_and_train(
    data_path: str | Path = "data.csv",
    output_dir: str | Path = "images",
    model_out: str | Path = "artifacts/blood_anomaly_v2.joblib",
    report_out: str | Path = "artifacts/benchmark_report.json",
    config: EvaluationConfig | None = None,
) -> dict[str, Any]:
    """Run complete audit -> Repeated Stratified Nested CV -> XAI -> final artifact -> charts."""
    cfg = config or EvaluationConfig()
    df = load_and_prepare_dataframe(data_path)
    data_audit = audit_dataset(df)

    cv_results = run_repeated_nested_cv(df, config=cfg)
    repeat0_bundles = cv_results.pop("_internal_repeat0_bundles")
    cv_results.pop("_internal_confirmed_df")
    cv_results.pop("_internal_y_confirmed")

    global_xai = compute_global_permutation_importance(
        fold_bundles=repeat0_bundles,
        feature_names=cfg.feature_names,
        n_repeats=cfg.permutation_repeats,
        random_state=cfg.random_state,
    )

    sel = cv_results["selected_unsupervised_model"]
    selected_name = sel["model_name"]
    selected_params = sel["final_cv_tuned_params"]

    cv_summary_for_meta = {
        "protocol": cv_results["protocol"]["name"],
        "total_outer_folds": cv_results["protocol"]["total_outer_folds"],
        "selected_model_metrics": cv_results["unsupervised_models"][selected_name]["metrics"],
        "nested_auto_selector_metrics": cv_results["nested_auto_unsupervised"]["metrics"],
    }

    trained = train_final_artifact(
        df=df,
        model_name=selected_name,
        model_params=selected_params,
        model_out=model_out,
        calibration_healthy_fraction=0.20,
        random_state=cfg.random_state,
        cv_summary=cv_summary_for_meta,
    )

    synthetic_sample = make_synthetic_demo_sample(trained["healthy_reference_stats"])
    sample_explanation = explain_single_sample(
        pipeline=trained["pipeline"],
        sample_df=synthetic_sample,
        threshold=trained["threshold"],
        healthy_reference_stats=trained["healthy_reference_stats"],
        feature_names=FEATURES,
    )

    chart_paths = generate_benchmark_charts(
        benchmark_report=cv_results,
        global_xai=global_xai,
        sample_explanation=sample_explanation,
        output_dir=output_dir,
    )

    full_report: dict[str, Any] = {
        "non_diagnostic_disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        "dataset_audit": data_audit,
        "benchmark": cv_results,
        "global_explainability": global_xai,
        "final_artifact": {
            "model_path": trained["model_path"],
            "metadata_path": trained["metadata_path"],
            "model_name": selected_name,
            "model_params": selected_params,
            "threshold": round(float(trained["threshold"]), 6),
            "calibration": trained["metadata"]["calibration"],
            "sha256": trained["metadata"]["sha256"],
        },
        "synthetic_sample_explanation_demo": sample_explanation,
        "charts": [str(p) for p in chart_paths],
    }

    if report_out is not None:
        r_path = Path(report_out)
        r_path.parent.mkdir(parents=True, exist_ok=True)
        r_path.write_text(json.dumps(full_report, indent=2), encoding="utf-8")

    return full_report
