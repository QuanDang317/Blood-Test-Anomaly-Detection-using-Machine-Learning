"""Tests for zero-leakage Nested CV, score direction normalization, CIs, and calibration."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from sklearn.metrics import roc_auc_score

from blood_anomaly.config import (
    FEATURES,
    SUPERVISED_PARAM_GRIDS,
    UNSUPERVISED_PARAM_GRIDS,
    EvaluationConfig,
)
from blood_anomaly.evaluation import (
    calibrate_threshold,
    evaluate_predictions,
    fit_and_calibrate_model,
    nadeau_bengio_ci,
    patient_level_bootstrap_ci,
    run_repeated_nested_cv,
    wilson_score_ci,
)
from blood_anomaly.models import (
    build_supervised_pipeline,
    build_unsupervised_pipeline,
    compute_anomaly_scores,
)
from blood_anomaly.preprocessing import extract_confirmed_and_suspect, load_and_prepare_dataframe

DATA_PATH = Path(__file__).resolve().parents[1] / "data.csv"


def test_score_direction_is_consistently_higher_for_anomalies_across_all_models() -> None:
    df = load_and_prepare_dataframe(DATA_PATH)
    confirmed, y, _ = extract_confirmed_and_suspect(df)
    healthy = confirmed.loc[y == 0]
    diseased = confirmed.loc[y == 1]

    for m_name in UNSUPERVISED_PARAM_GRIDS:
        pipe = build_unsupervised_pipeline(m_name, random_state=42)
        pipe.fit(healthy[FEATURES])
        h_scores = compute_anomaly_scores(pipe, healthy, feature_names=FEATURES, is_supervised=False)
        d_scores = compute_anomaly_scores(pipe, diseased, feature_names=FEATURES, is_supervised=False)
        assert float(np.median(d_scores)) > float(np.median(h_scores)), (
            f"Score direction inverted for unsupervised model {m_name}"
        )

    for s_name in SUPERVISED_PARAM_GRIDS:
        pipe = build_supervised_pipeline(s_name, random_state=42)
        pipe.fit(confirmed[FEATURES], y)
        h_scores = compute_anomaly_scores(pipe, healthy, feature_names=FEATURES, is_supervised=True)
        d_scores = compute_anomaly_scores(pipe, diseased, feature_names=FEATURES, is_supervised=True)
        assert float(np.median(d_scores)) > float(np.median(h_scores)), (
            f"Score direction inverted for supervised baseline {s_name}"
        )


def test_fit_and_calibrate_model_uses_disjoint_healthy_calibration_with_zero_refit_drift() -> None:
    df = load_and_prepare_dataframe(DATA_PATH)
    confirmed, y, _ = extract_confirmed_and_suspect(df)

    pipe, thr, meta = fit_and_calibrate_model(
        train_df=confirmed,
        train_y=y,
        model_name="isolation_forest",
        params={"n_estimators": 100},
        is_supervised=False,
        feature_names=tuple(FEATURES),
        calibration_healthy_fraction=0.25,
        random_state=42,
    )

    assert meta["n_fit_healthy"] + meta["n_cal_healthy"] == 533
    assert meta["n_cal_diseased"] == 75
    assert "no_refit" in meta["calibration_method"]

    # Imputer medians must match fit_healthy_df ONLY (never calibration healthy or diseased)
    expected_medians = meta["fit_healthy_df"][FEATURES].median().to_numpy()
    np.testing.assert_allclose(pipe.named_steps["imputer"].statistics_, expected_medians, rtol=1e-7)
    assert np.isfinite(thr)


def test_nadeau_bengio_ci_accounts_for_cv_dependence_and_is_wider_than_naive_se() -> None:
    vals = [0.91, 0.94, 0.89, 0.95, 0.92, 0.90, 0.93, 0.88, 0.96, 0.92]
    res = nadeau_bengio_ci(vals, n_outer_splits=5, alpha=0.05)

    assert 0.0 <= res["ci_low"] <= res["mean"] <= res["ci_high"] <= 1.0
    naive_half = 1.96 * (np.std(vals, ddof=1) / np.sqrt(len(vals)))
    nb_half = (res["ci_high"] - res["ci_low"]) / 2.0
    assert nb_half > naive_half


def test_patient_level_bootstrap_ci_and_wilson_ci_bounds() -> None:
    y = np.array([0] * 40 + [1] * 15)
    scores = np.r_[np.linspace(-0.5, 0.1, 40), np.linspace(0.05, 0.9, 15)]
    ci = patient_level_bootstrap_ci(y, scores, lambda yt, sc: float(roc_auc_score(yt, sc)), n_bootstrap=200)
    assert ci["n_unique_patients"] == 55
    assert 0.0 <= ci["ci_low"] <= ci["point"] <= ci["ci_high"] <= 1.0

    w_lo, w_hi = wilson_score_ci(12, 15)
    assert 0.0 <= w_lo < 0.8 < w_hi <= 1.0


def test_calibrate_threshold_objectives_and_complete_metrics() -> None:
    y = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.55, 0.5, 0.7, 0.8, 0.9, 0.95])

    thr_f1 = calibrate_threshold(y, scores, objective="f1")
    m = evaluate_predictions(y, scores, thr_f1)
    for key in ("roc_auc", "pr_auc", "precision", "recall", "f1", "specificity", "fpr", "fnr"):
        assert 0.0 <= m[key] <= 1.0
    assert abs((m["specificity"] + m["fpr"]) - 1.0) < 1e-9
    assert abs((m["recall"] + m["fnr"]) - 1.0) < 1e-9

    thr_fpr = calibrate_threshold(y, scores, objective="recall_at_max_fpr", max_fpr=0.0)
    m_fpr = evaluate_predictions(y, scores, thr_fpr)
    assert m_fpr["fpr"] == 0.0


def test_repeated_nested_cv_fast_end_to_end_zero_leakage_structure() -> None:
    df = load_and_prepare_dataframe(DATA_PATH)
    fast_cfg = EvaluationConfig(
        n_outer_splits=3,
        n_repeats=1,
        n_inner_splits=2,
        permutation_repeats=2,
        n_bootstrap=50,
        sensitivity_seeds=(42, 7),
        missingness_rates=(0.0, 0.1),
        noise_levels=(0.0, 0.1),
        unsupervised_grids={
            "pca_reconstruction": [{"n_components": 5}],
            "isolation_forest": [{"n_estimators": 20, "max_samples": "auto", "max_features": 1.0}],
            "lof_novelty": [{"n_neighbors": 15, "metric": "euclidean"}],
            "one_class_svm": [{"nu": 0.05, "gamma": "scale"}],
        },
        supervised_grids={
            "logistic_regression": [{"C": 1.0}],
            "random_forest": [{"n_estimators": 20, "max_depth": 4, "min_samples_leaf": 2}],
        },
    )
    res = run_repeated_nested_cv(df, config=fast_cfg)

    assert set(res["unsupervised_models"].keys()) == set(UNSUPERVISED_PARAM_GRIDS.keys())
    assert set(res["supervised_reference_baselines"].keys()) == set(SUPERVISED_PARAM_GRIDS.keys())
    assert res["nested_auto_unsupervised"]["paradigm"] == "nested_unsupervised_model_selection"
    assert sum(res["nested_auto_unsupervised"]["selected_family_counts"].values()) == 3
    assert res["subgroup_analysis"]["suspect_cohort"]["n_cases"] == 7
    assert res["subgroup_analysis"]["suspect_cohort"]["low_sample_warning"] is True
    assert "without_age_11f" in res["robustness"]["age_cohort_ablation"]
    assert "with_age_12f" in res["robustness"]["age_cohort_ablation"]


def test_outer_test_perturbation_never_affects_inner_tuning_or_calibration() -> None:
    from sklearn.model_selection import StratifiedGroupKFold
    from blood_anomaly.preprocessing import make_feature_duplicate_groups, make_stratification_key

    df = load_and_prepare_dataframe(DATA_PATH)
    confirmed, y, _ = extract_confirmed_and_suspect(df)
    groups = make_feature_duplicate_groups(confirmed, FEATURES)
    strat = make_stratification_key(confirmed)

    # Duplicate feature signatures must NEVER cross train/test across ALL 5x3 outer folds
    for rep in range(3):
        rep_splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42 + rep * 101)
        for f_tr, f_te in rep_splitter.split(confirmed, strat, groups):
            assert set(groups[f_tr]).isdisjoint(set(groups[f_te]))

    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    tr_idx, te_idx = next(splitter.split(confirmed, strat, groups))

    outer_train = confirmed.iloc[tr_idx].reset_index(drop=True)
    outer_train_y = y[tr_idx]

    pipe_a, thr_a, _ = fit_and_calibrate_model(
        train_df=outer_train,
        train_y=outer_train_y,
        model_name="one_class_svm",
        params={"nu": 0.05, "gamma": "scale"},
        is_supervised=False,
        feature_names=tuple(FEATURES),
        calibration_healthy_fraction=0.25,
        random_state=42,
    )

    # Perturb held-out rows drastically in full df; outer_train stays identical
    df_mut = confirmed.copy()
    df_mut.loc[te_idx, "ALT"] = 9999.0
    df_mut.loc[te_idx, "AST"] = 9999.0
    outer_train_mut = df_mut.iloc[tr_idx].reset_index(drop=True)

    pipe_b, thr_b, _ = fit_and_calibrate_model(
        train_df=outer_train_mut,
        train_y=outer_train_y,
        model_name="one_class_svm",
        params={"nu": 0.05, "gamma": "scale"},
        is_supervised=False,
        feature_names=tuple(FEATURES),
        calibration_healthy_fraction=0.25,
        random_state=42,
    )
    assert thr_a == thr_b
    np.testing.assert_allclose(pipe_a.named_steps["scaler"].mean_, pipe_b.named_steps["scaler"].mean_)
    np.testing.assert_allclose(pipe_a.named_steps["imputer"].statistics_, pipe_b.named_steps["imputer"].statistics_)

