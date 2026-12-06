"""Repeated Stratified Nested CV, dependency-aware CIs, robustness, subgroup & error analysis."""

from __future__ import annotations

import math
from typing import Any, Callable

import numpy as np
import pandas as pd
from scipy import stats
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
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline

from .config import (
    BIOCHEMICAL_FEATURES,
    DISEASED_CATEGORIES,
    FEATURES,
    FEATURES_WITH_AGE,
    HEALTHY_CATEGORY,
    MIN_SUBGROUP_POSITIVES_RELIABLE,
    SUPERVISED_PARAM_GRIDS,
    UNSUPERVISED_PARAM_GRIDS,
    UNSUPERVISED_SIMPLICITY_ORDER,
    EvaluationConfig,
)
from .models import build_supervised_pipeline, build_unsupervised_pipeline, compute_anomaly_scores
from .preprocessing import (
    extract_confirmed_and_suspect,
    make_feature_duplicate_groups,
    make_stratification_key,
)

METRIC_KEYS: tuple[str, ...] = (
    "roc_auc",
    "pr_auc",
    "precision",
    "recall",
    "f1",
    "specificity",
    "fpr",
    "fnr",
)


def evaluate_predictions(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Compute ROC-AUC, PR-AUC, Precision, Recall, F1, Specificity, FPR, FNR, and CM."""
    y_true_arr = np.asarray(y_true, dtype=int)
    scores_arr = np.asarray(scores, dtype=float)
    y_pred = (scores_arr >= threshold).astype(int)

    cm = confusion_matrix(y_true_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
    fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    has_both_classes = len(np.unique(y_true_arr)) == 2
    roc_auc = float(roc_auc_score(y_true_arr, scores_arr)) if has_both_classes else float("nan")
    pr_auc = float(average_precision_score(y_true_arr, scores_arr)) if has_both_classes else float("nan")

    return {
        "threshold": float(threshold),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision": float(precision_score(y_true_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_arr, y_pred, zero_division=0)),
        "specificity": float(specificity),
        "fpr": float(fpr),
        "fnr": float(fnr),
        "confusion_matrix": [[tn, fp], [fn, tp]],
        "support_normal": int((y_true_arr == 0).sum()),
        "support_abnormal": int((y_true_arr == 1).sum()),
    }


def calibrate_threshold(
    y_true: np.ndarray,
    scores: np.ndarray,
    objective: str = "f1",
    max_fpr: float = 0.10,
) -> float:
    """Select decision threshold strictly on validation/calibration scores.

    Objectives:
    - ``"f1"``: maximize F1 score (returns the first maximizing threshold along sorted scores).
    - ``"recall_at_max_fpr"``: maximize Recall subject to ``FPR <= max_fpr``.
    """
    y_true_arr = np.asarray(y_true, dtype=int)
    scores_arr = np.asarray(scores, dtype=float)
    candidates = np.unique(scores_arr)
    if len(candidates) == 0:
        raise ValueError("Cannot calibrate threshold on empty score array.")

    if objective == "f1":
        prec, rec, thresholds = precision_recall_curve(y_true_arr, scores_arr)
        if len(thresholds) == 0:
            return float(candidates[0])
        p = prec[:-1]
        r = rec[:-1]
        denom = p + r
        f1_vals = np.where(denom > 0.0, 2.0 * p * r / denom, 0.0)
        best_idx = int(np.argmax(f1_vals))
        return float(thresholds[best_idx])

    if objective == "recall_at_max_fpr":
        healthy_mask = y_true_arr == 0
        diseased_mask = y_true_arr == 1
        best_threshold = float(candidates[-1])
        best_recall = -1.0
        for thr in candidates:
            fpr = float((scores_arr[healthy_mask] >= thr).mean()) if healthy_mask.any() else 0.0
            if fpr <= max_fpr:
                rec = float((scores_arr[diseased_mask] >= thr).mean()) if diseased_mask.any() else 0.0
                if rec > best_recall:
                    best_recall = rec
                    best_threshold = float(thr)
        return best_threshold

    raise ValueError(f"Unsupported threshold calibration objective: {objective!r}")


def nadeau_bengio_ci(
    fold_values: list[float] | np.ndarray,
    n_outer_splits: int,
    alpha: float = 0.05,
    clamp_unit: bool = True,
) -> dict[str, float | str | int]:
    """Compute Nadeau & Bengio (2003) corrected resampled t-CI for repeated K-fold CV.

    Accounts for training-set overlap across folds/repeats using:
        var_corr = (1 / m + n_test / n_train) * sample_var
    where m = K * R and n_test / n_train = 1 / (K - 1).
    """
    vals = np.asarray(fold_values, dtype=float)
    vals = vals[np.isfinite(vals)]
    m = len(vals)
    if m == 0:
        return {
            "mean": float("nan"),
            "std": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_folds": 0,
            "method": "nadeau_bengio_corrected_t",
        }
    mean_val = float(np.mean(vals))
    if m < 2 or n_outer_splits < 2:
        return {
            "mean": mean_val,
            "std": 0.0,
            "ci_low": mean_val,
            "ci_high": mean_val,
            "n_folds": m,
            "method": "nadeau_bengio_corrected_t",
        }

    sample_var = float(np.var(vals, ddof=1))
    sample_std = float(math.sqrt(sample_var))
    ratio = 1.0 / (n_outer_splits - 1)
    corrected_se = math.sqrt((1.0 / m + ratio) * sample_var)
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=m - 1))
    low = mean_val - t_crit * corrected_se
    high = mean_val + t_crit * corrected_se
    if clamp_unit:
        low = max(0.0, low)
        high = min(1.0, high)

    return {
        "mean": round(mean_val, 4),
        "std": round(sample_std, 4),
        "ci_low": round(float(low), 4),
        "ci_high": round(float(high), 4),
        "n_folds": m,
        "method": "nadeau_bengio_corrected_t",
    }


def wilson_score_ci(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Wilson score confidence interval for a binomial proportion k/n on unique patients."""
    if n <= 0:
        return (float("nan"), float("nan"))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    p = k / n
    denom = 1.0 + (z**2) / n
    center = (p + (z**2) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z**2) / (4.0 * n)) / n)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def patient_level_bootstrap_ci(
    y_true_unique: np.ndarray,
    scores_unique: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    n_bootstrap: int = 1000,
    random_state: int = 42,
    alpha: float = 0.05,
) -> dict[str, float | int | str]:
    """Stratified bootstrap strictly over UNIQUE patient IDs (never repeated CV rows)."""
    y_arr = np.asarray(y_true_unique, dtype=int)
    s_arr = np.asarray(scores_unique, dtype=float)
    pos_idx = np.where(y_arr == 1)[0]
    neg_idx = np.where(y_arr == 0)[0]

    point = float(metric_fn(y_arr, s_arr))
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return {
            "point": round(point, 4),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_unique_patients": int(len(y_arr)),
            "method": "unique_patient_stratified_bootstrap",
        }

    rng = np.random.default_rng(random_state)
    boot_vals = np.empty(n_bootstrap, dtype=float)
    for i in range(n_bootstrap):
        b_pos = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        b_neg = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([b_neg, b_pos])
        boot_vals[i] = float(metric_fn(y_arr[idx], s_arr[idx]))

    low = float(np.percentile(boot_vals, 100.0 * alpha / 2.0))
    high = float(np.percentile(boot_vals, 100.0 * (1.0 - alpha / 2.0)))
    return {
        "point": round(point, 4),
        "ci_low": round(max(0.0, low), 4),
        "ci_high": round(min(1.0, high), 4),
        "n_unique_patients": int(len(y_arr)),
        "method": "unique_patient_stratified_bootstrap",
    }


def _evaluate_candidate_inner_cv(
    outer_train_df: pd.DataFrame,
    outer_train_y: np.ndarray,
    model_name: str,
    params: dict[str, Any],
    is_supervised: bool,
    feature_names: tuple[str, ...],
    n_inner_splits: int,
    random_state: int,
) -> float:
    """Evaluate one (model_name, params) pair via inner StratifiedGroupKFold CV (mean PR-AUC)."""
    strat_key = make_stratification_key(outer_train_df)
    groups = make_feature_duplicate_groups(outer_train_df, feature_names=feature_names)
    inner_cv = StratifiedGroupKFold(
        n_splits=n_inner_splits,
        shuffle=True,
        random_state=random_state,
    )
    pr_aucs: list[float] = []
    for fold_idx, (in_tr_idx, in_val_idx) in enumerate(inner_cv.split(outer_train_df, strat_key, groups)):
        in_tr_df = outer_train_df.iloc[in_tr_idx]
        in_tr_y = outer_train_y[in_tr_idx]
        in_val_df = outer_train_df.iloc[in_val_idx]
        in_val_y = outer_train_y[in_val_idx]

        fold_seed = random_state + fold_idx * 17
        if is_supervised:
            pipe = build_supervised_pipeline(model_name, params=params, random_state=fold_seed)
            pipe.fit(in_tr_df[list(feature_names)], in_tr_y)
        else:
            pipe = build_unsupervised_pipeline(model_name, params=params, random_state=fold_seed)
            healthy_tr = in_tr_df.loc[in_tr_y == 0, list(feature_names)]
            pipe.fit(healthy_tr)

        val_scores = compute_anomaly_scores(
            pipe, in_val_df, feature_names=feature_names, is_supervised=is_supervised
        )
        pr_aucs.append(float(average_precision_score(in_val_y, val_scores)))

    return float(np.mean(pr_aucs))


def select_best_params_inner_cv(
    outer_train_df: pd.DataFrame,
    outer_train_y: np.ndarray,
    model_name: str,
    param_grid: list[dict[str, Any]],
    is_supervised: bool,
    feature_names: tuple[str, ...],
    n_inner_splits: int,
    random_state: int,
) -> tuple[dict[str, Any], float]:
    """Tune hyperparameters strictly on outer_train using inner CV (never touching outer_test)."""
    best_params = dict(param_grid[0])
    best_score = -1.0
    for params in param_grid:
        score = _evaluate_candidate_inner_cv(
            outer_train_df=outer_train_df,
            outer_train_y=outer_train_y,
            model_name=model_name,
            params=params,
            is_supervised=is_supervised,
            feature_names=feature_names,
            n_inner_splits=n_inner_splits,
            random_state=random_state,
        )
        if score > best_score:
            best_score = score
            best_params = dict(params)
    return best_params, best_score


def fit_and_calibrate_model(
    train_df: pd.DataFrame,
    train_y: np.ndarray,
    model_name: str,
    params: dict[str, Any],
    is_supervised: bool,
    feature_names: tuple[str, ...],
    calibration_healthy_fraction: float,
    random_state: int,
    threshold_objective: str = "f1",
    max_fpr: float = 0.10,
) -> tuple[Pipeline, float, dict[str, Any]]:
    """Fit model and calibrate threshold on a DISJOINT calibration split of the SAME fitted model.

    Because the estimator is NEVER refit after threshold calibration, the calibration
    score distribution matches the deployed model's exact score distribution (no cross-fold
    or post-refit threshold copying).
    """
    feat_list = list(feature_names)

    if is_supervised:
        strat_key = make_stratification_key(train_df)
        fit_df, cal_df, fit_y, cal_y = train_test_split(
            train_df,
            train_y,
            test_size=calibration_healthy_fraction,
            random_state=random_state,
            stratify=strat_key,
        )
        pipeline = build_supervised_pipeline(model_name, params=params, random_state=random_state)
        pipeline.fit(fit_df[feat_list], fit_y)
        cal_scores = compute_anomaly_scores(
            pipeline, cal_df, feature_names=feat_list, is_supervised=True
        )
        threshold = calibrate_threshold(cal_y, cal_scores, objective=threshold_objective, max_fpr=max_fpr)
        cal_metrics = evaluate_predictions(cal_y, cal_scores, threshold)
        fit_meta = {
            "n_fit_total": int(len(fit_df)),
            "n_fit_healthy": int((fit_y == 0).sum()),
            "n_fit_diseased": int((fit_y == 1).sum()),
            "n_cal_healthy": int((cal_y == 0).sum()),
            "n_cal_diseased": int((cal_y == 1).sum()),
            "calibration_method": "disjoint_stratified_calibration_no_refit",
            "calibration_metrics": cal_metrics,
        }
        return pipeline, threshold, fit_meta

    healthy_df = train_df.loc[train_y == 0].copy().reset_index(drop=True)
    diseased_df = train_df.loc[train_y == 1].copy().reset_index(drop=True)

    # Keep identical biochemical profiles together across fit_healthy vs cal_healthy.
    n_cal_splits = max(2, int(round(1.0 / calibration_healthy_fraction)))
    h_groups = make_feature_duplicate_groups(healthy_df, feature_names=feature_names)
    h_splitter = StratifiedGroupKFold(n_splits=n_cal_splits, shuffle=True, random_state=random_state)
    fit_idx, cal_idx = next(h_splitter.split(healthy_df, healthy_df["Sex"], h_groups))
    fit_healthy = healthy_df.iloc[fit_idx].copy()
    cal_healthy = healthy_df.iloc[cal_idx].copy()

    pipeline = build_unsupervised_pipeline(model_name, params=params, random_state=random_state)
    pipeline.fit(fit_healthy[feat_list])

    cal_df = pd.concat([cal_healthy, diseased_df], ignore_index=True)
    cal_y = np.r_[np.zeros(len(cal_healthy), dtype=int), np.ones(len(diseased_df), dtype=int)]
    cal_scores = compute_anomaly_scores(
        pipeline, cal_df, feature_names=feat_list, is_supervised=False
    )
    threshold = calibrate_threshold(cal_y, cal_scores, objective=threshold_objective, max_fpr=max_fpr)
    cal_metrics = evaluate_predictions(cal_y, cal_scores, threshold)

    # Also compute a healthy-only 95th percentile reference threshold on UNSEEN cal_healthy.
    cal_healthy_scores = cal_scores[: len(cal_healthy)]
    healthy_p95_threshold = float(np.quantile(cal_healthy_scores, 0.95))

    fit_meta = {
        "n_fit_healthy": int(len(fit_healthy)),
        "n_cal_healthy": int(len(cal_healthy)),
        "n_cal_diseased": int(len(diseased_df)),
        "healthy_only_p95_threshold": round(healthy_p95_threshold, 6),
        "calibration_method": "disjoint_healthy_train_and_unseen_calibration_no_refit",
        "calibration_metrics": cal_metrics,
        "fit_healthy_df": fit_healthy[feat_list],
    }
    return pipeline, threshold, fit_meta


def _select_unsupervised_family_with_parsimony(
    inner_family_scores: dict[str, tuple[dict[str, Any], float]],
    parsimony_tolerance: float,
) -> tuple[str, dict[str, Any], float]:
    """Select unsupervised model family strictly from inner CV scores with parsimony preference."""
    best_pr_auc = max(val[1] for val in inner_family_scores.values())
    for family in UNSUPERVISED_SIMPLICITY_ORDER:
        if family in inner_family_scores:
            params, score = inner_family_scores[family]
            if best_pr_auc - score <= parsimony_tolerance:
                return family, params, score
    # Fallback to strict max if custom family not in simplicity order
    best_family = max(inner_family_scores, key=lambda k: inner_family_scores[k][1])
    params, score = inner_family_scores[best_family]
    return best_family, params, score


def _summarize_fold_metrics(
    fold_records: list[dict[str, Any]],
    n_outer_splits: int,
) -> dict[str, Any]:
    """Aggregate per-fold metrics with Nadeau-Bengio corrected 95% CIs."""
    summary: dict[str, Any] = {}
    for key in METRIC_KEYS:
        vals = [rec[key] for rec in fold_records]
        summary[key] = nadeau_bengio_ci(vals, n_outer_splits=n_outer_splits, clamp_unit=True)
    summary["threshold_mean"] = round(float(np.mean([rec["threshold"] for rec in fold_records])), 6)
    summary["threshold_std"] = round(float(np.std([rec["threshold"] for rec in fold_records], ddof=1)), 6)
    return summary


def _compute_mean_curves(
    fold_curves: list[tuple[np.ndarray, np.ndarray]],
) -> dict[str, list[float]]:
    """Interpolate ROC and PR curves across outer folds without pooling raw cross-fold scores."""
    grid = np.linspace(0.0, 1.0, 101)
    tprs: list[np.ndarray] = []
    precs: list[np.ndarray] = []

    for y_t, s_t in fold_curves:
        fpr, tpr, _ = roc_curve(y_t, s_t)
        interp_tpr = np.interp(grid, fpr, tpr)
        interp_tpr[0] = 0.0
        tprs.append(interp_tpr)

        prec, rec, _ = precision_recall_curve(y_t, s_t)
        # precision_recall_curve returns recall in descending order; reverse for interpolation.
        interp_prec = np.interp(grid, rec[::-1], prec[::-1])
        precs.append(interp_prec)

    tprs_arr = np.vstack(tprs)
    precs_arr = np.vstack(precs)
    return {
        "grid": [round(float(x), 4) for x in grid],
        "roc_tpr_mean": [round(float(x), 4) for x in np.mean(tprs_arr, axis=0)],
        "roc_tpr_std": [round(float(x), 4) for x in np.std(tprs_arr, axis=0, ddof=1)],
        "pr_prec_mean": [round(float(x), 4) for x in np.mean(precs_arr, axis=0)],
        "pr_prec_std": [round(float(x), 4) for x in np.std(precs_arr, axis=0, ddof=1)],
    }


def _aggregate_unique_patient_oof(
    confirmed_df: pd.DataFrame,
    y_confirmed: np.ndarray,
    oof_margins_by_patient: dict[int, list[float]],
    oof_preds_by_patient: dict[int, list[int]],
) -> pd.DataFrame:
    """Aggregate repeated out-of-fold outputs to ONE row per unique patient."""
    rows: list[dict[str, Any]] = []
    for pid in range(len(confirmed_df)):
        margins = oof_margins_by_patient[pid]
        preds = oof_preds_by_patient[pid]
        mean_margin = float(np.mean(margins))
        flag_rate = float(np.mean(preds))
        majority_pred = int(flag_rate >= 0.5)
        rows.append(
            {
                "patient_idx": pid,
                "Category": str(confirmed_df.loc[pid, "Category"]),
                "Sex": int(confirmed_df.loc[pid, "Sex"]),
                "Age": float(confirmed_df.loc[pid, "Age"]) if "Age" in confirmed_df.columns else float("nan"),
                "y_true": int(y_confirmed[pid]),
                "oof_mean_margin": mean_margin,
                "oof_flag_rate": flag_rate,
                "oof_majority_pred": majority_pred,
                "n_repeats_evaluated": len(preds),
                "missing_count": int(confirmed_df.loc[pid, list(BIOCHEMICAL_FEATURES)].isna().sum()),
            }
        )
    return pd.DataFrame(rows)


def compute_subgroup_analysis(
    patient_oof_df: pd.DataFrame,
    suspect_fold_flag_rates: list[float],
    n_suspect: int,
) -> dict[str, Any]:
    """Compute subgroup performance strictly on UNIQUE patients with Wilson CIs & low-n flags."""
    def _group_metrics(sub: pd.DataFrame) -> dict[str, Any]:
        y_t = sub["y_true"].to_numpy(dtype=int)
        y_p = sub["oof_majority_pred"].to_numpy(dtype=int)
        scores = sub["oof_mean_margin"].to_numpy(dtype=float)

        cm = confusion_matrix(y_t, y_p, labels=[0, 1])
        tn, fp, fn, tp = (int(v) for v in cm.ravel())
        n_pos = tp + fn
        n_neg = tn + fp

        rec_ci = wilson_score_ci(tp, n_pos) if n_pos > 0 else (float("nan"), float("nan"))
        fpr_ci = wilson_score_ci(fp, n_neg) if n_neg > 0 else (float("nan"), float("nan"))
        roc_auc = (
            round(float(roc_auc_score(y_t, scores)), 4)
            if (n_pos > 0 and n_neg > 0)
            else None
        )
        pr_auc = (
            round(float(average_precision_score(y_t, scores)), 4)
            if (n_pos > 0 and n_neg > 0)
            else None
        )
        return {
            "n_total": int(len(sub)),
            "n_healthy": int(n_neg),
            "n_diseased": int(n_pos),
            "roc_auc": roc_auc,
            "pr_auc": pr_auc,
            "recall": round(tp / n_pos, 4) if n_pos > 0 else None,
            "recall_wilson_95ci": list(rec_ci) if n_pos > 0 else None,
            "fpr": round(fp / n_neg, 4) if n_neg > 0 else None,
            "fpr_wilson_95ci": list(fpr_ci) if n_neg > 0 else None,
            "f1": round(float(f1_score(y_t, y_p, zero_division=0)), 4) if (n_pos > 0 and n_neg > 0) else None,
            "confusion_matrix": [[tn, fp], [fn, tp]],
            "low_sample_warning": bool(n_pos < MIN_SUBGROUP_POSITIVES_RELIABLE),
        }

    by_sex = {
        ("male" if sex_val == 1 else "female"): _group_metrics(grp)
        for sex_val, grp in patient_oof_df.groupby("Sex")
    }

    by_age: dict[str, Any] = {}
    if patient_oof_df["Age"].notna().all():
        age_bins = pd.cut(
            patient_oof_df["Age"],
            bins=[0, 40, 55, 120],
            labels=["<=40", "41-55", ">55"],
        )
        for label, grp in patient_oof_df.groupby(age_bins, observed=False):
            by_age[str(label)] = _group_metrics(grp)

    by_disease_stage: dict[str, Any] = {}
    for stage in DISEASED_CATEGORIES:
        sub = patient_oof_df[patient_oof_df["Category"] == stage]
        tp = int((sub["oof_majority_pred"] == 1).sum())
        n_stage = int(len(sub))
        ci = wilson_score_ci(tp, n_stage)
        by_disease_stage[stage] = {
            "n_cases": n_stage,
            "detected_majority_oof": tp,
            "recall": round(tp / n_stage, 4) if n_stage > 0 else None,
            "recall_wilson_95ci": list(ci),
            "low_sample_warning": bool(n_stage < MIN_SUBGROUP_POSITIVES_RELIABLE),
        }

    suspect_summary = {
        "n_cases": int(n_suspect),
        "mean_flagged_rate_across_folds": round(float(np.mean(suspect_fold_flag_rates)), 4)
        if suspect_fold_flag_rates
        else None,
        "low_sample_warning": True,
        "note": (
            "0s=suspect Blood Donor (n=7) is strictly isolated from training, tuning, "
            "and calibration, and reported only as a small borderline sensitivity cohort."
        ),
    }

    return {
        "by_sex": by_sex,
        "by_age_group": by_age,
        "by_disease_stage": by_disease_stage,
        "suspect_cohort": suspect_summary,
        "caveat": (
            f"Subgroups with fewer than {MIN_SUBGROUP_POSITIVES_RELIABLE} confirmed disease "
            "cases have wide statistical uncertainty and must be interpreted cautiously."
        ),
    }


def compute_error_analysis(
    confirmed_df: pd.DataFrame,
    patient_oof_df: pd.DataFrame,
) -> dict[str, Any]:
    """Analyze persistent False Positives and False Negatives on unique out-of-fold patients."""
    fp_mask = (patient_oof_df["y_true"] == 0) & (patient_oof_df["oof_majority_pred"] == 1)
    fn_mask = (patient_oof_df["y_true"] == 1) & (patient_oof_df["oof_majority_pred"] == 0)

    fp_ids = patient_oof_df.loc[fp_mask, "patient_idx"].to_list()
    fn_ids = patient_oof_df.loc[fn_mask, "patient_idx"].to_list()

    healthy_medians = confirmed_df.loc[
        confirmed_df["Category"] == HEALTHY_CATEGORY, list(BIOCHEMICAL_FEATURES)
    ].median()
    diseased_medians = confirmed_df.loc[
        confirmed_df["Category"].isin(DISEASED_CATEGORIES), list(BIOCHEMICAL_FEATURES)
    ].median()

    def _summarize_subset(idxs: list[int]) -> dict[str, Any]:
        if not idxs:
            return {"count": 0, "category_breakdown": {}, "feature_medians": {}}
        sub = confirmed_df.iloc[idxs]
        oof_sub = patient_oof_df.iloc[idxs]
        return {
            "count": int(len(sub)),
            "category_breakdown": {
                str(k): int(v) for k, v in sub["Category"].value_counts().items()
            },
            "sex_breakdown": {
                ("male" if int(k) == 1 else "female"): int(v)
                for k, v in sub["Sex"].value_counts().items()
            },
            "mean_age": round(float(sub["Age"].mean()), 1) if "Age" in sub.columns else None,
            "rows_with_missing_values": int(sub[list(BIOCHEMICAL_FEATURES)].isna().any(axis=1).sum()),
            "mean_oof_margin": round(float(oof_sub["oof_mean_margin"].mean()), 4),
            "feature_medians": {
                col: round(float(sub[col].median()), 3) if sub[col].notna().any() else None
                for col in BIOCHEMICAL_FEATURES
            },
        }

    return {
        "false_positives": _summarize_subset(fp_ids),
        "false_negatives": _summarize_subset(fn_ids),
        "reference_healthy_medians": {
            col: round(float(healthy_medians[col]), 3) for col in BIOCHEMICAL_FEATURES
        },
        "reference_diseased_medians": {
            col: round(float(diseased_medians[col]), 3) for col in BIOCHEMICAL_FEATURES
        },
    }


def compute_threshold_tradeoff_curve(patient_oof_df: pd.DataFrame) -> dict[str, list[float]]:
    """Evaluate operating-point tradeoffs across calibrated score margins on unique patients.

    Because each fold's score is centered as ``margin = score - fold_threshold``,
    ``margin_shift = 0.0`` corresponds to the inner-calibrated operating point.
    """
    y_t = patient_oof_df["y_true"].to_numpy(dtype=int)
    margins = patient_oof_df["oof_mean_margin"].to_numpy(dtype=float)

    lo = float(np.quantile(margins, 0.05))
    hi = float(min(np.quantile(margins, 0.92), max(4.0, abs(lo) * 4.0)))
    if hi <= lo:
        hi = float(np.quantile(margins, 0.98))
    shifts = np.linspace(lo, hi, 45)

    out: dict[str, list[float]] = {
        "margin_shift": [],
        "precision": [],
        "recall": [],
        "f1": [],
        "specificity": [],
        "fpr": [],
        "fnr": [],
    }
    for shift in shifts:
        m = evaluate_predictions(y_t, margins, float(shift))
        out["margin_shift"].append(round(float(shift), 5))
        for k in ("precision", "recall", "f1", "specificity", "fpr", "fnr"):
            out[k].append(round(float(m[k]), 4))
    return out


def run_robustness_suite(
    confirmed_df: pd.DataFrame,
    y_confirmed: np.ndarray,
    model_name: str,
    params: dict[str, Any],
    config: EvaluationConfig,
) -> dict[str, Any]:
    """Run seed stability, synthetic missingness, Gaussian noise, and Age-bias ablation checks."""
    feat_list = list(config.feature_names)
    strat_key = make_stratification_key(confirmed_df)
    groups = make_feature_duplicate_groups(confirmed_df, feature_names=config.feature_names)

    # 1. Random seed sensitivity (5-fold group-stratified CV across multiple seeds)
    seed_results: list[dict[str, Any]] = []
    for seed in config.sensitivity_seeds:
        cv = StratifiedGroupKFold(n_splits=config.n_outer_splits, shuffle=True, random_state=seed)
        fold_metrics: list[dict[str, Any]] = []
        for f_idx, (tr_idx, te_idx) in enumerate(cv.split(confirmed_df, strat_key, groups)):
            pipe, thr, _ = fit_and_calibrate_model(
                train_df=confirmed_df.iloc[tr_idx],
                train_y=y_confirmed[tr_idx],
                model_name=model_name,
                params=params,
                is_supervised=False,
                feature_names=config.feature_names,
                calibration_healthy_fraction=config.calibration_healthy_fraction,
                random_state=seed + f_idx * 13,
            )
            scores = compute_anomaly_scores(pipe, confirmed_df.iloc[te_idx], feature_names=feat_list)
            fold_metrics.append(evaluate_predictions(y_confirmed[te_idx], scores, thr))
        seed_results.append(
            {
                "seed": int(seed),
                "roc_auc_mean": round(float(np.mean([m["roc_auc"] for m in fold_metrics])), 4),
                "pr_auc_mean": round(float(np.mean([m["pr_auc"] for m in fold_metrics])), 4),
                "f1_mean": round(float(np.mean([m["f1"] for m in fold_metrics])), 4),
                "recall_mean": round(float(np.mean([m["recall"] for m in fold_metrics])), 4),
                "fpr_mean": round(float(np.mean([m["fpr"] for m in fold_metrics])), 4),
            }
        )

    # 2. Synthetic MCAR missingness & Gaussian noise sensitivity on outer test folds (fixed train fit)
    cv_base = StratifiedGroupKFold(
        n_splits=config.n_outer_splits, shuffle=True, random_state=config.random_state
    )
    fitted_folds: list[tuple[Pipeline, float, pd.DataFrame, np.ndarray, np.ndarray]] = []
    for f_idx, (tr_idx, te_idx) in enumerate(cv_base.split(confirmed_df, strat_key, groups)):
        pipe, thr, _ = fit_and_calibrate_model(
            train_df=confirmed_df.iloc[tr_idx],
            train_y=y_confirmed[tr_idx],
            model_name=model_name,
            params=params,
            is_supervised=False,
            feature_names=config.feature_names,
            calibration_healthy_fraction=config.calibration_healthy_fraction,
            random_state=config.random_state + f_idx * 13,
        )
        # Scale of each biochemical marker from the healthy-fitted StandardScaler
        biochem_scales = np.asarray(pipe.named_steps["scaler"].scale_[: len(BIOCHEMICAL_FEATURES)], dtype=float)
        fitted_folds.append((pipe, thr, confirmed_df.iloc[te_idx].copy(), y_confirmed[te_idx], biochem_scales))

    missingness_results: list[dict[str, Any]] = []
    for rate in config.missingness_rates:
        rng = np.random.default_rng(config.random_state + int(rate * 1000))
        fold_m: list[dict[str, Any]] = []
        for pipe, thr, te_df, y_te, _ in fitted_folds:
            perturbed = te_df.copy()
            if rate > 0.0:
                mask = rng.random((len(perturbed), len(BIOCHEMICAL_FEATURES))) < rate
                arr = perturbed[list(BIOCHEMICAL_FEATURES)].to_numpy(dtype=float, copy=True)
                arr[mask] = np.nan
                perturbed[list(BIOCHEMICAL_FEATURES)] = arr
            scores = compute_anomaly_scores(pipe, perturbed, feature_names=feat_list)
            fold_m.append(evaluate_predictions(y_te, scores, thr))
        missingness_results.append(
            {
                "synthetic_mcar_rate": float(rate),
                "roc_auc": round(float(np.mean([m["roc_auc"] for m in fold_m])), 4),
                "pr_auc": round(float(np.mean([m["pr_auc"] for m in fold_m])), 4),
                "f1": round(float(np.mean([m["f1"] for m in fold_m])), 4),
                "recall": round(float(np.mean([m["recall"] for m in fold_m])), 4),
                "fpr": round(float(np.mean([m["fpr"] for m in fold_m])), 4),
            }
        )

    noise_results: list[dict[str, Any]] = []
    for sigma in config.noise_levels:
        rng = np.random.default_rng(config.random_state + int(sigma * 10000))
        fold_m = []
        for pipe, thr, te_df, y_te, scales in fitted_folds:
            perturbed = te_df.copy()
            if sigma > 0.0:
                arr = perturbed[list(BIOCHEMICAL_FEATURES)].to_numpy(dtype=float, copy=True)
                noise = rng.normal(loc=0.0, scale=sigma * scales, size=arr.shape)
                arr = np.where(np.isnan(arr), np.nan, np.maximum(0.0, arr + noise))
                perturbed[list(BIOCHEMICAL_FEATURES)] = arr
            scores = compute_anomaly_scores(pipe, perturbed, feature_names=feat_list)
            fold_m.append(evaluate_predictions(y_te, scores, thr))
        noise_results.append(
            {
                "noise_sigma_std_units": float(sigma),
                "roc_auc": round(float(np.mean([m["roc_auc"] for m in fold_m])), 4),
                "pr_auc": round(float(np.mean([m["pr_auc"] for m in fold_m])), 4),
                "f1": round(float(np.mean([m["f1"] for m in fold_m])), 4),
                "recall": round(float(np.mean([m["recall"] for m in fold_m])), 4),
                "fpr": round(float(np.mean([m["fpr"] for m in fold_m])), 4),
            }
        )

    # 3. Age cohort bias ablation (11 features without Age vs 12 features with Age)
    age_ablation: dict[str, Any] = {}
    if "Age" in confirmed_df.columns:
        for label, f_cols in (("without_age_11f", tuple(FEATURES)), ("with_age_12f", tuple(FEATURES_WITH_AGE))):
            fold_m = []
            young_flagged = 0
            young_total = 0
            for f_idx, (tr_idx, te_idx) in enumerate(cv_base.split(confirmed_df, strat_key, groups)):
                pipe, thr, _ = fit_and_calibrate_model(
                    train_df=confirmed_df.iloc[tr_idx],
                    train_y=y_confirmed[tr_idx],
                    model_name=model_name,
                    params=params,
                    is_supervised=False,
                    feature_names=f_cols,
                    calibration_healthy_fraction=config.calibration_healthy_fraction,
                    random_state=config.random_state + f_idx * 13,
                )
                te_df = confirmed_df.iloc[te_idx]
                scores = compute_anomaly_scores(pipe, te_df, feature_names=list(f_cols))
                fold_m.append(evaluate_predictions(y_confirmed[te_idx], scores, thr))
                young_mask = (te_df["Age"] < 32).to_numpy()
                young_total += int(young_mask.sum())
                young_flagged += int((scores[young_mask] >= thr).sum())
            age_ablation[label] = {
                "roc_auc": round(float(np.mean([m["roc_auc"] for m in fold_m])), 4),
                "pr_auc": round(float(np.mean([m["pr_auc"] for m in fold_m])), 4),
                "f1": round(float(np.mean([m["f1"] for m in fold_m])), 4),
                "patients_age_lt_32_flagged": f"{young_flagged}/{young_total}",
            }

    return {
        "evaluated_model": model_name,
        "evaluated_params": params,
        "seed_sensitivity": seed_results,
        "synthetic_missingness_sensitivity": missingness_results,
        "gaussian_noise_sensitivity": noise_results,
        "age_cohort_ablation": age_ablation,
    }


def run_repeated_nested_cv(
    df: pd.DataFrame,
    config: EvaluationConfig | None = None,
) -> dict[str, Any]:
    """Execute Repeated Stratified Nested CV for 4 unsupervised + 2 supervised models + nested auto-selector.

    Strict Zero-Leakage Guarantee:
    - ``0s=suspect Blood Donor`` is separated before any splitting and never enters train/val/calibration.
    - Outer test folds are NEVER used for imputation, scaling, model fitting, hyperparameter tuning,
      model-family selection, or threshold calibration.
    - Every threshold is calibrated on a disjoint split of outer_train using the exact fitted estimator
      scored on outer_test (no post-calibration refit drift).
    """
    cfg = config or EvaluationConfig()
    confirmed_df, y_confirmed, suspect_df = extract_confirmed_and_suspect(df)
    strat_key = make_stratification_key(confirmed_df)
    groups = make_feature_duplicate_groups(confirmed_df, feature_names=cfg.feature_names)

    outer_splits: list[tuple[int, np.ndarray, np.ndarray]] = []
    for repeat_idx in range(cfg.n_repeats):
        cv_rep = StratifiedGroupKFold(
            n_splits=cfg.n_outer_splits,
            shuffle=True,
            random_state=cfg.random_state + repeat_idx * 101,
        )
        for outer_tr_idx, outer_te_idx in cv_rep.split(confirmed_df, strat_key, groups):
            outer_splits.append((repeat_idx, outer_tr_idx, outer_te_idx))

    unsup_grids = cfg.unsupervised_grids or UNSUPERVISED_PARAM_GRIDS
    sup_grids = cfg.supervised_grids or SUPERVISED_PARAM_GRIDS
    unsupervised_names = list(unsup_grids.keys())
    supervised_names = list(sup_grids.keys())
    all_trackers = [*unsupervised_names, "nested_auto_unsupervised", *supervised_names]

    fold_metrics_by_model: dict[str, list[dict[str, Any]]] = {k: [] for k in all_trackers}
    fold_curves_by_model: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {k: [] for k in all_trackers}
    oof_margins_by_model: dict[str, dict[int, list[float]]] = {
        k: {pid: [] for pid in range(len(confirmed_df))} for k in all_trackers
    }
    oof_preds_by_model: dict[str, dict[int, list[int]]] = {
        k: {pid: [] for pid in range(len(confirmed_df))} for k in all_trackers
    }
    suspect_flag_rates_by_model: dict[str, list[float]] = {k: [] for k in all_trackers}
    selected_family_history: list[str] = []
    chosen_params_by_model: dict[str, list[dict[str, Any]]] = {
        k: [] for k in [*unsupervised_names, *supervised_names]
    }
    # Keep fitted pipelines from Repeat 0 of the nested-auto / per-family runs for permutation XAI
    repeat0_eval_bundles: dict[str, list[tuple[Pipeline, pd.DataFrame, np.ndarray]]] = {
        k: [] for k in [*unsupervised_names, "nested_auto_unsupervised"]
    }

    for split_idx, (repeat_idx, outer_tr_idx, outer_te_idx) in enumerate(outer_splits):
        fold_seed = cfg.random_state + split_idx * 31

        outer_tr_df = confirmed_df.iloc[outer_tr_idx].reset_index(drop=True)
        outer_tr_y = y_confirmed[outer_tr_idx]
        outer_te_df = confirmed_df.iloc[outer_te_idx].reset_index(drop=True)
        outer_te_y = y_confirmed[outer_te_idx]

        # 1. Evaluate all 4 unsupervised families via inner CV on outer_train
        inner_family_winners: dict[str, tuple[dict[str, Any], float]] = {}
        outer_fitted_unsupervised: dict[str, tuple[Pipeline, float, dict[str, Any], np.ndarray]] = {}

        for m_name in unsupervised_names:
            best_params, inner_pr_auc = select_best_params_inner_cv(
                outer_train_df=outer_tr_df,
                outer_train_y=outer_tr_y,
                model_name=m_name,
                param_grid=unsup_grids[m_name],
                is_supervised=False,
                feature_names=cfg.feature_names,
                n_inner_splits=cfg.n_inner_splits,
                random_state=fold_seed,
            )
            inner_family_winners[m_name] = (best_params, inner_pr_auc)
            chosen_params_by_model[m_name].append(best_params)

            pipe, thr, _ = fit_and_calibrate_model(
                train_df=outer_tr_df,
                train_y=outer_tr_y,
                model_name=m_name,
                params=best_params,
                is_supervised=False,
                feature_names=cfg.feature_names,
                calibration_healthy_fraction=cfg.calibration_healthy_fraction,
                random_state=fold_seed,
            )
            te_scores = compute_anomaly_scores(
                pipe, outer_te_df, feature_names=cfg.feature_names, is_supervised=False
            )
            m_eval = evaluate_predictions(outer_te_y, te_scores, thr)
            fold_metrics_by_model[m_name].append(m_eval)
            fold_curves_by_model[m_name].append((outer_te_y.copy(), te_scores.copy()))
            outer_fitted_unsupervised[m_name] = (pipe, thr, m_eval, te_scores)

            for local_i, global_pid in enumerate(outer_te_idx):
                margin = float(te_scores[local_i] - thr)
                oof_margins_by_model[m_name][int(global_pid)].append(margin)
                oof_preds_by_model[m_name][int(global_pid)].append(int(margin >= 0.0))

            if not suspect_df.empty:
                sus_scores = compute_anomaly_scores(
                    pipe, suspect_df, feature_names=cfg.feature_names, is_supervised=False
                )
                suspect_flag_rates_by_model[m_name].append(float((sus_scores >= thr).mean()))

            if repeat_idx == 0:
                repeat0_eval_bundles[m_name].append((pipe, outer_te_df.copy(), outer_te_y.copy()))

        # 2. Nested Auto-Unsupervised Selector (picks family strictly from inner CV + parsimony)
        chosen_family, _, _ = _select_unsupervised_family_with_parsimony(
            inner_family_winners, parsimony_tolerance=cfg.parsimony_tolerance_pr_auc
        )
        selected_family_history.append(chosen_family)
        win_pipe, win_thr, win_eval, win_te_scores = outer_fitted_unsupervised[chosen_family]
        fold_metrics_by_model["nested_auto_unsupervised"].append(dict(win_eval))
        fold_curves_by_model["nested_auto_unsupervised"].append((outer_te_y.copy(), win_te_scores.copy()))
        for local_i, global_pid in enumerate(outer_te_idx):
            margin = float(win_te_scores[local_i] - win_thr)
            oof_margins_by_model["nested_auto_unsupervised"][int(global_pid)].append(margin)
            oof_preds_by_model["nested_auto_unsupervised"][int(global_pid)].append(int(margin >= 0.0))
        if not suspect_df.empty:
            sus_scores = compute_anomaly_scores(
                win_pipe, suspect_df, feature_names=cfg.feature_names, is_supervised=False
            )
            suspect_flag_rates_by_model["nested_auto_unsupervised"].append(float((sus_scores >= win_thr).mean()))
        if repeat_idx == 0:
            repeat0_eval_bundles["nested_auto_unsupervised"].append(
                (win_pipe, outer_te_df.copy(), outer_te_y.copy())
            )

        # 3. Evaluate 2 Supervised Reference Baselines (clearly separated; trained on labels)
        for s_name in supervised_names:
            best_params, _ = select_best_params_inner_cv(
                outer_train_df=outer_tr_df,
                outer_train_y=outer_tr_y,
                model_name=s_name,
                param_grid=sup_grids[s_name],
                is_supervised=True,
                feature_names=cfg.feature_names,
                n_inner_splits=cfg.n_inner_splits,
                random_state=fold_seed,
            )
            chosen_params_by_model[s_name].append(best_params)
            s_pipe, s_thr, _ = fit_and_calibrate_model(
                train_df=outer_tr_df,
                train_y=outer_tr_y,
                model_name=s_name,
                params=best_params,
                is_supervised=True,
                feature_names=cfg.feature_names,
                calibration_healthy_fraction=cfg.calibration_healthy_fraction,
                random_state=fold_seed,
            )
            s_te_scores = compute_anomaly_scores(
                s_pipe, outer_te_df, feature_names=cfg.feature_names, is_supervised=True
            )
            s_eval = evaluate_predictions(outer_te_y, s_te_scores, s_thr)
            fold_metrics_by_model[s_name].append(s_eval)
            fold_curves_by_model[s_name].append((outer_te_y.copy(), s_te_scores.copy()))
            for local_i, global_pid in enumerate(outer_te_idx):
                margin = float(s_te_scores[local_i] - s_thr)
                oof_margins_by_model[s_name][int(global_pid)].append(margin)
                oof_preds_by_model[s_name][int(global_pid)].append(int(margin >= 0.0))
            if not suspect_df.empty:
                sus_scores = compute_anomaly_scores(
                    s_pipe, suspect_df, feature_names=cfg.feature_names, is_supervised=True
                )
                suspect_flag_rates_by_model[s_name].append(float((sus_scores >= s_thr).mean()))

    # Summarize all models
    unsupervised_summary: dict[str, Any] = {}
    for m_name in unsupervised_names:
        patient_oof = _aggregate_unique_patient_oof(
            confirmed_df, y_confirmed, oof_margins_by_model[m_name], oof_preds_by_model[m_name]
        )
        unsupervised_summary[m_name] = {
            "paradigm": "unsupervised_novelty",
            "metrics": _summarize_fold_metrics(fold_metrics_by_model[m_name], cfg.n_outer_splits),
            "unique_patient_bootstrap_roc_auc": patient_level_bootstrap_ci(
                patient_oof["y_true"].to_numpy(),
                patient_oof["oof_mean_margin"].to_numpy(),
                lambda yt, sc: float(roc_auc_score(yt, sc)),
                n_bootstrap=cfg.n_bootstrap,
                random_state=cfg.random_state,
            ),
            "unique_patient_bootstrap_pr_auc": patient_level_bootstrap_ci(
                patient_oof["y_true"].to_numpy(),
                patient_oof["oof_mean_margin"].to_numpy(),
                lambda yt, sc: float(average_precision_score(yt, sc)),
                n_bootstrap=cfg.n_bootstrap,
                random_state=cfg.random_state,
            ),
            "curves": _compute_mean_curves(fold_curves_by_model[m_name]),
            "suspect_mean_flag_rate": round(float(np.mean(suspect_flag_rates_by_model[m_name])), 4)
            if suspect_flag_rates_by_model[m_name]
            else None,
        }

    # Nested auto-unsupervised summary
    auto_oof = _aggregate_unique_patient_oof(
        confirmed_df,
        y_confirmed,
        oof_margins_by_model["nested_auto_unsupervised"],
        oof_preds_by_model["nested_auto_unsupervised"],
    )
    family_counts: dict[str, int] = {}
    for fam in selected_family_history:
        family_counts[fam] = family_counts.get(fam, 0) + 1

    nested_auto_summary = {
        "paradigm": "nested_unsupervised_model_selection",
        "metrics": _summarize_fold_metrics(
            fold_metrics_by_model["nested_auto_unsupervised"], cfg.n_outer_splits
        ),
        "selected_family_counts": family_counts,
        "unique_patient_bootstrap_roc_auc": patient_level_bootstrap_ci(
            auto_oof["y_true"].to_numpy(),
            auto_oof["oof_mean_margin"].to_numpy(),
            lambda yt, sc: float(roc_auc_score(yt, sc)),
            n_bootstrap=cfg.n_bootstrap,
            random_state=cfg.random_state,
        ),
        "unique_patient_bootstrap_pr_auc": patient_level_bootstrap_ci(
            auto_oof["y_true"].to_numpy(),
            auto_oof["oof_mean_margin"].to_numpy(),
            lambda yt, sc: float(average_precision_score(yt, sc)),
            n_bootstrap=cfg.n_bootstrap,
            random_state=cfg.random_state,
        ),
        "curves": _compute_mean_curves(fold_curves_by_model["nested_auto_unsupervised"]),
        "suspect_mean_flag_rate": round(
            float(np.mean(suspect_flag_rates_by_model["nested_auto_unsupervised"])), 4
        )
        if suspect_flag_rates_by_model["nested_auto_unsupervised"]
        else None,
    }

    supervised_summary: dict[str, Any] = {}
    for s_name in supervised_names:
        supervised_summary[s_name] = {
            "paradigm": "supervised_reference_baseline",
            "metrics": _summarize_fold_metrics(fold_metrics_by_model[s_name], cfg.n_outer_splits),
            "curves": _compute_mean_curves(fold_curves_by_model[s_name]),
            "suspect_mean_flag_rate": round(float(np.mean(suspect_flag_rates_by_model[s_name])), 4)
            if suspect_flag_rates_by_model[s_name]
            else None,
        }

    # Select final unsupervised family strictly via majority of inner nested selections
    # (tie-broken by parsimony order — NEVER by peeking at outer-test results).
    max_votes = max(family_counts.values())
    final_model_family = next(
        fam for fam in UNSUPERVISED_SIMPLICITY_ORDER if family_counts.get(fam, 0) == max_votes
    )
    # Tune final model family's hyperparameters strictly via inner CV on the confirmed cohort.
    final_best_params, final_inner_pr_auc = select_best_params_inner_cv(
        outer_train_df=confirmed_df,
        outer_train_y=y_confirmed,
        model_name=final_model_family,
        param_grid=unsup_grids[final_model_family],
        is_supervised=False,
        feature_names=cfg.feature_names,
        n_inner_splits=cfg.n_outer_splits,
        random_state=cfg.random_state,
    )

    final_oof = _aggregate_unique_patient_oof(
        confirmed_df,
        y_confirmed,
        oof_margins_by_model[final_model_family],
        oof_preds_by_model[final_model_family],
    )

    subgroup_analysis = compute_subgroup_analysis(
        final_oof,
        suspect_fold_flag_rates=suspect_flag_rates_by_model[final_model_family],
        n_suspect=len(suspect_df),
    )
    error_analysis = compute_error_analysis(confirmed_df, final_oof)
    threshold_tradeoff = compute_threshold_tradeoff_curve(final_oof)
    robustness = run_robustness_suite(
        confirmed_df=confirmed_df,
        y_confirmed=y_confirmed,
        model_name=final_model_family,
        params=final_best_params,
        config=cfg,
    )

    # Pooled unique-patient confusion matrix for the selected family
    cm_unique = confusion_matrix(
        final_oof["y_true"].to_numpy(dtype=int),
        final_oof["oof_majority_pred"].to_numpy(dtype=int),
        labels=[0, 1],
    ).tolist()

    return {
        "protocol": {
            "name": "Repeated Stratified Group Nested Cross-Validation",
            "n_outer_splits": cfg.n_outer_splits,
            "n_repeats": cfg.n_repeats,
            "total_outer_folds": cfg.n_outer_splits * cfg.n_repeats,
            "n_inner_splits": cfg.n_inner_splits,
            "calibration_healthy_fraction": cfg.calibration_healthy_fraction,
            "duplicate_grouping": "StratifiedGroupKFold grouped by 11-feature signature (prevents 5 duplicate healthy donor pairs crossing splits)",
            "parsimony_tolerance_pr_auc": cfg.parsimony_tolerance_pr_auc,
            "ci_method_folds": "Nadeau & Bengio (2003) corrected resampled t-interval",
            "ci_method_unique_patients": "Stratified bootstrap over unique patient IDs (never repeated rows)",
            "suspect_cohort_handling": "Isolated from training, tuning, and calibration (n=7)",
            "random_state": cfg.random_state,
            "features": list(cfg.feature_names),
        },
        "unsupervised_models": unsupervised_summary,
        "nested_auto_unsupervised": nested_auto_summary,
        "supervised_reference_baselines": supervised_summary,
        "selected_unsupervised_model": {
            "model_name": final_model_family,
            "selection_rule": "Majority vote across inner-CV nested fold selections (parsimony tie-break; zero outer-test peeking)",
            "nested_fold_votes": family_counts,
            "final_cv_tuned_params": final_best_params,
            "final_cv_inner_pr_auc": round(final_inner_pr_auc, 4),
            "unique_patient_oof_confusion_matrix": cm_unique,
        },
        "subgroup_analysis": subgroup_analysis,
        "error_analysis": error_analysis,
        "threshold_tradeoff": threshold_tradeoff,
        "robustness": robustness,
        "_internal_repeat0_bundles": repeat0_eval_bundles[final_model_family],
        "_internal_confirmed_df": confirmed_df,
        "_internal_y_confirmed": y_confirmed,
    }
