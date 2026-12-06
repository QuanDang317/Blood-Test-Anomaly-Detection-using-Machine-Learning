"""Dataset loading, data-quality auditing, strict input validation, and leak-free preprocessing."""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import (
    BIOCHEMICAL_FEATURES,
    DISEASED_CATEGORIES,
    FEATURE_BOUNDS,
    FEATURES,
    HEALTHY_CATEGORY,
    MAX_MISSING_BIOCHEMICAL_FEATURES,
    SEX_MAP,
    SEX_NUMERIC_VALID,
    SUSPECT_CATEGORY,
)


class InputValidationError(ValueError):
    """Raised when inference or dataset input violates the expected schema."""


@dataclass(frozen=True)
class DatasetSplits:
    """Disjoint dataset splits preventing train/validation/test leakage (legacy holdout)."""

    train_healthy: pd.DataFrame
    val_healthy: pd.DataFrame
    test_healthy: pd.DataFrame
    val_diseased: pd.DataFrame
    test_diseased: pd.DataFrame
    suspect: pd.DataFrame


def encode_sex_value(value: Any) -> int:
    """Normalize a single Sex value ('m'/'f' or 1/0) to integer 1 or 0."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        raise InputValidationError("Missing 'Sex' value is not allowed; expected 'm', 'f', 1, or 0.")
    if isinstance(value, bool):
        raise InputValidationError("Boolean value is not valid for 'Sex'; expected 'm', 'f', 1, or 0.")
    if isinstance(value, (int, np.integer)):
        ival = int(value)
        if ival in SEX_NUMERIC_VALID:
            return ival
        raise InputValidationError(f"Invalid numeric Sex value {value!r}; expected 0 or 1.")
    if isinstance(value, (float, np.floating)):
        if math.isfinite(float(value)) and float(value).is_integer() and int(value) in SEX_NUMERIC_VALID:
            return int(value)
        raise InputValidationError(f"Invalid numeric Sex value {value!r}; expected 0 or 1.")
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in SEX_MAP:
            return SEX_MAP[cleaned]
        if cleaned in {"0", "1"}:
            return int(cleaned)
        raise InputValidationError(f"Invalid Sex value {value!r}; expected 'm', 'f', 1, or 0.")
    raise InputValidationError(f"Unsupported type for Sex: {type(value).__name__}.")


def load_and_prepare_dataframe(csv_path: str | Path) -> pd.DataFrame:
    """Load blood-test CSV and encode Sex without global imputation or scaling."""
    path = Path(csv_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    df = pd.read_csv(path)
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

    for col in BIOCHEMICAL_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="raise")
    if "Age" in df.columns:
        df["Age"] = pd.to_numeric(df["Age"], errors="raise")

    return df


def audit_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Audit dataset validity: shape, duplicates, class imbalance, missingness, and Age cohort bias.

    Note: Missingness is reported descriptively by category; observational tabulations
    alone cannot definitively establish MAR vs. MNAR without clinical ordering metadata.
    """
    non_index_cols = [c for c in df.columns if c not in {"Unnamed: 0"}]
    feature_cols = [c for c in FEATURES if c in df.columns]

    category_counts = {str(k): int(v) for k, v in df["Category"].value_counts().items()}
    healthy_mask = df["Category"] == HEALTHY_CATEGORY
    diseased_mask = df["Category"].isin(DISEASED_CATEGORIES)
    suspect_mask = df["Category"] == SUSPECT_CATEGORY

    n_healthy = int(healthy_mask.sum())
    n_diseased = int(diseased_mask.sum())
    n_suspect = int(suspect_mask.sum())
    n_confirmed = n_healthy + n_diseased

    missing_total = {
        col: int(df[col].isna().sum())
        for col in feature_cols
        if int(df[col].isna().sum()) > 0
    }
    missing_by_category: dict[str, dict[str, int]] = {}
    for cat, group in df.groupby("Category"):
        cat_missing = {
            col: int(group[col].isna().sum())
            for col in feature_cols
            if int(group[col].isna().sum()) > 0
        }
        missing_by_category[str(cat)] = {
            "rows": int(len(group)),
            "rows_with_any_missing": int(group[feature_cols].isna().any(axis=1).sum()),
            "total_missing_cells": int(group[feature_cols].isna().sum().sum()),
            "by_feature": cat_missing,
        }

    age_cohort_analysis: dict[str, Any] = {}
    if "Age" in df.columns:
        healthy_min_age = int(df.loc[healthy_mask, "Age"].min()) if n_healthy else None
        healthy_max_age = int(df.loc[healthy_mask, "Age"].max()) if n_healthy else None
        below_donor_min = df[df["Age"] < healthy_min_age] if healthy_min_age is not None else df.iloc[0:0]
        age_cohort_analysis = {
            "healthy_age_min": healthy_min_age,
            "healthy_age_max": healthy_max_age,
            "diseased_age_min": int(df.loc[diseased_mask, "Age"].min()) if n_diseased else None,
            "diseased_age_max": int(df.loc[diseased_mask, "Age"].max()) if n_diseased else None,
            "records_below_healthy_min_age": {
                str(k): int(v) for k, v in below_donor_min["Category"].value_counts().items()
            },
            "methodological_note": (
                "All healthy blood donors in this cohort have Age >= 32, whereas some "
                "confirmed disease cases are aged 19-31. Excluding Age from unsupervised "
                "features prevents exploiting donor age-eligibility selection bias."
            ),
        }

    return {
        "total_rows": int(len(df)),
        "columns": list(df.columns),
        "exact_row_duplicates": int(df.duplicated(subset=non_index_cols).sum()),
        "feature_duplicates": int(df.duplicated(subset=feature_cols).sum()),
        "duplicate_feature_note": (
            "Found 5 duplicate biochemical profiles (5 pairs / 10 rows, all in "
            "'0=Blood Donor') with identical 10-marker serum values and Sex but "
            "different Age values. Nested CV uses StratifiedGroupKFold grouped by "
            "feature signature so identical profiles never cross train/test splits."
        )
        if int(df.duplicated(subset=feature_cols).sum()) > 0
        else "No duplicate feature profiles detected.",
        "category_counts": category_counts,
        "confirmed_cohort": {
            "n_total": n_confirmed,
            "n_healthy": n_healthy,
            "n_diseased": n_diseased,
            "disease_prevalence": round(n_diseased / n_confirmed, 4) if n_confirmed else 0.0,
            "healthy_to_diseased_ratio": round(n_healthy / n_diseased, 2) if n_diseased else None,
        },
        "suspect_cohort_count": n_suspect,
        "missing_values_total": missing_total,
        "missing_by_category": missing_by_category,
        "missingness_note": (
            "Observed missingness is concentrated in confirmed disease records "
            "(notably ALP and CHOL). Because laboratory ordering provenance is absent "
            "from data.csv, observational counts alone cannot establish MAR vs. MNAR; "
            "missingness indicators are intentionally omitted to avoid exploiting "
            "clinical workflow artifacts."
        ),
        "age_cohort_bias": age_cohort_analysis,
    }


def extract_confirmed_and_suspect(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
    """Separate confirmed cohort (0=Blood Donor vs 1/2/3 disease) from isolated suspect cohort."""
    healthy_mask = df["Category"] == HEALTHY_CATEGORY
    diseased_mask = df["Category"].isin(DISEASED_CATEGORIES)
    suspect_mask = df["Category"] == SUSPECT_CATEGORY

    unknown_mask = ~(healthy_mask | diseased_mask | suspect_mask)
    if unknown_mask.any():
        unknown_cats = sorted(df.loc[unknown_mask, "Category"].unique().tolist())
        raise ValueError(f"Unexpected Category labels in dataset: {unknown_cats}")

    confirmed = df.loc[healthy_mask | diseased_mask].copy().reset_index(drop=True)
    y_confirmed = confirmed["Category"].isin(DISEASED_CATEGORIES).astype(int).to_numpy()
    suspect = df.loc[suspect_mask].copy().reset_index(drop=True)

    if (y_confirmed == 0).sum() == 0 or (y_confirmed == 1).sum() == 0:
        raise ValueError("Dataset must contain both healthy and confirmed diseased samples.")

    return confirmed, y_confirmed, suspect


def make_stratification_key(df: pd.DataFrame) -> pd.Series:
    """Create fine-grained stratification key: Category + Sex for healthy, Category for diseased."""
    return np.where(
        df["Category"] == HEALTHY_CATEGORY,
        df["Category"].astype(str) + "_" + df["Sex"].astype(str),
        df["Category"].astype(str),
    )


def make_feature_duplicate_groups(
    df: pd.DataFrame,
    feature_names: Sequence[str] = FEATURES,
) -> np.ndarray:
    """Assign identical group IDs to rows sharing an identical feature profile.

    Prevents near-duplicate records (identical biochemical panel + Sex, differing
    only in Age) from being split across train/validation/test folds.
    """
    keys = df[list(feature_names)].fillna(-999999.0).astype(str).agg("|".join, axis=1)
    codes, _ = pd.factorize(keys, sort=False)
    return np.asarray(codes, dtype=int)


def split_dataset(df: pd.DataFrame, random_state: int = 42) -> DatasetSplits:
    """Legacy single holdout split (60/20/20 healthy, 50/50 diseased, suspect isolated).

    Preserved for backwards compatibility with baseline tests (`56ac0ea`) and
    transparent BEFORE/AFTER comparison. New model selection uses Repeated
    Stratified Nested CV in ``evaluation.py`` instead of reusing this split.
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


def validate_inference_record(
    record: Mapping[str, Any],
    feature_names: Sequence[str] = FEATURES,
    allow_extra_keys: bool = False,
    max_missing_biochem: int = MAX_MISSING_BIOCHEMICAL_FEATURES,
) -> dict[str, float | int]:
    """Validate and normalize a single inference record into exact feature schema & order."""
    if not isinstance(record, Mapping):
        raise InputValidationError(f"Record must be a mapping, got {type(record).__name__}.")

    expected_set = set(feature_names)
    provided_set = set(record.keys())

    missing_keys = expected_set - provided_set
    if missing_keys:
        raise InputValidationError(f"Missing required feature(s): {sorted(missing_keys)}")

    if not allow_extra_keys:
        extra_keys = provided_set - expected_set
        if extra_keys:
            raise InputValidationError(f"Unexpected extra feature(s): {sorted(extra_keys)}")

    validated: dict[str, float | int] = {}
    missing_biochem_count = 0

    for feat in feature_names:
        raw_val = record[feat]
        if feat == "Sex":
            validated[feat] = encode_sex_value(raw_val)
            continue

        if raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == ""):
            validated[feat] = float("nan")
            if feat in BIOCHEMICAL_FEATURES:
                missing_biochem_count += 1
            continue

        if isinstance(raw_val, bool):
            raise InputValidationError(f"Feature '{feat}' cannot be a boolean.")

        try:
            fval = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise InputValidationError(
                f"Feature '{feat}' must be numeric or null, got {raw_val!r}."
            ) from exc

        if math.isnan(fval):
            validated[feat] = float("nan")
            if feat in BIOCHEMICAL_FEATURES:
                missing_biochem_count += 1
            continue

        if not math.isfinite(fval):
            raise InputValidationError(f"Feature '{feat}' must be finite, got {raw_val!r}.")

        if feat in FEATURE_BOUNDS:
            lo, hi = FEATURE_BOUNDS[feat]
            if fval < lo or fval > hi:
                raise InputValidationError(
                    f"Feature '{feat}' value {fval} is outside valid bounds [{lo}, {hi}]."
                )
        validated[feat] = fval

    if missing_biochem_count > max_missing_biochem:
        raise InputValidationError(
            f"Too many missing biochemical markers ({missing_biochem_count} > "
            f"max allowed {max_missing_biochem})."
        )

    return validated


def validate_inference_dataframe(
    df: pd.DataFrame,
    feature_names: Sequence[str] = FEATURES,
    allow_extra_columns: bool = False,
    max_missing_biochem: int = MAX_MISSING_BIOCHEMICAL_FEATURES,
) -> pd.DataFrame:
    """Validate and order a batch DataFrame strictly according to feature_names."""
    if not isinstance(df, pd.DataFrame):
        raise InputValidationError(f"Expected pandas DataFrame, got {type(df).__name__}.")
    if df.empty:
        raise InputValidationError("Input batch is empty; at least one record is required.")

    work = df.copy()
    work.columns = work.columns.str.strip()

    expected_set = set(feature_names)
    provided_set = set(work.columns)
    missing_cols = expected_set - provided_set
    if missing_cols:
        raise InputValidationError(f"Missing required column(s): {sorted(missing_cols)}")
    if not allow_extra_columns:
        extra_cols = provided_set - expected_set
        if extra_cols:
            raise InputValidationError(f"Unexpected extra column(s): {sorted(extra_cols)}")

    normalized_rows: list[dict[str, float | int]] = []
    for row_idx, row in enumerate(work[list(feature_names)].to_dict(orient="records")):
        try:
            normalized_rows.append(
                validate_inference_record(
                    row,
                    feature_names=feature_names,
                    allow_extra_keys=False,
                    max_missing_biochem=max_missing_biochem,
                )
            )
        except InputValidationError as exc:
            raise InputValidationError(f"Row {row_idx}: {exc}") from exc

    return pd.DataFrame(normalized_rows, columns=list(feature_names))


def make_preprocessing_steps() -> list[tuple[str, Any]]:
    """Return leak-free preprocessing steps (fit strictly on training fold)."""
    return [
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
