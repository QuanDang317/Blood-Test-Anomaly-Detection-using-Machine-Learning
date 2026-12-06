"""Tests for dataset auditing, preprocessing, and strict inference input validation."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import pytest

from blood_anomaly.config import FEATURES, HEALTHY_CATEGORY, SUSPECT_CATEGORY
from blood_anomaly.preprocessing import (
    InputValidationError,
    audit_dataset,
    extract_confirmed_and_suspect,
    load_and_prepare_dataframe,
    validate_inference_dataframe,
    validate_inference_record,
)

DATA_PATH = Path(__file__).resolve().parents[1] / "data.csv"

VALID_RECORD = {
    "ALB": 42.0,
    "ALP": 65.0,
    "ALT": 22.0,
    "AST": 24.0,
    "BIL": 8.0,
    "CHE": 8.5,
    "CHOL": 5.0,
    "CREA": 78.0,
    "GGT": 21.0,
    "PROT": 72.0,
    "Sex": "m",
}


def test_audit_dataset_reports_exact_counts_duplicates_and_missingness() -> None:
    df = load_and_prepare_dataframe(DATA_PATH)
    audit = audit_dataset(df)

    assert audit["total_rows"] == 615
    assert audit["exact_row_duplicates"] == 0
    assert audit["feature_duplicates"] == 5
    assert "duplicate biochemical profiles" in audit["duplicate_feature_note"]
    assert audit["confirmed_cohort"]["n_healthy"] == 533
    assert audit["confirmed_cohort"]["n_diseased"] == 75
    assert audit["suspect_cohort_count"] == 7
    assert audit["missing_values_total"]["ALP"] == 18
    assert audit["age_cohort_bias"]["healthy_age_min"] == 32
    assert sum(audit["age_cohort_bias"]["records_below_healthy_min_age"].values()) == 7


def test_extract_confirmed_and_suspect_keeps_suspect_isolated() -> None:
    df = load_and_prepare_dataframe(DATA_PATH)
    confirmed, y_confirmed, suspect = extract_confirmed_and_suspect(df)

    assert len(confirmed) == 608
    assert len(suspect) == 7
    assert SUSPECT_CATEGORY not in set(confirmed["Category"].unique())
    assert set(suspect["Category"].unique()) == {SUSPECT_CATEGORY}
    assert int((y_confirmed == 0).sum()) == 533
    assert int((y_confirmed == 1).sum()) == 75
    assert set(confirmed.loc[y_confirmed == 0, "Category"].unique()) == {HEALTHY_CATEGORY}


def test_validate_inference_record_normalizes_sex_and_missing_values() -> None:
    rec = dict(VALID_RECORD)
    rec["Sex"] = " F "
    rec["ALP"] = None
    cleaned = validate_inference_record(rec)

    assert list(cleaned.keys()) == FEATURES
    assert cleaned["Sex"] == 0
    assert math.isnan(cleaned["ALP"])


def test_validate_inference_record_rejects_invalid_inputs() -> None:
    # Missing required feature
    missing_feat = dict(VALID_RECORD)
    del missing_feat["AST"]
    with pytest.raises(InputValidationError, match="Missing required"):
        validate_inference_record(missing_feat)

    # Unexpected extra key
    extra_feat = dict(VALID_RECORD)
    extra_feat["Age"] = 45
    with pytest.raises(InputValidationError, match="Unexpected extra"):
        validate_inference_record(extra_feat)

    # Infinite value
    inf_rec = dict(VALID_RECORD)
    inf_rec["ALT"] = float("inf")
    with pytest.raises(InputValidationError, match="finite"):
        validate_inference_record(inf_rec)

    # Negative biochemical value
    neg_rec = dict(VALID_RECORD)
    neg_rec["ALB"] = -5.0
    with pytest.raises(InputValidationError, match="outside valid bounds"):
        validate_inference_record(neg_rec)

    # Invalid Sex value
    bad_sex = dict(VALID_RECORD)
    bad_sex["Sex"] = "unknown"
    with pytest.raises(InputValidationError, match="Invalid Sex"):
        validate_inference_record(bad_sex)

    # Boolean disguised as numeric
    bool_rec = dict(VALID_RECORD)
    bool_rec["GGT"] = True
    with pytest.raises(InputValidationError, match="boolean"):
        validate_inference_record(bool_rec)

    # Exceeding missing biochemical budget (>3 missing)
    too_missing = dict(VALID_RECORD)
    for col in ("ALB", "ALP", "ALT", "AST"):
        too_missing[col] = None
    with pytest.raises(InputValidationError, match="Too many missing"):
        validate_inference_record(too_missing)

    # Literal "NA" string is rejected while literal "NaN" maps to NaN
    na_rec = dict(VALID_RECORD, ALP="NA")
    with pytest.raises(InputValidationError, match="must be numeric"):
        validate_inference_record(na_rec)

    nan_str_rec = dict(VALID_RECORD, ALP="NaN")
    cleaned_nan = validate_inference_record(nan_str_rec)
    assert math.isnan(cleaned_nan["ALP"])


def test_validate_inference_dataframe_reorders_columns_and_rejects_empty() -> None:
    reversed_cols = list(reversed(FEATURES))
    df_rev = pd.DataFrame([{k: VALID_RECORD[k] for k in reversed_cols}])
    cleaned = validate_inference_dataframe(df_rev)
    assert list(cleaned.columns) == FEATURES
    assert int(cleaned.loc[0, "Sex"]) == 1

    with pytest.raises(InputValidationError, match="empty"):
        validate_inference_dataframe(pd.DataFrame(columns=FEATURES))
