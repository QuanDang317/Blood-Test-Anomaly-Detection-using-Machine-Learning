"""Tests for technical XAI (global permutation + local LOFO) and SHA-256 verified persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from blood_anomaly.config import FEATURES
from blood_anomaly.evaluation import fit_and_calibrate_model
from blood_anomaly.explain import (
    compute_global_permutation_importance,
    compute_healthy_reference_stats,
    explain_single_sample,
)
from blood_anomaly.persistence import (
    ArtifactVerificationError,
    load_model_artifact,
    metadata_path_for,
    save_model_artifact,
)
from blood_anomaly.preprocessing import extract_confirmed_and_suspect, load_and_prepare_dataframe

DATA_PATH = Path(__file__).resolve().parents[1] / "data.csv"


def _fit_demo_bundle():
    df = load_and_prepare_dataframe(DATA_PATH)
    confirmed, y, _ = extract_confirmed_and_suspect(df)
    pipe, thr, meta = fit_and_calibrate_model(
        train_df=confirmed,
        train_y=y,
        model_name="isolation_forest",
        params={"n_estimators": 80},
        is_supervised=False,
        feature_names=tuple(FEATURES),
        calibration_healthy_fraction=0.20,
        random_state=42,
    )
    h_stats = compute_healthy_reference_stats(meta["fit_healthy_df"], FEATURES)
    return pipe, thr, meta, h_stats, confirmed, y


def test_explainability_global_permutation_and_local_lofo() -> None:
    pipe, thr, _, h_stats, confirmed, y = _fit_demo_bundle()

    global_imp = compute_global_permutation_importance(
        fold_bundles=[(pipe, confirmed, y)],
        feature_names=FEATURES,
        n_repeats=3,
        random_state=42,
    )
    assert len(global_imp["features_ranked"]) == len(FEATURES)
    assert "NOT a clinical finding" in global_imp["methodology_note"]

    high_sample = pd.DataFrame(
        [
            {
                "ALB": 28.0,
                "ALP": 160.0,
                "ALT": 140.0,
                "AST": 180.0,
                "BIL": 75.0,
                "CHE": 3.0,
                "CHOL": 3.0,
                "CREA": 90.0,
                "GGT": 240.0,
                "PROT": 60.0,
                "Sex": 1,
            }
        ],
        columns=FEATURES,
    )
    exp = explain_single_sample(pipe, high_sample, thr, h_stats, feature_names=FEATURES, top_k=5)
    assert exp["is_anomaly"] is True
    assert len(exp["top_contributors"]) == 5
    assert "NON-DIAGNOSTIC" in exp["disclaimer"]
    assert "NOT a clinical finding" in exp["methodology_note"]


def test_persistence_roundtrip_and_security_rejections(tmp_path: Path) -> None:
    pipe, thr, meta, h_stats, _, _ = _fit_demo_bundle()
    model_path = tmp_path / "model_v2.joblib"

    saved_p, meta_p, saved_meta = save_model_artifact(
        pipeline=pipe,
        model_name="isolation_forest",
        model_params={"n_estimators": 80},
        threshold=thr,
        healthy_reference_stats=h_stats,
        calibration_metadata=meta,
        model_path=model_path,
    )
    assert saved_p.exists() and meta_p.exists()

    # Valid trusted load passes
    bundle, loaded_meta = load_model_artifact(saved_p, trusted_root=tmp_path)
    assert bundle["model_name"] == "isolation_forest"
    assert loaded_meta["sha256"] == saved_meta["sha256"]

    # Reject path escaping trusted_root
    with pytest.raises(ArtifactVerificationError, match="escapes trusted directory"):
        load_model_artifact(saved_p, trusted_root=tmp_path / "subdir")

    # Reject remote URL
    with pytest.raises(ArtifactVerificationError, match="Remote URLs"):
        load_model_artifact("https://example.com/model.joblib")

    # Reject schema_version mismatch BEFORE joblib.load
    tampered_meta = json.loads(meta_p.read_text(encoding="utf-8"))
    tampered_meta["schema_version"] = "0.0.1-broken"
    meta_p.write_text(json.dumps(tampered_meta), encoding="utf-8")
    with pytest.raises(ArtifactVerificationError, match="Incompatible artifact schema_version"):
        load_model_artifact(saved_p, trusted_root=tmp_path)

    # Reject corrupted / non-dict / mismatched metadata JSON BEFORE or AFTER hash check
    meta_p.write_text("[]", encoding="utf-8")
    with pytest.raises(ArtifactVerificationError, match="must be an object"):
        load_model_artifact(saved_p, trusted_root=tmp_path)

    meta_p.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(ArtifactVerificationError, match="Corrupted artifact metadata"):
        load_model_artifact(saved_p, trusted_root=tmp_path)

    bad_sha_meta = dict(saved_meta, sha256="0" * 64)
    meta_p.write_text(json.dumps(bad_sha_meta), encoding="utf-8")
    with pytest.raises(ArtifactVerificationError, match="SHA-256 integrity mismatch"):
        load_model_artifact(saved_p, trusted_root=tmp_path)

    bad_model_meta = dict(saved_meta, model_name="one_class_svm")
    meta_p.write_text(json.dumps(bad_model_meta), encoding="utf-8")
    with pytest.raises(ArtifactVerificationError, match="model_name disagrees"):
        load_model_artifact(saved_p, trusted_root=tmp_path)

    bad_thr_meta = dict(saved_meta, threshold=float(saved_meta["threshold"]) + 5.0)
    meta_p.write_text(json.dumps(bad_thr_meta), encoding="utf-8")
    with pytest.raises(ArtifactVerificationError, match="threshold disagrees"):
        load_model_artifact(saved_p, trusted_root=tmp_path)

    # Restore valid metadata, then tamper with joblib bytes -> SHA-256 must reject!
    meta_p.write_text(json.dumps(saved_meta), encoding="utf-8")
    with saved_p.open("ab") as fh:
        fh.write(b"TAMPERED")
    with pytest.raises(ArtifactVerificationError, match="SHA-256 integrity mismatch"):
        load_model_artifact(saved_p, trusted_root=tmp_path)

    # Reject missing metadata file
    meta_p.unlink()
    with pytest.raises(ArtifactVerificationError, match="Missing sidecar metadata"):
        load_model_artifact(saved_p, trusted_root=tmp_path)
