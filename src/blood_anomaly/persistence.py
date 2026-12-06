"""Versioned, checksum-verified local model persistence (trusted local artifacts only)."""

from __future__ import annotations

import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import joblib
import sklearn
from sklearn.pipeline import Pipeline

from . import __version__ as PACKAGE_VERSION
from .config import (
    ARTIFACT_SCHEMA_VERSION,
    FEATURES,
    NON_DIAGNOSTIC_DISCLAIMER,
    SEX_MAP,
)


class ArtifactVerificationError(RuntimeError):
    """Raised when a model artifact fails integrity, path-trust, or schema checks."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def metadata_path_for(model_path: str | Path) -> Path:
    """Return canonical sidecar JSON metadata path for a .joblib artifact."""
    p = Path(model_path)
    return p.with_suffix(".meta.json")


def _validate_local_artifact_path(
    model_path: str | Path,
    trusted_root: str | Path | None = None,
) -> Path:
    raw = str(model_path)
    if "://" in raw:
        raise ArtifactVerificationError(
            "Remote URLs are forbidden; only trusted local model artifacts may be loaded."
        )
    resolved = Path(model_path).resolve()
    if resolved.suffix.lower() != ".joblib":
        raise ArtifactVerificationError(
            f"Unsupported artifact extension {resolved.suffix!r}; expected '.joblib'."
        )
    if trusted_root is not None:
        root_resolved = Path(trusted_root).resolve()
        try:
            resolved.relative_to(root_resolved)
        except ValueError as exc:
            raise ArtifactVerificationError(
                f"Artifact path {resolved} escapes trusted directory {root_resolved}."
            ) from exc
    return resolved


def save_model_artifact(
    pipeline: Pipeline,
    model_name: str,
    model_params: dict[str, Any],
    threshold: float,
    healthy_reference_stats: dict[str, dict[str, float]],
    calibration_metadata: dict[str, Any],
    model_path: str | Path,
    feature_names: Sequence[str] = FEATURES,
    cv_summary: dict[str, Any] | None = None,
    artifact_version: str = PACKAGE_VERSION,
) -> tuple[Path, Path, dict[str, Any]]:
    """Serialize model bundle + write SHA-256 verified sidecar metadata JSON."""
    out_path = _validate_local_artifact_path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = metadata_path_for(out_path)

    feat_list = list(feature_names)
    bundle = {
        "pipeline": pipeline,
        "model_name": model_name,
        "model_params": dict(model_params),
        "threshold": float(threshold),
        "feature_names": feat_list,
        "healthy_reference_stats": healthy_reference_stats,
        "artifact_version": artifact_version,
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "score_direction": "higher_is_more_anomalous",
    }
    joblib.dump(bundle, out_path, compress=3)
    sha256 = _sha256_file(out_path)

    # Strip non-JSON-serializable DataFrame fields if present in calibration_metadata
    clean_cal_meta = {
        k: v for k, v in calibration_metadata.items() if k != "fit_healthy_df"
    }

    metadata: dict[str, Any] = {
        "artifact_version": artifact_version,
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": model_name,
        "model_params": dict(model_params),
        "paradigm": "unsupervised_novelty_detection",
        "feature_names": feat_list,
        "sex_map": dict(SEX_MAP),
        "score_direction": "higher_is_more_anomalous",
        "threshold": round(float(threshold), 6),
        "calibration": clean_cal_meta,
        "healthy_reference_stats": healthy_reference_stats,
        "cv_summary": cv_summary or {},
        "runtime": {
            "python_version": sys.version.split()[0],
            "scikit_learn_version": sklearn.__version__,
            "joblib_version": joblib.__version__,
        },
        "artifact_file": out_path.name,
        "sha256": sha256,
        "non_diagnostic_disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
    }
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return out_path, meta_path, metadata


def load_model_artifact(
    model_path: str | Path,
    trusted_root: str | Path | None = None,
    expected_features: Sequence[str] = FEATURES,
    strict_sklearn_version: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify path trust, schema, version, and SHA-256 BEFORE deserializing joblib bundle."""
    resolved = _validate_local_artifact_path(model_path, trusted_root=trusted_root)
    if not resolved.exists() or not resolved.is_file():
        raise ArtifactVerificationError(f"Model artifact not found: {resolved}")

    meta_path = metadata_path_for(resolved)
    if not meta_path.exists() or not meta_path.is_file():
        raise ArtifactVerificationError(
            f"Missing sidecar metadata file ({meta_path.name}); refusing to load unverified pickle/joblib."
        )

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactVerificationError(f"Corrupted artifact metadata JSON: {exc}") from exc

    if not isinstance(metadata, dict):
        raise ArtifactVerificationError("Artifact metadata JSON must be an object.")

    if metadata.get("schema_version") != ARTIFACT_SCHEMA_VERSION:
        raise ArtifactVerificationError(
            f"Incompatible artifact schema_version={metadata.get('schema_version')!r}; "
            f"expected {ARTIFACT_SCHEMA_VERSION!r}."
        )

    if metadata.get("score_direction") != "higher_is_more_anomalous":
        raise ArtifactVerificationError(
            f"Unexpected score_direction={metadata.get('score_direction')!r}."
        )

    if list(metadata.get("feature_names", [])) != list(expected_features):
        raise ArtifactVerificationError(
            f"Artifact feature_names {metadata.get('feature_names')} do not match "
            f"expected schema {list(expected_features)}."
        )

    runtime_info = metadata.get("runtime")
    if not isinstance(runtime_info, dict):
        runtime_info = {}
    recorded_sklearn = runtime_info.get("scikit_learn_version")
    if strict_sklearn_version and recorded_sklearn != sklearn.__version__:
        raise ArtifactVerificationError(
            f"scikit-learn version mismatch: artifact={recorded_sklearn}, runtime={sklearn.__version__}."
        )

    expected_sha = metadata.get("sha256")
    if not isinstance(expected_sha, str) or len(expected_sha) != 64:
        raise ArtifactVerificationError("Metadata is missing a valid SHA-256 checksum.")

    actual_sha = _sha256_file(resolved)
    if actual_sha != expected_sha:
        raise ArtifactVerificationError(
            f"SHA-256 integrity mismatch for {resolved.name}: "
            f"expected {expected_sha[:12]}..., got {actual_sha[:12]}... "
            "Refusing to deserialize potentially tampered artifact."
        )

    bundle = joblib.load(resolved)
    if not isinstance(bundle, dict):
        raise ArtifactVerificationError("Deserialized artifact bundle is not a dictionary.")

    required_bundle_keys = {
        "pipeline",
        "model_name",
        "threshold",
        "feature_names",
        "healthy_reference_stats",
        "schema_version",
    }
    missing_bundle = required_bundle_keys - set(bundle.keys())
    if missing_bundle:
        raise ArtifactVerificationError(f"Artifact bundle missing keys: {sorted(missing_bundle)}")

    if bundle["schema_version"] != metadata["schema_version"]:
        raise ArtifactVerificationError("Bundle schema_version disagrees with metadata.")
    if list(bundle["feature_names"]) != list(metadata["feature_names"]):
        raise ArtifactVerificationError("Bundle feature_names disagree with metadata.")
    if bundle["model_name"] != metadata.get("model_name"):
        raise ArtifactVerificationError("Bundle model_name disagrees with metadata.")
    if bundle.get("score_direction") != "higher_is_more_anomalous":
        raise ArtifactVerificationError("Bundle score_direction is invalid or missing.")
    meta_thr = metadata.get("threshold")
    if not isinstance(meta_thr, (int, float)) or isinstance(meta_thr, bool):
        raise ArtifactVerificationError("Metadata threshold is missing or non-numeric.")
    if not math.isclose(float(bundle["threshold"]), float(meta_thr), abs_tol=1e-5):
        raise ArtifactVerificationError("Bundle threshold disagrees with metadata.")

    return bundle, metadata
