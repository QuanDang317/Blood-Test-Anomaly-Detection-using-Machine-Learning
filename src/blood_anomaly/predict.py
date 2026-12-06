"""Validated single and batch inference using SHA-256 verified local model artifacts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import numpy as np
import pandas as pd

from .config import MAX_BATCH_SIZE, NON_DIAGNOSTIC_DISCLAIMER
from .explain import explain_single_sample
from .models import compute_anomaly_scores
from .persistence import load_model_artifact
from .preprocessing import (
    InputValidationError,
    validate_inference_dataframe,
    validate_inference_record,
)


class AnomalyPredictor:
    """Inference wrapper enforcing strict input validation and verified artifact loading."""

    def __init__(
        self,
        model_path: str | Path,
        trusted_root: str | Path | None = None,
    ) -> None:
        bundle, metadata = load_model_artifact(model_path, trusted_root=trusted_root)
        self.pipeline = bundle["pipeline"]
        self.model_name: str = bundle["model_name"]
        self.threshold: float = float(bundle["threshold"])
        self.feature_names: list[str] = list(bundle["feature_names"])
        self.healthy_reference_stats: dict[str, dict[str, float]] = bundle[
            "healthy_reference_stats"
        ]
        self.metadata: dict[str, Any] = metadata

    def predict_one(
        self,
        record: Mapping[str, Any],
        include_explanation: bool = True,
        allow_extra_keys: bool = False,
        top_k: int = 5,
    ) -> dict[str, Any]:
        """Validate and score a single blood-test record."""
        validated = validate_inference_record(
            record,
            feature_names=self.feature_names,
            allow_extra_keys=allow_extra_keys,
        )
        row_df = pd.DataFrame([validated], columns=self.feature_names)
        score = float(
            compute_anomaly_scores(
                self.pipeline, row_df, feature_names=self.feature_names, is_supervised=False
            )[0]
        )
        margin = score - self.threshold
        is_anomaly = bool(score >= self.threshold)

        result: dict[str, Any] = {
            "model_name": self.model_name,
            "artifact_version": self.metadata["artifact_version"],
            "anomaly_score": round(score, 6),
            "threshold": round(self.threshold, 6),
            "score_margin": round(margin, 6),
            "is_anomaly": is_anomaly,
            "label": "anomaly" if is_anomaly else "normal",
            "iforest_label": -1 if is_anomaly else 1,
            "score_direction": "higher_is_more_anomalous",
            "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        }
        if include_explanation:
            exp = explain_single_sample(
                pipeline=self.pipeline,
                sample_df=row_df,
                threshold=self.threshold,
                healthy_reference_stats=self.healthy_reference_stats,
                feature_names=self.feature_names,
                top_k=top_k,
            )
            result["explanation"] = {
                "method": exp["method"],
                "top_contributors": exp["top_contributors"],
                "technical_summary": exp["technical_summary"],
                "methodology_note": exp["methodology_note"],
            }
        return result

    def predict_batch(
        self,
        records: pd.DataFrame | list[Mapping[str, Any]],
        include_explanation: bool = False,
        allow_extra_columns: bool = False,
        max_batch_size: int = MAX_BATCH_SIZE,
    ) -> dict[str, Any]:
        """Validate and score a batch of blood-test records."""
        if isinstance(records, pd.DataFrame):
            raw_df = records
        elif isinstance(records, list):
            if not records:
                raise InputValidationError("Batch records list cannot be empty.")
            raw_df = pd.DataFrame(records)
        else:
            raise InputValidationError(
                f"Expected DataFrame or list of mappings, got {type(records).__name__}."
            )

        if len(raw_df) > max_batch_size:
            raise InputValidationError(
                f"Batch size {len(raw_df)} exceeds maximum allowed limit ({max_batch_size})."
            )

        clean_df = validate_inference_dataframe(
            raw_df,
            feature_names=self.feature_names,
            allow_extra_columns=allow_extra_columns,
        )
        scores = compute_anomaly_scores(
            self.pipeline, clean_df, feature_names=self.feature_names, is_supervised=False
        )
        predictions: list[dict[str, Any]] = []
        for idx in range(len(clean_df)):
            score = float(scores[idx])
            margin = score - self.threshold
            is_anomaly = bool(score >= self.threshold)
            item: dict[str, Any] = {
                "row_index": idx,
                "anomaly_score": round(score, 6),
                "threshold": round(self.threshold, 6),
                "score_margin": round(margin, 6),
                "is_anomaly": is_anomaly,
                "label": "anomaly" if is_anomaly else "normal",
                "iforest_label": -1 if is_anomaly else 1,
            }
            if include_explanation:
                exp = explain_single_sample(
                    pipeline=self.pipeline,
                    sample_df=clean_df.iloc[[idx]],
                    threshold=self.threshold,
                    healthy_reference_stats=self.healthy_reference_stats,
                    feature_names=self.feature_names,
                    top_k=3,
                )
                item["top_contributors"] = exp["top_contributors"]
                item["technical_summary"] = exp["technical_summary"]
            predictions.append(item)

        n_flagged = int(np.sum(scores >= self.threshold))
        return {
            "model_name": self.model_name,
            "artifact_version": self.metadata["artifact_version"],
            "score_direction": "higher_is_more_anomalous",
            "total_records": len(predictions),
            "flagged_anomalies": n_flagged,
            "predictions": predictions,
            "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        }
