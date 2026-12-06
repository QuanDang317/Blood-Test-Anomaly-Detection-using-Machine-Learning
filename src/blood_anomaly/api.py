"""Lightweight, hardened FastAPI inference service for verified local anomaly models.

Security & Privacy Defaults:
- Loads ONLY SHA-256 verified local model artifacts within a trusted directory.
- Enforces strict HTTP payload size limit (128 KiB) and max batch size (100 records).
- Rejects unknown fields (extra='forbid'), non-finite floats, and out-of-range markers.
- Does NOT store, cache, or log submitted blood-test biomarker values by default.
"""

from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from .config import (
    BIOCHEMICAL_FEATURES,
    FEATURE_BOUNDS,
    MAX_API_PAYLOAD_BYTES,
    MAX_BATCH_SIZE,
    MAX_MISSING_BIOCHEMICAL_FEATURES,
    NON_DIAGNOSTIC_DISCLAIMER,
)
from .predict import AnomalyPredictor
from .preprocessing import InputValidationError, encode_sex_value


class BloodTestRecord(BaseModel):
    """Strict Pydantic schema for a single blood-test inference request."""

    model_config = ConfigDict(extra="forbid")

    ALB: float | None = Field(default=None, description="Albumin (g/L)")
    ALP: float | None = Field(default=None, description="Alkaline Phosphatase (U/L)")
    ALT: float | None = Field(default=None, description="Alanine Transaminase (U/L)")
    AST: float | None = Field(default=None, description="Aspartate Transaminase (U/L)")
    BIL: float | None = Field(default=None, description="Bilirubin (umol/L)")
    CHE: float | None = Field(default=None, description="Cholinesterase (kU/L)")
    CHOL: float | None = Field(default=None, description="Cholesterol (mmol/L)")
    CREA: float | None = Field(default=None, description="Creatinine (umol/L)")
    GGT: float | None = Field(default=None, description="Gamma-Glutamyl Transferase (U/L)")
    PROT: float | None = Field(default=None, description="Total Protein (g/L)")
    Sex: str | int = Field(..., description="Biological sex ('m'/'f' or 1/0)")

    @field_validator(*BIOCHEMICAL_FEATURES, mode="before")
    @classmethod
    def _reject_boolean_biochemical(cls, v: Any, info: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError(f"{info.field_name} cannot be boolean.")
        return v

    @field_validator(*BIOCHEMICAL_FEATURES)
    @classmethod
    def _validate_biochemical_value(cls, v: float | None, info: Any) -> float | None:
        if v is None:
            return None
        if not math.isfinite(v):
            raise ValueError(f"{info.field_name} must be finite.")
        lo, hi = FEATURE_BOUNDS[info.field_name]
        if v < lo or v > hi:
            raise ValueError(f"{info.field_name} value {v} outside valid bounds [{lo}, {hi}].")
        return float(v)

    @field_validator("Sex", mode="before")
    @classmethod
    def _validate_sex(cls, v: Any) -> int:
        try:
            return encode_sex_value(v)
        except InputValidationError as exc:
            raise ValueError(str(exc)) from exc

    @model_validator(mode="after")
    def _check_missing_budget(self) -> "BloodTestRecord":
        missing = sum(getattr(self, feat) is None for feat in BIOCHEMICAL_FEATURES)
        if missing > MAX_MISSING_BIOCHEMICAL_FEATURES:
            raise ValueError(
                f"Too many missing biochemical markers ({missing} > {MAX_MISSING_BIOCHEMICAL_FEATURES})."
            )
        return self


class SinglePredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    record: BloodTestRecord
    include_explanation: bool = True


class BatchPredictRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    records: list[BloodTestRecord] = Field(..., min_length=1, max_length=MAX_BATCH_SIZE)
    include_explanation: bool = False


class PayloadLimitMiddleware:
    """Pure-ASGI streaming body-size limiter (handles Content-Length & chunked streams).

    Reads incoming HTTP request chunks incrementally up to ``max_payload_bytes`` and
    immediately returns HTTP 413 as soon as cumulative bytes exceed the limit,
    without buffering unbounded chunked payloads in memory or letting FastAPI
    convert stream errors into HTTP 400.
    """

    def __init__(self, app: ASGIApp, max_payload_bytes: int) -> None:
        self.app = app
        self.max_payload_bytes = max_payload_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        for header_name, header_val in scope.get("headers", []):
            if header_name.lower() == b"content-length":
                try:
                    declared = int(header_val.decode("ascii").strip())
                except (UnicodeDecodeError, ValueError):
                    resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
                    await resp(scope, receive, send)
                    return
                if declared < 0:
                    resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
                    await resp(scope, receive, send)
                    return
                if declared > self.max_payload_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={
                            "detail": (
                                f"Request payload exceeds maximum limit of "
                                f"{self.max_payload_bytes} bytes."
                            )
                        },
                    )
                    await resp(scope, receive, send)
                    return

        if scope.get("method", "GET").upper() in {"GET", "HEAD", "OPTIONS"}:
            await self.app(scope, receive, send)
            return

        chunks: list[bytes] = []
        received_bytes = 0
        disconnected = False

        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "http.disconnect":
                disconnected = True
                break
            if msg_type != "http.request":
                continue
            chunk = message.get("body", b"")
            if chunk:
                received_bytes += len(chunk)
                if received_bytes > self.max_payload_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={
                            "detail": (
                                f"Request payload exceeds maximum limit of "
                                f"{self.max_payload_bytes} bytes."
                            )
                        },
                    )
                    await resp(scope, receive, send)
                    return
                chunks.append(chunk)
            if not message.get("more_body", False):
                break

        full_body = b"".join(chunks)
        body_sent = False

        async def replay_receive() -> Message:
            nonlocal body_sent
            if disconnected:
                return {"type": "http.disconnect"}
            if not body_sent:
                body_sent = True
                return {"type": "http.request", "body": full_body, "more_body": False}
            return await receive()

        await self.app(scope, replay_receive, send)


def create_app(
    model_path: str | Path | None = None,
    trusted_root: str | Path | None = None,
    max_payload_bytes: int = MAX_API_PAYLOAD_BYTES,
) -> FastAPI:
    """Create a configured FastAPI application bound to a verified local artifact."""
    resolved_model = Path(
        model_path or os.environ.get("BLOOD_ANOMALY_MODEL_PATH", "artifacts/blood_anomaly_v2.joblib")
    )
    resolved_root = (
        Path(trusted_root)
        if trusted_root is not None
        else resolved_model.resolve().parent
    )

    predictor = AnomalyPredictor(resolved_model, trusted_root=resolved_root)

    app = FastAPI(
        title="Blood Test Anomaly Detection API (Research Only)",
        version=predictor.metadata.get("artifact_version", "2.0.0"),
        description=NON_DIAGNOSTIC_DISCLAIMER,
    )
    app.add_middleware(PayloadLimitMiddleware, max_payload_bytes=max_payload_bytes)

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_name": predictor.model_name,
            "artifact_version": predictor.metadata["artifact_version"],
            "schema_version": predictor.metadata["schema_version"],
            "stores_submitted_data": False,
        }

    @app.get("/metadata")
    def metadata() -> dict[str, Any]:
        return {
            "model_name": predictor.model_name,
            "artifact_version": predictor.metadata["artifact_version"],
            "schema_version": predictor.metadata["schema_version"],
            "feature_names": predictor.feature_names,
            "score_direction": predictor.metadata["score_direction"],
            "threshold": predictor.threshold,
            "max_batch_size": MAX_BATCH_SIZE,
            "max_payload_bytes": max_payload_bytes,
            "stores_submitted_data": False,
            "disclaimer": NON_DIAGNOSTIC_DISCLAIMER,
        }

    @app.post("/predict")
    def predict_single(payload: SinglePredictRequest) -> dict[str, Any]:
        try:
            return predictor.predict_one(
                payload.record.model_dump(),
                include_explanation=payload.include_explanation,
            )
        except InputValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    @app.post("/predict/batch")
    def predict_batch(payload: BatchPredictRequest) -> dict[str, Any]:
        try:
            raw_records = [rec.model_dump() for rec in payload.records]
            return predictor.predict_batch(
                raw_records,
                include_explanation=payload.include_explanation,
                max_batch_size=MAX_BATCH_SIZE,
            )
        except InputValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

    return app
