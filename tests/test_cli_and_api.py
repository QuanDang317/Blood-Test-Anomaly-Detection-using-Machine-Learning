"""Tests for CLI commands and hardened FastAPI inference endpoints."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from blood_anomaly.api import create_app
from blood_anomaly.cli import main as cli_main
from blood_anomaly.config import MAX_BATCH_SIZE

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_ROOT / "data.csv"
SYNTHETIC_DEMO = PROJECT_ROOT / "data" / "synthetic_demo.csv"

VALID_SAMPLE = {
    "ALB": 42.5,
    "ALP": 64.0,
    "ALT": 21.0,
    "AST": 23.5,
    "BIL": 8.2,
    "CHE": 8.6,
    "CHOL": 5.1,
    "CREA": 79.0,
    "GGT": 22.0,
    "PROT": 72.5,
    "Sex": "m",
}


def test_cli_train_predict_one_and_predict_batch(tmp_path: Path, capsys) -> None:
    model_path = tmp_path / "cli_model.joblib"
    rc_train = cli_main(
        [
            "train",
            "--data-path",
            str(DATA_PATH),
            "--model",
            "isolation_forest",
            "--model-out",
            str(model_path),
            "--seed",
            "42",
        ]
    )
    assert rc_train == 0
    train_out = json.loads(capsys.readouterr().out)
    assert train_out["status"] == "trained"
    assert model_path.exists()

    rc_one = cli_main(
        [
            "predict-one",
            "--model-path",
            str(model_path),
            "--json",
            json.dumps(VALID_SAMPLE),
        ]
    )
    assert rc_one == 0
    one_out = json.loads(capsys.readouterr().out)
    assert one_out["score_direction"] == "higher_is_more_anomalous"
    assert "explanation" in one_out
    assert "NON-DIAGNOSTIC" in one_out["disclaimer"]

    batch_out_path = tmp_path / "batch_preds.json"
    rc_batch = cli_main(
        [
            "predict-batch",
            "--model-path",
            str(model_path),
            "--input-csv",
            str(SYNTHETIC_DEMO),
            "--allow-extra-columns",
            "--output-json",
            str(batch_out_path),
        ]
    )
    assert rc_batch == 0
    batch_out = json.loads(capsys.readouterr().out)
    assert batch_out["total_records"] == 6
    assert batch_out_path.exists()


def test_fastapi_endpoints_validation_limits_and_no_disk_storage(tmp_path: Path) -> None:
    model_path = tmp_path / "api_model.joblib"
    cli_main(
        [
            "train",
            "--data-path",
            str(DATA_PATH),
            "--model",
            "isolation_forest",
            "--model-out",
            str(model_path),
            "--seed",
            "42",
        ]
    )
    files_before = set(p.name for p in tmp_path.iterdir())

    app = create_app(model_path=model_path, trusted_root=tmp_path, max_payload_bytes=4096)
    client = TestClient(app)

    # /health and /metadata
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json()["stores_submitted_data"] is False

    r_meta = client.get("/metadata")
    assert r_meta.status_code == 200
    assert r_meta.json()["max_batch_size"] == MAX_BATCH_SIZE

    # /predict valid single
    r_pred = client.post("/predict", json={"record": VALID_SAMPLE, "include_explanation": True})
    assert r_pred.status_code == 200
    body = r_pred.json()
    assert body["label"] in ("normal", "anomaly")
    assert "explanation" in body

    # /predict rejects extra unknown fields (422)
    bad_extra = dict(VALID_SAMPLE, PatientName="DoNotStore")
    assert client.post("/predict", json={"record": bad_extra}).status_code == 422

    # /predict rejects negative lab values (422)
    bad_neg = dict(VALID_SAMPLE, AST=-10.0)
    assert client.post("/predict", json={"record": bad_neg}).status_code == 422

    # /predict rejects booleans before Pydantic v2 coercion (422)
    bad_bool_marker = dict(VALID_SAMPLE, GGT=True)
    assert client.post("/predict", json={"record": bad_bool_marker}).status_code == 422
    bad_bool_sex = dict(VALID_SAMPLE, Sex=True)
    assert client.post("/predict", json={"record": bad_bool_sex}).status_code == 422

    # /predict rejects non-numeric string marker (422)
    bad_str_marker = dict(VALID_SAMPLE, ALP="NA")
    assert client.post("/predict", json={"record": bad_str_marker}).status_code == 422

    # /predict/batch valid
    r_batch = client.post(
        "/predict/batch",
        json={"records": [VALID_SAMPLE, dict(VALID_SAMPLE, AST=220.0, ALT=180.0, BIL=65.0)]},
    )
    assert r_batch.status_code == 200
    assert r_batch.json()["total_records"] == 2

    # /predict/batch rejects > MAX_BATCH_SIZE (422)
    app_large_payload = create_app(model_path=model_path, trusted_root=tmp_path, max_payload_bytes=256 * 1024)
    client_large = TestClient(app_large_payload)
    overflow_records = [VALID_SAMPLE] * (MAX_BATCH_SIZE + 1)
    assert client_large.post("/predict/batch", json={"records": overflow_records}).status_code == 422

    # Oversized payload rejected with 413 Payload Too Large
    huge_payload = {"records": [VALID_SAMPLE] * 40}
    r_413 = client.post("/predict/batch", json=huge_payload)
    assert r_413.status_code == 413

    # Verify zero files were persisted to tmp_path during inference
    files_after = set(p.name for p in tmp_path.iterdir())
    assert files_after == files_before


def test_cli_and_api_end_to_end_with_pca_reconstruction(tmp_path: Path, capsys) -> None:
    model_path = tmp_path / "pca_model.joblib"
    rc = cli_main(
        [
            "train",
            "--data-path",
            str(DATA_PATH),
            "--model",
            "pca_reconstruction",
            "--model-out",
            str(model_path),
            "--seed",
            "42",
        ]
    )
    assert rc == 0
    _ = capsys.readouterr()

    app = create_app(model_path=model_path, trusted_root=tmp_path)
    client = TestClient(app)
    r_ok = client.post("/predict", json={"record": VALID_SAMPLE, "include_explanation": True})
    assert r_ok.status_code == 200
    assert r_ok.json()["model_name"] == "pca_reconstruction"
    assert r_ok.json()["label"] == "normal"


def test_fastapi_streaming_chunked_payload_limit_without_content_length(tmp_path: Path) -> None:
    model_path = tmp_path / "chunk_model.joblib"
    cli_main(
        [
            "train",
            "--data-path",
            str(DATA_PATH),
            "--model",
            "pca_reconstruction",
            "--model-out",
            str(model_path),
            "--seed",
            "42",
        ]
    )
    app = create_app(model_path=model_path, trusted_root=tmp_path, max_payload_bytes=1024)
    client = TestClient(app)

    # 1. Valid chunked request WITHOUT Content-Length within 1024 bytes -> 200
    valid_bytes = json.dumps({"record": VALID_SAMPLE, "include_explanation": False}).encode("utf-8")

    def small_chunks():
        for i in range(0, len(valid_bytes), 32):
            yield valid_bytes[i : i + 32]

    r_ok = client.post(
        "/predict",
        content=small_chunks(),
        headers={"Content-Type": "application/json"},
    )
    assert r_ok.status_code == 200

    # 2. Oversized chunked request WITHOUT Content-Length returns 413
    def huge_chunks():
        for _ in range(20):
            yield b"x" * 256

    r_413 = client.post(
        "/predict/batch",
        content=huge_chunks(),
        headers={"Content-Type": "application/json"},
    )
    assert r_413.status_code == 413

    # 3. Direct ASGI streaming verification: middleware aborts BEFORE reading all chunks
    import asyncio
    from blood_anomaly.api import PayloadLimitMiddleware

    chunks_read = 0
    sent_messages: list[dict] = []

    async def dummy_app(scope, receive, send):
        raise AssertionError("Downstream app must not run on oversized chunked stream")

    async def fake_receive():
        nonlocal chunks_read
        chunks_read += 1
        return {"type": "http.request", "body": b"y" * 256, "more_body": chunks_read < 100}

    async def fake_send(msg):
        sent_messages.append(msg)

    mw = PayloadLimitMiddleware(dummy_app, max_payload_bytes=1024)
    scope = {
        "type": "http",
        "method": "POST",
        "path": "/predict/batch",
        "headers": [(b"content-type", b"application/json"), (b"transfer-encoding", b"chunked")],
    }
    asyncio.run(mw(scope, fake_receive, fake_send))
    assert sent_messages[0]["status"] == 413
    assert chunks_read == 5  # 5 * 256 = 1280 > 1024; stopped reading remaining 95 chunks!

    # 4. Invalid negative Content-Length -> 400
    r_400 = client.post(
        "/predict",
        content=valid_bytes,
        headers={"Content-Type": "application/json", "Content-Length": "-5"},
    )
    assert r_400.status_code == 400


