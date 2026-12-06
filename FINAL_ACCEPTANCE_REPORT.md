# Final Acceptance Report — Blood Test Anomaly Detection (v2.0.0)

> [!CAUTION]
> **Non-Diagnostic Disclaimer:** This project is strictly for educational and applied machine-learning research. It is **NOT** a medical device, clinical decision-support system, or diagnostic tool, has **NO external clinical validation**, and must **NOT** be used to diagnose, triage, treat, cure, or prevent any disease.

- **Target Repository:** `QuanDang317/Blood-Test-Anomaly-Detection-using-Machine-Learning` (`main`)
- **Pre-Acceptance Baseline:** commit `2ee4058` (`22/22` pytest PASS, Independent Code Review `PASS`)
- **Final Acceptance Status:** **`PASS`** (all 8 acceptance gates verified with live execution evidence)

---

## 1. Live Uvicorn Smoke Test & Streaming Chunked Payload Limit

- **Hardening Applied (`src/blood_anomaly/api.py`):** Replaced buffered `BaseHTTPMiddleware` with pure-ASGI `PayloadLimitMiddleware` that checks `Content-Length` up front (`400` on negative/invalid, `413` if `> 128 KiB`) and reads chunked request bodies incrementally, returning `HTTP 413` mid-stream as soon as cumulative bytes exceed `max_payload_bytes` without buffering unbounded streams or allowing FastAPI to mask the abort as `HTTP 400`.
- **Live Server Run:** Started `uvicorn blood_anomaly.api:create_app --factory` on ephemeral free loopback port `127.0.0.1:57966` against `artifacts/blood_anomaly_v2.joblib` (`pca_reconstruction`, `threshold=1.168862`):
  - `GET /health` → `200 OK` (`status="ok"`, `model_name="pca_reconstruction"`, `stores_submitted_data=false`)
  - `GET /metadata` → `200 OK` (`model_name="pca_reconstruction"`)
  - `POST /predict` (synthetic anomaly row from `data/synthetic_demo.csv`) → `200 OK` (`label="anomaly"`, `anomaly_score=13.759208`, LOFO explanation returned)
  - `POST /predict/batch` (`data/synthetic_demo.csv`, 6 synthetic rows) → `200 OK` (`total_records=6`, `flagged_anomalies=2`)
  - `POST /predict/batch` with raw HTTP/1.1 `Transfer-Encoding: chunked` (`> 128 KiB`, no `Content-Length`) → **`413 Payload Too Large`** (`{"detail": "Request payload exceeds maximum limit of 131072 bytes."}`)

---

## 2. Clean Clone Installation, Artifact Reproduction & Inference

- **Package Installation:** Verified `pip install --no-deps --no-build-isolation --target <tmp> .` builds cleanly and imports `blood_anomaly.__version__ == "2.0.0"`.
- **Clean Git Clone Verification (`git clone . <tmp>`):**
  - Re-ran `PYTHONPATH=src python -m blood_anomaly.cli train --data-path data.csv --model pca_reconstruction --model-out artifacts/blood_anomaly_v2.joblib --seed 42`
  - Reproduced **identical bit-for-bit SHA-256** (`fcbec8a24f24713185568f366159ff5fcdf365c7afa7424f039dd14d155cc06e`) matching the workspace artifact and metadata.
  - Verified `predict-one` and `predict-batch` (`data/synthetic_demo.csv` → `total_records=6`, `flagged_anomalies=2`) on the clean clone.

---

## 3. Compliance, Security, Privacy & Documentation Audit

- **Dataset Attribution & License:** UCI Machine Learning Repository *HCV data* (Lichtinghagen et al., 2020; DOI `10.24432/C5D612`, CC BY 4.0) cited in `README.md`, `README.vi.md`, and `CASE_STUDY.md`.
- **Secrets / PII / Forbidden Files Scan (`git ls-files`):**
  - `0` secrets, API keys, private keys, or email PII detected across tracked source/doc files.
  - `0` forbidden or generated files tracked (`artifacts/`, `*.joblib`, `.postman/`, `postman/`, `.env*` all excluded via `.gitignore`).
- **Documentation & Visual Assets:**
  - `README.md` (EN), `README.vi.md` (VI), and `CASE_STUDY.md` all include the non-diagnostic disclaimer and explicit statement that **no external clinical validation** has been performed.
  - All 6 English PNG charts referenced in `README.md` (`model_comparison.png`, `roc_pr_curves.png`, `confusion_matrix_and_subgroups.png`, `threshold_tradeoff.png`, `robustness_analysis.png`, `feature_analysis.png`) exist on disk and are tracked in Git.
  - Legacy holdout (`56ac0ea`: `ROC-AUC=0.9717`, `PR-AUC=0.9329`, `26.2%` test prevalence) and upgraded Repeated Stratified Group Nested CV (`5×3`, `12.3%` natural prevalence, `PCA Reconstruction ROC-AUC=0.9569 [0.9259, 0.9878]`, `Nested Auto-Select ROC-AUC=0.9548 [0.9249, 0.9846]`) remain strictly separated.

---

## 4. Regression Testing Evidence

- **Command:** `python -m pytest -v`
- **Result:** **`23 passed, 0 failed, 0 skipped`** (`39.49s`, including all `5/5` untouched baseline tests in `tests/test_pipeline.py` and the new streaming chunked middleware test verifying mid-stream abort after `5` chunks of `100`).

---

## 5. Limitations Retained Explicitly

- Single retrospective cohort (`n=615`, `75` confirmed disease cases); **no external clinical validation**.
- Unsupervised statistical deviation detection only — not a differential diagnostic tool.
- Small subgroup sizes (`n_diseased < 30` across most sex/age/stage strata) yield wide Wilson confidence intervals.
- Natural missingness in `ALP` (`18/18` in disease records) cannot be classified as MAR vs. MNAR without laboratory ordering provenance.
