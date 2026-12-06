# Case Study: Upgrading a Blood-Test Anomaly Detector to Research-Grade & Production-Ready ML

> **Non-Diagnostic Scope:** Educational and applied ML engineering portfolio project built on the public UCI HCV dataset (`n=615`). Not a medical device; no external clinical validation.

---

## 1. Executive Summary (For Clients & Engineering Leads)

Most anomaly-detection repositories stop at a single notebook script with global scaling leakage, an arbitrary `contamination` knob, and a single lucky split. This project demonstrates how a Senior ML Engineer takes an already leak-free baseline (`commit 56ac0ea`, `5/5` tests) and upgrades it into a **statistically rigorous, auditable, and production-hardened ML system** — without over-engineering or inflating metrics.

### Headline Outcomes
- **Uncovered hidden upstream data-quality issues** that ordinary splits miss: `5` pairs of healthy donors with identical 10-marker floating-point serum profiles (differing only in `Age`), `18/18` missing `ALP` values concentrated in disease records, and a donor recruitment age floor (`Age >= 32` for all 533 healthy donors vs `Age 19–31` in 7 diseased cases).
- **Eliminated test-set selection bias** by replacing reuse of the already-observed holdout split (`ROC-AUC=0.9717` at `26.2%` test prevalence) with **Repeated Stratified Group Nested Cross-Validation (`5×3 = 15` folds)** at natural cohort prevalence (`12.3%`) and **Nadeau-Bengio (2003) dependency-corrected 95% confidence intervals**.
- **Proved parsimony beats unnecessary complexity:** Benchmarking 4 unsupervised novelty families (`PCA Reconstruction`, `Isolation Forest`, `LOF novelty`, `One-Class SVM`) inside nested CV showed all four fall within overlapping 95% CIs (`ROC-AUC 0.953–0.960`). Under inner-only parsimony selection (`ΔPR-AUC <= 0.015`), the simplest linear model — **3-component PCA Reconstruction** — won **9/15 outer folds**, delivering `ROC-AUC = 0.9569 [0.9259, 0.9878]`, `100%` recall on `3=Cirrhosis` (`30/30`), and ~20× faster inference than tree ensembles.
- **Shipped hardened engineering primitives:** Modular Python package (`src/blood_anomaly/`), SHA-256 verified local model artifacts (rejecting tampering and schema drift *before* `joblib.load`), single/batch CLI, hardened FastAPI inference service (strict Pydantic v2 validation, 128 KiB payload cap, 100-record batch cap, zero PHI storage), and `21/21` automated `pytest` checks.

---

## 2. Technical Challenges Solved

### Challenge A: Preventing Adaptive Leakage After Observing a Holdout Split
- **Problem:** Once a holdout split (`random_state=42`) has been evaluated and published, tuning new model families on it causes silent overfitting. Moreover, the legacy split had `26.2%` test prevalence (`38/145`) versus `12.3%` in the full confirmed cohort (`75/608`), making PR-AUC incomparable across protocols.
- **Solution:** Built a **Repeated Stratified Group Nested CV (`5×3`)** protocol where hyperparameter tuning, family selection, and threshold calibration execute strictly inside each outer training fold, with `StratifiedGroupKFold` keeping duplicate biochemical profiles together across splits.

### Challenge B: Valid Threshold Calibration Without Refit Drift
- **Problem:** Copying a threshold calibrated on CV folds onto a model refitted on 100% of healthy data breaks threshold validity because score distributions shift with sample size and refitting.
- **Solution:** Every outer fold — and the final deployed artifact (`artifacts/blood_anomaly_v2.joblib`) — fits strictly on a healthy training subset (`80%`, `n=426`) and calibrates its operating threshold directly on the disjoint unseen healthy subset (`20%`, `n=107`) plus confirmed disease (`n=75`) **without refitting afterward**.

### Challenge C: Statistically Honest Uncertainty Quantification
- **Problem:** Naive bootstrapping over `n × R` repeated CV predictions treats each patient seen `R=3` times as `3` independent patients, artificially shrinking confidence intervals.
- **Solution:** Implemented **Nadeau & Bengio (2003) corrected resampled *t*-intervals** across fold metrics, **unique-patient stratified bootstrap CIs** (1 aggregated out-of-fold row per unique patient), and **Wilson score 95% CIs** with explicit `n_diseased < 30` warning flags on subgroups.

### Challenge D: Technical Explainability Without Overclaiming
- **Problem:** Black-box anomaly scores need per-sample justification, yet healthcare-adjacent ML must never conflate mathematical feature sensitivity with clinical causation.
- **Solution:** Combined **outer-test permutation importance** (global sensitivity: `AST`, `BIL`, `GGT`, `CREA`, `ALT`) with per-sample **Leave-One-Feature-Out (LOFO) score deltas** and healthy-donor reference z-scores, embedded with explicit non-diagnostic methodology disclaimers in CLI and API responses.

### Challenge E: Safe Model Persistence & Privacy-First API Serving
- **Problem:** Raw `pickle`/`joblib` deserialization is an arbitrary-code-execution risk, and medical-adjacent APIs risk accidental PHI leakage or payload abuse.
- **Solution:** Enforced trusted local directory boundaries, mandatory `.meta.json` sidecars, schema/version validation, and **pre-deserialization SHA-256 verification** (`persistence.py`). FastAPI (`api.py`) enforces `extra="forbid"`, physiological sanity bounds, `128 KiB` payload limits (`HTTP 413`), `100`-row batch limits (`HTTP 422`), and zero disk/log persistence by default.

---

## 3. Verified Benchmark Snapshot

| Paradigm | Model | ROC-AUC (95% NB CI) | PR-AUC (95% NB CI) | Recall | Specificity | FPR |
| :--- | :--- | :---: | :---: | ---: | ---: | ---: |
| Unsupervised | **PCA Reconstruction (Selected)** | `0.9569` `[0.9259, 0.9878]` | `0.8282` `[0.7354, 0.9209]` | `0.8277` | `0.9212` | `0.0788` |
| Unsupervised | Isolation Forest | `0.9527` `[0.9115, 0.9940]` | `0.8304` `[0.7526, 0.9083]` | `0.8398` | `0.9092` | `0.0908` |
| Unsupervised | LOF (Novelty) | `0.9596` `[0.9302, 0.9889]` | `0.8565` `[0.7902, 0.9228]` | `0.8275` | `0.9236` | `0.0764` |
| Unsupervised | One-Class SVM | `0.9585` `[0.9337, 0.9832]` | `0.8364` `[0.7549, 0.9179]` | `0.8142` | `0.9149` | `0.0851` |
| Unsupervised | Nested Auto-Select (Unbiased) | `0.9548` `[0.9249, 0.9846]` | `0.8266` `[0.7401, 0.9132]` | `0.8399` | `0.9181` | `0.0819` |
| Supervised Ref.* | Logistic Regression (balanced) | `0.9547` `[0.9048, 1.0000]` | `0.8922` `[0.8236, 0.9607]` | `0.8147` | `0.9762` | `0.0238` |
| Supervised Ref.* | Random Forest (balanced) | `0.9864` `[0.9612, 1.0000]` | `0.9623` `[0.9199, 1.0000]` | `0.8462` | `0.9800` | `0.0200` |

*\*Supervised reference baselines are trained with disease labels and separated strictly from healthy-only unsupervised novelty detectors.*

---

## 4. Skills Demonstrated (Freelancer / Fiverr / Contra / LinkedIn)

- **Applied ML & Research Methodology:** Zero-leakage Nested CV, duplicate-grouped splitting, parsimonious model selection, Nadeau-Bengio & Wilson confidence intervals, error & subgroup analysis, robustness stress testing.
- **ML Engineering & MLOps:** Modular Python packaging (`pyproject.toml`, `src/` layout), deterministic reproducible benchmarks, SHA-256 verified artifact versioning, backwards-compatible refactoring.
- **Backend & Security Engineering:** Hardened FastAPI + Pydantic v2 inference API, strict input/schema validation, payload/batch DoS controls, zero-storage privacy defaults, and comprehensive `pytest` coverage (`21` automated tests).
