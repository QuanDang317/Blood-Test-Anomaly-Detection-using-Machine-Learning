# Blood Test Anomaly Detection — Rigorous Unsupervised ML Research & Inference Pipeline

> [!CAUTION]
> **Medical / Non-Diagnostic Disclaimer:** This repository is strictly for **educational and machine-learning research purposes only**. It is **NOT** a medical device, clinical decision-support system, or diagnostic tool, has **NO external clinical validation**, and must **NOT** be used to diagnose, triage, treat, cure, or prevent any disease.

*Languages & Docs:* **English (`README.md`)** | [Tiếng Việt (`README.vi.md`)](README.vi.md) | [Portfolio Case Study (`CASE_STUDY.md`)](CASE_STUDY.md)

A modular, zero-leakage anomaly-detection benchmark and inference package built on `scikit-learn`, `FastAPI`, and `Pydantic`. It evaluates four unsupervised novelty-detection families against two clearly separated supervised reference baselines under **Repeated Stratified Group Nested Cross-Validation**, with dependency-aware confidence intervals, robustness stress-testing, technical model-behavior explainability, SHA-256 verified local model artifacts, and strict CLI/API input hardening.

---

## 1. Architecture Overview

```mermaid
flowchart LR
    CSV["data.csv\n(UCI HCV, n=615)"] --> Audit["Data Audit\n(Duplicates, Missingness, Age Bias)"]
    Audit --> Split["Isolate Suspect Cohort (n=7)\nConfirmed Cohort (n=608: 533H / 75D)"]

    Split --> Outer["Outer Loop: 5x3 StratifiedGroupKFold\n(Grouped by 11-Feature Signature)"]
    Outer --> Inner["Inner 3-Fold Group CV\n(Hyperparam Tuning + Parsimony Family Selection)"]
    Inner --> Cal["Disjoint Healthy-Train + Unseen Calibration\n(No Post-Calibration Refit Drift)"]
    Cal --> Eval["Untouched Outer-Test Evaluation\n(Nadeau-Bengio 95% CIs, Subgroups, FP/FN)"]

    Eval --> Art["SHA-256 Verified Artifact\n(.joblib + .meta.json)"]
    Art --> CLI["CLI: predict-one / predict-batch\n(Schema & Bounds Validation + LOFO XAI)"]
    Art --> API["Hardened FastAPI Service\n(Payload/Batch Limits, Zero Storage)"]
```

---

## 2. Dataset Attribution, Schema & Data Quality Audit

- **Source & Attribution:** UCI Machine Learning Repository — *HCV data* (Lichtinghagen, R., Klawonn, F., & Hoffmann, G., 2020; DOI: `10.24432/C5D612`, CC BY 4.0).
- **Sample Size:** `615` total records (`14` CSV columns):
  - `0=Blood Donor` (Healthy): **533**
  - `1=Hepatitis`: **24**
  - `2=Fibrosis`: **21**
  - `3=Cirrhosis`: **30**
  - Confirmed evaluation cohort: **608** (`533` healthy / `75` confirmed liver disease; natural prevalence `12.34%`, `7.11:1` imbalance)
  - `0s=suspect Blood Donor`: **7** — **strictly isolated** from training, tuning, and threshold calibration; evaluated separately as a small borderline sensitivity cohort.

### Verified Model Input Schema (11 Features)

10 serum biochemical markers (`ALB`, `ALP`, `ALT`, `AST`, `BIL`, `CHE`, `CHOL`, `CREA`, `GGT`, `PROT`) + `Sex` (`m -> 1`, `f -> 0`).

### Key Data Quality Findings

1. **Near-Duplicate Biochemical Profiles (`5` pairs / `10` rows):** While full-row exact duplicates are `0`, auditing the 11 model features revealed **5 pairs of `0=Blood Donor` records** with identical 10-marker floating-point serum values and `Sex`, differing only in `Age`. To prevent duplicate profiles from crossing train/test splits, all Nested CV splits use **`StratifiedGroupKFold`** grouped by exact 11-feature signature.
2. **Observed Class-Concentrated Missingness (`31` cells):** `ALP` (`18` missing — all `18` in confirmed disease rows, `0` in healthy donors), `CHOL` (`10` missing: `7` healthy / `3` disease), `ALB` (`1`), `ALT` (`1`), `PROT` (`1`). Because laboratory ordering provenance is absent from `data.csv`, observational counts alone **cannot establish MAR vs. MNAR**; missingness indicators are intentionally omitted to avoid exploiting clinical ordering artifacts, and missing values are median-imputed strictly inside each healthy training fold.
3. **Donor Age-Eligibility Cohort Bias:** All `533` healthy blood donors have `Age >= 32`, whereas `7` confirmed disease patients (`6` Hepatitis, `1` Fibrosis) have `Age` between `19` and `31`. Excluding `Age` from unsupervised model inputs prevents flagging younger patients purely via donor recruitment age limits. An ablation check (`11` features without `Age` vs `12` features with `Age`) confirms minimal difference (`ROC-AUC 0.9553` vs `0.9580`; `6/7` under-32 cases flagged in both).

---

## 3. Evaluation Methodology: Baseline Holdout vs. New Nested CV

> [!IMPORTANT]
> **Strict Protocol Separation (BEFORE vs. AFTER):** Baseline commit `56ac0ea` was evaluated on a single holdout split (`random_state=42`, `n=145`: `107` healthy / `38` diseased, test prevalence `26.2%`). Because that holdout test set was already observed, it is **NOT** reused for model selection. The upgraded evaluation uses **Repeated Stratified Group Nested CV (`5 outer folds × 3 repeats = 15 folds`, `n=608`, natural `12.3%` prevalence)**.
>
> **Do NOT compare raw metrics across these two protocols as an "improvement" or "regression":** PR-AUC and Precision depend strongly on class prevalence (`26.2%` in the legacy single split vs `12.3%` in stratified CV), and a single split reflects higher split variance.

### Legacy Baseline (`56ac0ea` — Single Holdout, Observed Previously)

| Protocol | Model | Test Split (`H / D`, Prevalence) | ROC-AUC | PR-AUC | Precision | Recall | F1 | FPR |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Single Holdout (`seed=42`) | Isolation Forest | `107 / 38` (`26.2%`) | `0.9717` | `0.9329` | `0.9032` | `0.7368` | `0.8116` | `0.0280` |

### Upgraded Benchmark: Repeated Stratified Group Nested CV (`5 × 3 = 15` Outer Folds)

- **Zero Outer-Test Leakage:** Hyperparameter tuning (`3-fold` inner Group CV optimizing PR-AUC) and threshold calibration (disjoint `75%` healthy train / `25%` unseen healthy + disease calibration with **no post-calibration refit drift**) occur exclusively inside each outer training fold.
- **Score Direction:** Standardized everywhere so **higher score = more anomalous** (`-decision_function(X)` for unsupervised models; `predict_proba[:, 1]` for supervised baselines).
- **Dependency-Aware Confidence Intervals:** All 95% CIs below use the **Nadeau & Bengio (2003) corrected resampled *t*-interval** accounting for fold overlap across repeats (`var_corr = (1/15 + 1/4) * s^2`). Unique-patient stratified bootstrap CIs (never treating repeated predictions as independent patients) are also recorded in `artifacts/benchmark_report.json`.

#### A. Unsupervised / Novelty Detection Models (Fit Strictly on Healthy Donors)

| Model Family | ROC-AUC (95% NB CI) | PR-AUC (95% NB CI) | Precision | Recall | F1 | Specificity | FPR | FNR | Suspect Flagged (`n=7`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PCA Reconstruction** *(selected)* | `0.9569` `[0.9259, 0.9878]` | `0.8282` `[0.7354, 0.9209]` | `0.6106` | `0.8277` | `0.6965` | `0.9212` | `0.0788` | `0.1723` | `92.4%` |
| **Isolation Forest** | `0.9527` `[0.9115, 0.9940]` | `0.8304` `[0.7526, 0.9083]` | `0.5936` | `0.8398` | `0.6839` | `0.9092` | `0.0908` | `0.1602` | `100.0%` |
| **LOF (Novelty Mode)** | `0.9596` `[0.9302, 0.9889]` | `0.8565` `[0.7902, 0.9228]` | `0.6169` | `0.8275` | `0.7014` | `0.9236` | `0.0764` | `0.1725` | `100.0%` |
| **One-Class SVM (RBF)** | `0.9585` `[0.9337, 0.9832]` | `0.8364` `[0.7549, 0.9179]` | `0.5927` | `0.8142` | `0.6767` | `0.9149` | `0.0851` | `0.1858` | `100.0%` |
| **`Nested Auto-Select` (Unbiased)** | `0.9548` `[0.9249, 0.9846]` | `0.8266` `[0.7401, 0.9132]` | `0.6008` | `0.8399` | `0.6961` | `0.9181` | `0.0819` | `0.1601` | `95.2%` |

- **Parsimony Model Selection Result:** Inside the nested selector (choosing family strictly on inner CV with parsimony tolerance `ΔPR-AUC <= 0.015`), the simplest linear model — **PCA Reconstruction (`n_components=3`)** — won **9/15 outer folds** (`lof_novelty: 2`, `isolation_forest: 2`, `one_class_svm: 2`). All four unsupervised families have heavily overlapping 95% CIs, showing that more complex non-linear models do **not** provide a statistically significant gain on this dataset while `PCA Reconstruction` is ~20× faster and analytically transparent.

#### B. Supervised Reference Baselines (Trained on Disease Labels — Not Directly Comparable)

| Supervised Reference Model | ROC-AUC (95% NB CI) | PR-AUC (95% NB CI) | Precision | Recall | F1 | Specificity | FPR | FNR | Suspect Flagged (`n=7`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (balanced)** | `0.9547` `[0.9048, 1.0000]` | `0.8922` `[0.8236, 0.9607]` | `0.8538` | `0.8147` | `0.8255` | `0.9762` | `0.0238` | `0.1853` | `56.2%` |
| **Random Forest (balanced)** | `0.9864` `[0.9612, 1.0000]` | `0.9623` `[0.9199, 1.0000]` | `0.8819` | `0.8462` | `0.8516` | `0.9800` | `0.0200` | `0.1538` | `25.7%` |

*Methodological note:* Supervised baselines use disease labels during training and achieve much lower FPR (`2.0–2.4%`) on known disease categories, yet flag far fewer borderline `0s=suspect Blood Donor` cases (`25.7–56.2%`) than healthy-only novelty detectors (`92.4–100%`), illustrating the fundamental difference between known-class classification and out-of-distribution novelty detection.

![Model Comparison](images/model_comparison.png)

![ROC and Precision-Recall Curves](images/roc_pr_curves.png)

---

## 4. Subgroup Performance, Error Analysis & Robustness

### Unique-Patient Out-of-Fold Subgroup Analysis (`PCA Reconstruction`, `n=608`)

Subgroups marked `*` have `n_diseased < 30` and wide Wilson 95% confidence intervals; interpret cautiously.

| Subgroup | Healthy (`n`) | Diseased (`n`) | ROC-AUC | Recall (Wilson 95% CI) | FPR (Wilson 95% CI) | Low-Sample Flag |
| :--- | ---: | ---: | ---: | :---: | :---: | :---: |
| Sex: `male` | 318 | 53 | `0.9556` | `0.8679` `[0.7516, 0.9345]` | `0.0786` `[0.0538, 0.1135]` | No |
| Sex: `female`* | 215 | 22 | `0.9615` | `0.7727` `[0.5656, 0.8988]` | `0.0605` `[0.0357, 0.1007]` | Yes (`n+<30`) |
| Age `<=40`* | 154 | 20 | `0.9117` | `0.7000` `[0.4810, 0.8545]` | `0.0844` `[0.0500, 0.1391]` | Yes (`n+<30`) |
| Age `41–55`* | 270 | 28 | `0.9737` | `0.9286` `[0.7735, 0.9802]` | `0.0741` `[0.0485, 0.1116]` | Yes (`n+<30`) |
| Age `>55`* | 109 | 27 | `0.9718` | `0.8519` `[0.6752, 0.9408]` | `0.0459` `[0.0198, 0.1029]` | Yes (`n+<30`) |
| Stage: `1=Hepatitis`* | — | 24 | — | `0.6667` `[0.4671, 0.8203]` | — | Yes (`n<30`) |
| Stage: `2=Fibrosis`* | — | 21 | — | `0.8095` `[0.6000, 0.9233]` | — | Yes (`n<30`) |
| Stage: `3=Cirrhosis` | — | 30 | — | `1.0000` `[0.8865, 1.0000]` | — | No |

### False Positive / False Negative Error Analysis (Unique OOF Majority Predictions)

- **Unique-Patient Confusion Matrix (`n=608`):** `TN = 495`, `FP = 38`, `FN = 12`, `TP = 63`.
- **False Negatives (`n=12`):** `8` `1=Hepatitis`, `4` `2=Fibrosis`, **`0` `3=Cirrhosis`**. Their median panel (`ALB 43.5`, `ALT 9.0`, `AST 34.9`, `BIL 11.0`, `CHE 8.69`) lies near the healthy-donor center, demonstrating why mild/early biochemical profiles are hardest for an unsupervised deviation model.
- **False Positives (`n=38`, `7.1%` of healthy donors):** Healthy donors with mildly elevated transaminases/GGT (`ALT` median `36.4` vs healthy `23.1`; `AST` `32.65` vs `24.8`; `GGT` `30.75` vs `21.4`) sitting in the statistical tail of the healthy cohort.

![Confusion Matrix and Subgroup Recall](images/confusion_matrix_and_subgroups.png)

![Operating-Point Threshold Trade-Off](images/threshold_tradeoff.png)

### Robustness Stress-Tests (`PCA Reconstruction`, 5-Fold Group CV)

- **Multi-seed stability (5 seeds: `42, 7, 123, 2024, 999`):** ROC-AUC `0.9553–0.9635`, PR-AUC `0.8376–0.8535`, F1 `0.6922–0.7095`.
- **Synthetic MCAR missingness (`0% -> 20%`):** ROC-AUC drops gently from `0.9553` to `0.9449`; PR-AUC from `0.8376` to `0.8153`.
- **Gaussian measurement noise (`σ = 0.0 -> 0.5` healthy std units):** ROC-AUC holds `0.9553 -> 0.9429`, while F1 drops (`0.6924 -> 0.5958`) at `σ=0.5` as FPR rises (`0.092 -> 0.163`) because heavy isotropic noise increases PCA reconstruction residuals for healthy samples.

![Robustness Analysis](images/robustness_analysis.png)

---

## 5. Technical Explainable AI (Model Behavior Only)

- **Global Outer-Test Permutation Importance:** Measures mean PR-AUC / ROC-AUC drop when permuting each feature strictly on untouched outer-test folds. Top model sensitivities: **`AST`** (`ΔPR-AUC = 0.2705`), **`BIL`** (`0.1541`), **`GGT`** (`0.1082`), **`CREA`** (`0.0839`), **`ALT`** (`0.0805`).
- **Local Leave-One-Feature-Out (LOFO) Attribution + Healthy Z-Score:** For each scored sample, replaces feature `j` with the healthy-training reference median and reports `lofo_score_delta = score(x) - score(x_replace_j)` alongside its standardized deviation relative to the healthy-donor training distribution.
- **Strict Non-Clinical Interpretation:** These attributions explain *why the mathematical model increased or decreased its anomaly score* relative to the healthy training distribution; they do **not** represent disease causality or medical interpretation.

![Feature Analysis](images/feature_analysis.png)

---

## 6. Final Artifact Calibration, Security & API Hardening

- **Valid Threshold Alignment (Zero Refit Drift):** The deployed artifact (`artifacts/blood_anomaly_v2.joblib`, `PCA Reconstruction n_components=3`) is fit on `80%` of healthy blood donors (`n=426`) and its threshold (`1.168862`) is calibrated directly on the disjoint unseen `20%` healthy donors (`n=107`) + confirmed disease (`n=75`) **without refitting afterward**, ensuring exact score-distribution alignment. Reported generalization metrics come exclusively from Nested CV above, never from this calibration split.
- **Artifact Integrity & Trust Boundary:** `persistence.py` refuses remote URLs, path traversal outside `trusted_root`, missing `.meta.json` sidecars, schema-version mismatches, or **SHA-256 digest mismatches BEFORE calling `joblib.load()`**.
- **Hardened FastAPI Service (`src/blood_anomaly/api.py`):**
  - Strict Pydantic v2 schema (`extra="forbid"`, physiological sanity bounds, finite float enforcement, max 3 missing biochemical markers).
  - Hard request payload cap (`128 KiB`, HTTP `413`) and batch cap (`100` records, HTTP `422`).
  - **Zero storage / zero PHI logging by default:** submitted biomarker payloads are never written to disk or logged.

---

## 7. Quickstart, Synthetic Demo & Testing

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Run full Repeated Stratified Group Nested CV benchmark, XAI, charts & verified artifact
PYTHONPATH=src python -m blood_anomaly.cli benchmark

# 3. Single-record CLI prediction with technical LOFO explanation (synthetic values)
PYTHONPATH=src python -m blood_anomaly.cli predict-one \
  --model-path artifacts/blood_anomaly_v2.joblib \
  --json '{"ALB":31.0,"ALP":138.0,"ALT":145.0,"AST":162.0,"BIL":48.5,"CHE":3.9,"CHOL":3.2,"CREA":88.0,"GGT":210.0,"PROT":63.0,"Sex":"m"}'

# 4. Batch CLI prediction on synthetic demo CSV (100% synthetic rows, zero real patient data)
PYTHONPATH=src python -m blood_anomaly.cli predict-batch \
  --model-path artifacts/blood_anomaly_v2.joblib \
  --input-csv data/synthetic_demo.csv \
  --allow-extra-columns --explain

# 5. Start hardened FastAPI inference server locally
PYTHONPATH=src uvicorn blood_anomaly.api:create_app --factory --host 127.0.0.1 --port 8000

# 6. Run full test suite (5 baseline regression tests + 16 v2 tests)
python -m pytest -v
```

---

## 8. Limitations

1. **No External Clinical Validation:** All experiments use a single small retrospective cohort (`UCI HCV`, `n=615`, `75` confirmed disease cases). Performance across different hospitals, analyzers, reagents, reference ranges, and demographics is unknown.
2. **Unsupervised Deviation vs. Differential Diagnosis:** Detecting deviation from healthy blood donors cannot distinguish liver disease etiology or separate hepatic from non-hepatic biochemical abnormalities.
3. **Small Subgroup Sample Sizes:** Most demographic and disease-stage subgroups have `n_diseased < 30`, resulting in wide Wilson confidence intervals.
4. **Early-Stage Sensitivity Trade-Off:** Recall on `1=Hepatitis` (`66.7%`) and `2=Fibrosis` (`81.0%`) is lower than on `3=Cirrhosis` (`100.0%`); lowering the threshold increases sensitivity at the cost of higher false positive rates.
5. **Unexplained Missingness Provenance:** Observed missingness in `ALP` (`18/18` in diseased rows) cannot be classified as MAR vs. MNAR without laboratory ordering records.

---

## 9. Project Structure

```text
blood-test-anomaly-detection/
├── src/blood_anomaly/
│   ├── __init__.py          # Package version & public constants
│   ├── config.py            # Feature schema, bounds, CV & hyperparameter grids
│   ├── preprocessing.py     # Loader, dataset audit, duplicate grouping, strict validation
│   ├── models.py            # 4 unsupervised novelty models + 2 supervised reference baselines
│   ├── evaluation.py        # Repeated Stratified Group Nested CV, Nadeau-Bengio CIs, robustness
│   ├── explain.py           # Outer-test permutation importance & local LOFO attribution
│   ├── persistence.py       # SHA-256 verified local artifact & sidecar metadata loader/saver
│   ├── charts.py            # Headless English matplotlib visualizations
│   ├── train.py             # End-to-end benchmark & disjoint-calibrated artifact trainer
│   ├── predict.py           # Validated single/batch inference wrapper
│   ├── cli.py               # Unified CLI (benchmark, train, predict-one, predict-batch)
│   └── api.py               # Hardened FastAPI inference service
├── data/
│   └── synthetic_demo.csv   # 100% synthetic demo batch for CLI/API verification
├── images/                  # 6 publication-grade English benchmark & XAI charts
├── tests/                   # 21 pytest tests (5 preserved baseline + 16 upgraded tests)
├── anomaly_detection.py     # Backwards-compatible legacy facade (baseline 56ac0ea)
├── pyproject.toml           # Package & pytest configuration
├── requirements.txt         # Pinned runtime & test dependencies
├── README.md                # English technical documentation
├── README.vi.md             # Vietnamese technical documentation
└── CASE_STUDY.md            # Portfolio case study (Freelancer / Fiverr / Contra / LinkedIn)
```
