# Blood Test Anomaly Detection (Isolation Forest)

> [!CAUTION]
> **Medical / Non-Diagnostic Disclaimer:** This repository is for **educational and exploratory machine-learning research only**. It is **not** a medical device, clinical decision-support system, or diagnostic tool, and must **not** be used to diagnose, treat, cure, or prevent any medical condition.

An unsupervised anomaly-detection pipeline using `scikit-learn` (`SimpleImputer` + `StandardScaler` + `IsolationForest`) trained **exclusively on healthy blood donor records** (`0=Blood Donor`) to flag biochemical deviations associated with liver disease (`1=Hepatitis`, `2=Fibrosis`, `3=Cirrhosis`).

---

## Dataset & Feature Schema

The dataset (`data.csv`, 615 rows, 14 CSV columns) contains demographic metadata and 10 serum biochemical markers across five clinical categories:

| Category Label (verbatim) | Count | Role in Pipeline |
| :--- | ---: | :--- |
| `0=Blood Donor` | 533 | Split **60% Train (319) / 20% Validation (107) / 20% Holdout Test (107)**, stratified by `Sex` (`random_state=42`) |
| `1=Hepatitis` | 24 | Confirmed disease — split **50% Validation / 50% Holdout Test**, stratified by `Category` |
| `2=Fibrosis` | 21 | Confirmed disease — split **50% Validation / 50% Holdout Test**, stratified by `Category` |
| `3=Cirrhosis` | 30 | Confirmed disease — split **50% Validation / 50% Holdout Test**, stratified by `Category` |
| `0s=suspect Blood Donor` | 7 | Borderline cohort — **excluded from training and calibration**, evaluated separately on holdout |

### Model Input Features (11 Features)

The pipeline uses the exact **11 features** defined in `anomaly_detection.py`:

1. `ALB` — Albumin *(1 missing value, median-imputed from healthy training split)*
2. `ALP` — Alkaline Phosphatase *(18 missing values)*
3. `ALT` — Alanine Transaminase *(1 missing value)*
4. `AST` — Aspartate Transaminase
5. `BIL` — Bilirubin
6. `CHE` — Cholinesterase
7. `CHOL` — Cholesterol *(10 missing values)*
8. `CREA` — Creatinine
9. `GGT` — Gamma-Glutamyl Transferase
10. `PROT` — Total Protein *(1 missing value)*
11. `Sex` — Biological sex (`m` -> `1`, `f` -> `0`)

*(Note: `data.csv` also includes an index column `Unnamed: 0` and `Age`; `Age` is preserved in the CSV as metadata and is not used as a model input in this 11-feature baseline.)*

---

## Leak-Free Pipeline Architecture

All preprocessing and modeling steps are encapsulated inside a single `sklearn.pipeline.Pipeline` fit **only** on `train_healthy` (`n=319`), eliminating global imputation/scaling leakage and in-sample evaluation bias:

```mermaid
flowchart LR
    CSV["data.csv (615 rows)"] --> Prep["Strip columns & encode Sex (no imputation)"]
    Prep --> HSplit["0=Blood Donor (533) stratified 60/20/20"]
    Prep --> DSplit["Confirmed Disease (75) stratified 50/50"]
    Prep --> Sus["0s=suspect Blood Donor (7)"]

    HSplit --> Train["Train Healthy (n=319)"]
    HSplit --> ValH["Val Healthy (n=107)"]
    HSplit --> TestH["Test Healthy (n=107)"]
    DSplit --> ValD["Val Disease (n=37)"]
    DSplit --> TestD["Test Disease (n=38)"]

    Train --> Pipe["Pipeline: SimpleImputer(median) -> StandardScaler -> IsolationForest"]
    Pipe --> Cal["Calibrate F1 Threshold on Validation (n=144)"]
    ValH --> Cal
    ValD --> Cal

    Cal --> TestEval["Evaluate Held-Out Test (n=145)"]
    TestH --> TestEval
    TestD --> TestEval
    Cal --> SusEval["Evaluate Suspect Cohort (n=7)"]
    Sus --> SusEval
```

---

## Verified Holdout Results (`random_state=42`)

Instead of forcing an arbitrary `contamination=0.2` rate onto test data, the pipeline sets `contamination="auto"`, defines `anomaly_score = -decision_function(X)` (higher = more anomalous), calibrates the decision threshold strictly on the validation set (`0.0092`), and evaluates on the unseen holdout test set:

| Split | Samples (Normal / Abnormal) | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1-score | Confusion Matrix `[[TN, FP], [FN, TP]]` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **Validation** | 144 (107 / 37) | `0.0092` | `0.9518` | `0.9182` | `0.8462` | `0.8919` | `0.8684` | `[[101, 6], [4, 33]]` |
| **Held-Out Test** | 145 (107 / 38) | `0.0092` | **`0.9717`** | **`0.9329`** | **`0.9032`** | **`0.7368`** | **`0.8116`** | `[[104, 3], [10, 28]]` |

- **Held-Out False Positive Rate (FPR):** `0.0280` (3 out of 107 healthy donors flagged).
- **Borderline Cohort (`0s=suspect Blood Donor`, `n=7`):** `7 / 7` flagged above the calibrated threshold (`0.0092`).

### Visual Evaluation (Held-Out Test Set)

![ROC and Precision-Recall Curves](images/roc_pr_curves.png)

![Anomaly Score Distribution and Calibrated Threshold](images/score_distribution_and_threshold.png)

![Held-Out Test Anomaly vs Normal Prediction Counts](images/anomaly_vs_normal_counts.png)

---

## Limitations

- **Small single-cohort sample size:** Only 615 total records (75 confirmed liver-disease cases across 3 stages and 7 suspect donors) from one cohort; metrics can vary across populations, analyzers, and lab reference ranges.
- **Unsupervised outlier detection, not differential diagnosis:** `IsolationForest` detects general biochemical deviation from healthy blood donors; it cannot distinguish Hepatitis, Fibrosis, Cirrhosis, or non-hepatic causes of abnormal lab values.
- **Threshold sensitivity:** Calibrating on a 144-sample validation split yielded `0.9032` precision and `0.7368` recall (`10` missed positive cases) on the held-out test split; a screening setting prioritizing higher recall would require a lower threshold at the cost of higher false positives.
- **Omitted demographic feature:** `Age` is present in `data.csv` but excluded from the 11-feature model.

---

## Quickstart & Testing

```bash
# 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Run leak-free training, calibration, evaluation, and chart generation
python anomaly_detection.py

# Optional: export trained pipeline bundle and JSON metrics report
python anomaly_detection.py --model-out artifacts/iforest_pipeline.joblib --metrics-out artifacts/metrics.json

# 3. Run unit & leakage tests
python -m pytest -q
```

### Project Structure

```text
blood-test-anomaly-detection/
├── anomaly_detection.py       # Leak-free Pipeline, threshold calibration, CLI & chart export
├── data.csv                   # Blood test biochemical dataset (615 samples)
├── images/                    # Headless-generated English evaluation charts
│   ├── anomaly_vs_normal_counts.png
│   ├── roc_pr_curves.png
│   └── score_distribution_and_threshold.png
├── tests/
│   └── test_pipeline.py       # Leakage, fit-isolation, metric bounds & chart alignment tests
├── requirements.txt           # Pinned runtime and test dependencies
├── .gitignore
└── README.md
```
