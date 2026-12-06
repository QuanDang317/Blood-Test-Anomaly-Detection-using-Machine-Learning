# Phát Hiện Bất Thường Xét Nghiệm Máu — Hệ Thống Nghiên Cứu ML & Inference Chuẩn Khoa Học

> [!CAUTION]
> **Cảnh báo Phi Lâm Sàng (Non-Diagnostic Disclaimer):** Dự án này chỉ phục vụ **mục đích học thuật và nghiên cứu Machine Learning**. Đây **KHÔNG** phải thiết bị y tế, hệ thống hỗ trợ quyết định lâm sàng hay công cụ chẩn đoán bệnh, **chưa có kiểm định lâm sàng độc lập bên ngoài (external clinical validation)**, và tuyệt đối **KHÔNG** được sử dụng để chẩn đoán, phân loại bệnh nhân hay điều trị.

*Tài liệu:* [English (`README.md`)](README.md) | **Tiếng Việt (`README.vi.md`)** | [Portfolio Case Study (`CASE_STUDY.md`)](CASE_STUDY.md)

---

## 1. Tổng quan & Kiến trúc hệ thống

Hệ thống được module hóa hoàn toàn trong `src/blood_anomaly/`, so sánh **4 họ mô hình phát hiện bất thường không giám sát (unsupervised novelty detection)** với **2 mô hình có giám sát đối chứng tách biệt (supervised reference baselines)** thông qua giao thức **Repeated Stratified Group Nested Cross-Validation (`5×3 = 15` outer folds)** không rò rỉ dữ liệu, tích hợp giải thích hành vi toán học của mô hình (XAI), kiểm định độ bền vững (robustness), kiểm tra toàn vẹn artifact bằng SHA-256 và API/CLI có kiểm soát đầu vào chặt chẽ.

```mermaid
flowchart LR
    CSV["data.csv\n(UCI HCV, n=615)"] --> Audit["Audit Dữ Liệu\n(Trùng lặp, Missing, Age Bias)"]
    Audit --> Split["Tách Suspect (n=7)\nTập xác nhận (n=608: 533H / 75D)"]
    Split --> Outer["Outer: 5x3 StratifiedGroupKFold\n(Nhóm theo chữ ký 11 đặc trưng)"]
    Outer --> Inner["Inner 3-Fold Group CV\n(Tuning + Chọn họ mô hình theo Parsimony)"]
    Inner --> Cal["Train Healthy + Calibration tách biệt\n(Không refit sau calibration)"]
    Cal --> Eval["Đánh giá Outer-Test độc lập\n(Nadeau-Bengio 95% CI, Subgroup, FP/FN)"]
    Eval --> Art["Artifact có SHA-256\n(.joblib + .meta.json)"]
    Art --> CLI["CLI: predict-one / predict-batch"]
    Art --> API["FastAPI Inference\n(Giới hạn payload/batch, không lưu dữ liệu)"]
```

---

## 2. Nguồn dữ liệu & Kết quả Audit Dữ liệu

- **Nguồn:** UCI Machine Learning Repository — *HCV data* (Lichtinghagen và cộng sự, 2020; DOI: `10.24432/C5D612`, CC BY 4.0).
- **Quy mô:** `615` bản ghi gồm `533` `0=Blood Donor`, `75` ca bệnh xác nhận (`24` Hepatitis, `21` Fibrosis, `30` Cirrhosis — tỷ lệ bệnh tự nhiên `12.34%`), và `7` `0s=suspect Blood Donor` (cô lập hoàn toàn khỏi huấn luyện/tinh chỉnh/hiệu chỉnh ngưỡng).
- **11 đặc trưng mô hình:** `ALB`, `ALP`, `ALT`, `AST`, `BIL`, `CHE`, `CHOL`, `CREA`, `GGT`, `PROT`, `Sex` (`m -> 1`, `f -> 0`).
- **3 phát hiện quan trọng khi audit dữ liệu:**
  1. **5 cặp hồ sơ trùng đặc trưng sinh hóa (`10` dòng trong `0=Blood Donor`):** Có 0 dòng trùng hoàn toàn khi tính cả `Age`, nhưng có 5 cặp hiến máu trùng khít cả 10 chỉ số sinh hóa dạng số thực và `Sex` (chỉ khác `Age`). Nested CV áp dụng **`StratifiedGroupKFold`** nhóm theo chữ ký 11 đặc trưng để các cặp này không bao giờ bị tách qua hai phía train/test.
  2. **Thiếu dữ liệu tập trung ở nhóm bệnh (`31` ô thiếu):** Toàn bộ `18/18` giá trị thiếu của `ALP` nằm ở nhóm bệnh (`0` ở người hiến máu). Do `data.csv` không chứa siêu dữ liệu quy trình chỉ định xét nghiệm, số liệu quan sát **chưa đủ bằng chứng kết luận MAR hay MNAR**; hệ thống không tạo missingness-indicator để tránh khai thác sai lệch quy trình bệnh viện.
  3. **Sai lệch tuyển chọn độ tuổi (`Age` cohort bias):** Toàn bộ `533` người hiến máu đều có `Age >= 32`, trong khi `7` bệnh nhân có `Age` từ `19–31`. Loại `Age` khỏi đầu vào unsupervised giúp mô hình không gắn cờ dựa trên giới hạn độ tuổi hiến máu.

---

## 3. So sánh Minh bạch: Holdout cũ (`56ac0ea`) vs. Nested CV mới

> [!IMPORTANT]
> **Không so sánh trực tiếp điểm số như một "cải thiện":** Baseline `56ac0ea` dùng 1 holdout split duy nhất (`n=145`, tỷ lệ bệnh trong test là `26.2%` — cao gấp đôi tỷ lệ tự nhiên `12.3%`, làm tăng cơ học PR-AUC và Precision). Giao thức mới đánh giá trên toàn bộ `608` mẫu qua `15` outer folds giữ nguyên tỷ lệ bệnh tự nhiên `12.3%`, có nhóm chống rò rỉ trùng lặp và khoảng tin cậy hiệu chỉnh sự phụ thuộc **Nadeau & Bengio (2003)**.

### Baseline cũ (`56ac0ea` — Single Holdout, đã quan sát trước đó)
- `Isolation Forest` (`n=145`, `107H/38D`, prevalence `26.2%`): `ROC-AUC = 0.9717`, `PR-AUC = 0.9329`, `Precision = 0.9032`, `Recall = 0.7368`, `F1 = 0.8116`, `FPR = 0.0280`.

### Benchmark mới: Repeated Stratified Group Nested CV (`5×3 = 15` outer folds, prevalence `12.3%`)

#### Nhóm A — Unsupervised / Novelty Detection (Chỉ học từ người hiến máu khỏe mạnh)

| Mô hình | ROC-AUC (95% NB CI) | PR-AUC (95% NB CI) | Precision | Recall | F1 | Specificity | FPR | FNR | Suspect (`n=7`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PCA Reconstruction** *(được chọn)* | `0.9569` `[0.9259, 0.9878]` | `0.8282` `[0.7354, 0.9209]` | `0.6106` | `0.8277` | `0.6965` | `0.9212` | `0.0788` | `0.1723` | `92.4%` |
| **Isolation Forest** | `0.9527` `[0.9115, 0.9940]` | `0.8304` `[0.7526, 0.9083]` | `0.5936` | `0.8398` | `0.6839` | `0.9092` | `0.0908` | `0.1602` | `100.0%` |
| **LOF (Novelty)** | `0.9596` `[0.9302, 0.9889]` | `0.8565` `[0.7902, 0.9228]` | `0.6169` | `0.8275` | `0.7014` | `0.9236` | `0.0764` | `0.1725` | `100.0%` |
| **One-Class SVM (RBF)** | `0.9585` `[0.9337, 0.9832]` | `0.8364` `[0.7549, 0.9179]` | `0.5927` | `0.8142` | `0.6767` | `0.9149` | `0.0851` | `0.1858` | `100.0%` |
| **`Nested Auto-Select` (Không thiên lệch)** | `0.9548` `[0.9249, 0.9846]` | `0.8266` `[0.7401, 0.9132]` | `0.6008` | `0.8399` | `0.6961` | `0.9181` | `0.0819` | `0.1601` | `95.2%` |

- **Kết quả nguyên tắc đơn giản hóa (Parsimony):** Khi đưa cả bước chọn họ mô hình vào bên trong Nested CV (`ΔPR-AUC <= 0.015`), mô hình tuyến tính đơn giản nhất (**PCA Reconstruction, `n_components=3`**) thắng **9/15 outer folds** (`lof_novelty: 2`, `isolation_forest: 2`, `one_class_svm: 2`). Cả 4 họ mô hình có khoảng tin cậy 95% giao nhau mạnh — các mô hình phi tuyến phức tạp không mang lại vượt trội có ý nghĩa thống kê trên tập 608 mẫu.

#### Nhóm B — Supervised Reference Baselines (Huấn luyện có nhãn bệnh — Tách biệt hoàn toàn)

| Mô hình đối chứng có giám sát | ROC-AUC (95% NB CI) | PR-AUC (95% NB CI) | Precision | Recall | F1 | Specificity | FPR | FNR | Suspect (`n=7`) |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Logistic Regression (balanced)** | `0.9547` `[0.9048, 1.0000]` | `0.8922` `[0.8236, 0.9607]` | `0.8538` | `0.8147` | `0.8255` | `0.9762` | `0.0238` | `0.1853` | `56.2%` |
| **Random Forest (balanced)** | `0.9864` `[0.9612, 1.0000]` | `0.9623` `[0.9199, 1.0000]` | `0.8819` | `0.8462` | `0.8516` | `0.9800` | `0.0200` | `0.1538` | `25.7%` |

---

## 4. Phân tích Nhóm con, Lỗi FP/FN, Độ bền vững & XAI Kỹ thuật

- **Phát hiện theo giai đoạn (unique patients):** `3=Cirrhosis` (`n=30`) đạt `100.0%` (`30/30`), `2=Fibrosis` (`n=21`, mẫu nhỏ) đạt `81.0%` (`17/21`), `1=Hepatitis` (`n=24`, mẫu nhỏ) đạt `66.7%` (`16/24`).
- **Phân tích lỗi (`TN=495, FP=38, FN=12, TP=63`):** Toàn bộ `12` False Negatives rơi vào giai đoạn sớm/nhẹ (`8` Hepatitis, `4` Fibrosis, `0` Cirrhosis) có chỉ số trung vị gần vùng người khỏe mạnh; `38` False Positives là người hiến máu nằm ở đuôi phân bố có `ALT/AST/GGT` cao nhẹ.
- **Độ bền vững (`PCA Reconstruction`):** Ổn định qua 5 seeds (`ROC-AUC 0.955–0.964`); khi tạo thiếu dữ liệu nhân tạo MCAR 20%, ROC-AUC chỉ giảm nhẹ (`0.955 -> 0.945`); dưới nhiễu Gaussian nặng (`σ=0.5`), ROC-AUC giữ `0.943` nhưng F1 giảm (`0.692 -> 0.596`) do FPR tăng.
- **XAI kỹ thuật (chỉ giải thích mô hình, không suy diễn nguyên nhân bệnh):** Global permutation trên outer-test cho thấy mô hình nhạy nhất với `AST` (`ΔPR-AUC = 0.2705`), `BIL` (`0.1541`), `GGT` (`0.1082`), `CREA` (`0.0839`), `ALT` (`0.0805`). Local LOFO hiển thị chính xác độ lệch điểm toán học và `z-score` từng chỉ số so với phân bố người hiến máu huấn luyện.

---

## 5. Hướng dẫn chạy nhanh & Kiểm thử

```bash
# Cài đặt phụ thuộc đã khóa phiên bản
pip install -r requirements.txt

# Chạy benchmark Repeated Stratified Group Nested CV + sinh biểu đồ & artifact SHA-256
PYTHONPATH=src python -m blood_anomaly.cli benchmark

# Dự đoán batch trên dữ liệu synthetic hoàn toàn nhân tạo
PYTHONPATH=src python -m blood_anomaly.cli predict-batch \
  --model-path artifacts/blood_anomaly_v2.joblib \
  --input-csv data/synthetic_demo.csv \
  --allow-extra-columns --explain

# Khởi chạy FastAPI inference cục bộ (giới hạn 128 KiB, tối đa 100 mẫu/batch, không lưu dữ liệu)
PYTHONPATH=src uvicorn blood_anomaly.api:create_app --factory --host 127.0.0.1 --port 8000

# Chạy toàn bộ 21 kiểm thử (5 baseline + 16 nâng cấp)
python -m pytest -v
```
