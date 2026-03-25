Blood Test Anomaly Detection using Machine Learning
Overview
This project uses Machine Learning to detect anomalies in blood test results and support early detection of liver diseases such as Hepatitis, Fibrosis, and Cirrhosis.
The model is trained on healthy blood donor data and identifies abnormal biochemical patterns.

Dataset
+) Real-world blood test dataset
+) Biochemical features include: ALT, AST, GGT, BIL, ALB, CHOL, CREA, PROT, ALP, CHE

Labels
Category Description
0 Healthy Blood Donor
1 Hepatitis
2 Fibrosis
3 Cirrhosis

Methodology

- Anomaly Detection
- Rain only on healthy samples
- Detect abnormal biochemical patterns
  Algorithm used: Isolation Forest

Pipeline
Data preprocessing

- Handle missing values
- Encode categorical features
- Feature selection
  Feature scaling
- StandardScaler
  Model training
- Train on healthy samples only
  Anomaly detection
- Predict abnormal samples
  Evaluation & Visualization

Results
Model successfully detects abnormal liver patterns ALT, AST, and GGT are the most important indicators
Abnormal samples clearly separated in scatter plots

Example Visualizations:

- Normal vs Abnormal distribution
- ALT Histogram
- ALT vs AST Scatter plot

Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib

Project Structure

blood-test-anomaly-detection/
├── images/
│ ├── alt_distribution_normal_vs_anomaly.PNG
│ ├── anomaly_distribution.PNG
│ └── Scatter ALT – AST.PNG
├── anomaly_detection.py
├── data.csv
├── README.md
└── Requirements.txt

Future Improvements

- Try One-Class SVM
- Hyperparameter tuning
- Add PCA visualization
- Build prediction interface
- Deploy model (Streamlit / Flask)

Use Cases

- Early disease detection
- Healthcare analytics
- Clinical decision support
- Medical AI research
