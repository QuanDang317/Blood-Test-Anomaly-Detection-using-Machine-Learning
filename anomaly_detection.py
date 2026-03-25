import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import classification_report
"""“Xây dựng hệ thống phát hiện bất thường trong xét nghiệm máu bằng Isolation Forest,
huấn luyện trên dữ liệu người khỏe mạnh và phát hiện bệnh gan dựa trên sai lệch sinh hóa.”"""

#B1 hieu du lieu
df = pd.read_csv("data.csv")
print(df.describe())
df.columns = df.columns.str.strip()

#B2 TIỀN XỬ LÝ DỮ LIỆU (PREPROCESSING)
# xử lý missing
df.fillna(df.median(numeric_only=True), inplace=True)
# encode giới tính
df['Sex'] = df['Sex'].map({'m': 1, 'f': 0})
df_normal = df[df['Category'] == '0=Blood Donor'] # nguoi binh thuong
df_abnormal = df[df['Category'] != '0=Blood Donor'] # người bệnh (để test)

# B3: chọn feature
features = [
    'ALB','ALP','ALT','AST','BIL',
    'CHE','CHOL','CREA','GGT','PROT','Sex'
]

# test trên toàn bộ dữ liệu
X_train = df_normal[features]
X_test  = df[features]

print("Normal samples:", X_train.shape[0])
print("Total samples:", X_test.shape[0])


# Giả sử Blood Donor là giá trị nhỏ nhất
print("Normal samples:", len(df_normal))
print("Abnormal samples:", len(df_abnormal))

#B4 CHUAN HOA DU LIEU
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

#B5 TRAIN MODEL ANOMALY
model = IsolationForest(
    n_estimators=200,
    contamination=0.2,   # ước lượng tỷ lệ bất thường
    random_state=42
)
model.fit(X_train_scaled)

#B6 DU DOAN
df['anomaly'] = model.predict(X_test_scaled) #1 binh thuong -1 bat binh thuong

#B7 DANH GIA
# chuyển label thật
df['true_label'] = df['Category'].apply(
    lambda x: 1 if x == '0=Blood Donor' else -1
)

print(classification_report(df['true_label'], df['anomaly']))

# ---------------------------------------------------------------------------------------------
#Biểu đồ 1: Số lượng mẫu bình thường vs bất thường
counts = df['anomaly'].value_counts()

plt.figure(figsize=(6,4))
counts.plot(kind='bar', color=['red', 'green'])
plt.xticks([0,1], ['Bất thường', 'Bình thường'], rotation=0)
plt.ylabel('Số lượng mẫu')
plt.title('Số lượng mẫu Bình thường vs Bất thường')
plt.grid(axis='y', linestyle='--', alpha=0.6)
plt.show()

#Biểu đồ 2: Histogram – so sánh ALT
plt.figure(figsize=(8,5))

plt.hist(
    df[df['anomaly'] == 1]['ALT'],
    bins=30,
    alpha=0.7,
    label='Bình thường'
)

plt.hist(
    df[df['anomaly'] == -1]['ALT'],
    bins=30,
    alpha=0.7,
    label='Bất thường'
)

plt.xlabel('ALT')
plt.ylabel('Số lượng')
plt.title('Phân bố ALT: Bình thường vs Bất thường')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# Biểu đồ 3: Scatter ALT – AST (phát hiện bất thường)
plt.figure(figsize=(7,6))

plt.scatter(
    df[df['anomaly'] == 1]['ALT'],
    df[df['anomaly'] == 1]['AST'],
    c='green',
    label='Bình thường',
    alpha=0.6
)

plt.scatter(
    df[df['anomaly'] == -1]['ALT'],
    df[df['anomaly'] == -1]['AST'],
    c='red',
    label='Bất thường',
    alpha=0.6
)

plt.xlabel('ALT')
plt.ylabel('AST')
plt.title('Phát hiện bất thường dựa trên ALT và AST')
plt.legend()
plt.grid(True, linestyle='--', alpha=0.5)
plt.show()

# Isolation Forest học trên dữ liệu người khỏe mạnh,
# các mẫu lệch khỏi phân bố sinh hóa bình thường
# sẽ bị đánh dấu là bất thường

