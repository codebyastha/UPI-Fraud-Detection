import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report

# -----------------------------
# Load Dataset
# -----------------------------
df = pd.read_csv("upi_transactions_2024.csv")

print("Dataset Loaded:")
print(df.head())

# -----------------------------
# Drop useless columns
# -----------------------------
df = df.drop(columns=['transaction id', 'timestamp'])

# -----------------------------
# Handle Categorical Features
# -----------------------------
categorical_cols = [
    'transaction type', 'merchant_category',
    'sender_age_group', 'receiver_age_group',
    'sender_state', 'sender_bank', 'receiver_bank',
    'device_type', 'network_type', 'day_of_week'
]

le = LabelEncoder()

for col in categorical_cols:
    df[col] = le.fit_transform(df[col])

# -----------------------------
# Features + Target
# -----------------------------
X = df.drop(columns=['fraud_flag'])  # input
y = df['fraud_flag']                 # actual (for evaluation)

# -----------------------------
# Normalize Data
# -----------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# -----------------------------
# Train Isolation Forest
# -----------------------------
model = IsolationForest(
    n_estimators=150,
    contamination=0.02,   # assume ~2% fraud
    random_state=42
)

model.fit(X_scaled)

# -----------------------------
# Predictions
# -----------------------------
df['anomaly'] = model.predict(X_scaled)

# Convert: -1 → Fraud, 1 → Normal
df['fraud_pred'] = df['anomaly'].apply(lambda x: 1 if x == -1 else 0)

# -----------------------------
# Evaluation
# -----------------------------
print("\nModel Evaluation:\n")
print(classification_report(y, df['fraud_pred']))

# -----------------------------
# Show Fraud Cases
# -----------------------------
fraud_cases = df[df['fraud_pred'] == 1]
print("\nDetected Fraud Transactions:")
print(fraud_cases.head())

# -----------------------------
# Save Results
# -----------------------------
df.to_csv("fraud_detection_output.csv", index=False)

print("\nOutput saved as fraud_detection_output.csv")