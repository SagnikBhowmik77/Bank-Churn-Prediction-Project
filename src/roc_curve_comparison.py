import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("data/processed_data.csv")

# Use correct target column
if 'Exited' in df.columns:
    target_col = 'Exited'
elif 'churn' in df.columns:
    target_col = 'churn'
else:
    raise ValueError("Target column 'Exited' or 'churn' not found in data/processed_data.csv")

X = df.drop(target_col, axis=1)
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

rf = joblib.load("models/random_forest_model.pkl")

xgb_path = "models/xgb_model.pkl"
xgb = joblib.load(xgb_path) if os.path.exists(xgb_path) else None

# Logistic requires scaler
scaler = joblib.load("models/scaler.pkl")

lr = LogisticRegression(max_iter=5000)
lr.fit(scaler.transform(X_train), y_train)

rf_probs = rf.predict_proba(X_test)[:, 1]
lr_probs = lr.predict_proba(scaler.transform(X_test))[:, 1]

if xgb:
    xgb_probs = xgb.predict_proba(X_test)[:, 1]


rf_fpr, rf_tpr, _ = roc_curve(y_test, rf_probs)
lr_fpr, lr_tpr, _ = roc_curve(y_test, lr_probs)

rf_auc = roc_auc_score(y_test, rf_probs)
lr_auc = roc_auc_score(y_test, lr_probs)

if xgb:
    xgb_fpr, xgb_tpr, _ = roc_curve(y_test, xgb_probs)
    xgb_auc = roc_auc_score(y_test, xgb_probs)


plt.figure(figsize=(8, 6))

plt.plot(rf_fpr, rf_tpr, label=f"Random Forest (AUC = {rf_auc:.3f})")
plt.plot(lr_fpr, lr_tpr, label=f"Logistic Regression (AUC = {lr_auc:.3f})")

if xgb:
    plt.plot(xgb_fpr, xgb_tpr, label=f"XGBoost (AUC = {xgb_auc:.3f})")

plt.plot([0, 1], [0, 1], linestyle="--", label="Random Guess")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve Comparison")
plt.legend()
plt.tight_layout()

os.makedirs("reports/roc", exist_ok=True)
plt.savefig("reports/roc/roc_comparison.png")
plt.close()

print("\n✅ ROC curve saved to reports/roc/")
