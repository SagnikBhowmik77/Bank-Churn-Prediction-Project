 
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, roc_auc_score, precision_recall_curve

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import RandomForestClassifier
from sklearn.calibration import CalibratedClassifierCV
from xgboost import XGBClassifier

from imblearn.combine import SMOTETomek


 
df = pd.read_csv("data/processed_data.csv")

if "Exited" in df.columns:
    target_col = "Exited"
elif "churn" in df.columns:
    target_col = "churn"
else:
    raise ValueError("Target column not found.")

X = df.drop(target_col, axis=1)
y = df[target_col]


 
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    stratify=y,
    random_state=42
)

print("\nOriginal Training Distribution:")
print(y_train.value_counts())


 
smote_tomek = SMOTETomek(random_state=42)
X_train_bal, y_train_bal = smote_tomek.fit_resample(X_train, y_train)

print("\nBalanced Training Distribution:")
print(pd.Series(y_train_bal).value_counts())


 
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_bal)
X_test_scaled = scaler.transform(X_test)

os.makedirs("models", exist_ok=True)
joblib.dump(scaler, "models/scaler.pkl")

lr = LogisticRegression(max_iter=5000, random_state=42)
lr.fit(X_train_scaled, y_train_bal)

lr_preds = lr.predict(X_test_scaled)
lr_probs = lr.predict_proba(X_test_scaled)[:, 1]

print("\n=== LOGISTIC REGRESSION ===")
print(classification_report(y_test, lr_preds))
print("AUC:", roc_auc_score(y_test, lr_probs))


 

rf = RandomForestClassifier(
    n_estimators=1000,
    max_depth=8,
    random_state=42
)

# Calibrate Random Forest probabilities using isotonic regression
calibrated_rf = CalibratedClassifierCV(
    rf,
    method="isotonic",
    cv=5
)

calibrated_rf.fit(X_train_bal, y_train_bal)

rf_probs = calibrated_rf.predict_proba(X_test)[:, 1]
rf_preds = (rf_probs >= 0.5).astype(int)

joblib.dump(calibrated_rf, "models/random_forest_model.pkl")

print("\n=== RANDOM FOREST (Default Threshold 0.5, Calibrated) ===")
print(classification_report(y_test, rf_preds))
print("AUC:", roc_auc_score(y_test, rf_probs))


 
xgb = XGBClassifier(
    n_estimators=1000,
    eval_metric="logloss",
    random_state=42
)

xgb.fit(X_train_bal, y_train_bal)

joblib.dump(xgb, "models/xgb_model.pkl")

xgb_probs = xgb.predict_proba(X_test)[:, 1]
xgb_preds = (xgb_probs >= 0.5).astype(int)

print("\n=== XGBOOST ===")
print(classification_report(y_test, xgb_preds))
print("AUC:", roc_auc_score(y_test, xgb_probs))


 

precision, recall, thresholds = precision_recall_curve(y_test, rf_probs)
# Find threshold with highest F1-score
f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
best_idx = np.argmax(f1_scores)
best_threshold = thresholds[best_idx]
print("\nSuggested Threshold for Highest F1-score:", best_threshold)
rf_preds_custom = (rf_probs >= best_threshold).astype(int)

print("\n=== RANDOM FOREST (Custom Threshold) ===")
print(classification_report(y_test, rf_preds_custom))


 

with open("src/results.txt", "w") as f:
    f.write("LOGISTIC REGRESSION\n")
    f.write(classification_report(y_test, lr_preds))
    f.write(f"AUC: {roc_auc_score(y_test, lr_probs):.4f}\n\n")


print("\nMODEL SUMMARY")
print("LR AUC:", roc_auc_score(y_test, lr_probs))
print("RF AUC:", roc_auc_score(y_test, rf_probs))
print("XGB AUC:", roc_auc_score(y_test, xgb_probs))

with open("src/results.txt", "a") as f:
    f.write("RANDOM FOREST (0.5 threshold)\n")
    f.write(classification_report(y_test, rf_preds))
    f.write(f"AUC: {roc_auc_score(y_test, rf_probs):.4f}\n\n")

    f.write("RANDOM FOREST (Custom Threshold)\n")
    f.write(classification_report(y_test, rf_preds_custom))
    f.write("\n")

    f.write("XGBOOST\n")
    f.write(classification_report(y_test, xgb_preds))
    f.write(f"AUC: {roc_auc_score(y_test, xgb_probs):.4f}\n\n")

print("\n✅ Training completed successfully.")
