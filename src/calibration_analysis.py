import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.calibration import calibration_curve, CalibratedClassifierCV
from sklearn.metrics import brier_score_loss

from imblearn.combine import SMOTETomek

# Get project root
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "reports")

df = pd.read_csv(os.path.join(DATA_DIR, "processed_data.csv"))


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
smote_tomek = SMOTETomek(random_state=42)
X_train_bal, y_train_bal = smote_tomek.fit_resample(X_train, y_train)

rf = joblib.load(os.path.join(PROJECT_ROOT, "models", "random_forest_model.pkl"))

rf_probs = rf.predict_proba(X_test)[:, 1]

prob_true, prob_pred = calibration_curve(
    y_test,
    rf_probs,
    n_bins=10
)

brier_uncal = brier_score_loss(y_test, rf_probs)

calibrated_rf = CalibratedClassifierCV(
    rf,
    method="isotonic",
    cv=5
)

calibrated_rf.fit(X_train_bal, y_train_bal)

cal_probs = calibrated_rf.predict_proba(X_test)[:, 1]

prob_true_cal, prob_pred_cal = calibration_curve(
    y_test,
    cal_probs,
    n_bins=10
)

brier_cal = brier_score_loss(y_test, cal_probs)


plt.figure(figsize=(8, 6))

# Perfect calibration line
plt.plot([0, 1], [0, 1], linestyle="--", label="Perfectly calibrated")

# Before calibration
plt.plot(prob_pred, prob_true, marker="o", label="Random Forest (Uncalibrated)")

# After calibration
plt.plot(prob_pred_cal, prob_true_cal, marker="o", label="Random Forest (Isotonic)")

plt.xlabel("Mean Predicted Probability")
plt.ylabel("Fraction of Positives")
plt.title("Calibration Curve - Random Forest")
plt.legend()
plt.tight_layout()

# Ensure directory exists
calibration_dir = os.path.join(REPORTS_DIR, "calibration")
os.makedirs(calibration_dir, exist_ok=True)

# Save plot
plot_path = os.path.join(calibration_dir, "calibration_curve_rf.png")
plt.savefig(plot_path)
plt.close()

print(f"\nCalibration curve saved to: {plot_path}")
print("\nBrier Score (Uncalibrated):", brier_uncal)
print("Brier Score (Isotonic):", brier_cal)
