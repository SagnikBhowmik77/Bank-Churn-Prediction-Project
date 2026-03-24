import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

print("Starting script...")

df = pd.read_csv("data/processed_data.csv")
print("Data loaded.")

target_col = "Exited"
X = df.drop(target_col, axis=1)
y = df[target_col]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    stratify=y,
    random_state=42
)

print("Data split.")

rf = joblib.load("models/random_forest_model.pkl")
print("RF model loaded.")

xgb_path = "models/xgb_model.pkl"
xgb = joblib.load(xgb_path) if os.path.exists(xgb_path) else None
print("XGBoost model loaded:", xgb is not None)

scaler = joblib.load("models/scaler.pkl")
print("Scaler loaded.")

# Refit logistic for evaluation
lr = LogisticRegression(max_iter=5000)
lr.fit(scaler.transform(X_train), y_train)
print("LR fitted.")

lr_preds = lr.predict(scaler.transform(X_test))
rf_preds = rf.predict(X_test)
print("Predictions made.")

if xgb:
    xgb_preds = xgb.predict(X_test)

lr_cm = confusion_matrix(y_test, lr_preds)
rf_cm = confusion_matrix(y_test, rf_preds)

if xgb:
    xgb_cm = confusion_matrix(y_test, xgb_preds)

print("Confusion matrices created.")

fig, axes = plt.subplots(1, 3 if xgb else 2, figsize=(15,5))

ConfusionMatrixDisplay(lr_cm).plot(ax=axes[0], colorbar=False)
axes[0].set_title("Logistic Regression")

ConfusionMatrixDisplay(rf_cm).plot(ax=axes[1], colorbar=False)
axes[1].set_title("Random Forest")

if xgb:
    ConfusionMatrixDisplay(xgb_cm).plot(ax=axes[2], colorbar=False)
    axes[2].set_title("XGBoost")

plt.tight_layout()

os.makedirs("reports/confusion", exist_ok=True)
plt.savefig("reports/confusion/confusion_matrix_comparison.png")
plt.close()

print("\n✅ Confusion matrix comparison saved to reports/confusion/")