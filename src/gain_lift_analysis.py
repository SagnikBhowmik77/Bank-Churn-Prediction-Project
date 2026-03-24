import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split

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
    test_size=0.25,
    stratify=y,
    random_state=42
)

rf = joblib.load("models/random_forest_model.pkl")

# Logistic needs scaler
scaler = joblib.load("models/scaler.pkl")
from sklearn.linear_model import LogisticRegression

# Refit logistic for evaluation consistency
lr = LogisticRegression(max_iter=5000)
lr.fit(scaler.transform(X_train), y_train)


rf_probs = rf.predict_proba(X_test)[:, 1]
lr_probs = lr.predict_proba(scaler.transform(X_test))[:, 1]


def compute_gain_lift(y_true, probs, model_name):
    df_eval = pd.DataFrame({
        "y": y_true,
        "prob": probs
    }).sort_values("prob", ascending=False)

    df_eval["cum_churn"] = df_eval["y"].cumsum()
    total_churn = df_eval["y"].sum()
    total_customers = len(df_eval)

    df_eval["cum_gain"] = df_eval["cum_churn"] / total_churn
    df_eval["population_pct"] = np.arange(1, total_customers + 1) / total_customers

    df_eval["lift"] = df_eval["cum_gain"] / df_eval["population_pct"]

    return df_eval, model_name


rf_eval, rf_name = compute_gain_lift(y_test, rf_probs, "Random Forest")
lr_eval, lr_name = compute_gain_lift(y_test, lr_probs, "Logistic Regression")

plt.figure(figsize=(8,6))

plt.plot(rf_eval["population_pct"], rf_eval["cum_gain"], label=rf_name)
plt.plot(lr_eval["population_pct"], lr_eval["cum_gain"], label=lr_name)

plt.plot([0,1], [0,1], linestyle="--", label="Baseline (Random)")

plt.xlabel("Proportion of Customers Contacted")
plt.ylabel("Proportion of Churners Captured")
plt.title("Cumulative Gain Curve")
plt.legend()
plt.tight_layout()

os.makedirs("reports/gain_lift", exist_ok=True)
plt.savefig("reports/gain_lift/cumulative_gain.png")
plt.close()

plt.figure(figsize=(8,6))

plt.plot(rf_eval["population_pct"], rf_eval["lift"], label=rf_name)
plt.plot(lr_eval["population_pct"], lr_eval["lift"], label=lr_name)

plt.axhline(y=1, linestyle="--", label="Baseline Lift")

plt.xlabel("Proportion of Customers Contacted")
plt.ylabel("Lift")
plt.title("Lift Curve")
plt.legend()
plt.tight_layout()

plt.savefig("reports/gain_lift/lift_curve.png")
plt.close()

print("\n✅ Gain & Lift curves saved to reports/gain_lift/")
