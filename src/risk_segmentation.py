import pandas as pd
import joblib
import os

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

rf = joblib.load("models/random_forest_model.pkl")

probs = rf.predict_proba(X)[:, 1]

df["Churn_Probability"] = probs


def assign_risk(prob):
    if prob >= 0.70:
        return "High Risk"
    elif prob >= 0.40:
        return "Medium Risk"
    else:
        return "Low Risk"

df["Risk_Band"] = df["Churn_Probability"].apply(assign_risk)


print("\nRisk Band Distribution:")
print(df["Risk_Band"].value_counts())

print("\nChurn Rate by Risk Band:")
print(df.groupby("Risk_Band")[target_col].mean())


os.makedirs("reports/risk", exist_ok=True)
df.to_csv("reports/risk/customer_risk_segmentation.csv", index=False)

print("\n✅ Risk segmentation file saved to reports/risk/")
