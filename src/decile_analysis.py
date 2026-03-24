import pandas as pd
import numpy as np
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

# Predict probabilities
df["Churn_Probability"] = rf.predict_proba(X)[:, 1]

# 
df["Decile"] = pd.qcut(
    df["Churn_Probability"],
    10,
    labels=False,
    duplicates="drop"
)

# Reverse so Decile 1 = Highest Risk
df["Decile"] = 9 - df["Decile"]

decile_table = df.groupby("Decile").agg(
    Customers=(target_col, "count"),
    Churners=(target_col, "sum"),
    Avg_Probability=("Churn_Probability", "mean")
).reset_index()

decile_table["Churn_Rate"] = (
    decile_table["Churners"] / decile_table["Customers"]
)

overall_churn_rate = df[target_col].mean()

decile_table["Lift"] = (
    decile_table["Churn_Rate"] / overall_churn_rate
)

decile_table = decile_table.sort_values("Decile")

decile_table["Cumulative_Churners"] = decile_table["Churners"].cumsum()
total_churners = df[target_col].sum()

decile_table["Cumulative_Capture_%"] = (
    decile_table["Cumulative_Churners"] / total_churners
) * 100


os.makedirs("reports/decile", exist_ok=True)
decile_table.to_csv("reports/decile/decile_analysis.csv", index=False)

print("\nDecile Analysis Completed.")
print("\nOverall Churn Rate:", round(overall_churn_rate, 4))
print("\nTop 5 Deciles:\n")
print(decile_table.head())
