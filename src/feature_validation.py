import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor
import numpy as np
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/processed_data.csv")

# Use correct churn column name
churn_col = None
for c in ["Exited", "churn"]:
    if c in df.columns:
        churn_col = c
        break
if churn_col is None:
    raise ValueError("No churn column found in processed_data.csv")

# Use correct inactivity and zero balance flag names
inactivity_col = None
for c in ["Inactivity_Risk", "inactivity_risk"]:
    if c in df.columns:
        inactivity_col = c
        break
zero_balance_col = None
for c in ["Zero_Balance_Flag", "zero_balance_flag"]:
    if c in df.columns:
        zero_balance_col = c
        break

# Use only numeric columns for VIF/correlation
X = df.drop(churn_col, axis=1)
X_numeric = X.select_dtypes(include=["number"])

vif_df = pd.DataFrame()
vif_df["feature"] = X_numeric.columns
vif_df["VIF"] = [
    variance_inflation_factor(X_numeric.values, i)
    for i in range(X_numeric.shape[1])
]
vif_df = vif_df.sort_values("VIF", ascending=False)
print("Top 10 features by VIF (multicollinearity):")
print(vif_df.head(10))

corr = X_numeric.corr().abs()
upper = corr.where(
    np.triu(np.ones(corr.shape), k=1).astype(bool)
)
to_drop = [col for col in upper.columns if any(upper[col] > 0.85)]
print("Highly correlated features (corr > 0.85):", to_drop)

X_train, X_test = train_test_split(X, test_size=0.25, random_state=42)
print("\nTrain set mean (first 5 features):")
print(X_train.mean().head())
print("\nTest set mean (first 5 features):")
print(X_test.mean().head())

if inactivity_col:
    print(f"\nChurn rate by {inactivity_col}:")
    print(df.groupby(inactivity_col)[churn_col].mean())
if zero_balance_col:
    print(f"\nChurn rate by {zero_balance_col}:")
    print(df.groupby(zero_balance_col)[churn_col].mean())

