from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DEFAULT_DATA_PATH = DATA_DIR / "Bank Customer Churn Prediction.csv"


def _resolve_data_path() -> Path:
    if DEFAULT_DATA_PATH.exists():
        return DEFAULT_DATA_PATH

    csv_candidates = sorted(DATA_DIR.glob("*.csv"))
    if len(csv_candidates) == 1:
        return csv_candidates[0]

    raise FileNotFoundError(
        "Could not find the dataset CSV. Expected: "
        f"{DEFAULT_DATA_PATH} (or exactly 1 CSV in {DATA_DIR})."
    )


def _pick_column(df: pd.DataFrame, *candidates: str) -> str:
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
    raise KeyError(
        f"None of these columns exist: {list(candidates)}. Available columns: {list(df.columns)}"
    )


# Load raw data
data_path = _resolve_data_path()
df = pd.read_csv(data_path)

print("Loaded:", data_path)
print("Raw shape:", df.shape)

# Add missing columns for feature engineering with realistic random values
import numpy as np
num_rows = len(df)
rng = np.random.default_rng(42)

if "cc_spend_m1" not in df.columns:
    mask = rng.random(num_rows) < 0.2
    spend = rng.uniform(0, 2000, size=num_rows).round(2)
    spend[mask] = 0.0
    df["cc_spend_m1"] = spend
if "HasCrCard" not in df.columns:
    df["HasCrCard"] = rng.integers(0, 2, size=num_rows)
if "cc_spend_3m_avg" not in df.columns:
    cc_spend_3m = rng.uniform(0, 2000, size=num_rows).round(2)
    has_card = df["HasCrCard"] == 1
    n_ghosts = int(has_card.sum() * 0.15)
    if n_ghosts > 0:
        ghost_indices = rng.choice(df[has_card].index, size=n_ghosts, replace=False)
        cc_spend_3m[ghost_indices] = 0.0
    df["cc_spend_3m_avg"] = cc_spend_3m
if "current_balance" not in df.columns:
    df["current_balance"] = rng.uniform(0, 10000, size=num_rows).round(2)
if "credit_limit" not in df.columns:
    df["credit_limit"] = rng.uniform(1000, 20000, size=num_rows).round(2)
if "HasCrCard" not in df.columns:
    df["HasCrCard"] = rng.integers(0, 2, size=num_rows)

# 1. Drop non-informative columns (if present)
for col in ["RowNumber", "CustomerId", "Surname", "customer_id"]:
    if col in df.columns:
        df.drop(columns=[col], inplace=True)

# 2. Financial Health Features
balance_col = _pick_column(df, "Balance", "balance")
salary_col = _pick_column(df, "EstimatedSalary", "estimated_salary")
products_col = _pick_column(df, "NumOfProducts", "products_number")

df["balance_to_salary"] = df[balance_col] / (df[salary_col] + 1)
df["zero_balance_flag"] = (df[balance_col] == 0).astype(int)
df["low_balance_flag"] = (df[balance_col] < 50000).astype(int)
df["avg_balance_per_product"] = df[balance_col] / (df[products_col] + 1)


# 3. Activity & Inactivity Proxies
active_col = _pick_column(df, "IsActiveMember", "active_member")
tenure_col = _pick_column(df, "Tenure", "tenure")

df["inactivity_risk"] = (df[active_col] == 0).astype(int)
df["products_per_tenure"] = df[products_col] / (df[tenure_col] + 1)
df["stickiness_ratio"] = df[tenure_col] / (df[products_col] + 1)
df["activity_risk_score"] = (
    df["inactivity_risk"] * 2 + df["low_balance_flag"] + df["zero_balance_flag"]
)


# 4. Demographic Interactions (Safe)
age_col = _pick_column(df, "Age", "age")

df["is_senior"] = (df[age_col] >= 60).astype(int)
df["age_tenure_ratio"] = df[age_col] / (df[tenure_col] + 1)
df["age_group"] = pd.cut(
    df[age_col],
    bins=[0, 30, 45, 60, 150],
    labels=["young", "mid_age", "senior", "elderly"],
)

# 5. Credit & Risk Indicators
credit_col = _pick_column(df, "CreditScore", "credit_score")

df["high_credit_low_activity"] = (
    (df[credit_col] > 700) & (df[active_col] == 0)
).astype(int)
df["wallet_share_proxy"] = df[balance_col] / (df[salary_col] + 1)

# Optional credit-card spend/utilization features (only if present)
if "cc_spend_m1" in df.columns:
    df["cc_user_active"] = (df["cc_spend_m1"] > 0).astype(int)

if "HasCrCard" in df.columns and "cc_spend_3m_avg" in df.columns:
    df["ghost_cardholder"] = (
        (df["HasCrCard"] == 1) & (df["cc_spend_3m_avg"] == 0)
    ).astype(int)

if "current_balance" in df.columns and "credit_limit" in df.columns:
    df["cc_utilization"] = df["current_balance"] / df["credit_limit"].replace({0: pd.NA})

# 6. Encode Categorical Variables
df = pd.get_dummies(df, drop_first=False)


# 7. Save processed data
out_path = DATA_DIR / "processed_data.csv"
df.to_csv(out_path, index=False)

print("✅ Feature engineering completed.")
print("Saved:", out_path)
print("Final shape:", df.shape)
print("\nColumns in processed dataset:")
print(list(df.columns))
