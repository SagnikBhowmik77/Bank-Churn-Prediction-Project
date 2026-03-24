import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os

print("Current dir:", os.getcwd())
import os

# Create directories for saving reports if they don't exist
os.makedirs("../reports/eda", exist_ok=True)

# Load processed data
df = pd.read_csv("data/processed_data.csv")

# Use correct target column
if 'Exited' in df.columns:
    target_col = 'Exited'
elif 'churn' in df.columns:
    target_col = 'churn'
else:
    raise ValueError("Target column 'Exited' or 'churn' not found in data/processed_data.csv")

X = df.drop(target_col, axis=1)

# Load trained Random Forest model
rf = joblib.load("models/random_forest_model.pkl")
print("Model loaded, n_classes:", rf.n_classes_)

# Load scaler
scaler = joblib.load("models/scaler.pkl")

# Feature importance
importances = rf.feature_importances_

fi_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importances
}).sort_values(by="Importance", ascending=False)

print("\nTop 15 Important Features:")
print(fi_df.head(15))

# Save feature importance plot
plt.figure(figsize=(10, 6))
plt.barh(fi_df["Feature"][:15], fi_df["Importance"][:15])
plt.gca().invert_yaxis()
plt.title("Top 15 Feature Importances - Random Forest")
plt.xlabel("Importance")
plt.tight_layout()
plt.savefig("../reports/eda/feature_importance_rf.png")
plt.close()

import shap
print("SHAP imported successfully")

# Use TreeExplainer for Random Forest
explainer = shap.TreeExplainer(rf)
print("Explainer created")

# Sample data for speed
X_sample = X.sample(100, random_state=42)
print("Sample created")

# Scale the sample
X_sample_scaled = pd.DataFrame(scaler.transform(X_sample), columns=X_sample.columns, index=X_sample.index)
print("Sample scaled")

shap_values = explainer.shap_values(X_sample_scaled)
print("SHAP values calculated")

import numpy as np
shap_values_array = np.array(shap_values)  # (100, 37, 2)
print("shap_values_array.shape:", shap_values_array.shape)

# Save SHAP summary plot
shap.summary_plot(shap_values_array[:, :, 1], X_sample_scaled, show=False)
save_path = os.path.join(os.path.dirname(__file__), "../reports/eda/shap_summary_rf.png")
print("Saving summary plot to", save_path)
plt.gcf().savefig(save_path, bbox_inches='tight')
plt.close()
print("SHAP summary plot saved")

# Explain one customer
customer_index = 0
# Describe features for the customer
shap_contributions = pd.DataFrame({
    'Feature': X_sample_scaled.columns,
    'SHAP_Value': shap_values_array[customer_index, :, 1]
}).sort_values(by='SHAP_Value', key=abs, ascending=False)

print("\nTop SHAP contributions for customer 0 (sorted by absolute value):")
print(shap_contributions)

