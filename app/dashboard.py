import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go
from pathlib import Path

# Set page config
st.set_page_config(
    page_title="Bank Churn Prediction",
    page_icon="🏦",
    layout="wide"
)

# Load model
model_path = Path("models/random_forest_model.pkl")
if not model_path.exists():
    st.error("Model file not found: models/random_forest_model.pkl")
    st.info("Add the model file to the models folder, then rerun the app.")
    st.stop()

rf = joblib.load(model_path)

# Custom CSS for better design
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .sidebar .sidebar-content {
        background-color: #f0f2f6;
    }
    .stButton>button {
        background-color: #1f77b4;
        color: white;
        border-radius: 5px;
    }
</style>
""", unsafe_allow_html=True)

# Main title
st.markdown('<h1 class="main-header">🏦 Bank Customer Churn Prediction Dashboard</h1>', unsafe_allow_html=True)

# Sidebar for inputs
with st.sidebar:
    st.header("Customer Inputs")
    credit_score = st.slider("Credit Score", 300, 900, 650)
    age = st.slider("Age", 18, 90, 35)
    tenure = st.slider("Tenure (years with bank)", 0, 10, 5)
    balance = st.number_input("Account Balance", value=50000.0)
    num_products = st.selectbox("Number of Bank Products", [1,2,3,4])
    has_credit_card = st.selectbox("Has Credit Card", [0,1])
    is_active = st.selectbox("Active Member", [0,1])
    estimated_salary = st.number_input("Estimated Salary", value=60000.0)
    country = st.selectbox("Country", ["France", "Germany", "Spain"])
    gender = st.selectbox("Gender", ["Male", "Female"])

# Prepare input data
input_data = pd.read_csv("data/processed_data.csv").head(1).copy()

# Update features
input_data["credit_score"] = credit_score
input_data["age"] = age
input_data["tenure"] = tenure
input_data["balance"] = balance
input_data["products_number"] = num_products
input_data["credit_card"] = has_credit_card
input_data["active_member"] = is_active
input_data["estimated_salary"] = estimated_salary

# Country encoding
input_data["country_France"] = 1 if country == "France" else 0
input_data["country_Germany"] = 1 if country == "Germany" else 0
input_data["country_Spain"] = 1 if country == "Spain" else 0

# Gender encoding
input_data["gender_Female"] = 1 if gender == "Female" else 0
input_data["gender_Male"] = 1 if gender == "Male" else 0

# Age groups
input_data["age_group_young"] = 1 if age < 30 else 0
input_data["age_group_mid_age"] = 1 if 30 <= age < 50 else 0
input_data["age_group_senior"] = 1 if 50 <= age < 65 else 0
input_data["age_group_elderly"] = 1 if age >= 65 else 0

# Drop target if present
if "churn" in input_data.columns:
    input_data = input_data.drop("churn", axis=1)

# Predict button
col1, col2, col3 = st.columns([1,2,1])
with col2:
    if st.button("Predict Churn Risk"):
        prob = rf.predict_proba(input_data)[0][1]
        pred = rf.predict(input_data)[0]

        # Gauge Chart
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            title={'text': "Churn Probability (%)"},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': "darkblue"},
                   'steps': [
                       {'range': [0, 40], 'color': "lightgreen"},
                       {'range': [40, 70], 'color': "yellow"},
                       {'range': [70, 100], 'color': "red"}],
                   'threshold': {'line': {'color': "red", 'width': 4}, 'thickness': 0.75, 'value': 70}}))
        fig.update_layout(height=350)
        st.plotly_chart(fig)

        # Risk Level
        if prob >= 0.7:
            st.markdown("### 🔴 High Risk Customer")
        elif prob >= 0.4:
            st.markdown("### 🟠 Medium Risk Customer")
        else:
            st.markdown("### 🟢 Low Risk Customer")

        st.divider()

        # Recommended Action
        st.subheader("Recommended Action")
        if prob >= 0.7:
            st.write("• Immediate retention call")
            st.write("• Offer loyalty discount")
            st.write("• Send targeted email")
        elif prob >= 0.4:
            st.write("• Send retention email")
            st.write("• Offer small incentive")
        else:
            st.write("• Customer stable")

        st.divider()

        # Model Performance
        st.subheader("Model Performance")
        col1, col2, col3 = st.columns(3)
        with col1:
            col1.metric("AUC", "0.85")
        with col2:
            col2.metric("Recall", "0.61")
        with col3:
            col3.metric("Precision", "0.61")

        st.divider()

        # Top Feature Importance
        st.subheader("Top Feature Importance")
        importances = rf.calibrated_classifiers_[0].estimator.feature_importances_
        features = input_data.columns
        fi = pd.Series(importances, index=features).sort_values(ascending=False)[:10]
        feature_map = {
            "age": "Age",
            "credit_score": "Credit Score",
            "tenure": "Tenure",
            "balance": "Account Balance",
            "products_number": "Number of Products",
            "credit_card": "Has Credit Card",
            "active_member": "Active Member",
            "estimated_salary": "Estimated Salary",
            "country_France": "France Customer",
            "country_Germany": "Germany Customer",
            "country_Spain": "Spain Customer",
            "gender_Female": "Female",
            "gender_Male": "Male",
            "age_group_young": "Young Age Group",
            "age_group_mid_age": "Middle Age Group",
            "age_group_senior": "Senior Age Group",
            "age_group_elderly": "Elderly Age Group"
        }
        fi.index = fi.index.map(lambda x: feature_map.get(x, x))
        st.bar_chart(fi)

        # Model Performance Charts
        st.subheader("Model Performance Charts")
        col1, col2 = st.columns(2)
        with col1:
            st.image("reports/roc/roc_comparison.png", caption="ROC Curve", width=400)
        with col2:
            st.image("reports/confusion/confusion_matrix_comparison.png", caption="Confusion Matrix", width=400)

        # Gain and Lift
        st.image("reports/gain_lift/cumulative_gain.png", caption="Cumulative Gain Chart", width=600)
        st.image("reports/gain_lift/lift_curve.png", caption="Lift Curve", width=600)