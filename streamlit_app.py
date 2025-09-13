import streamlit as st
import pandas as pd
import requests
import joblib
from pathlib import Path

st.set_page_config(page_title="Risk Dashboard", layout="wide")
st.title("Risk Monitoring & Model Validation Dashboard")

# -----------------------------
# KPI Section (from Flask API)
# -----------------------------
st.header("Key Risks (Latest Day)")
try:
    resp = requests.get("http://127.0.0.1:8501/kpis").json()
    st.write(f"📅 Date: {resp['date']}")
    cols = st.columns(len(resp["risks"]))
    for i, r in enumerate(resp["risks"]):
        cols[i].metric(r["risk_name"], r["value"])
except Exception as e:
    st.error(f"Could not fetch KPIs from API: {e}")

st.markdown("---")

# -----------------------------
# Vendor Risk Scores (from Flask API)
# -----------------------------
st.header("Vendor Risk Scores (Top 10)")
try:
    resp = requests.get("http://127.0.0.1:8501/vendor_scores").json()
    df_vendors = pd.DataFrame(resp)
    st.dataframe(df_vendors)
except Exception as e:
    st.error(f"Could not fetch vendor scores from API: {e}")

st.markdown("---")

# -----------------------------
# Model Scenario Testing (local)
# -----------------------------
st.header("Vendor Risk Scenario Testing")
df_v = pd.read_csv("sample_data/vendors.csv")

# load model for scenario testing
model_path = Path("models/model.joblib")
if model_path.exists():
    bundle = joblib.load(model_path)
    model = bundle["model"]
    cols = bundle["feature_columns"]
    contract_mean = bundle.get("contract_mean", 0)
    contract_std = bundle.get("contract_std", 1)

    st.subheader("Select a Vendor for Scenario")
    demo = df_v.sample(1).iloc[0].to_dict()
    st.write("🎯 Selected vendor:", demo["vendor_id"])

    # interactive sliders / inputs
    fh = st.slider("Financial health (0-1)", 0.0, 1.0, float(demo["financial_health"]))
    sr = st.slider("Security rating (0-1)", 0.0, 1.0, float(demo["security_rating"]))
    pi = st.number_input("Prior incidents", min_value=0, max_value=10, value=int(demo["prior_incidents"]))
    contract = st.number_input("Contract value (USD)", value=float(demo["contract_value"]))

    # Create dataframe for prediction
    X = pd.DataFrame([{
        "financial_health": fh,
        "prior_incidents": pi,
        "security_rating": sr,
        "contract_value": contract
    }])

    # Apply same scaling as training
    X["contract_value"] = (X["contract_value"] - contract_mean) / (contract_std + 1e-9)

    # Predict risk probability
    prob = model.predict_proba(X)[0, 1]
    st.metric("Predicted probability of HIGH RISK", round(float(prob), 3))

else:
    st.info("⚠️ Train model first (run `python train_model.py`)")

st.markdown("---")
st.caption("Lightweight demo: KPIs and Vendor Scores are fetched from Flask API (http://127.0.0.1:8501).")
