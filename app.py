from flask import Flask, jsonify
import pandas as pd
import joblib
from pathlib import Path

app = Flask(__name__)

DATA_DIR = Path("sample_data")
MODEL_PATH = Path("models/model.joblib")

@app.route("/kpis")
def kpis():
    df = pd.read_csv(DATA_DIR / "logs.csv")
    latest = df['date'].max()
    today = df[df['date'] == latest]

    risks = [
        {
            "risk_name": "Unauthorized Access Risk",
            "metric": "failed_logins",
            "value": int(today['failed_logins'].sum())
        },
        {
            "risk_name": "Vulnerability Exploitation Risk",
            "metric": "avg_patch_compliance",
            "value": round(float(today['patch_compliance'].mean()), 2)
        },
        {
            "risk_name": "Infrastructure Weakness Risk",
            "metric": "total_high_vulns",
            "value": int(today['vuln_high'].sum())
        }
    ]

    return jsonify({"date": latest, "risks": risks})


@app.route("/vendor_scores")
def vendor_scores():
    df = pd.read_csv(DATA_DIR / "vendors.csv")
    model_bundle = joblib.load(MODEL_PATH)
    model = model_bundle["model"]
    cols = model_bundle["feature_columns"]

    X = df[cols].copy()
    X["contract_value"] = (X["contract_value"] - X["contract_value"].mean()) / (
        X["contract_value"].std() + 1e-9
    )
    probs = model.predict_proba(X)[:, 1]

    # Risk mapping
    risk_map = {
        "financial_health": "Financial Risk",
        "prior_incidents": "Operational Risk",
        "security_rating": "Cybersecurity Risk",
        "contract_value": "Concentration Risk"
    }

    df_out = df.copy()
    df_out["risk_prob"] = probs

    # Add "main risk category" based on lowest feature values
    df_out["risk_categories"] = df_out.apply(
        lambda row: ", ".join(
            [
                name for feature, name in risk_map.items()
                if (
                    (feature == "financial_health" and row[feature] < 0.5)
                    or (feature == "prior_incidents" and row[feature] >= 1)
                    or (feature == "security_rating" and row[feature] < 0.4)
                    or (feature == "contract_value" and row[feature] > df["contract_value"].mean())
                )
            ]
        ),
        axis=1,
    )

    top = df_out[["vendor_id", "risk_prob", "risk_categories"]].sort_values(
        "risk_prob", ascending=False
    ).head(10)

    return top.to_json(orient="records")


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=8501)
