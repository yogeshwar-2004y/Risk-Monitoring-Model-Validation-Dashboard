import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib

out = Path("sample_data")
df = pd.read_csv(out / "vendors.csv")

# Features and label
X = df[["financial_health", "prior_incidents", "security_rating", "contract_value"]].copy()

# Compute scaling params for contract_value
contract_mean = X["contract_value"].mean()
contract_std = X["contract_value"].std() + 1e-9
X["contract_value"] = (X["contract_value"] - contract_mean) / contract_std

y = df["high_risk_label"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# Train model
model = LogisticRegression()
model.fit(X_train, y_train)
preds = model.predict(X_test)

print("Classification report:\n", classification_report(y_test, preds))

# Save model and scaling params
Path("models").mkdir(exist_ok=True)
joblib.dump(
    {
        "model": model,
        "feature_columns": list(X.columns),
        "contract_mean": contract_mean,
        "contract_std": contract_std,
    },
    "models/model.joblib",
)

X_test.to_csv("models/X_test_sample.csv", index=False)
print("Model trained and saved to models/model.joblib")
