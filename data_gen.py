import pandas as pd
import numpy as np
from pathlib import Path
import random
random.seed(42)
np.random.seed(42)
out = Path("sample_data")
out.mkdir(parents=True, exist_ok=True)

# Generate synthetic logs (failed logins, patch compliance by host, vulnerability counts)
n_hosts = 30
hosts = [f"host-{i:03d}" for i in range(1, n_hosts+1)]
records = []
for day in pd.date_range(end=pd.Timestamp.today(), periods=30):
    for h in hosts:
        failed_logins = np.random.poisson(lam=2)
        patch_compliance = max(50, min(100, int(np.random.normal(90,8))))
        vuln_high = np.random.poisson(lam=0.1)
        vuln_medium = np.random.poisson(lam=1)
        records.append({
            "date": day.strftime("%Y-%m-%d"),
            "host": h,
            "failed_logins": int(failed_logins),
            "patch_compliance": int(patch_compliance),
            "vuln_high": int(vuln_high),
            "vuln_medium": int(vuln_medium)
        })
df_logs = pd.DataFrame(records)
df_logs.to_csv(out / "logs.csv", index=False)

# Generate vendor dataset for risk scoring
n_vendors = 120
vendors = []
for i in range(1, n_vendors+1):
    financial_health = np.random.normal(0.7, 0.15)  # 0..1 (higher better)
    prior_incidents = np.random.poisson(lam=0.3)
    security_rating = np.clip(np.random.normal(0.6,0.2), 0, 1)
    contract_value = np.random.exponential(scale=200000)  # in USD
    # synthetic label: high risk if poor finances, many incidents or low security rating
    risk_score = (financial_health < 0.5) + (prior_incidents >= 1) + (security_rating < 0.4)
    high_risk = 1 if risk_score >= 2 else 0
    vendors.append({
        "vendor_id": f"V{1000+i}",
        "financial_health": round(float(financial_health),3),
        "prior_incidents": int(prior_incidents),
        "security_rating": round(float(security_rating),3),
        "contract_value": round(float(contract_value),2),
        "high_risk_label": high_risk
    })
df_vendors = pd.DataFrame(vendors)
df_vendors.to_csv(out / "vendors.csv", index=False)

print("Generated sample_data/logs.csv and sample_data/vendors.csv")
