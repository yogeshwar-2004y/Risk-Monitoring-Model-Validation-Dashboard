# Risk Monitoring & Model Validation – Lightweight Portfolio Project

**Stack:** Python (pandas, scikit-learn), Flask, Streamlit, SQLite/CSV

This project contains two complementary components:
1. **Real-time Risk Monitoring (simulated)** — processes log-like data producing KRIs and alert thresholds.
2. **Vendor Risk Scoring & Model Validation** — train & validate a simple ML model that scores vendor risk.

Files:
- `data_gen.py` — generates synthetic logs and vendor datasets.
- `train_model.py` — trains a simple logistic regression vendor risk model and saves `model.joblib`.
- `app.py` — a minimal Flask API serving KRIs and vendor risk scores.
- `streamlit_app.py` — Streamlit dashboard to visualize KRIs and model validation results.
- `requirements.txt` — Python dependencies.
- `sample_data/` — generated CSVs (logs.csv, vendors.csv).
- `models/model.joblib` — trained model.

Run (local):
1. Install dependencies: `pip install -r requirements.txt`
2. Generate data & train model:
   - `python data_gen.py`
   - `python train_model.py`
3. Run Flask API:
   - `python app.py`
4. Run dashboard (separate terminal):
   - `streamlit run streamlit_app.py`

The project is lightweight and intended for demonstration / portfolio use.
