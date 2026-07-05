# AI-Driven Financial System — Fraud Detection (Base Project)

A minimal, end-to-end base project for an AI-driven financial system:
a **real-time credit card fraud detection service** with a trained
scikit-learn model, a Flask REST API, and a simple web UI.

This is meant as a **starting point/skeleton** you can extend with a
real dataset, better models, authentication, a database, etc.

## Project Structure

```
ai_financial_system/
├── app.py                     # Flask app (web UI + REST API)
├── requirements.txt
├── data/
│   ├── generate_data.py       # Creates synthetic transaction dataset
│   └── transactions.csv       # Generated dataset (created on first run)
├── model/
│   ├── train_model.py         # Trains & saves the fraud detection model
│   └── fraud_model.joblib     # Saved trained pipeline (created after training)
├── templates/
│   └── index.html             # Web UI form + results
└── static/
    └── style.css              # UI styling
```

## How It Works

1. **Data**: `data/generate_data.py` synthesizes ~20,000 transactions
   with realistic-looking features (amount, time of day, transaction
   type, merchant category, location risk score, distance from home,
   recent transaction frequency) and a `is_fraud` label. Replace this
   with real data (e.g. the Kaggle "Credit Card Fraud Detection"
   dataset) when you're ready.

2. **Model**: `model/train_model.py` builds a scikit-learn `Pipeline`
   (StandardScaler + OneHotEncoder → RandomForestClassifier with
   `class_weight="balanced"` to handle the fraud class imbalance),
   trains it, prints a classification report + ROC-AUC, and saves the
   fitted pipeline to `model/fraud_model.joblib`.

3. **Serving**: `app.py` loads the saved pipeline and exposes:
   - `GET /` — a web form to manually test a transaction
   - `POST /api/predict` — JSON API for programmatic predictions
   - `GET /api/health` — health check

## Setup & Run

```bash
# 1. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Generate synthetic data
python data/generate_data.py

# 4. Train the model
python model/train_model.py

# 5. Run the web app
python app.py
```

Then open **http://127.0.0.1:5000** in your browser.

## API Example

```bash
curl -X POST http://127.0.0.1:5000/api/predict \
  -H "Content-Type: application/json" \
  -d '{
        "amount": 850.00,
        "hour_of_day": 3,
        "transaction_type": "withdrawal",
        "merchant_category": "electronics",
        "location_risk_score": 0.85,
        "distance_from_home_km": 420,
        "num_transactions_last_hour": 6
      }'
```

Response:
```json
{
  "is_fraud": 1,
  "fraud_probability": 0.83,
  "risk_level": "HIGH"
}
```

## Extending This Base Project

- **Real data**: swap `data/transactions.csv` for a real, labeled dataset.
- **Better models**: try XGBoost/LightGBM, or a neural network (Keras/PyTorch).
- **Explainability**: add SHAP values to explain individual predictions.
- **Persistence**: log every prediction to a database (e.g. PostgreSQL) for auditing.
- **Auth & security**: add API keys / OAuth before exposing `/api/predict` publicly.
- **Monitoring**: track model drift and prediction distribution over time.
- **Other financial AI use cases**: this same skeleton (data → train → serve → UI)
  can be adapted for credit scoring, stock forecasting, or a personal finance assistant.

## Disclaimer

This is a **demo/educational base project** using synthetic data. It
is not production-ready fraud detection and should not be used to
make real financial decisions without significant further validation,
compliance review, and real-world data.
