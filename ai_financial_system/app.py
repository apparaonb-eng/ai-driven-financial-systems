"""
app.py
------
Flask application that serves:
  1. A simple web form (/) for submitting a transaction and viewing
     the fraud prediction.
  2. A JSON REST API (/api/predict) for programmatic access.

Run with:
    python app.py
Then open http://127.0.0.1:5000 in your browser.
"""

import os
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model", "fraud_model.joblib")

app = Flask(__name__)

NUMERIC_FEATURES = [
    "amount",
    "hour_of_day",
    "location_risk_score",
    "distance_from_home_km",
    "num_transactions_last_hour",
]
CATEGORICAL_FEATURES = ["transaction_type", "merchant_category"]

_model = None  # lazy-loaded model, cached after first load


def get_model():
    global _model
    if _model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run `python model/train_model.py` first to train and save it."
            )
        _model = joblib.load(MODEL_PATH)
    return _model


def build_input_df(data: dict) -> pd.DataFrame:
    """Validate + coerce incoming form/JSON data into a one-row DataFrame."""
    row = {
        "amount": float(data.get("amount", 0)),
        "hour_of_day": int(data.get("hour_of_day", 0)),
        "location_risk_score": float(data.get("location_risk_score", 0)),
        "distance_from_home_km": float(data.get("distance_from_home_km", 0)),
        "num_transactions_last_hour": int(data.get("num_transactions_last_hour", 0)),
        "transaction_type": data.get("transaction_type", "purchase"),
        "merchant_category": data.get("merchant_category", "grocery"),
    }
    return pd.DataFrame([row], columns=NUMERIC_FEATURES + CATEGORICAL_FEATURES)


def predict(data: dict) -> dict:
    model = get_model()
    X = build_input_df(data)
    proba = float(model.predict_proba(X)[0, 1])
    label = int(proba >= 0.5)
    return {
        "is_fraud": label,
        "fraud_probability": round(proba, 4),
        "risk_level": (
            "HIGH" if proba >= 0.7 else "MEDIUM" if proba >= 0.3 else "LOW"
        ),
    }


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    if request.method == "POST":
        try:
            result = predict(request.form)
        except FileNotFoundError as e:
            error = str(e)
        except Exception as e:  # noqa: BLE001
            error = f"Invalid input: {e}"
    return render_template("index.html", result=result, error=error)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    try:
        data = request.get_json(force=True)
        result = predict(data)
        return jsonify(result), 200
    except FileNotFoundError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:  # noqa: BLE001
        return jsonify({"error": f"Invalid input: {e}"}), 400


@app.route("/api/health", methods=["GET"])
def health():
    model_ready = os.path.exists(MODEL_PATH)
    return jsonify({"status": "ok", "model_ready": model_ready})


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
