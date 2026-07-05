"""
train_model.py
---------------
Trains a fraud-detection classifier on the transaction dataset and
saves the fitted pipeline (preprocessing + model) to disk with joblib.

Usage:
    python model/train_model.py
"""

import os
import sys
import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

NUMERIC_FEATURES = [
    "amount",
    "hour_of_day",
    "location_risk_score",
    "distance_from_home_km",
    "num_transactions_last_hour",
]
CATEGORICAL_FEATURES = ["transaction_type", "merchant_category"]
TARGET = "is_fraud"

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "transactions.csv")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "fraud_model.joblib")


def load_data(path=DATA_PATH):
    if not os.path.exists(path):
        # Generate data on the fly if it doesn't exist yet
        from data.generate_data import generate_transactions
        df = generate_transactions()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        df.to_csv(path, index=False)
    else:
        df = pd.read_csv(path)
    return df


def build_pipeline():
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )

    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        class_weight="balanced",   # helps with imbalanced fraud data
        random_state=42,
        n_jobs=-1,
    )

    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("classifier", clf),
    ])
    return pipeline


def main():
    df = load_data()

    X = df[NUMERIC_FEATURES + CATEGORICAL_FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    y_proba = pipeline.predict_proba(X_test)[:, 1]

    print("=== Classification Report ===")
    print(classification_report(y_test, y_pred, digits=3))
    print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

    joblib.dump(pipeline, MODEL_PATH)
    print(f"\nModel saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
