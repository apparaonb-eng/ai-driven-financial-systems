"""
generate_data.py
-----------------
Generates a synthetic credit-card-transaction dataset for the
AI-Driven Fraud Detection base project.

In a real system you would replace this with actual transaction
data (e.g. from a data warehouse or the Kaggle "Credit Card Fraud
Detection" dataset). This synthetic generator exists so the project
runs end-to-end out of the box with no external downloads.
"""

import numpy as np
import pandas as pd

RANDOM_SEED = 42
N_SAMPLES = 20000
FRAUD_RATIO = 0.03  # ~3% of transactions are fraudulent


def generate_transactions(n_samples=N_SAMPLES, fraud_ratio=FRAUD_RATIO, seed=RANDOM_SEED):
    rng = np.random.default_rng(seed)

    n_fraud = int(n_samples * fraud_ratio)
    n_legit = n_samples - n_fraud

    # ---- Legitimate transactions ----
    legit = pd.DataFrame({
        "amount": rng.gamma(shape=2.0, scale=40, size=n_legit),          # mostly small amounts
        "hour_of_day": rng.normal(loc=14, scale=4, size=n_legit).clip(0, 23),
        "transaction_type": rng.choice(
            ["purchase", "withdrawal", "transfer", "online"],
            size=n_legit, p=[0.55, 0.15, 0.10, 0.20]
        ),
        "merchant_category": rng.choice(
            ["grocery", "electronics", "travel", "utilities", "entertainment"],
            size=n_legit, p=[0.35, 0.15, 0.10, 0.25, 0.15]
        ),
        "location_risk_score": rng.beta(2, 8, size=n_legit),             # low risk mostly
        "distance_from_home_km": rng.exponential(scale=15, size=n_legit),
        "num_transactions_last_hour": rng.poisson(lam=1.0, size=n_legit),
        "is_fraud": 0,
    })

    # ---- Fraudulent transactions (different statistical profile) ----
    fraud = pd.DataFrame({
        "amount": rng.gamma(shape=3.0, scale=150, size=n_fraud),          # larger amounts
        "hour_of_day": rng.uniform(0, 23, size=n_fraud),                  # fraud spread across day/night
        "transaction_type": rng.choice(
            ["purchase", "withdrawal", "transfer", "online"],
            size=n_fraud, p=[0.20, 0.30, 0.30, 0.20]
        ),
        "merchant_category": rng.choice(
            ["grocery", "electronics", "travel", "utilities", "entertainment"],
            size=n_fraud, p=[0.10, 0.35, 0.30, 0.05, 0.20]
        ),
        "location_risk_score": rng.beta(6, 3, size=n_fraud),              # higher risk
        "distance_from_home_km": rng.exponential(scale=200, size=n_fraud),
        "num_transactions_last_hour": rng.poisson(lam=4.0, size=n_fraud),
        "is_fraud": 1,
    })

    df = pd.concat([legit, fraud], ignore_index=True)
    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)  # shuffle
    df["hour_of_day"] = df["hour_of_day"].round().astype(int).clip(0, 23)
    df["amount"] = df["amount"].round(2)
    df["location_risk_score"] = df["location_risk_score"].round(3)
    df["distance_from_home_km"] = df["distance_from_home_km"].round(1)

    return df


if __name__ == "__main__":
    df = generate_transactions()
    out_path = "data/transactions.csv"
    df.to_csv(out_path, index=False)
    print(f"Generated {len(df)} transactions -> {out_path}")
    print(df["is_fraud"].value_counts(normalize=True))
