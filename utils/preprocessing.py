import numpy as np
import pandas as pd
import random
from typing import Any

FEATURE_NAMES = [
    "amount",
    "hour_of_day",
    "day_of_week",
    "transaction_frequency",
    "avg_transaction_amount",
    "amount_deviation",
    "merchant_risk_score",
    "geo_distance",
    "is_international",
    "account_age_days",
]


def generate_synthetic_transaction(force_fraud: bool = False) -> dict:
    is_fraud = force_fraud or (random.random() < 0.1)

    if is_fraud:
        amount = random.uniform(800, 5000)
        hour = random.choice([0, 1, 2, 3, 22, 23])
        merchant_risk = random.uniform(0.7, 1.0)
        geo_dist = random.uniform(500, 5000)
        is_intl = 1
        freq = random.uniform(0.1, 0.5)
        avg_amount = random.uniform(50, 200)
    else:
        amount = random.uniform(5, 500)
        hour = random.randint(8, 21)
        merchant_risk = random.uniform(0.0, 0.4)
        geo_dist = random.uniform(0, 100)
        is_intl = random.choice([0, 0, 0, 1])
        freq = random.uniform(1.0, 10.0)
        avg_amount = random.uniform(100, 600)

    day_of_week = random.randint(0, 6)
    amount_deviation = abs(amount - avg_amount) / (avg_amount + 1)
    account_age = random.randint(30, 3650)

    return {
        "amount": round(amount, 2),
        "hour_of_day": hour,
        "day_of_week": day_of_week,
        "transaction_frequency": round(freq, 2),
        "avg_transaction_amount": round(avg_amount, 2),
        "amount_deviation": round(amount_deviation, 4),
        "merchant_risk_score": round(merchant_risk, 4),
        "geo_distance": round(geo_dist, 2),
        "is_international": is_intl,
        "account_age_days": account_age,
        "_is_fraud": int(is_fraud),
    }


def preprocess_features(transaction: dict) -> np.ndarray:
    return np.array([[transaction[f] for f in FEATURE_NAMES]], dtype=float)


def generate_synthetic_dataset(n: int = 2000) -> pd.DataFrame:
    fraud_count = int(n * 0.1)
    legit_count = n - fraud_count

    records = [generate_synthetic_transaction(force_fraud=True) for _ in range(fraud_count)]
    records += [generate_synthetic_transaction(force_fraud=False) for _ in range(legit_count)]
    random.shuffle(records)

    df = pd.DataFrame(records)
    df["label"] = df["_is_fraud"]
    df.drop(columns=["_is_fraud"], inplace=True)
    return df
