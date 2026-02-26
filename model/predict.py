import logging
import joblib
import numpy as np
from functools import lru_cache
from pathlib import Path

import config
from database import db_manager
from utils.preprocessing import FEATURE_NAMES, preprocess_features

logger = logging.getLogger(__name__)

_model_cache: dict = {}


def _load_active_model() -> tuple:
    active = db_manager.get_active_model()
    if not active:
        raise RuntimeError("No active model found. Run initial training first.")

    version = active["version_name"]
    if _model_cache.get("version") == version:
        return _model_cache["clf"], _model_cache["scaler"]

    clf = joblib.load(active["model_path"])
    scaler = joblib.load(active["scaler_path"])
    _model_cache.update({"version": version, "clf": clf, "scaler": scaler})
    logger.debug("Loaded model %s from disk.", version)
    return clf, scaler


def predict_transaction(transaction: dict) -> dict:
    clf, scaler = _load_active_model()
    features = preprocess_features(transaction)
    features_scaled = scaler.transform(features)

    probability = clf.predict_proba(features_scaled)[0][1]
    prediction = int(probability >= config.FRAUD_THRESHOLD)

    active = db_manager.get_active_model()

    return {
        "prediction": prediction,
        "probability": round(float(probability), 4),
        "threshold_used": config.FRAUD_THRESHOLD,
        "model_version": active["version_name"] if active else "unknown",
    }


def invalidate_model_cache() -> None:
    _model_cache.clear()
    logger.info("Model cache invalidated.")
