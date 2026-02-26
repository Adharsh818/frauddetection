import logging
import pandas as pd
from database import db_manager
from model.train import train_model
from model.predict import invalidate_model_cache
from utils.preprocessing import FEATURE_NAMES

logger = logging.getLogger(__name__)


def trigger_retrain() -> dict:
    logger.info("Retrain triggered. Fetching recent transactions...")

    transactions = db_manager.get_recent_transactions(limit=500)

    if len(transactions) < 100:
        logger.warning("Not enough data for retraining (%d samples).", len(transactions))
        return {
            "success": False,
            "reason": f"Insufficient data: {len(transactions)} samples (need >= 100)",
            "old_accuracy": None,
            "new_accuracy": None,
        }

    active = db_manager.get_active_model()
    old_accuracy = active["accuracy"] if active else 0.0

    try:
        rows = []
        for t in transactions:
            try:
                import json
                features = json.loads(t["features_json"])
                features["label"] = t["is_fraud"]
                rows.append(features)
            except Exception:
                continue

        df = pd.DataFrame(rows)
        if "label" not in df.columns or len(df) < 100:
            raise ValueError("DataFrame construction failed or insufficient rows.")

        for col in FEATURE_NAMES:
            if col not in df.columns:
                df[col] = 0.0

        clf, scaler, new_accuracy, report = train_model(df)

        if new_accuracy > old_accuracy:
            invalidate_model_cache()
            logger.info(
                "Retrain successful. %.4f -> %.4f. Model deployed.", old_accuracy, new_accuracy
            )
            return {
                "success": True,
                "old_accuracy": old_accuracy,
                "new_accuracy": new_accuracy,
                "version": db_manager.get_active_model()["version_name"],
            }
        else:
            db_manager.rollback_model(active["id"] if active else 1)
            invalidate_model_cache()
            logger.warning(
                "New model (%.4f) did not improve over current (%.4f). Reverting.",
                new_accuracy,
                old_accuracy,
            )
            return {
                "success": False,
                "reason": "New model accuracy did not improve.",
                "old_accuracy": old_accuracy,
                "new_accuracy": new_accuracy,
            }

    except Exception as exc:
        logger.error("Retraining failed: %s", exc, exc_info=True)
        if active:
            db_manager.rollback_model(active["id"])
            invalidate_model_cache()
        return {
            "success": False,
            "reason": str(exc),
            "old_accuracy": old_accuracy,
            "new_accuracy": None,
        }
