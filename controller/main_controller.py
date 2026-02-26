import logging
from database import db_manager
from model.predict import predict_transaction
from model.retrain_manager import trigger_retrain
from drift.drift_detector import DriftDetector
from security.encryption import encrypt_transaction

logger = logging.getLogger(__name__)

_drift_detector = DriftDetector()
_retrain_in_progress = False


def get_drift_detector() -> DriftDetector:
    return _drift_detector


def process_transaction(transaction: dict) -> dict:
    node_id = transaction.pop("node_id", "manual")

    encrypted = encrypt_transaction(transaction)

    result = predict_transaction(transaction)
    prediction = result["prediction"]
    probability = result["probability"]
    is_fraud = prediction

    amount = transaction.get("amount", 0.0)
    tx_id = db_manager.insert_transaction(
        amount=amount,
        features=transaction,
        prediction=prediction,
        probability=probability,
        is_fraud=is_fraud,
        node_id=node_id,
        encrypted_payload=encrypted,
    )

    _drift_detector.update(prediction, is_fraud)
    drift_status = _drift_detector.check_drift()

    if drift_status["drift_detected"]:
        logger.warning("Drift detected: %s", drift_status["reason"])
        db_manager.insert_drift_event(
            reason=drift_status["reason"],
            accuracy=drift_status["accuracy"],
            action="auto_retrain_triggered",
        )
        _auto_retrain_if_needed()
        _drift_detector.reset()

    return {
        "tx_id": tx_id,
        "node_id": node_id,
        "prediction": prediction,
        "probability": probability,
        "is_fraud": is_fraud,
        "model_version": result["model_version"],
        "drift_status": drift_status,
    }


def _auto_retrain_if_needed() -> None:
    global _retrain_in_progress
    if _retrain_in_progress:
        return
    _retrain_in_progress = True
    try:
        logger.info("Auto-retraining triggered by drift...")
        retrain_result = trigger_retrain()
        logger.info("Auto-retrain result: %s", retrain_result)
    except Exception as exc:
        logger.error("Auto-retrain failed: %s", exc)
    finally:
        _retrain_in_progress = False


def manual_retrain() -> dict:
    logger.info("Manual retrain initiated.")
    result = trigger_retrain()
    logger.info("Manual retrain complete: %s", result)
    return result


def get_system_stats() -> dict:
    total = db_manager.get_transaction_count()
    fraud = db_manager.get_fraud_count()
    active = db_manager.get_active_model()
    drift = _drift_detector.check_drift()

    return {
        "total_transactions": total,
        "fraud_count": fraud,
        "fraud_rate": round(fraud / total * 100, 2) if total > 0 else 0.0,
        "current_accuracy": round(drift["accuracy"] * 100, 2),
        "active_model": active["version_name"] if active else "None",
        "active_model_accuracy": round(active["accuracy"] * 100, 2) if active else 0.0,
        "drift_detected": drift["drift_detected"],
        "drift_reason": drift["reason"],
    }
